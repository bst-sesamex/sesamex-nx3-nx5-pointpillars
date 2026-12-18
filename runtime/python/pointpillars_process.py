# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""PointPillars (KITTI, 4 classes) CPU pre/post-processing: the single source of truth.

Split of work:
  CPU   points -> pillars (voxelize) -> 10-channel pillar features -> pseudo image
  NPU   backbone + 4 detection heads (12 outputs: cls / box / dir per anchor class)
  CPU   anchor decode -> score filter -> top-100 -> axis-aligned BEV NMS -> direction fix

Semantics follow the training code (second.core.point_cloud_ops / PillarFeatureNet /
PointPillarsDecoder); runtime/cpp/src/pointpillars_process.cpp reproduces this file
bit for bit (sequential float32 sums, same rounding, same tie-breaking).

Pillar feature layout (channels of the [10, 400, 352] pseudo image):
  0-3  max over the pillar's points of (x, y, z, r) - pillar mean  (padded rows count as 0)
  4-7  pillar mean (x, y, z, r)
  8-9  pillar centre x, y
The model input is int8 with scale 1.0: q = clip(floor(v), -128, 127).
"""
import ctypes
import math
import os
import numpy as np
try:
    import pybsnn
    _HAS_PYBSNN_QUANT = hasattr(pybsnn, "quantize")
except ImportError:
    pybsnn = None
    _HAS_PYBSNN_QUANT = False


def _load_pp_ops():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libpointpillars_ops.so")
    if not os.path.isfile(so_path):
        return None
    try:
        lib = ctypes.CDLL(so_path)
        lib.voxelize_pointpillars.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.voxelize_pointpillars.restype = None
        return lib
    except OSError:
        return None


_PP_OPS = _load_pp_ops()

# ---- configuration (config/multiclass/xyres_20.yaml) ----
PC_LOW = np.array([0.0, -40.0, -3.0], np.float32)
PC_HIGH = np.array([70.4, 40.0, 1.0], np.float32)
VOXEL = np.array([0.2, 0.2, 4.0], np.float32)
GRID = np.floor((PC_HIGH - PC_LOW) / VOXEL).astype(np.int64)      # (352, 400, 1)  x, y, z
NX, NY = int(GRID[0]), int(GRID[1])
MAX_POINTS = 50
MAX_VOXELS = 12000
NUM_FEATURES = 10
CLASSES = ("Car", "Pedestrian", "Cyclist", "Van")
# anchor generator per class: size (w, l, h), z offset. stride 0.4 m, rotations 0 / 1.57
ANCHOR_SIZES = np.array([[1.6, 3.9, 1.56], [0.6, 0.8, 1.73], [0.6, 1.76, 1.73],
                         [1.87103749, 5.02808195, 2.20964255]], np.float32)
ANCHOR_Z = np.array([-1.78, -1.465, -1.465, -1.78], np.float32)
ANCHOR_STRIDE, ANCHOR_X0, ANCHOR_Y0 = 0.4, 0.2, -39.8
ROTATIONS = np.array([0.0, 1.57], np.float32)
FEAT_H, FEAT_W = 200, 176
SCORE_THRESHOLD = 0.45
NMS_PRE_MAX, NMS_POST_MAX, NMS_IOU = 100, 100, 0.3
# 12 NPU outputs, in model order: for head g in 0..3 -> (cls[8], box[14], dir[4]) channels
HEAD_CHANNELS = (8, 14, 4)


def load_points(path):
    """KITTI velodyne .bin -> (N, 4) float32 x, y, z, reflectance."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def voxelize(points):
    """Points -> (voxel_points [M, 50, 4], num_points [M], coors_xy [M, 2]).

    First-come order, like the training kernel: a voxel is created by the first point
    that falls in it; each voxel keeps its first 50 points; when a 12001st voxel would
    be created, processing stops (later points are dropped, even for existing voxels).
    """
    pts = np.ascontiguousarray(points, dtype=np.float32)
    c = np.floor((pts[:, :3] - PC_LOW) / VOXEL)
    valid = np.all((c >= 0) & (c < GRID.astype(np.float32)), axis=1)
    idx_pt = np.nonzero(valid)[0]
    cx = c[idx_pt, 0].astype(np.int64)
    cy = c[idx_pt, 1].astype(np.int64)
    lin = cy * NX + cx
    # voxels in order of first appearance
    uniq, first = np.unique(lin, return_index=True)
    order = np.argsort(first, kind="stable")
    uniq, first = uniq[order], first[order]
    if uniq.size > MAX_VOXELS:                      # break at the point that opens voxel 12001
        stop = first[MAX_VOXELS]
        idx_pt, lin = idx_pt[:stop], lin[:stop]
        uniq, first = uniq[:MAX_VOXELS], first[:MAX_VOXELS]
    m = uniq.size
    grid_vid = np.full(NX * NY, -1, dtype=np.int32)
    grid_vid[uniq] = np.arange(m, dtype=np.int32)
    vid = grid_vid[lin]
    # rank of each point inside its voxel (stable, in point order)
    srt = np.argsort(vid, kind="stable")
    sorted_vid = vid[srt]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_vid)) + 1]
    rank_sorted = np.arange(sorted_vid.size) - np.repeat(starts, np.diff(np.r_[starts, sorted_vid.size]))
    rank = np.empty_like(rank_sorted)
    rank[srt] = rank_sorted
    keep = rank < MAX_POINTS
    voxels = np.zeros((m, MAX_POINTS, 4), np.float32)
    voxels[vid[keep], rank[keep]] = pts[idx_pt[keep]]
    num = np.bincount(vid[keep], minlength=m).astype(np.int32)
    coors = np.stack([uniq % NX, uniq // NX], axis=1).astype(np.int32)   # (x, y)
    return voxels, num, coors


def pillar_features(voxels, num):
    """[M, 50, 4] -> [M, 10] float32 (see module docstring)."""
    m = voxels.shape[0]
    total = np.zeros((m, 4), np.float32)
    for j in range(MAX_POINTS):                     # sequential float32 sum, same order as C++
        total += voxels[:, j, :]
    mean = total / num[:, None].astype(np.float32)
    valid = (np.arange(MAX_POINTS)[None, :] < num[:, None])[..., None]
    centered = np.where(valid, voxels - mean[:, None, :], np.float32(0.0))
    feat_max = centered.max(axis=1)
    return np.concatenate([feat_max, mean], axis=1)


def pseudo_image(points):
    """Points -> float32 pseudo image [10, 400, 352] (empty pillars are 0)."""
    voxels, num, coors = voxelize(points)
    f8 = pillar_features(voxels, num)
    img = np.zeros((NUM_FEATURES, NY, NX), np.float32)
    ys, xs = coors[:, 1], coors[:, 0]
    img[:8, ys, xs] = f8.T
    img[8, ys, xs] = xs.astype(np.float32) * VOXEL[0] + (PC_LOW[0] + VOXEL[0] / np.float32(2))
    img[9, ys, xs] = ys.astype(np.float32) * VOXEL[1] + (PC_LOW[1] + VOXEL[1] / np.float32(2))
    return img


def quantize(img):
    """float [10, H, W] -> int8 [10, H, W]; the model input scale is 1.0 with floor rounding."""
    return np.clip(np.floor(img), -128, 127).astype(np.int8)


def preprocess(points):
    """Points -> uint8 HWC [400, 352, 10]: repo-local NEON voxelize op with pure NumPy fallback."""
    pts = np.ascontiguousarray(points, dtype=np.float32)
    if _PP_OPS is not None:
        out = np.empty((NY, NX, NUM_FEATURES), dtype=np.uint8)
        _PP_OPS.voxelize_pointpillars(
            pts.ctypes.data, int(pts.shape[0]), PC_LOW.ctypes.data, VOXEL.ctypes.data,
            NX, NY, MAX_POINTS, MAX_VOXELS, out.ctypes.data,
        )
        return out
    c = np.floor((pts[:, :3] - PC_LOW) / VOXEL)
    valid = (
        (c[:, 0] >= 0) & (c[:, 0] < NX)
        & (c[:, 1] >= 0) & (c[:, 1] < NY)
        & (c[:, 2] >= 0) & (c[:, 2] < 1)
    )
    idx_pt = np.nonzero(valid)[0]
    img_hwc = np.zeros((NY, NX, NUM_FEATURES), dtype=np.float32)
    if idx_pt.size == 0:
        return img_hwc.astype(np.int8).view(np.uint8)

    cx = c[idx_pt, 0].astype(np.int32)
    cy = c[idx_pt, 1].astype(np.int32)
    lin = cy * NX + cx
    uniq, first = np.unique(lin, return_index=True)
    order = np.argsort(first, kind="stable")
    uniq, first = uniq[order], first[order]
    if uniq.size > MAX_VOXELS:
        stop = first[MAX_VOXELS]
        idx_pt, lin = idx_pt[:stop], lin[:stop]
        uniq = uniq[:MAX_VOXELS]

    m = uniq.size
    grid_vid = np.full(NX * NY, -1, dtype=np.int32)
    grid_vid[uniq] = np.arange(m, dtype=np.int32)
    vid = grid_vid[lin]

    srt = np.argsort(vid, kind="stable")
    sorted_vid = vid[srt]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_vid)) + 1]
    counts = np.diff(np.r_[starts, sorted_vid.size])
    rank_sorted = np.arange(sorted_vid.size, dtype=np.int32) - np.repeat(starts, counts)
    keep_s = rank_sorted < MAX_POINTS

    pts_kept = pts[idx_pt[srt[keep_s]]]
    vid_kept = sorted_vid[keep_s]
    starts_k = np.r_[0, np.flatnonzero(np.diff(vid_kept)) + 1]
    num = np.minimum(counts, MAX_POINTS).astype(np.int32)

    total = np.add.reduceat(pts_kept, starts_k, axis=0)
    mean = total / num[:, None].astype(np.float32)
    centered = pts_kept - np.repeat(mean, num, axis=0)
    feat_max = np.maximum.reduceat(centered, starts_k, axis=0)
    feat_max = np.where(num[:, None] < MAX_POINTS, np.maximum(feat_max, np.float32(0.0)), feat_max)

    xs = (uniq % NX).astype(np.int32)
    ys = (uniq // NX).astype(np.int32)
    img_hwc[ys, xs, :4] = feat_max
    img_hwc[ys, xs, 4:8] = mean
    img_hwc[ys, xs, 8] = xs.astype(np.float32) * VOXEL[0] + (PC_LOW[0] + VOXEL[0] / np.float32(2))
    img_hwc[ys, xs, 9] = ys.astype(np.float32) * VOXEL[1] + (PC_LOW[1] + VOXEL[1] / np.float32(2))

    if _HAS_PYBSNN_QUANT:
        return pybsnn.quantize(img_hwc, 1.0, dtype="int8", rounding="floor").view(np.uint8)
    return quantize(img_hwc).view(np.uint8)


def to_float_input(img):
    """Float pseudo image -> [1, 10, 400, 352] for quant_model.onnx / the float ONNX."""
    return np.floor(img).clip(-128, 127).astype(np.float32)[None]


# ---------------------------------------------------------------- post-processing
def anchors():
    """[281600, 7] anchors (x, y, z, w, l, h, yaw); order: class, y, x, rotation."""
    ys = np.arange(FEAT_H, dtype=np.float32) * np.float32(ANCHOR_STRIDE) + np.float32(ANCHOR_Y0)
    xs = np.arange(FEAT_W, dtype=np.float32) * np.float32(ANCHOR_STRIDE) + np.float32(ANCHOR_X0)
    out = []
    for k in range(len(CLASSES)):
        yy, xx, rr = np.meshgrid(ys, xs, ROTATIONS, indexing="ij")
        a = np.zeros(yy.shape + (7,), np.float32)
        a[..., 0], a[..., 1], a[..., 2] = xx, yy, ANCHOR_Z[k]
        a[..., 3:6] = ANCHOR_SIZES[k]
        a[..., 6] = rr
        out.append(a.reshape(-1, 7))
    return np.concatenate(out, axis=0)


ANCHORS = anchors()


def flatten_heads(outputs_hwc):
    """12 NPU outputs (HWC float32) -> cls [281600, 4], box [281600, 7], dir [281600, 2]."""
    cls, box, dr = [], [], []
    for g in range(4):
        c, b, d = (np.asarray(outputs_hwc[g * 3 + i], np.float32).reshape(FEAT_H, FEAT_W, HEAD_CHANNELS[i])
                   for i in range(3))
        cls.append(c.reshape(-1, 4)); box.append(b.reshape(-1, 7)); dr.append(d.reshape(-1, 2))
    return np.concatenate(cls), np.concatenate(box), np.concatenate(dr)


def decode_boxes(box, anc):
    """SECOND residual decode (training: box_torch_ops.second_box_decode)."""
    xa, ya, za, wa, la, ha, ra = (anc[:, i] for i in range(7))
    za = za + ha / np.float32(2)
    diag = np.sqrt(la * la + wa * wa)
    xg = box[:, 0] * diag + xa
    yg = box[:, 1] * diag + ya
    zg = box[:, 2] * ha + za
    wg = np.exp(box[:, 3]) * wa
    lg = np.exp(box[:, 4]) * la
    hg = np.exp(box[:, 5]) * ha
    rg = box[:, 6] + ra
    zg = zg - hg / np.float32(2)
    return np.stack([xg, yg, zg, wg, lg, hg, rg], axis=1).astype(np.float32)


def standup_bev(boxes):
    """Rotated BEV boxes (x, y, w, l, yaw) -> axis-aligned [xmin, ymin, xmax, ymax]."""
    x, y, w, l, r = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    c, s = np.cos(r), np.sin(r)
    dx = np.stack([-0.5 * w, -0.5 * w, 0.5 * w, 0.5 * w], axis=1)
    dy = np.stack([-0.5 * l, 0.5 * l, 0.5 * l, -0.5 * l], axis=1)
    px = dx * c[:, None] + dy * s[:, None] + x[:, None]       # rotation_2d: [x y] @ [[c, -s], [s, c]]
    py = -dx * s[:, None] + dy * c[:, None] + y[:, None]
    return np.stack([px.min(1), py.min(1), px.max(1), py.max(1)], axis=1)


def nms(bev, iou_thr):
    """Greedy NMS on boxes already sorted by score; IoU uses the training's +1 convention."""
    keep, suppressed = [], np.zeros(len(bev), bool)
    area = (bev[:, 2] - bev[:, 0] + 1) * (bev[:, 3] - bev[:, 1] + 1)
    for i in range(len(bev)):
        if suppressed[i]:
            continue
        keep.append(i)
        xx1 = np.maximum(bev[i, 0], bev[i + 1:, 0]); yy1 = np.maximum(bev[i, 1], bev[i + 1:, 1])
        xx2 = np.minimum(bev[i, 2], bev[i + 1:, 2]); yy2 = np.minimum(bev[i, 3], bev[i + 1:, 3])
        inter = np.maximum(xx2 - xx1 + 1, 0) * np.maximum(yy2 - yy1 + 1, 0)
        iou = inter / (area[i] + area[i + 1:] - inter)
        suppressed[i + 1:] |= iou > iou_thr
    return np.array(keep, np.int64)


# sigmoid(x) >= 0.45  <=>  x >= log(0.45 / 0.55); selecting on logits keeps C++ and Python
# identical (no exp rounding involved); INT8 cls logits are multiples of 0.25.
LOGIT_THRESHOLD = np.float32(np.log(SCORE_THRESHOLD / (1.0 - SCORE_THRESHOLD)))


def postprocess(outputs_hwc):
    """12 NPU outputs -> dict(boxes [K, 7] lidar x y z(bottom) w l h yaw, labels [K], scores [K])."""
    cls, box, dr = flatten_heads(outputs_hwc)
    label_all = cls.argmax(axis=1)                             # first max on ties
    top = cls.max(axis=1)
    cand = np.flatnonzero(top >= LOGIT_THRESHOLD)
    empty = dict(boxes=np.zeros((0, 7), np.float32), labels=np.zeros(0, np.int64), scores=np.zeros(0, np.float32))
    if cand.size == 0:
        return empty
    order = cand[np.lexsort((cand, -top[cand]))][:NMS_PRE_MAX]  # score desc, anchor index asc
    boxes = decode_boxes(box[order], ANCHORS[order])
    keep = nms(standup_bev(boxes), NMS_IOU)[:NMS_POST_MAX]
    sel = order[keep]
    boxes = boxes[keep]
    dir_label = dr[sel].argmax(axis=1)                         # first max on ties
    flip = (boxes[:, 6] > 0) ^ (dir_label == 1)
    boxes[:, 6] += np.where(flip, np.float32(np.pi), np.float32(0))
    scores = (1.0 / (1.0 + np.exp(-top[sel]))).astype(np.float32)
    return dict(boxes=boxes, labels=label_all[sel], scores=scores)


def _dequant_sel(arr, info, sel_idx):
    sub = arr[sel_idx].astype(np.float32)
    if info.get("per_channel", False):
        sc = np.asarray(info["scales"], dtype=np.float32)
        return sub * sc
    return sub * float(info.get("scale", 1.0))


def postprocess_raw(raw_outputs, out_info):
    """Fast PointPillars postprocess on raw int8/int16 outputs (dequantizing only surviving candidates)."""
    num_per_head = FEAT_H * FEAT_W * 2  # 70400 anchors per head
    cands = []
    cand_scores = []
    cand_labels = []
    for g in range(4):
        info_c = out_info[g * 3]
        raw_c = raw_outputs[g * 3].reshape(-1, 4)
        base_off = g * num_per_head
        if info_c.get("per_channel", False):
            sc_vec = np.asarray(info_c["scales"], dtype=np.float32)
            # Expand/slice to 4 classes if needed
            if sc_vec.size == 8:
                cls_f = raw_c.reshape(-1, 8).astype(np.float32) * sc_vec
                cls_f = cls_f.reshape(-1, 4)
            else:
                cls_f = raw_c.astype(np.float32) * float(info_c.get("scale", 1.0))
            lbl = cls_f.argmax(axis=1)
            top = cls_f[np.arange(len(lbl)), lbl]
            m = np.flatnonzero(top >= LOGIT_THRESHOLD)
            if m.size == 0:
                continue
            cands.append(m + base_off)
            cand_scores.append(top[m])
            cand_labels.append(lbl[m])
        else:
            sc_c = float(info_c.get("scale", 1.0))
            if sc_c > 0.0 and raw_c.dtype in (np.int8, np.int16):
                raw_thr = math.ceil(float(LOGIT_THRESHOLD) / sc_c)
                top_raw = raw_c.max(axis=1)
                m = np.flatnonzero(top_raw >= raw_thr)
                if m.size == 0:
                    continue
                sub_raw = raw_c[m]
                lbl = sub_raw.argmax(axis=1)
                top = sub_raw[np.arange(len(lbl)), lbl].astype(np.float32) * np.float32(sc_c)
                # Guard exact float threshold parity
                keep_f = top >= LOGIT_THRESHOLD
                if not keep_f.any():
                    continue
                m, top, lbl = m[keep_f], top[keep_f], lbl[keep_f]
                cands.append(m + base_off)
                cand_scores.append(top)
                cand_labels.append(lbl)
            else:
                cls_f = raw_c.astype(np.float32) * np.float32(sc_c)
                lbl = cls_f.argmax(axis=1)
                top = cls_f[np.arange(len(lbl)), lbl]
                m = np.flatnonzero(top >= LOGIT_THRESHOLD)
                if m.size == 0:
                    continue
                cands.append(m + base_off)
                cand_scores.append(top[m])
                cand_labels.append(lbl[m])

    empty = dict(boxes=np.zeros((0, 7), np.float32), labels=np.zeros(0, np.int64), scores=np.zeros(0, np.float32))
    if not cands:
        return empty

    cand_all = np.concatenate(cands)
    top_all = np.concatenate(cand_scores)
    lbl_all = np.concatenate(cand_labels)
    ord_idx = np.lexsort((cand_all, -top_all))[:NMS_PRE_MAX]
    sel_global = cand_all[ord_idx]
    sel_top = top_all[ord_idx]
    sel_lbl = lbl_all[ord_idx]

    sel_box = np.empty((sel_global.size, 7), dtype=np.float32)
    sel_dir_lbl = np.empty(sel_global.size, dtype=np.int64)
    for g in range(4):
        mask_g = (sel_global >= g * num_per_head) & (sel_global < (g + 1) * num_per_head)
        if not mask_g.any():
            continue
        loc = sel_global[mask_g] - g * num_per_head
        raw_b = raw_outputs[g * 3 + 1].reshape(-1, 7)
        raw_d = raw_outputs[g * 3 + 2].reshape(-1, 2)
        info_b = out_info[g * 3 + 1]
        info_d = out_info[g * 3 + 2]
        if info_b.get("per_channel", False):
            sc_b = np.asarray(info_b["scales"], dtype=np.float32).reshape(-1, 7)
            b_vals = raw_b[loc].astype(np.float32)
            # handle 14-ch (2 rot * 7) scale if needed
            if sc_b.shape[0] == 2:
                b_vals *= sc_b[loc & 1]
            else:
                b_vals *= sc_b[0]
        else:
            b_vals = raw_b[loc].astype(np.float32) * np.float32(info_b.get("scale", 1.0))
        sel_box[mask_g] = b_vals
        if info_d.get("per_channel", False):
            d_vals = raw_d[loc].astype(np.float32) * np.asarray(info_d["scales"], dtype=np.float32)[:2]
            sel_dir_lbl[mask_g] = d_vals.argmax(axis=1)
        else:
            sel_dir_lbl[mask_g] = raw_d[loc].argmax(axis=1)

    boxes = decode_boxes(sel_box, ANCHORS[sel_global])
    keep = nms(standup_bev(boxes), NMS_IOU)[:NMS_POST_MAX]
    boxes = boxes[keep]
    dir_label = sel_dir_lbl[keep]
    flip = (boxes[:, 6] > 0) ^ (dir_label == 1)
    boxes[:, 6] += np.where(flip, np.float32(np.pi), np.float32(0))
    scores = (1.0 / (1.0 + np.exp(-sel_top[keep]))).astype(np.float32)
    return dict(boxes=boxes, labels=sel_lbl[keep], scores=scores)


def outputs_from_nchw(outputs_nchw):
    """ONNX outputs [1, C, 200, 176] -> HWC like PyBSNN, so postprocess() accepts both."""
    return [np.asarray(o)[0].transpose(1, 2, 0) for o in outputs_nchw]


# ---------------------------------------------------------------- visualization
def draw_bev(points, det, path=None, px_per_m=10):
    """Bird's-eye view: points in grey, boxes coloured by class, heading line from centre."""
    import cv2
    h, w = int(80 * px_per_m), int(70.4 * px_per_m)
    img = np.zeros((h, w, 3), np.uint8)
    m = (points[:, 0] >= 0) & (points[:, 0] < 70.4) & (np.abs(points[:, 1]) < 40)
    u = (points[m, 0] * px_per_m).astype(int)
    v = ((40 - points[m, 1]) * px_per_m).astype(int)
    img[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)] = (110, 110, 110)
    colors = [(0, 255, 0), (0, 200, 255), (255, 128, 0), (255, 0, 255)]
    for b, lab, sc in zip(det["boxes"], det["labels"], det["scores"]):
        x, y, _, bw, bl, _, r = b
        c, s = np.cos(r), np.sin(r)
        dx = np.array([-0.5, -0.5, 0.5, 0.5]) * bw
        dy = np.array([-0.5, 0.5, 0.5, -0.5]) * bl
        px, py = dx * c + dy * s + x, -dx * s + dy * c + y
        poly = np.stack([px * px_per_m, (40 - py) * px_per_m], 1).astype(np.int32)
        cv2.polylines(img, [poly], True, colors[int(lab) % 4], 2)
        fx, fy = x + 0.5 * bl * s, y + 0.5 * bl * c
        cv2.line(img, (int(x * px_per_m), int((40 - y) * px_per_m)),
                 (int(fx * px_per_m), int((40 - fy) * px_per_m)), colors[int(lab) % 4], 1)
        cv2.putText(img, f"{CLASSES[int(lab)]} {sc:.2f}", (int(poly[:, 0].min()), int(poly[:, 1].min()) - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[int(lab) % 4], 1, cv2.LINE_AA)
    img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)      # forward (x) points up
    if path:
        cv2.imwrite(path, img)
    return img
