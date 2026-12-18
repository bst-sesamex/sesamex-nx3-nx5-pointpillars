# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""KITTI-format BEV detection check for PointPillars (board INT8 or PC float ONNX).

Reads <kitti>/velodyne/*.bin with matching label_2/ and calib/, runs the model and reports,
per class, BEV recall / precision at score >= 0.45 (IoU 0.7 Car/Van, 0.5 Pedestrian/Cyclist)
and BEV AP (11-point, all difficulties merged). This is a light-weight check that shares the
deployment pre/post-processing; it does not reproduce the official KITTI devkit
(no difficulty split, no 2D/3D/AOS metrics, no camera-FOV filtering).

  --backend pybsnn   quantized model package on the board (default)
  --backend onnx     float ONNX on a PC (onnxruntime)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "runtime" / "python"))
sys.path.insert(0, str(HERE.parent / "runtime" / "common"))
import pointpillars_process as pp  # noqa: E402

IOU_THR = {0: 0.7, 1: 0.5, 2: 0.5, 3: 0.7}


def bev_corners(b):
    x, y, w, l, r = b[0], b[1], b[3], b[4], b[6]
    c, s = np.cos(r), np.sin(r)
    dx = np.array([-0.5, -0.5, 0.5, 0.5]) * w
    dy = np.array([-0.5, 0.5, 0.5, -0.5]) * l
    return np.stack([dx * c + dy * s + x, -dx * s + dy * c + y], 1)


def poly_area(p):
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))


def clip_poly(subject, clip):
    """Sutherland-Hodgman intersection of two convex polygons (counter-clockwise)."""
    def inside(p, a, b):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0
    def inter(p, q, a, b):
        d1, d2 = p - q, a - b
        den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-12:
            return q
        t = ((p[0] - a[0]) * d2[1] - (p[1] - a[1]) * d2[0]) / den
        return p - t * d1
    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if inside(e, a, b):
                if not inside(s, a, b):
                    out.append(inter(s, e, a, b))
                out.append(e)
            elif inside(s, a, b):
                out.append(inter(s, e, a, b))
            s = e
    return np.array(out) if len(out) >= 3 else None


def ccw(p):
    return p if np.cross(p[1] - p[0], p[2] - p[1]) > 0 else p[::-1]


def bev_iou(a, b):
    pa, pb = ccw(bev_corners(a)), ccw(bev_corners(b))
    ip = clip_poly(pa, pb)
    inter = poly_area(ip) if ip is not None else 0.0
    union = poly_area(pa) + poly_area(pb) - inter
    return inter / union if union > 0 else 0.0


def read_calib(p):
    v = {}
    for line in Path(p).read_text().splitlines():
        if ":" in line:
            k, s = line.split(":", 1)
            v[k.strip()] = np.array([float(x) for x in s.split()])
    r0 = np.eye(4); r0[:3, :3] = v["R0_rect"].reshape(3, 3)
    tr = np.eye(4); tr[:3, :4] = v["Tr_velo_to_cam"].reshape(3, 4)
    return np.linalg.inv(r0 @ tr)


def read_gt(label, calib):
    inv = read_calib(calib)
    gts = []
    for line in Path(label).read_text().splitlines():
        f = line.split()
        if not f or f[0] not in pp.CLASSES:
            continue
        h, w, l = map(float, f[8:11])
        xl, yl, zl = (inv @ np.array([float(f[11]), float(f[12]), float(f[13]), 1.0]))[:3]
        if 0 <= xl < 70.4 and abs(yl) < 40:
            gts.append((pp.CLASSES.index(f[0]), np.array([xl, yl, zl, w, l, h, float(f[14])], np.float32)))
    return gts


def ap11(rec, prec):
    return float(np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0.0 for t in np.linspace(0, 1, 11)]))


def make_runner(args):
    if args.backend == "onnx":
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        return lambda pts: pp.outputs_from_nchw(sess.run(None, {name: pp.to_float_input(pp.pseudo_image(pts))}))
    from pybsnn import BSNNLite
    from pybsnn_paths import resolve_model_dir
    model = BSNNLite(args.model or resolve_model_dir(str(HERE.parent / "runtime" / "python"), "pointpillars"))
    return lambda pts: model.inference([pp.preprocess(pts)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kitti", type=Path, required=True, help="dir containing velodyne/ label_2/ calib/")
    ap.add_argument("--backend", choices=("pybsnn", "onnx"), default="pybsnn")
    ap.add_argument("--model", help="model package dir (pybsnn); default: this sample's package")
    ap.add_argument("--onnx", type=Path, help="float ONNX (onnx backend)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", type=Path, help="write per-frame detections here")
    args = ap.parse_args()
    if args.backend == "onnx" and not args.onnx:
        ap.error("--onnx is required for the onnx backend")

    frames = sorted(p for p in (args.kitti / "velodyne").glob("*.bin") if (args.kitti / "label_2" / f"{p.stem}.txt").exists())
    if args.limit:
        frames = frames[:args.limit]
    if not frames:
        print(f"no labeled frames under {args.kitti}")
        return 1
    run = make_runner(args)
    per_cls = {c: {"scores": [], "tp": [], "ngt": 0} for c in range(len(pp.CLASSES))}
    records, t0 = {}, time.time()
    for f in frames:
        pts = pp.load_points(f)
        det = pp.postprocess(run(pts))
        gts = read_gt(args.kitti / "label_2" / f"{f.stem}.txt", args.kitti / "calib" / f"{f.stem}.txt")
        for c in per_cls:
            g = [b for k, b in gts if k == c]
            per_cls[c]["ngt"] += len(g)
            used = set()
            idx = [i for i in np.argsort(-det["scores"]) if det["labels"][i] == c]
            for i in idx:
                best, bj = IOU_THR[c], -1
                for j, gb in enumerate(g):
                    if j not in used:
                        iou = bev_iou(det["boxes"][i], gb)
                        if iou >= best:
                            best, bj = iou, j
                per_cls[c]["scores"].append(float(det["scores"][i]))
                per_cls[c]["tp"].append(bj >= 0)
                if bj >= 0:
                    used.add(bj)
        records[f.stem] = {"boxes": det["boxes"].tolist(), "labels": det["labels"].tolist(),
                           "scores": det["scores"].tolist(), "num_gt": len(gts)}
    print(f"backend={args.backend} frames={len(frames)} wall={time.time() - t0:.1f}s  (score >= {pp.SCORE_THRESHOLD})")
    print(f"{'class':10s} {'GT':>5s} {'det':>5s} {'TP':>5s} {'recall':>8s} {'precision':>9s} {'BEV AP11':>9s}")
    for c, v in per_cls.items():
        tp = np.array(v["tp"], bool); sc = np.array(v["scores"])
        o = np.argsort(-sc); tpc = np.cumsum(tp[o]); fpc = np.cumsum(~tp[o])
        rec = tpc / max(v["ngt"], 1); prec = tpc / np.maximum(tpc + fpc, 1)
        ap_v = ap11(rec, prec) if v["ngt"] else float("nan")
        print(f"{pp.CLASSES[c]:10s} {v['ngt']:5d} {len(tp):5d} {int(tp.sum()):5d} "
              f"{tp.sum() / max(v['ngt'], 1):8.1%} {tp.sum() / max(len(tp), 1):9.1%} {ap_v:9.3f}")
    if args.json:
        args.json.write_text(json.dumps(records, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
