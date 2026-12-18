/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
#include "pointpillars_process.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "bsnn_model_load.h"

namespace pp {

const char* const kClassNames[kNumClasses] = {"Car", "Pedestrian", "Cyclist", "Van"};

namespace {

// config/multiclass/xyres_20.yaml
const float kLow[3] = {0.0f, -40.0f, -3.0f};
const float kVoxel[3] = {0.2f, 0.2f, 4.0f};
const int kGrid[3] = {kNX, kNY, 1};
const float kAnchorSize[kNumClasses][3] = {
    {1.6f, 3.9f, 1.56f}, {0.6f, 0.8f, 1.73f}, {0.6f, 1.76f, 1.73f},
    {1.87103749f, 5.02808195f, 2.20964255f}};
const float kAnchorZ[kNumClasses] = {-1.78f, -1.465f, -1.465f, -1.78f};
const float kRotations[2] = {0.0f, 1.57f};
const float kScoreThreshold = 0.45f;
const int kNmsPreMax = 100, kNmsPostMax = 100;
const float kNmsIou = 0.3f;
const int kHeadChannels[3] = {8, 14, 4};   // cls, box, dir per head

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

bool load_points(const std::string& path, std::vector<Point>& points, std::string& error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) { error = "cannot open " + path; return false; }
    const std::streamsize bytes = in.tellg();
    if (bytes <= 0 || bytes % sizeof(Point) != 0) { error = "not a KITTI float32x4 file: " + path; return false; }
    points.resize(static_cast<size_t>(bytes) / sizeof(Point));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(points.data()), bytes);
    return static_cast<bool>(in);
}

bool preprocess(const std::vector<Point>& pts, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, StageTimes& t, std::string& error) {
    // Input metadata: dims {C=10, W=352, H=400} (DWH order), channel pitch pitches[0] (16).
    if (attr.dtype != BSNN_TENSOR_INT8 || attr.dims[0] != (uint32_t)kFeatures ||
        attr.dims[1] != (uint32_t)kNX || attr.dims[2] != (uint32_t)kNY) {
        error = "model input is not INT8 10x352x400";
        return false;
    }
    const size_t cpitch = std::max<size_t>(attr.pitches[0], kFeatures);

    // ---- voxelize: first-come voxels, first 50 points each, stop at voxel 12001
    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> grid_to_voxel(static_cast<size_t>(kNX) * kNY, -1);
    std::vector<float> voxels;          // [M][50][4]
    std::vector<int> num, coor_x, coor_y;
    voxels.reserve(static_cast<size_t>(kMaxVoxels) * kMaxPoints * 4);
    for (const Point& p : pts) {
        const float v[3] = {p.x, p.y, p.z};
        int c[3];
        bool ok = true;
        for (int i = 0; i < 3 && ok; ++i) {
            const float f = std::floor((v[i] - kLow[i]) / kVoxel[i]);
            ok = f >= 0.0f && f < static_cast<float>(kGrid[i]);
            c[i] = static_cast<int>(f);
        }
        if (!ok) continue;
        const size_t lin = static_cast<size_t>(c[1]) * kNX + c[0];
        int vid = grid_to_voxel[lin];
        if (vid < 0) {
            if (static_cast<int>(num.size()) >= kMaxVoxels) break;
            vid = static_cast<int>(num.size());
            grid_to_voxel[lin] = vid;
            num.push_back(0);
            coor_x.push_back(c[0]);
            coor_y.push_back(c[1]);
            voxels.resize(voxels.size() + kMaxPoints * 4, 0.0f);
        }
        if (num[vid] < kMaxPoints) {
            float* dst = &voxels[(static_cast<size_t>(vid) * kMaxPoints + num[vid]) * 4];
            dst[0] = p.x; dst[1] = p.y; dst[2] = p.z; dst[3] = p.r;
            ++num[vid];
        }
    }
    t.voxel_ms = ms_since(t0);

    // ---- pillar features -> int8 HWC buffer (q = clip(floor(v), -128, 127))
    t0 = std::chrono::steady_clock::now();
    buf.assign(std::max(attr.size, static_cast<size_t>(kNY) * kNX * cpitch), 0);
    auto q = [](float v) {
        const float f = std::floor(v);
        return static_cast<uint8_t>(static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, f))));
    };
    const float cx0 = kLow[0] + kVoxel[0] / 2.0f, cy0 = kLow[1] + kVoxel[1] / 2.0f;
    for (size_t m = 0; m < num.size(); ++m) {
        const float* vp = &voxels[m * kMaxPoints * 4];
        const int cnt = num[m];
        const float inv_cnt = 1.0f / static_cast<float>(cnt);
        float mean[4], mx[4];
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (int j = 0; j < cnt; ++j) {
            vsum = vaddq_f32(vsum, vld1q_f32(vp + j * 4));
        }
        float32x4_t vmean = vmulq_n_f32(vsum, inv_cnt);
        float32x4_t vmx = vsubq_f32(vld1q_f32(vp), vmean);
        for (int j = 1; j < cnt; ++j) {
            vmx = vmaxq_f32(vmx, vsubq_f32(vld1q_f32(vp + j * 4), vmean));
        }
        // Padded rows (cnt..kMaxPoints-1) contribute (0 - 0) or 0 in reference loop,
        // wait: reference computes d = j < num[m] ? vp - mean : 0.0f; max(mx, 0) when cnt < kMaxPoints.
        if (cnt < kMaxPoints) {
            vmx = vmaxq_f32(vmx, vdupq_n_f32(0.0f));
        }
        float32x4_t v127 = vdupq_n_f32(127.0f), vm128 = vdupq_n_f32(-128.0f);
        int32x4_t qmx = vcvtmq_s32_f32(vminq_f32(v127, vmaxq_f32(vm128, vmx)));
        int32x4_t qmn = vcvtmq_s32_f32(vminq_f32(v127, vmaxq_f32(vm128, vmean)));
        int16x8_t q16 = vcombine_s16(vqmovn_s32(qmx), vqmovn_s32(qmn));
        int8x8_t q8 = vqmovn_s16(q16);
        uint8_t* dst = &buf[(static_cast<size_t>(coor_y[m]) * kNX + coor_x[m]) * cpitch];
        vst1_u8(dst, vreinterpret_u8_s8(q8));
        (void)mean;
        (void)mx;
#else
        float sum[4] = {0, 0, 0, 0};
        for (int j = 0; j < cnt; ++j)
            for (int k = 0; k < 4; ++k) sum[k] += vp[j * 4 + k];
        for (int k = 0; k < 4; ++k) {
            mean[k] = sum[k] * inv_cnt;
            mx[k] = vp[k] - mean[k];
        }
        for (int j = 1; j < cnt; ++j)
            for (int k = 0; k < 4; ++k) {
                const float d = vp[j * 4 + k] - mean[k];
                if (d > mx[k]) mx[k] = d;
            }
        if (cnt < kMaxPoints) {
            for (int k = 0; k < 4; ++k) {
                if (0.0f > mx[k]) mx[k] = 0.0f;
            }
        }
        uint8_t* dst = &buf[(static_cast<size_t>(coor_y[m]) * kNX + coor_x[m]) * cpitch];
        for (int k = 0; k < 4; ++k) { dst[k] = q(mx[k]); dst[4 + k] = q(mean[k]); }
#endif
        dst[8] = q(static_cast<float>(coor_x[m]) * kVoxel[0] + cx0);
        dst[9] = q(static_cast<float>(coor_y[m]) * kVoxel[1] + cy0);
    }
    t.feature_ms = ms_since(t0);
    return true;
}

std::vector<Box3D> postprocess(const BSNN_MODEL& m, std::string& error) {
    const size_t per_head = static_cast<size_t>(kFeatH) * kFeatW * 2;   // anchors per class

    // Raw INT8 views of the 12 outputs (WHD: element (c, y, x) at (c*H + y)*pitch + x).
    struct View { const int8_t* v; size_t pitch; float scale; };
    View views[12];
    for (int i = 0; i < 12; ++i) {
        const int ch = kHeadChannels[i % 3];
        if (static_cast<size_t>(i) >= m.GetOutputs().size() || !m.GetOutputs()[i] || !m.GetOutputs()[i]->va) {
            error = "missing output " + std::to_string(i);
            return {};
        }
        const bsnn_tensor_attr& a = m.GetOutputAttrs()[i];
        if (a.dtype != BSNN_TENSOR_INT8 || a.dims[0] != (uint32_t)kFeatW || a.dims[1] != (uint32_t)kFeatH ||
            a.dims[2] != (uint32_t)ch) {
            error = "unexpected shape/dtype for output " + std::to_string(i);
            return {};
        }
        views[i] = {static_cast<const int8_t*>(m.GetOutputs()[i]->va),
                    std::max<size_t>(a.pitches[0], kFeatW), BSNN_MODEL::QuantScale(a, 0)};
    }
    // Head value of anchor (class head g, position y/x, anchor slot s in 0..1, field f).
    // HWC reshape (H, W, C) -> (H*W*2, C/2): channel = s * (C/2) + f.
    auto value = [&](int out, int y, int x, int s, int f, int per_anchor) {
        const View& w = views[out];
        const int c = s * per_anchor + f;
        return w.v[(static_cast<size_t>(c) * kFeatH + y) * w.pitch + x] * w.scale;
    };

    // score filter on logits: sigmoid(x) >= 0.45  <=>  x >= log(0.45 / 0.55)
    const float logit_thr = static_cast<float>(std::log(kScoreThreshold / (1.0 - kScoreThreshold)));
    std::vector<int> cand;
    std::vector<float> top_c;
    std::vector<int> label_c;
    for (int g = 0; g < kNumClasses; ++g) {
        const View& cv = views[g * 3];
        const float raw_thr = logit_thr / cv.scale;     // compare in the int8 domain first
        const int raw_thr_floor = static_cast<int>(std::floor(raw_thr));
        const bool all_pass = (raw_thr_floor < -128);
        const bool none_pass = (raw_thr > 127.0f);
        if (none_pass) continue;
        const int8_t thr_i8 = static_cast<int8_t>(std::max(-128, std::min(127, raw_thr_floor)));
#if defined(__ARM_NEON) || defined(__aarch64__)
        const int8x16_t v_thr = vdupq_n_s8(thr_i8);
#endif
        for (int y = 0; y < kFeatH; ++y) {
            for (int s = 0; s < 2; ++s) {
                const int8_t* r0 = cv.v + (static_cast<size_t>(s * 4 + 0) * kFeatH + y) * cv.pitch;
                const int8_t* r1 = cv.v + (static_cast<size_t>(s * 4 + 1) * kFeatH + y) * cv.pitch;
                const int8_t* r2 = cv.v + (static_cast<size_t>(s * 4 + 2) * kFeatH + y) * cv.pitch;
                const int8_t* r3 = cv.v + (static_cast<size_t>(s * 4 + 3) * kFeatH + y) * cv.pitch;
                int x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (!all_pass) {
                    for (; x + 16 <= kFeatW; x += 16) {
                        int8x16_t vmax = vmaxq_s8(vmaxq_s8(vld1q_s8(r0 + x), vld1q_s8(r1 + x)),
                                                  vmaxq_s8(vld1q_s8(r2 + x), vld1q_s8(r3 + x)));
                        uint8x16_t mask = vcgeq_s8(vmax, v_thr);
                        if (vmaxvq_u8(mask) == 0) continue;
                        for (int xi = x; xi < x + 16; ++xi) {
                            const int8_t vals[4] = {r0[xi], r1[xi], r2[xi], r3[xi]};
                            int best = 0;
                            int8_t bv = vals[0];
                            for (int k = 1; k < kNumClasses; ++k) {
                                if (vals[k] > bv) { bv = vals[k]; best = k; }
                            }
                            if (static_cast<float>(bv) < raw_thr) continue;
                            cand.push_back(static_cast<int>(g * per_head + (static_cast<size_t>(y) * kFeatW + xi) * 2 + s));
                            top_c.push_back(bv * cv.scale);
                            label_c.push_back(best);
                        }
                    }
                }
#endif
                for (; x < kFeatW; ++x) {
                    const int8_t vals[4] = {r0[x], r1[x], r2[x], r3[x]};
                    int best = 0;
                    int8_t bv = vals[0];
                    for (int k = 1; k < kNumClasses; ++k) {
                        if (vals[k] > bv) { bv = vals[k]; best = k; }
                    }
                    if (!all_pass && static_cast<float>(bv) < raw_thr) continue;
                    cand.push_back(static_cast<int>(g * per_head + (static_cast<size_t>(y) * kFeatW + x) * 2 + s));
                    top_c.push_back(bv * cv.scale);
                    label_c.push_back(best);
                }
            }
        }
    }
    // score desc, anchor index asc
    std::vector<int> ord(cand.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int i, int j) {
        return top_c[i] != top_c[j] ? top_c[i] > top_c[j] : cand[i] < cand[j];
    });
    if (static_cast<int>(ord.size()) > kNmsPreMax) ord.resize(kNmsPreMax);
    std::vector<float> top(ord.size());
    std::vector<int> label(ord.size());
    {
        std::vector<int> c2(ord.size());
        for (size_t i = 0; i < ord.size(); ++i) { c2[i] = cand[ord[i]]; top[i] = top_c[ord[i]]; label[i] = label_c[ord[i]]; }
        cand.swap(c2);
    }
    std::vector<float> box(cand.size() * 7), dir(cand.size() * 2);
    for (size_t i = 0; i < cand.size(); ++i) {
        const int g = cand[i] / static_cast<int>(per_head);
        const int r = cand[i] % static_cast<int>(per_head);
        const int y = r / (kFeatW * 2), x = (r / 2) % kFeatW, s = r % 2;
        for (int f = 0; f < 7; ++f) box[i * 7 + f] = value(g * 3 + 1, y, x, s, f, 7);
        for (int f = 0; f < 2; ++f) dir[i * 2 + f] = value(g * 3 + 2, y, x, s, f, 2);
    }

    // decode (SECOND residual coder) and axis-aligned BEV boxes
    const int n = static_cast<int>(cand.size());
    std::vector<Box3D> dec(n);
    std::vector<std::array<float, 4>> bev(n);
    for (int i = 0; i < n; ++i) {
        const int a = cand[i];
        const int k = a / static_cast<int>(per_head);
        const int r = a % static_cast<int>(per_head);
        const int y = r / (kFeatW * 2), x = (r / 2) % kFeatW, rot = r % 2;
        const float xa = static_cast<float>(x) * 0.4f + 0.2f, ya = static_cast<float>(y) * 0.4f + -39.8f;
        const float wa = kAnchorSize[k][0], la = kAnchorSize[k][1], ha = kAnchorSize[k][2];
        const float za = kAnchorZ[k] + ha / 2.0f, ra = kRotations[rot];
        const float* b = &box[static_cast<size_t>(i) * 7];
        const float diag = std::sqrt(la * la + wa * wa);
        Box3D o;
        o.x = b[0] * diag + xa;
        o.y = b[1] * diag + ya;
        o.w = std::exp(b[3]) * wa;
        o.l = std::exp(b[4]) * la;
        o.h = std::exp(b[5]) * ha;
        o.z = b[2] * ha + za - o.h / 2.0f;
        o.yaw = b[6] + ra;
        o.label = label[i];
        o.score = top[i];
        dec[i] = o;
        const float cs = std::cos(o.yaw), sn = std::sin(o.yaw);
        const float dx[4] = {-0.5f * o.w, -0.5f * o.w, 0.5f * o.w, 0.5f * o.w};
        const float dy[4] = {-0.5f * o.l, 0.5f * o.l, 0.5f * o.l, -0.5f * o.l};
        float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
        for (int c = 0; c < 4; ++c) {
            const float px = dx[c] * cs + dy[c] * sn + o.x;
            const float py = -dx[c] * sn + dy[c] * cs + o.y;
            x0 = std::min(x0, px); x1 = std::max(x1, px); y0 = std::min(y0, py); y1 = std::max(y1, py);
        }
        bev[i] = {x0, y0, x1, y1};
    }

    // greedy NMS (training IoU convention: +1 on width / height)
    std::vector<char> suppressed(n, 0);
    std::vector<Box3D> out;
    for (int i = 0; i < n && static_cast<int>(out.size()) < kNmsPostMax; ++i) {
        if (suppressed[i]) continue;
        const auto& A = bev[i];
        const float area_a = (A[2] - A[0] + 1) * (A[3] - A[1] + 1);
        for (int j = i + 1; j < n; ++j) {
            const auto& B = bev[j];
            const float iw = std::max(std::min(A[2], B[2]) - std::max(A[0], B[0]) + 1, 0.0f);
            const float ih = std::max(std::min(A[3], B[3]) - std::max(A[1], B[1]) + 1, 0.0f);
            const float inter = iw * ih;
            const float area_b = (B[2] - B[0] + 1) * (B[3] - B[1] + 1);
            if (inter / (area_a + area_b - inter) > kNmsIou) suppressed[j] = 1;
        }
        Box3D o = dec[i];
        const float* d = &dir[static_cast<size_t>(i) * 2];
        const bool dir1 = d[1] > d[0];
        if ((o.yaw > 0) != dir1) o.yaw += static_cast<float>(M_PI);
        o.score = 1.0f / (1.0f + std::exp(-o.score));
        out.push_back(o);
    }
    return out;
}

}  // namespace pp
