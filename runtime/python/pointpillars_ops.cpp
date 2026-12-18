#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define OPS_HAS_NEON 1
#else
#define OPS_HAS_NEON 0
#endif

extern "C" {

void voxelize_pointpillars(const float* pts,
                           int n_pts,
                           const float* pc_low,
                           const float* voxel_size,
                           int nx,
                           int ny,
                           int max_points,
                           int max_voxels,
                           uint8_t* out_u8) {
    const float low0 = pc_low[0], low1 = pc_low[1], low2 = pc_low[2];
    const float vox0 = voxel_size[0], vox1 = voxel_size[1], vox2 = voxel_size[2];
    const float inv0 = 1.0f / vox0, inv1 = 1.0f / vox1, inv2 = 1.0f / vox2;

    std::memset(out_u8, 0, static_cast<size_t>(ny) * nx * 10);

    std::vector<int32_t> grid_to_vid(static_cast<size_t>(ny) * nx, -1);
    std::vector<float> voxels(static_cast<size_t>(max_voxels) * max_points * 4, 0.0f);
    std::vector<int32_t> num_pts(static_cast<size_t>(max_voxels), 0);
    std::vector<int32_t> coors_x(static_cast<size_t>(max_voxels), 0);
    std::vector<int32_t> coors_y(static_cast<size_t>(max_voxels), 0);

    int num_voxels = 0;
    for (int i = 0; i < n_pts; ++i) {
        const float px = pts[i * 4 + 0];
        const float py = pts[i * 4 + 1];
        const float pz = pts[i * 4 + 2];
        const float pr = pts[i * 4 + 3];

        const int cx = static_cast<int>(std::floor((px - low0) * inv0));
        const int cy = static_cast<int>(std::floor((py - low1) * inv1));
        const int cz = static_cast<int>(std::floor((pz - low2) * inv2));
        if (cx < 0 || cx >= nx || cy < 0 || cy >= ny || cz != 0) {
            continue;
        }

        const int lin = cy * nx + cx;
        int vid = grid_to_vid[lin];
        if (vid < 0) {
            if (num_voxels >= max_voxels) {
                break;
            }
            vid = num_voxels++;
            grid_to_vid[lin] = vid;
            coors_x[vid] = cx;
            coors_y[vid] = cy;
        }
        const int cnt = num_pts[vid];
        if (cnt < max_points) {
            float* dst = voxels.data() + (static_cast<size_t>(vid) * max_points + cnt) * 4;
            dst[0] = px;
            dst[1] = py;
            dst[2] = pz;
            dst[3] = pr;
            num_pts[vid] = cnt + 1;
        }
    }

    const float x_off = low0 + vox0 * 0.5f;
    const float y_off = low1 + vox1 * 0.5f;
    auto* out_i8 = reinterpret_cast<int8_t*>(out_u8);

    for (int v = 0; v < num_voxels; ++v) {
        const int cnt = num_pts[v];
        const float* vp = voxels.data() + static_cast<size_t>(v) * max_points * 4;

#if OPS_HAS_NEON
        float32x4_t vsum = vdupq_n_f32(0.0f);
        for (int j = 0; j < cnt; ++j) {
            vsum = vaddq_f32(vsum, vld1q_f32(vp + j * 4));
        }
        const float32x4_t vmean = vmulq_f32(vsum, vdupq_n_f32(1.0f / static_cast<float>(cnt)));
        float32x4_t vmax = vdupq_n_f32((cnt < max_points) ? 0.0f : -std::numeric_limits<float>::infinity());
        for (int j = 0; j < cnt; ++j) {
            vmax = vmaxq_f32(vmax, vsubq_f32(vld1q_f32(vp + j * 4), vmean));
        }
        float32x4_t v_lo = vdupq_n_f32(-128.0f), v_hi = vdupq_n_f32(127.0f);
        int32x4_t qi0 = vcvtmq_s32_f32(vminq_f32(vmaxq_f32(vmax, v_lo), v_hi));
        int32x4_t qi1 = vcvtmq_s32_f32(vminq_f32(vmaxq_f32(vmean, v_lo), v_hi));
        int8x8_t q8 = vmovn_s16(vcombine_s16(vqmovn_s32(qi0), vqmovn_s32(qi1)));
        int8_t* dst = out_i8 + (static_cast<size_t>(coors_y[v]) * nx + coors_x[v]) * 10;
        vst1_s8(dst, q8);
        const float f8 = std::floor(static_cast<float>(coors_x[v]) * vox0 + x_off);
        const float f9 = std::floor(static_cast<float>(coors_y[v]) * vox1 + y_off);
        dst[8] = static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, f8)));
        dst[9] = static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, f9)));
#else
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            sum0 += vp[j * 4 + 0];
            sum1 += vp[j * 4 + 1];
            sum2 += vp[j * 4 + 2];
            sum3 += vp[j * 4 + 3];
        }
        const float inv_c = 1.0f / static_cast<float>(cnt);
        const float m0 = sum0 * inv_c, m1 = sum1 * inv_c, m2 = sum2 * inv_c, m3 = sum3 * inv_c;
        float mx0 = (cnt < max_points) ? 0.0f : -std::numeric_limits<float>::infinity();
        float mx1 = mx0, mx2 = mx0, mx3 = mx0;
        for (int j = 0; j < cnt; ++j) {
            mx0 = std::max(mx0, vp[j * 4 + 0] - m0);
            mx1 = std::max(mx1, vp[j * 4 + 1] - m1);
            mx2 = std::max(mx2, vp[j * 4 + 2] - m2);
            mx3 = std::max(mx3, vp[j * 4 + 3] - m3);
        }
        const float f8 = static_cast<float>(coors_x[v]) * vox0 + x_off;
        const float f9 = static_cast<float>(coors_y[v]) * vox1 + y_off;
        const float vals[10] = {mx0, mx1, mx2, mx3, m0, m1, m2, m3, f8, f9};
        int8_t* dst = out_i8 + (static_cast<size_t>(coors_y[v]) * nx + coors_x[v]) * 10;
        for (int k = 0; k < 10; ++k) {
            const float q = std::floor(vals[k]);
            dst[k] = static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, q)));
        }
#endif
    }
}

}  // extern "C"
