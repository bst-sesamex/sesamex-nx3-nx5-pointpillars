/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
// PointPillars CPU stages. Mirrors runtime/python/pointpillars_process.py exactly.
#ifndef POINTPILLARS_PROCESS_H
#define POINTPILLARS_PROCESS_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "bsnn.h"

class BSNN_MODEL;

namespace pp {

constexpr int kNX = 352, kNY = 400;            // pillar grid (x, y), 0.2 m
constexpr int kMaxPoints = 50, kMaxVoxels = 12000;
constexpr int kFeatures = 10;
constexpr int kFeatH = 200, kFeatW = 176;       // head resolution
constexpr int kNumClasses = 4;
constexpr int kNumAnchors = kNumClasses * kFeatH * kFeatW * 2;   // 281600
extern const char* const kClassNames[kNumClasses];

struct Point { float x, y, z, r; };

struct Box3D {
    float x, y, z, w, l, h, yaw;   // lidar frame; z is the box bottom
    int label;
    float score;
};

struct StageTimes { double voxel_ms = 0, feature_ms = 0, post_ms = 0; };

// KITTI velodyne .bin (float32 x, y, z, reflectance).
bool load_points(const std::string& path, std::vector<Point>& points, std::string& error);

// Points -> int8 model input packed for the BSNN tensor (HWC, channel pitch from attr).
bool preprocess(const std::vector<Point>& points, const bsnn_tensor_attr& attr,
                std::vector<uint8_t>& buf, StageTimes& t, std::string& error);

// 12 INT8 outputs -> decoded boxes after score filter + NMS + direction fix.
std::vector<Box3D> postprocess(const BSNN_MODEL& model, std::string& error);

}  // namespace pp

#endif
