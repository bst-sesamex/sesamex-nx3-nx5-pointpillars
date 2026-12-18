/*******************************************************************************
 * Copyright (c) 2026, Black Sesame Technologies Inc.
 *
 * SPDX-License-Identifier: MIT
 ******************************************************************************/
// PointPillars 3D detection (KITTI, Car / Pedestrian / Cyclist / Van) on BSNN 0.13.0.
//
// Do not use <filesystem>: libbsnnrt 0.13.0 exports its own GCC 8 std::filesystem
// symbols, which crash binaries built with GCC 11 that use it.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "benchmark_timing.h"
#include "bsnn_model_load.h"
#include "pointpillars_process.h"

int main(int argc, char* argv[]) {
    std::string points_path = "./input.bin";
    std::string model_dir = "./model";
    std::string out_path;
    std::string dump_input;
    int loop = 0;
    const char* engine_cli = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (bst_bsnn::parse_engine_cli(argc, argv, i, &engine_cli)) continue;
        const bool has_val = i + 1 < argc;
        if (!std::strcmp(argv[i], "-i") && has_val) points_path = argv[++i];
        else if (!std::strcmp(argv[i], "-m") && has_val) model_dir = argv[++i];
        else if (!std::strcmp(argv[i], "-o") && has_val) out_path = argv[++i];
        else if (!std::strcmp(argv[i], "-d") && has_val) dump_input = argv[++i];
        else if (!std::strcmp(argv[i], "--loop") && has_val) loop = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "-h") || !std::strcmp(argv[i], "--help")) {
            std::printf("Usage: %s -i POINTS.bin -m MODEL_DIR [-o RESULT.txt] [-d INPUT_DUMP.bin] [--loop N] [--engine auto|top|lite]\n", argv[0]);
            return 0;
        }
    }
    std::printf("-> Point cloud: %s\n-> Model dir:   %s\n", points_path.c_str(), model_dir.c_str());

    std::string error;
    std::vector<pp::Point> points;
    if (!pp::load_points(points_path, points, error)) {
        std::cerr << "Error: " << error << '\n';
        return 1;
    }
    BSNN_MODEL model(model_dir, 1, bst_bsnn::resolve_target_engine(engine_cli));
    if (!model.model_init_succ_ || model.GetInputAttrs().empty() || model.GetOutputAttrs().size() != 12) {
        std::cerr << "Error: model initialization failed (expect 1 input, 12 outputs)\n";
        return 1;
    }

    pp::StageTimes t;
    std::vector<uint8_t> input;
    if (!pp::preprocess(points, model.GetInputAttrs()[0], input, t, error)) {
        std::cerr << "Error: preprocess: " << error << '\n';
        return 1;
    }
    if (!dump_input.empty()) {   // packed NPU input (HWC int8, channel pitch), for checking vs Python
        std::ofstream(dump_input, std::ios::binary).write(reinterpret_cast<const char*>(input.data()),
                                                          static_cast<std::streamsize>(input.size()));
    }
    // Run() warms up once, then times one synchronous bsnn_run + bsnn_wait.
    if (!model.Run(input.data(), input.size())) {
        std::cerr << "Error: inference failed\n";
        return 1;
    }
    const auto t_post = std::chrono::steady_clock::now();
    const auto boxes = pp::postprocess(model, error);
    t.post_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_post).count();
    if (!error.empty()) {
        std::cerr << "Error: postprocess: " << error << '\n';
        return 1;
    }

    std::printf("-> Points: %zu  voxelize %.3f ms  pillar features %.3f ms  postprocess %.3f ms\n",
                points.size(), t.voxel_ms, t.feature_ms, t.post_ms);
    bst_benchmark::print_engine_inference_stats(model.engine_label(), model.LastInferUs());
    std::printf("-> %zu detections (lidar frame: x y z_bottom w l h yaw):\n", boxes.size());
    for (const auto& b : boxes) {
        std::printf("   %-10s %.3f  %7.2f %7.2f %6.2f  %5.2f %5.2f %5.2f  %6.3f\n", pp::kClassNames[b.label],
                    b.score, b.x, b.y, b.z, b.w, b.l, b.h, b.yaw);
    }
    if (!out_path.empty()) {
        std::ofstream out(out_path);
        for (const auto& b : boxes)
            out << pp::kClassNames[b.label] << ' ' << b.score << ' ' << b.x << ' ' << b.y << ' ' << b.z << ' '
                << b.w << ' ' << b.l << ' ' << b.h << ' ' << b.yaw << '\n';
        std::printf("-> Saved: %s\n", out_path.c_str());
    }
    if (loop > 0) {
        // End-to-end loop: preprocess -> NPU -> postprocess, results must stay identical.
        std::vector<double> e2e, npu;
        int failures = 0;
        for (int it = 0; it < loop; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            pp::StageTimes lt;
            std::vector<uint8_t> in2;
            if (!pp::preprocess(points, model.GetInputAttrs()[0], in2, lt, error) ||
                !model.Run(in2.data(), in2.size())) { ++failures; continue; }
            const auto b2 = pp::postprocess(model, error);
            e2e.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            npu.push_back(model.LastInferUs() / 1000.0);
            if (b2.size() != boxes.size()) ++failures;
        }
        auto pct = [](std::vector<double> v, double q) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5))];
        };
        std::printf("[LOOP] runs=%d failures=%d npu_p50_ms=%.3f e2e_p50_ms=%.3f e2e_p99_ms=%.3f e2e_max_ms=%.3f\n",
                    loop, failures, pct(npu, 0.5), pct(e2e, 0.5), pct(e2e, 0.99), pct(e2e, 1.0));
        if (failures) return 1;
    }
    std::printf("SUCCESS\n");
    return 0;
}
