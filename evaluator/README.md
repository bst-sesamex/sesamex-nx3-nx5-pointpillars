English | [简体中文](./README_cn.md)

# PointPillars evaluation

This document describes how the performance and accuracy figures of this repository are produced.

## Prerequisites

- Board: NX-3000-D008-M or NX-5000-D016-M with libbsnnrt 0.13.0 and PyBSNN.
- Model packages under `model/<chip>/` checked with `sh tools/verify.sh --chip <chip>`.

## NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `pointpillars` | 1 | 6.945 / 143.99 ([1](../benchmarks/a1000/pointpillars-a1000/lidar3d.md)) | 4.727 / 211.54 ([1](../benchmarks/c1200/pointpillars-c1200/lidar3d.md)) |
| `pointpillars_mmdet3d_3class` | 1 | 11.338 / 88.20 ([1](../benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md)) | 7.683 / 130.16 ([1](../benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md)) |
| `pointpillars_mmdet3d_car` | 1 | 11.097 / 90.11 ([1](../benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md)) | 7.682 / 130.18 ([1](../benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" pointpillars
sh tools/benchmark.sh pointpillars --chip "$CHIP"
```

## Files

- [`eval_pointpillars_det_kitti.py`](./eval_pointpillars_det_kitti.py): KITTI-format BEV detection check for PointPillars (board INT8 or PC float ONNX).
