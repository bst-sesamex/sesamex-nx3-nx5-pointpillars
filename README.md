English | [简体中文](./README_cn.md)

# PointPillars

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

LiDAR point-cloud 3D object detection with PointPillars (KITTI), including a SECOND-style 4-class model and two mmdetection3d models. The models are compiled with BSTNNX 8.3.1 for both platforms. This repository provides the compiled packages, Python and C++ samples, conversion configs and test reports.

## Overview

- **Task**: LiDAR 3D detection
- **Paper**: https://arxiv.org/abs/1812.05784 / https://www.mdpi.com/1424-8220/18/10/3337
- **Upstream**: [nutonomy/second.pytorch](https://github.com/nutonomy/second.pytorch), [open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board runtime**: libbsnnrt 0.13.0
Training code is not part of this repository.

### Deployment notes

- `pointpillars`: KITTI 4 classes (Car, Pedestrian, Cyclist, Van), quantization-aware trained. The host voxelizes the point cloud (0.2x0.2x4 m pillars, at most 12000 pillars) into a `[1,10,400,352]` INT8 pseudo-image; the NPU runs the backbone and four detection heads; the host decodes boxes and applies BEV NMS (IoU 0.3).
- `pointpillars_mmdet3d_3class` / `pointpillars_mmdet3d_car`: mmdetection3d checkpoints, NPU input is the `[1,64,496,432]` pillar feature map.
- Point cloud input: KITTI velodyne `.bin`, float32 x 4 (x, y, z, reflectance).

### Upstream pretrained weights

- Default `pointpillars`: trained on KITTI by Black Sesame Technologies (float ONNX included under `conversion/assets/`).
- `pointpillars_mmdet3d_3class`: https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth
- `pointpillars_mmdet3d_car`: https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth

## Supported models

| Model | Task | Input | Parts | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `pointpillars` | LiDAR 3D detection | 1x10x400x352 | 1 | [143.99](benchmarks/a1000/pointpillars-a1000/lidar3d.md) | [211.54](benchmarks/c1200/pointpillars-c1200/lidar3d.md) |
| `pointpillars_mmdet3d_3class` | LiDAR 3D detection | 1x64x496x432 | 1 | [88.20](benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md) | [130.16](benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md) |
| `pointpillars_mmdet3d_car` | LiDAR 3D detection | 1x64x496x432 | 1 | [90.11](benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md) | [130.18](benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md) |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Model packages

| Platform | Model | Package directories (execution order) | Size | Config | Report |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `pointpillars` | `pointpillars-a1000` | 1.5 MiB | [1](conversion/configs/a1000/pointpillars-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars` | `pointpillars-c1200` | 1.5 MiB | [1](conversion/configs/c1200/pointpillars-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars-c1200/lidar3d.md) |
| NX-3000-D008-M | `pointpillars_mmdet3d_3class` | `pointpillars_mmdet3d_3class-a1000` | 4.6 MiB | [1](conversion/configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars_mmdet3d_3class` | `pointpillars_mmdet3d_3class-c1200` | 4.6 MiB | [1](conversion/configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md) |
| NX-3000-D008-M | `pointpillars_mmdet3d_car` | `pointpillars_mmdet3d_car-a1000` | 4.6 MiB | [1](conversion/configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars_mmdet3d_car` | `pointpillars_mmdet3d_car-c1200` | 4.6 MiB | [1](conversion/configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md) |

The model packages are stored in this repository under `model/<chip>/<package>/` and can be used on the board right after cloning. Run `sh tools/verify.sh --chip <chip> <model>` to check every file against the SHA256 in `manifest.yaml`.

## Layout

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT
├── manifest.yaml                          # model index and per-file SHA256
├── model/<chip>/<package>/                # compiled model packages
├── conversion/                            # export scripts and compile configs
├── benchmarks/<chip>/<package>/<task>.md  # per-package test report
├── runtime/{common,cpp,python}/           # Python and C++ samples, shared headers
├── evaluator/                             # benchmark and accuracy instructions
├── test_data/                             # sample inputs and reference outputs
├── tools/                                 # zoo.py, verify / run / benchmark scripts, bsnn_bench
```

## Quick start

Requirements on the board: libbsnnrt 0.13.0 with PyBSNN, Python 3 with numpy, opencv-python and PyYAML, and g++ / CMake for the C++ sample.

Check the board installation with `python3 -c "import pybsnn"`. To install PyBSNN, obtain a wheel matching the board image, Python ABI and libbsnnrt from the corresponding SDK release. Copy it to the board. The repository does not include a wheel.

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# On the board, from the repository root (use --chip a1000 on NX-3000-D008-M)
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 pointpillars
sh tools/run.sh pointpillars --chip c1200
sh tools/benchmark.sh pointpillars --chip c1200

# Python sample (PyBSNN)
(cd runtime/python && python3 pybsnn_demo.py)

# C++ sample (native build on the board)
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

To compile the models yourself, see [conversion/README.md](./conversion/README.md).

## License

The code and documentation in this repository are licensed under the MIT License, see [LICENSE](./LICENSE).

The models are derived from the third-party projects and datasets below. Use and redistribution of the compiled models must also follow their licenses:

| Component | Source | License |
|-|-|-|
| Reference code | [nutonomy/second.pytorch](https://github.com/nutonomy/second.pytorch) | MIT |
| `pointpillars` weights | Black Sesame Technologies (trained on KITTI) | MIT (this repository) |
| mmdetection3d weights | [open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d) | Apache-2.0 |
| Training data | [KITTI](https://www.cvlibs.net/datasets/kitti/) | CC BY-NC-SA 3.0 |
