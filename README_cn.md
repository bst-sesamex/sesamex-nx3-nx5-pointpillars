[English](./README.md) | 简体中文

# PointPillars

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

PointPillars 激光点云 3D 目标检测（KITTI），包含 SECOND 风格 4 类模型与两个 mmdetection3d 模型。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：激光点云 3D 检测
- **论文**：https://arxiv.org/abs/1812.05784 / https://www.mdpi.com/1424-8220/18/10/3337
- **上游实现**：[nutonomy/second.pytorch](https://github.com/nutonomy/second.pytorch), [open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d)
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0
训练代码不包含在本仓库中。

### 部署说明

- `pointpillars`：KITTI 4 类（Car、Pedestrian、Cyclist、Van），经量化感知训练。主机将点云体素化（0.2x0.2x4 m 柱体，最多 12000 个）为 `[1,10,400,352]` 的 INT8 伪图像；NPU 执行 backbone 与 4 个检测头；主机解码 3D 框并做 BEV NMS（IoU 0.3）。
- `pointpillars_mmdet3d_3class` / `pointpillars_mmdet3d_car`：mmdetection3d 权重，NPU 输入为 `[1,64,496,432]` 柱体特征图。
- 点云输入：KITTI velodyne `.bin`，float32 x 4（x、y、z、反射率）。

### 上游预训练权重下载

- 默认 `pointpillars`：由黑芝麻智能基于 KITTI 训练（浮点 ONNX 已随附于 `conversion/assets/`）。
- `pointpillars_mmdet3d_3class`：https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth
- `pointpillars_mmdet3d_car`：https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `pointpillars` | 激光点云 3D 检测 | 1x10x400x352 | 1 | [143.99](benchmarks/a1000/pointpillars-a1000/lidar3d.md) | [211.54](benchmarks/c1200/pointpillars-c1200/lidar3d.md) |
| `pointpillars_mmdet3d_3class` | 激光点云 3D 检测 | 1x64x496x432 | 1 | [88.20](benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md) | [130.16](benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md) |
| `pointpillars_mmdet3d_car` | 激光点云 3D 检测 | 1x64x496x432 | 1 | [90.11](benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md) | [130.18](benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md) |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `pointpillars` | `pointpillars-a1000` | 1.5 MiB | [1](conversion/configs/a1000/pointpillars-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars` | `pointpillars-c1200` | 1.5 MiB | [1](conversion/configs/c1200/pointpillars-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars-c1200/lidar3d.md) |
| NX-3000-D008-M | `pointpillars_mmdet3d_3class` | `pointpillars_mmdet3d_3class-a1000` | 4.6 MiB | [1](conversion/configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars_mmdet3d_3class` | `pointpillars_mmdet3d_3class-c1200` | 4.6 MiB | [1](conversion/configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md) |
| NX-3000-D008-M | `pointpillars_mmdet3d_car` | `pointpillars_mmdet3d_car-a1000` | 4.6 MiB | [1](conversion/configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml) | [1](benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md) |
| NX-5000-D016-M | `pointpillars_mmdet3d_car` | `pointpillars_mmdet3d_car-c1200` | 4.6 MiB | [1](conversion/configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml) | [1](benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md) |

模型包在本仓库 `model/<芯片>/<包目录>/` 下，克隆后可直接在板端使用。执行 `sh tools/verify.sh --chip <芯片> <模型>` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 导出脚本与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp,python}/           # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入与参考输出
├── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

板端需要：libbsnnrt 0.13.0 与 PyBSNN，Python 3 及 numpy、opencv-python、PyYAML，C++ 示例需要 g++ / CMake。

在板端执行 `python3 -c "import pybsnn"` 检查依赖。若未安装，请从目标板系统镜像配套的 SDK 发布包获取匹配 Python ABI 和 libbsnnrt 的 wheel，复制到板端后执行以下命令。仓库不含 wheel。

```bash
read -r -p "PyBSNN wheel path: " PYBSNN_WHEEL
sh tools/install_pybsnn.sh "$PYBSNN_WHEEL"
```

```bash
# 板端，在仓库根目录执行（在 NX-3000-D008-M 平台上使用 --chip a1000）
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 pointpillars
sh tools/run.sh pointpillars --chip c1200
sh tools/benchmark.sh pointpillars --chip c1200

# Python 示例（PyBSNN）
(cd runtime/python && python3 pybsnn_demo.py)

# C++ 示例（板端原生编译）
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh)
```

自行转换与编译模型见 [conversion/README_cn.md](./conversion/README_cn.md)。

## 许可

本仓库的代码与文档采用 MIT 许可，见 [LICENSE](./LICENSE)。

模型源自下列第三方项目与数据集，使用、再分发编译后的模型时须同时遵守其许可：

| 组件 | 来源 | 许可 |
|-|-|-|
| 参考代码 | [nutonomy/second.pytorch](https://github.com/nutonomy/second.pytorch) | MIT |
| `pointpillars` 权重 | Black Sesame Technologies (trained on KITTI) | MIT (this repository) |
| mmdetection3d 权重 | [open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d) | Apache-2.0 |
| 训练数据 | [KITTI](https://www.cvlibs.net/datasets/kitti/) | CC BY-NC-SA 3.0 |
