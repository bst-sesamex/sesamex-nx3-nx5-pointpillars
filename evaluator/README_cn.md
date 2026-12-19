[English](./README.md) | 简体中文

# PointPillars 评测说明

本文说明本仓库性能与精度数据的测试方法。

## 准备

- 板卡：NX-3000-D008-M 或 NX-5000-D016-M，已安装 libbsnnrt 0.13.0 与 PyBSNN。
- `model/<芯片>/` 下的模型包已通过 `sh tools/verify.sh --chip <芯片>` 校验。

## NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `pointpillars` | 1 | 6.945 / 143.99 ([1](../benchmarks/a1000/pointpillars-a1000/lidar3d.md)) | 4.727 / 211.54 ([1](../benchmarks/c1200/pointpillars-c1200/lidar3d.md)) |
| `pointpillars_mmdet3d_3class` | 1 | 11.338 / 88.20 ([1](../benchmarks/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.md)) | 7.683 / 130.16 ([1](../benchmarks/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.md)) |
| `pointpillars_mmdet3d_car` | 1 | 11.097 / 90.11 ([1](../benchmarks/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.md)) | 7.682 / 130.18 ([1](../benchmarks/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" pointpillars
sh tools/benchmark.sh pointpillars --chip "$CHIP"
```

## 文件

- [`eval_pointpillars_det_kitti.py`](./eval_pointpillars_det_kitti.py)：KITTI-format BEV detection check for PointPillars (board INT8 or PC float ONNX)
