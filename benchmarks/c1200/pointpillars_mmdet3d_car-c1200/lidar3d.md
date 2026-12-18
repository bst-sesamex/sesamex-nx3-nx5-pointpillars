# PointPillars · `pointpillars_mmdet3d_car-c1200`

LiDAR 3D detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `pointpillars_mmdet3d_car`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **7.682 ms** (rounds: 7.685, 7.682, 7.676 ms, 50 inferences per round) |
| Equivalent rate | **130.18 FPS** |
| Probe latency | 7.666 ms |
| NPU memory | 39.8 MiB (weights 4.6 MiB, internal 20.4 MiB, I/O 14.7 MiB) |
| Stability | 523 inferences in 5.01 s, 0 failures |
| Model UID | `0xbab0f52e` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `spatial_features` | 1x64x496x432 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/pointpillars_mmdet3d_car-c1200/`, compiled from [`conversion/configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml`](../../../conversion/configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `pointpillars_mmdet3d_car.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `pointpillars_mmdet3d_car.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `pointpillars_mmdet3d_car.meta` | 1,974 | `a441a764c1a0ff9160365cae3e0d6dba8f2b8e9a0d52ac40627f8f16e9a54831` |
| `pointpillars_mmdet3d_car.sdag.bin` | 3,584 | `94561119782260e421531f45d5e630853e7bac43af71d5a39ab753955b476bbd` |
| `weights.bin` | 4,844,224 | `877ca92cf471d2e58d62166bc1476dc9b1073f09bba4bd4e78ff0211fe1778fd` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 pointpillars_mmdet3d_car
sh tools/benchmark.sh pointpillars_mmdet3d_car --chip c1200
```
