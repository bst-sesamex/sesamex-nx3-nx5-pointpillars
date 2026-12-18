# PointPillars · `pointpillars_mmdet3d_car-a1000`

LiDAR 3D detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `pointpillars_mmdet3d_car`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **11.097 ms** (rounds: 11.097, 11.103, 11.092 ms, 50 inferences per round) |
| Equivalent rate | **90.11 FPS** |
| Probe latency | 11.055 ms |
| NPU memory | 39.8 MiB (weights 4.6 MiB, internal 20.4 MiB, I/O 14.7 MiB) |
| Stability | 326 inferences in 5.01 s, 0 failures |
| Model UID | `0xbab0f52e` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `spatial_features` | 1x64x496x432 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/a1000/pointpillars_mmdet3d_car-a1000/`, compiled from [`conversion/configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml`](../../../conversion/configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `pointpillars_mmdet3d_car.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `pointpillars_mmdet3d_car.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `pointpillars_mmdet3d_car.meta` | 1,976 | `bd7d7265d3fa03e311b110439607afdd14db7c2975530efb3d9d1855c6300bec` |
| `pointpillars_mmdet3d_car.sdag.bin` | 3,584 | `94561119782260e421531f45d5e630853e7bac43af71d5a39ab753955b476bbd` |
| `weights.bin` | 4,844,224 | `38784c73d7aa25fcf7190f76b366d19d0dcbf26c205c5fadd999a92707e9865a` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 pointpillars_mmdet3d_car
sh tools/benchmark.sh pointpillars_mmdet3d_car --chip a1000
```
