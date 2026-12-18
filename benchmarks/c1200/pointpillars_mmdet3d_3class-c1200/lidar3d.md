# PointPillars · `pointpillars_mmdet3d_3class-c1200`

LiDAR 3D detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `pointpillars_mmdet3d_3class`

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
| Latency (median) | **7.683 ms** (rounds: 7.681, 7.683, 7.693 ms, 50 inferences per round) |
| Equivalent rate | **130.16 FPS** |
| Probe latency | 7.668 ms |
| NPU memory | 41.4 MiB (weights 4.6 MiB, internal 19.6 MiB, I/O 17.2 MiB) |
| Stability | 520 inferences in 5.01 s, 0 failures |
| Model UID | `0xb8a9100d` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `spatial_features` | 1x64x496x432 | INT8 | DEFAULT | DWH |
| outputs | 1 tensor | | | |

## Package

Directory `model/c1200/pointpillars_mmdet3d_3class-c1200/`, compiled from [`conversion/configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml`](../../../conversion/configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `pointpillars_mmdet3d_3class.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `pointpillars_mmdet3d_3class.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `pointpillars_mmdet3d_3class.meta` | 2,807 | `116b238e4de48b424d0b5a8e12eb793e68a54a20017c9cbc8e8f4bba60ad9a39` |
| `pointpillars_mmdet3d_3class.sdag.bin` | 3,584 | `453a51cfd10655c35be729d368a8d7f55b86a09c1f1820d78497b1bf3a98c257` |
| `weights.bin` | 4,863,040 | `059966ad2e6e49bf62431f5a3e64d50173f86cf49c55377147b556a78ad9a173` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 pointpillars_mmdet3d_3class
sh tools/benchmark.sh pointpillars_mmdet3d_3class --chip c1200
```
