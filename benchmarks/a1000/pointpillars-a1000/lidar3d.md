# PointPillars · `pointpillars-a1000`

LiDAR 3D detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `pointpillars`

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
| Latency (median) | **6.945 ms** (rounds: 6.943, 6.946, 6.945 ms, 50 inferences per round) |
| Equivalent rate | **143.99 FPS** |
| Probe latency | 6.950 ms |
| NPU memory | 14.6 MiB (weights 1.5 MiB, internal 7.5 MiB, I/O 5.6 MiB) |
| Stability | 645 inferences in 5.01 s, 0 failures |
| Model UID | `0x7e8aa9ba` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `0` | 1x10x400x352 | INT8 | DEFAULT | DWH |
| outputs | 12 tensors | | | |

## Package

Directory `model/a1000/pointpillars-a1000/`, compiled from [`conversion/configs/a1000/pointpillars-a1000/lidar3d.yaml`](../../../conversion/configs/a1000/pointpillars-a1000/lidar3d.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `pointpillar_backbone.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `pointpillar_backbone.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `pointpillar_backbone.meta` | 7,665 | `09a98c60ea900bc7672a31d43fb03f27995df2ebd4c6d27d07e9d227882bf57f` |
| `pointpillar_backbone.sdag.bin` | 3,840 | `210aab9d70dcdc4af0cf35fd551b38edfe17be5d6d545078a448571f27dd0c6e` |
| `weights.bin` | 1,539,840 | `6ce598f3de4005bf3f3de9cc4ce36fb0da4be7e49c51dbadef04f27049b9889e` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip a1000 pointpillars
sh tools/benchmark.sh pointpillars --chip a1000
```
