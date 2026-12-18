# PointPillars · `pointpillars-c1200`

LiDAR 3D detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `pointpillars`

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
| Latency (median) | **4.727 ms** (rounds: 4.732, 4.727, 4.725 ms, 50 inferences per round) |
| Equivalent rate | **211.54 FPS** |
| Probe latency | 4.791 ms |
| NPU memory | 14.6 MiB (weights 1.5 MiB, internal 7.5 MiB, I/O 5.6 MiB) |
| Stability | 969 inferences in 5.00 s, 0 failures |
| Model UID | `0x7e8aa9ba` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `0` | 1x10x400x352 | INT8 | DEFAULT | DWH |
| outputs | 12 tensors | | | |

## Package

Directory `model/c1200/pointpillars-c1200/`, compiled from [`conversion/configs/c1200/pointpillars-c1200/lidar3d.yaml`](../../../conversion/configs/c1200/pointpillars-c1200/lidar3d.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `pointpillar_backbone.ModelGraph.bin` | 40 | `ecf7a9d46ae202a3c0bf9348d6d9ff06ff2a4f7f856bcb307cdc8760ad85ef0d` |
| `pointpillar_backbone.ModelGraph.bin.txt` | 492 | `abcee167302ef10b552c2a6acd4b7eeba333941cdafae7c505a61c614d972545` |
| `pointpillar_backbone.meta` | 7,663 | `5024f0887144f692f41b793e8b2f2eb771c0548b4fd5b2c5c66fa0ec7163b4f2` |
| `pointpillar_backbone.sdag.bin` | 3,840 | `210aab9d70dcdc4af0cf35fd551b38edfe17be5d6d545078a448571f27dd0c6e` |
| `weights.bin` | 1,539,840 | `4b664b012807d92a00573b41092a98bdee15cf1f7f9e7f2bcdb025b22eec9d94` |

## Reproduce

On the board, from the repository root:

```bash
sh tools/verify.sh --chip c1200 pointpillars
sh tools/benchmark.sh pointpillars --chip c1200
```
