English | [简体中文](./README_cn.md)

# PointPillars model conversion

The packages under `model/` are compiled from the configs in `configs/` with the BSTNNX 8.3.1 toolchain (`bstnnx_run`, compiler version `8.3.1-de1720ad`). Training code is not part of this repository.

## Upstream pretrained weights

- Default `pointpillars`: trained on KITTI by Black Sesame Technologies (float ONNX included under `conversion/assets/`).
- `pointpillars_mmdet3d_3class`: https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth
- `pointpillars_mmdet3d_car`: https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth

## Steps

1. **Float model.** The float ONNX used for every released package is included under `assets/` and referenced by `model_path` in its config. The scripts below export it again from the upstream checkpoint if needed.
2. **Calibration data.** Calibration data is not included. Place the calibration data in the directory specified by `input_data_set_path` (column *Calibration input* below): images for `image_folder_data_reader`, `.npy` files for `npy_folder_data_reader`. Configs marked *random* use `random_data_reader` and need no data. For split models, the calibration data of a later part is the quantized output of the previous part on the same inputs.
3. **Compile**　Run the following commands from the repository root on a host with BSTNNX 8.3.1.

```bash
cd conversion
bstnnx_run --config configs/a1000/pointpillars-a1000/lidar3d.yaml
bstnnx_run --config configs/c1200/pointpillars-c1200/lidar3d.yaml
```

4. **Verify the output**　Test the new package in a separate directory. Keep the distributed files and checksums intact. When publishing a new version, update the packages, configs, checksum records and test reports together.

Paths in the scripts and configs are relative to `conversion/`; the export scripts expect the upstream code, checkpoints and intermediate files under `./work/`. Adjust them to your environment.

## Scripts

- [`expand_qparams.py`](./expand_qparams.py): Rewrite a BST QAT quant_param_dict_standard.json so every scale is per-channel.
- [`export_mmdet3d_pp.py`](./export_mmdet3d_pp.py): Export the mmdetection3d PointPillars backbone and head (SECOND + FPN) to ONNX.

## Configs

| Platform | Package | Config | Float model (`model_path`) | Shipped | Calibration input |
|-|-|-|-|-|-|
| NX-3000-D008-M | `pointpillars-a1000` | [configs/a1000/pointpillars-a1000/lidar3d.yaml](configs/a1000/pointpillars-a1000/lidar3d.yaml) | `./assets/pointpillars/torch_frozen_model.onnx` | yes | QAT (see below) |
| NX-5000-D016-M | `pointpillars-c1200` | [configs/c1200/pointpillars-c1200/lidar3d.yaml](configs/c1200/pointpillars-c1200/lidar3d.yaml) | `./assets/pointpillars/torch_frozen_model.onnx` | yes | QAT (see below) |
| NX-3000-D008-M | `pointpillars_mmdet3d_3class-a1000` | [configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml](configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_3class/pointpillars_mmdet3d_3class.onnx` | yes | random |
| NX-5000-D016-M | `pointpillars_mmdet3d_3class-c1200` | [configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml](configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_3class/pointpillars_mmdet3d_3class.onnx` | yes | random |
| NX-3000-D008-M | `pointpillars_mmdet3d_car-a1000` | [configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml](configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_car/pointpillars_mmdet3d_car.onnx` | yes | random |
| NX-5000-D016-M | `pointpillars_mmdet3d_car-c1200` | [configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml](configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_car/pointpillars_mmdet3d_car.onnx` | yes | random |

## QAT model

`pointpillars` is quantization-aware trained and needs no calibration data. Its configs read per-channel quantization parameters from `quant_param_dict_perchannel.json`; generate that file first:

```bash
cd conversion
python3 expand_qparams.py --onnx assets/pointpillars/torch_frozen_model.onnx \
    --json assets/pointpillars/quant_param_dict_standard.json --out quant_param_dict_perchannel.json --mode wb
```

## Input format

`Quant.inputs[].image_process_config` in each config defines the color conversion, mean and scale that the compiled model applies on the NPU. The runtimes feed the raw planar uint8 image described by the package `.meta`; they must not repeat these steps.
