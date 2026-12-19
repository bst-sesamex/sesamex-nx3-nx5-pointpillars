[English](./README.md) | 简体中文

# PointPillars 模型转换

`model/` 下的模型包由 `configs/` 中的配置经 BSTNNX 8.3.1 工具链（`bstnnx_run`，编译器版本 `8.3.1-de1720ad`）编译得到。训练代码不包含在本仓库中。

## 上游预训练权重下载

- 默认 `pointpillars`：由黑芝麻智能基于 KITTI 训练（浮点 ONNX 已随附于 `conversion/assets/`）。
- `pointpillars_mmdet3d_3class`：https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth
- `pointpillars_mmdet3d_car`：https://download.openmmlab.com/mmdetection3d/v1.0.0_models/pointpillars/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth

## 步骤

1. **浮点模型**：每个发布模型包所用的浮点 ONNX 都在 `assets/` 下，配置中的 `model_path` 指向它。需要时可用下列脚本从上游权重重新导出。
2. **校准数据**：校准数据不随仓库提供，请自行准备，放到配置中 `input_data_set_path` 指定的目录（见下表“校准输入”列）：`image_folder_data_reader` 用图像，`npy_folder_data_reader` 用 `.npy` 文件。标为“随机”的配置使用 `random_data_reader`，不需要数据。分段模型的后续段，校准数据是前一段对同一批输入的量化输出。
3. **编译**　在已安装 BSTNNX 8.3.1 的主机环境中，从仓库根目录执行以下命令。

```bash
cd conversion
bstnnx_run --config configs/a1000/pointpillars-a1000/lidar3d.yaml
bstnnx_run --config configs/c1200/pointpillars-c1200/lidar3d.yaml
```

4. **验证产物**　将新生成的模型包保存在独立目录中验证，保留发布包及原始校验值。维护者发布新版本时再一起更新模型、配置、校验清单和测试报告。

脚本与配置中的路径均相对于 `conversion/`；导出脚本默认上游代码、权重与中间文件位于 `./work/`，请按实际环境调整。

## 脚本

- [`expand_qparams.py`](./expand_qparams.py)：Rewrite a BST QAT quant_param_dict_standard.json so every scale is per-channel。
- [`export_mmdet3d_pp.py`](./export_mmdet3d_pp.py)：导出 mmdetection3d PointPillars 的 backbone 与检测头（SECOND + FPN）ONNX。

## 编译配置

| 平台 | 包目录 | 配置 | 浮点模型（`model_path`） | 随附 | 校准输入 |
|-|-|-|-|-|-|
| NX-3000-D008-M | `pointpillars-a1000` | [configs/a1000/pointpillars-a1000/lidar3d.yaml](configs/a1000/pointpillars-a1000/lidar3d.yaml) | `./assets/pointpillars/torch_frozen_model.onnx` | 是 | QAT（见下文） |
| NX-5000-D016-M | `pointpillars-c1200` | [configs/c1200/pointpillars-c1200/lidar3d.yaml](configs/c1200/pointpillars-c1200/lidar3d.yaml) | `./assets/pointpillars/torch_frozen_model.onnx` | 是 | QAT（见下文） |
| NX-3000-D008-M | `pointpillars_mmdet3d_3class-a1000` | [configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml](configs/a1000/pointpillars_mmdet3d_3class-a1000/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_3class/pointpillars_mmdet3d_3class.onnx` | 是 | 随机 |
| NX-5000-D016-M | `pointpillars_mmdet3d_3class-c1200` | [configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml](configs/c1200/pointpillars_mmdet3d_3class-c1200/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_3class/pointpillars_mmdet3d_3class.onnx` | 是 | 随机 |
| NX-3000-D008-M | `pointpillars_mmdet3d_car-a1000` | [configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml](configs/a1000/pointpillars_mmdet3d_car-a1000/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_car/pointpillars_mmdet3d_car.onnx` | 是 | 随机 |
| NX-5000-D016-M | `pointpillars_mmdet3d_car-c1200` | [configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml](configs/c1200/pointpillars_mmdet3d_car-c1200/lidar3d.yaml) | `./assets/pointpillars_mmdet3d_car/pointpillars_mmdet3d_car.onnx` | 是 | 随机 |

## QAT 模型

`pointpillars` 为量化感知训练模型，不需要校准数据。其配置读取逐通道量化参数 `quant_param_dict_perchannel.json`，编译前先生成该文件：

```bash
cd conversion
python3 expand_qparams.py --onnx assets/pointpillars/torch_frozen_model.onnx \
    --json assets/pointpillars/quant_param_dict_standard.json --out quant_param_dict_perchannel.json --mode wb
```

## 输入格式

各配置中的 `Quant.inputs[].image_process_config` 定义了编译后模型在 NPU 上执行的颜色转换、均值与缩放。运行时按包内 `.meta` 描述送入原始的平面 uint8 图像，不能重复这些步骤。
