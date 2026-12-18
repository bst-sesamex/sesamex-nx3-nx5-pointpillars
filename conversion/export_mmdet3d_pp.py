import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from pathlib import Path

class SECOND(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([
            self._make_block(64, 64, 4, 2),
            self._make_block(64, 128, 6, 2),
            self._make_block(128, 256, 6, 2),
        ])
    def _make_block(self, in_c, out_c, n_layers, stride):
        layers = [
            nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
            nn.ReLU(inplace=True),
        ]
        for _ in range(n_layers - 1):
            layers += [
                nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_c, eps=1e-3, momentum=0.01),
                nn.ReLU(inplace=True),
            ]
        return nn.Sequential(*layers)
    def forward(self, x):
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        return outs

class SECONDFPN(nn.Module):
    def __init__(self):
        super().__init__()
        self.deblocks = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(64, 128, 1, stride=1, bias=False), nn.BatchNorm2d(128, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)),
            nn.Sequential(nn.ConvTranspose2d(128, 128, 2, stride=2, bias=False), nn.BatchNorm2d(128, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)),
            nn.Sequential(nn.ConvTranspose2d(256, 128, 4, stride=4, bias=False), nn.BatchNorm2d(128, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)),
        ])
    def forward(self, xs):
        return torch.cat([d(x) for d, x in zip(self.deblocks, xs)], dim=1)

class Anchor3DHead(nn.Module):
    def __init__(self, n_cls_ch, n_reg_ch, n_dir_ch):
        super().__init__()
        self.conv_cls = nn.Conv2d(384, n_cls_ch, 1)
        self.conv_reg = nn.Conv2d(384, n_reg_ch, 1)
        self.conv_dir_cls = nn.Conv2d(384, n_dir_ch, 1)
    def forward(self, x):
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)

class PointPillarsMMDet3D(nn.Module):
    def __init__(self, n_cls_ch, n_reg_ch, n_dir_ch):
        super().__init__()
        self.backbone = SECOND()
        self.neck = SECONDFPN()
        self.bbox_head = Anchor3DHead(n_cls_ch, n_reg_ch, n_dir_ch)
    def forward(self, spatial_features):
        xs = self.backbone(spatial_features)
        feat = self.neck(xs)
        return self.bbox_head(feat)

out_dir = Path("./work/conv_831_extra/pointpillars_mmdet3d")
for name, ckpt, chs in [
    ("pointpillars_mmdet3d_3class", "./work/pretrained/74_pointpillars/mmdet3d/hv_pointpillars_secfpn_6x8_160e_kitti-3d-3class_20220301_150306-37dc2420.pth", (18, 42, 12)),
    ("pointpillars_mmdet3d_car", "./work/pretrained/74_pointpillars/mmdet3d/hv_pointpillars_secfpn_6x8_160e_kitti-3d-car_20220331_134606-d42d15ed.pth", (2, 14, 4)),
]:
    sd = torch.load(ckpt, map_location="cpu")
    if "state_dict" in sd: sd = sd["state_dict"]
    sub_sd = {k: v for k, v in sd.items() if not k.startswith("voxel_encoder.")}
    m = PointPillarsMMDet3D(*chs).eval()
    m.load_state_dict(sub_sd, strict=True)
    x = torch.randn(1, 64, 496, 432)
    onnx_p = str(out_dir / f"{name}.onnx")
    torch.onnx.export(
        m, x, onnx_p,
        input_names=["spatial_features"],
        output_names=["cls_score", "bbox_pred", "dir_cls_preds"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(onnx_p))
    with torch.no_grad():
        pt_outs = [o.numpy() for o in m(x)]
    sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"spatial_features": x.numpy()})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))
    print(f"[OK] {name}: strict=True loaded, exported {onnx_p}, ORT max_abs_diff={max_diff:.2e}")
