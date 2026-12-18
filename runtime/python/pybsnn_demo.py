# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""PointPillars 3D detection demo (PyBSNN, on board)."""
import glob
import os
import sys
import time

import numpy as np
from pybsnn import BSNNLite

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(BASE_DIR, "../.."))
sys.path.insert(0, os.path.join(REPO_ROOT, "runtime/common"))
sys.path.insert(0, BASE_DIR)

from pybsnn_paths import get_platform, resolve_model_dir, resolve_prebuild_asset  # noqa: E402
import pointpillars_process as pp  # noqa: E402

VARIANT = "pointpillars"


def main() -> int:
    model_dir = resolve_model_dir(BASE_DIR, VARIANT)
    if not glob.glob(os.path.join(model_dir, "*.meta")):
        print(f"Error: no {VARIANT} model package for platform '{get_platform()}' ({model_dir}); "
              "this release ships an A1000 package only.")
        return 1
    path = sys.argv[1] if len(sys.argv) > 1 else resolve_prebuild_asset(BASE_DIR, "000008.bin")
    points = pp.load_points(path)

    print("Running PointPillars Demo...")
    model = BSNNLite(model_dir)
    t0 = time.perf_counter()
    x = pp.preprocess(points)
    pre_ms = (time.perf_counter() - t0) * 1000
    use_raw = hasattr(pp, "postprocess_raw") and hasattr(model, "get_output_info")
    if use_raw:
        out_info = model.get_output_info()
        model.inference([x], dequant=False)  # warmup
        t0 = time.perf_counter()
        outputs = model.inference([x], dequant=False)
        infer_ms = (time.perf_counter() - t0) * 1000
        det = pp.postprocess_raw(outputs, out_info)
    else:
        model.inference([x])  # warmup
        t0 = time.perf_counter()
        outputs = model.inference([x])  # 12 dequantized float32 HWC tensors
        infer_ms = (time.perf_counter() - t0) * 1000
        det = pp.postprocess(outputs)
    print(f"-> Points: {len(points)}  preprocess {pre_ms:.1f} ms (numpy)")
    # Parsed by tools/zoo.py; keep the format.
    print(f"-> bsnn model inference time : {infer_ms:.3f} ms")
    print(f"-> {len(det['scores'])} detections (lidar frame: x y z_bottom w l h yaw):")
    for b, lab, sc in zip(det["boxes"], det["labels"], det["scores"]):
        print(f"   {pp.CLASSES[int(lab)]:10s} {sc:.3f}  " + " ".join(f"{v:7.2f}" for v in b))
    try:
        pp.draw_bev(points, det, "pybsnn_result.jpg")
        print("Saved BEV view to pybsnn_result.jpg")
    except ImportError:
        pass
    print("Test Passed: Predictions generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
