#!/usr/bin/env python3
# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""Rewrite a BST QAT quant_param_dict_standard.json so every scale is per-channel.

Why: with BSTNNX 8.3.1 / A1000B0, a model whose weight/bias/activation scales are all
per-tensor scalars compiles into DAG requant tables that hold a single entry, while the
NPU reads a per-channel table -> wrong results on the board (V0 mismatch, and the 800
stage reports "wt_size is not correct"). PTQ-generated params are per-channel and work.

The rewrite is numerically exact: each per-channel list repeats the original scalar.
  --mode wb   : expand weights and biases only
  --mode wba  : also expand activations that are produced by Conv/ConvTranspose (quant_type 1)
"""
import argparse
import json

import onnx
from onnx import shape_inference


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("wb", "wba"), default="wba")
    args = ap.parse_args()

    m = shape_inference.infer_shapes(onnx.load(args.onnx))
    g = m.graph
    init = {i.name: list(i.dims) for i in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.output) + list(g.input)}

    d = json.load(open(args.json))
    T = d["Tensor"]
    changed = {"weight": 0, "bias": 0, "act": 0}

    def expand(entry, n, quant_type=None):
        for k in ("quant_scale", "quant_zero_point"):
            if not isinstance(entry.get(k), list):
                entry[k] = [entry[k]] * n
        for k in ("range_min", "range_max"):
            if k in entry and not isinstance(entry[k], list):
                entry[k] = [entry[k]] * n
        if quant_type is not None:
            entry["quant_type"] = quant_type

    for node in g.node:
        if node.op_type not in ("Conv", "ConvTranspose"):
            continue
        w = node.input[1]
        out_ch = init[w][0] if node.op_type == "Conv" else init[w][1]
        if w in T:
            expand(T[w], out_ch); changed["weight"] += 1
        if len(node.input) > 2 and node.input[2] in T:
            expand(T[node.input[2]], out_ch); changed["bias"] += 1
        if args.mode == "wba":
            y = node.output[0]
            consumers = [n for n in g.node if y in n.input]
            if y not in T and len(consumers) == 1 and consumers[0].op_type == "Relu":
                y = consumers[0].output[0]          # Conv+Relu is fused; the Relu output carries the scale
            if y in T and shapes.get(y) and shapes[y][1] == out_ch:
                expand(T[y], out_ch, quant_type=1)
                T[y]["per_channel_axis"] = [1]
                changed["act"] += 1

    json.dump(d, open(args.out, "w"), indent=1)
    print(f"expanded {changed} -> {args.out}")


if __name__ == "__main__":
    main()
