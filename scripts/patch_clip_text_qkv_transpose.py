#!/usr/bin/env python3
"""Rewrite CLIP qkv Unsqueeze -> 5D Transpose -> Squeeze into direct 4D Transpose."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def const_map(model: onnx.ModelProto) -> dict[str, object]:
    values = {}
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value":
                values[node.output[0]] = numpy_helper.to_array(attr.t)
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=1152)
    parser.add_argument("--external-data-name", default=None)
    args = parser.parse_args()

    model = onnx.load(args.input, load_external_data=True)
    constants = const_map(model)
    producer = {out: node for node in model.graph.node for out in node.output}
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    for node in model.graph.node:
        for inp in node.input:
            consumers[inp].append(node)

    remove: set[str] = set()
    add_after: dict[str, onnx.NodeProto] = {}
    rewritten = 0
    for trans in list(model.graph.node):
        if trans.op_type != "Transpose":
            continue
        perm = next((tuple(attr.ints) for attr in trans.attribute if attr.name == "perm"), None)
        if perm != (3, 1, 2, 0, 4):
            continue
        unsqueeze = producer.get(trans.input[0])
        if unsqueeze is None or unsqueeze.op_type != "Unsqueeze":
            continue
        if len(consumers[trans.output[0]]) != 1:
            continue
        squeeze = consumers[trans.output[0]][0]
        if squeeze.op_type != "Squeeze":
            continue
        if list(constants.get(unsqueeze.input[1], [])) != [0] or list(constants.get(squeeze.input[1], [])) != [3]:
            continue

        direct = helper.make_node(
            "Transpose",
            [unsqueeze.input[0]],
            [squeeze.output[0]],
            name=(trans.name or "qkv_transpose") + "_direct4d",
            perm=[2, 0, 1, 3],
        )
        shape_name = (trans.name or "qkv_transpose").replace("/", "_") + "_static_qkv_shape"
        model.graph.initializer.append(
            numpy_helper.from_array(np.array([args.tokens, 1, 3, args.hidden], dtype=np.int64), shape_name)
        )
        reshape = producer.get(unsqueeze.input[0])
        if reshape is not None and reshape.op_type == "Reshape":
            reshape.input[1] = shape_name
        remove.update({unsqueeze.name, trans.name, squeeze.name})
        add_after[unsqueeze.name] = direct
        rewritten += 1

    new_nodes = []
    for node in model.graph.node:
        if node.name in add_after:
            new_nodes.append(add_after[node.name])
        if node.name not in remove:
            new_nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    print(f"rewritten={rewritten}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(
        model,
        args.output,
        save_as_external_data=args.external_data_name is not None,
        all_tensors_to_one_file=True,
        location=args.external_data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    onnx.checker.check_model(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
