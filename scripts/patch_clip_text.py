#!/usr/bin/env python3
"""Patch CLIP text ONNX patterns that can confuse IREE import.

This removes scalar Transpose nodes and optionally attempts opset conversion.
For very large external-data models, the output is saved with external data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import version_converter


def shape_map(model: onnx.ModelProto) -> dict[str, list[int | str | None]]:
    shapes: dict[str, list[int | str | None]] = {}
    values = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
    for value in values:
        tensor_type = value.type.tensor_type
        if tensor_type.HasField("shape"):
            dims: list[int | str | None] = []
            for dim in tensor_type.shape.dim:
                dims.append(dim.dim_value or dim.dim_param or None)
            shapes[value.name] = dims
    for initializer in model.graph.initializer:
        shapes.setdefault(initializer.name, list(initializer.dims))
    return shapes


def remove_scalar_transposes(model: onnx.ModelProto) -> int:
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as exc:
        print(f"shape inference warning: {exc}")
    shapes = shape_map(model)
    rewire: dict[str, str] = {}
    remove = []
    for node in model.graph.node:
        if node.op_type == "Transpose" and shapes.get(node.input[0]) == []:
            rewire[node.output[0]] = node.input[0]
            remove.append(node)
    for node in remove:
        model.graph.node.remove(node)
    for node in model.graph.node:
        for index, value in enumerate(node.input):
            while value in rewire:
                value = rewire[value]
            node.input[index] = value
    return len(remove)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--external-data-name", default=None)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(args.input, load_external_data=True)
    try:
        model = version_converter.convert_version(model, args.opset)
    except Exception as exc:
        print(f"opset conversion warning: {exc}")
    print(f"removed_scalar_transposes={remove_scalar_transposes(model)}")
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
