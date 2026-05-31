"""ONNX Runtime-shaped IREE sessions for Immich ML porting experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import iree.runtime as ireert
import numpy as np


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int | str, ...]
    type: str


@dataclass(frozen=True)
class ModelSpec:
    vmfb: Path
    function: str
    inputs: tuple[TensorInfo, ...]
    outputs: tuple[TensorInfo, ...]


def default_model_specs(vmfb_dir: Path) -> dict[str, ModelSpec]:
    """Example registry keyed by Immich cache-relative ONNX path."""
    return {
        "clip/ViT-SO400M-16-SigLIP2-384__webli/visual/model.onnx": ModelSpec(
            vmfb=vmfb_dir / "clip_visual_siglip2_384_rocm.vmfb",
            function="main_graph",
            inputs=(TensorInfo("image", (1, 3, 384, 384), "tensor(float)"),),
            outputs=(TensorInfo("embedding", (1, 1152), "tensor(float)"),),
        ),
        "clip/ViT-SO400M-16-SigLIP2-384__webli/textual/model.onnx": ModelSpec(
            vmfb=vmfb_dir / "clip_text_qkv_patched_rocm.vmfb",
            function="main_graph",
            inputs=(TensorInfo("text", (1, 64), "tensor(int32)"),),
            outputs=(TensorInfo("embedding", (1, 1152), "tensor(float)"),),
        ),
        "facial-recognition/antelopev2/recognition/model.onnx": ModelSpec(
            vmfb=vmfb_dir / "arcface_bn_decomposed_rocm.vmfb",
            function="torch-jit-export",
            inputs=(TensorInfo("input.1", (1, 3, 112, 112), "tensor(float)"),),
            outputs=(TensorInfo("1333", (1, 512), "tensor(float)"),),
        ),
        "ocr/LATIN__PP-OCRv5_mobile/recognition/model.onnx": ModelSpec(
            vmfb=vmfb_dir / "ocr_recog_simplified_rocm.vmfb",
            function="PaddlePaddle Graph in PIR mode",
            inputs=(TensorInfo("x", (1, 3, 48, 320), "tensor(float)"),),
            outputs=(TensorInfo("fetch_name_0", (1, 40, 504), "tensor(float)"),),
        ),
    }


def model_key(model_path: str | Path, cache_marker: str = "cache") -> str:
    path = Path(model_path)
    parts = path.parts
    if cache_marker in parts:
        index = parts.index(cache_marker)
        return str(Path(*parts[index + 1 :]))
    return path.name


class IreeImmichSession:
    """Small subset of `onnxruntime.InferenceSession` used by Immich ML."""

    def __init__(
        self,
        model_path: str | Path,
        specs: dict[str, ModelSpec],
        device: str = "hip",
        cache_marker: str = "cache",
    ) -> None:
        self.model_path = Path(model_path)
        self.model_key = model_key(self.model_path, cache_marker)
        self.spec = specs[self.model_key]
        if not self.spec.vmfb.exists():
            raise FileNotFoundError(self.spec.vmfb)

        self.config = ireert.Config(device)
        self.context = ireert.SystemContext(config=self.config)
        module = ireert.VmModule.from_flatbuffer(
            self.context.instance,
            self.spec.vmfb.read_bytes(),
            warn_if_copy=False,
        )
        self.context.add_vm_module(module)
        self.callable = self.context.modules.module[self.spec.function]
        self.session = self
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self.callable = None
        self.context = None
        self.config = None
        self._closed = True

    def __del__(self) -> None:
        self.close()

    def get_inputs(self) -> list[TensorInfo]:
        return list(self.spec.inputs)

    def get_outputs(self) -> list[TensorInfo]:
        return list(self.spec.outputs)

    def run(
        self,
        output_names: Any,
        input_feed: dict[str, np.ndarray],
        run_options: Any = None,
    ) -> list[np.ndarray]:
        del output_names, run_options
        values = [np.asarray(input_feed[info.name]) for info in self.spec.inputs]

        if self._can_split_batch(values):
            return self._run_split_batch(values)

        args = []
        for info, value in zip(self.spec.inputs, values, strict=True):
            if info.type == "tensor(float)":
                value = value.astype(np.float32, copy=False)
            elif info.type == "tensor(int32)":
                value = value.astype(np.int32, copy=False)
            args.append(value)

        output = self.callable(*args)
        if not isinstance(output, tuple):
            output = (output,)
        return [item.to_host() if hasattr(item, "to_host") else np.asarray(item) for item in output]

    def _can_split_batch(self, values: list[np.ndarray]) -> bool:
        if not self.spec.inputs or not values:
            return False
        if self.spec.inputs[0].shape[0] != 1 or values[0].ndim == 0 or values[0].shape[0] <= 1:
            return False
        batch = values[0].shape[0]
        return all(value.ndim > 0 and value.shape[0] == batch for value in values)

    def _run_split_batch(self, values: list[np.ndarray]) -> list[np.ndarray]:
        outputs = []
        for index in range(values[0].shape[0]):
            single_feed = {
                info.name: value[index : index + 1]
                for info, value in zip(self.spec.inputs, values, strict=True)
            }
            outputs.append(self.run(None, single_feed))
        return [
            np.concatenate([item[output_index] for item in outputs], axis=0)
            for output_index in range(len(outputs[0]))
        ]


def create_iree_or_original_session(
    original_factory: Any,
    model_path: str | Path,
    specs: dict[str, ModelSpec],
    device: str = "hip",
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Factory wrapper: use IREE for registered paths, otherwise original."""
    key = model_key(model_path)
    if key in specs:
        return IreeImmichSession(model_path, specs=specs, device=device)
    return original_factory(model_path, *args, **kwargs)
