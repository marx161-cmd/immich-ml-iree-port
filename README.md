# Immich ML IREE Port Notes

Source-only notes, templates, and small adapters for replacing selected Immich
Machine Learning ONNX Runtime sessions with IREE VMFB calls.

This is not a drop-in package. It is the reproducible shape of the experiment:
keep Immich preprocessing and postprocessing, swap only the model session for
models that are worth accelerating, and leave small or awkward models on CPU.

## What Is Included

- An ONNX Runtime-shaped IREE session adapter.
- Example model registry patterns for CLIP visual, CLIP text, ArcFace, and OCR
  recognition.
- ONNX graph patch scripts that document the CLIP text fixes used during the
  experiment.
- Compile command templates.
- Bare-metal service template.
- Status and troubleshooting notes.

## What Is Not Included

- No model weights.
- No generated ONNX, MLIR, or VMFB artifacts.
- No Immich cache data.
- No private paths, service logs, venvs, or Docker/container layers.

## Porting Pattern

1. Identify the model path Immich passes to `onnxruntime.InferenceSession`.
2. Preserve Immich's preprocessing code and request/response schemas.
3. For selected model paths, return an IREE-backed session with `get_inputs()`,
   `get_outputs()`, and `run()` methods shaped like ONNX Runtime.
4. For unsupported models, call the original session factory unchanged.
5. Compile static VMFBs for the active model variants.
6. Parity-check IREE output against CPU ONNX Runtime before routing live jobs.
7. Run as a sidecar or bare-metal service on a different port before switching
   Immich to it.

## Experiment Status

The local experiment successfully routed these paths through IREE:

- CLIP visual embedding, static `1x3x384x384 -> 1x1152`
- CLIP text embedding, static `1x64 -> 1x1152`
- ArcFace recognition, static `1x3x112x112 -> 1x512`
- OCR recognition compiled successfully, but RapidOCR integration required a
  dedicated decode/session patch.

CPU fallback was kept for lightweight or troublesome pieces such as face
detection and OCR detection.

## Repository Layout

```text
src/immich_iree_port/session_adapter.py
scripts/patch_clip_text.py
scripts/patch_clip_text_qkv_transpose.py
scripts/compile_model.template.sh
templates/immich-ml-iree.service.in
docs/status.md
docs/troubleshooting.md
```

## License

MIT for the code in this repository. See [NOTICE.md](NOTICE.md) for upstream
credit and expectations.
