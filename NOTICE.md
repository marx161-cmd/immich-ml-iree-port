# Notice

This repository documents a personal Immich Machine Learning to IREE porting
experiment. It intentionally does not include model weights, Immich cache data,
generated ONNX variants, MLIR, VMFB files, logs, private service config, or
runtime environments.

Use it, fork it, adapt it, or strip it for parts. Do not expect maintenance,
support, compatibility guarantees, issue response, or a stable roadmap from the
original author.

## Credits

- Immich provides the machine-learning service this work integrates with.
- IREE provides the compiler/runtime target.
- ONNX, ONNX Runtime, NumPy, RapidOCR, InsightFace/ArcFace, OpenCLIP/SigLIP
  style model packaging, and the broader ROCm/Linux community provided the
  building blocks and debugging surface.

This project is not affiliated with Immich, IREE, or the model authors.
