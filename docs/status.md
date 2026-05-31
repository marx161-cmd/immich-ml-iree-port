# Status Snapshot

The source experiment used IREE for the high-value Immich ML paths and kept CPU
fallbacks where that was simpler or fast enough.

## IREE Routed

- CLIP visual embedding: `float32[1,3,384,384] -> float32[1,1152]`
- CLIP text embedding: `int32[1,64] -> float32[1,1152]`
- ArcFace recognition: `float32[1,3,112,112] -> float32[1,512]`
- OCR recognition compiled, but service integration needed a RapidOCR-specific
  adapter because RapidOCR type-checked for ONNX Runtime sessions.

## CPU Fallback Kept

- Face detection: importer/legalization issues around model ops.
- OCR detection: graph cleanup possible, but not worth prioritizing initially.
- OCR recognition service path until the RapidOCR decode/session boundary is
  patched.

## Practical Lesson

Accelerate the heavy stable feed-forward model calls first. Avoid replacing the
whole ML service at once.
