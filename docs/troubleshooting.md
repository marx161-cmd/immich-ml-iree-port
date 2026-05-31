# Troubleshooting Notes

## Keep The App Glue

Most of the hard-won compatibility lives in the host app's preprocessing,
tokenization, decoding, and response schemas. Replace the inference session,
not the whole stack.

## Static Shapes Help

The working path used static batch-1 VMFBs. When Immich sent a larger batch, the
adapter split the batch and concatenated outputs. This is slower than native
batching but keeps the compiler target simple.

## Compare Against CPU ORT

Before using a VMFB live, run the same preprocessed tensors through CPU ONNX
Runtime and IREE, then compare shape, dtype, range, mean absolute error, and
cosine similarity for embeddings.

## Do Not Publish Artifacts

Model weights, generated ONNX files, MLIR, and VMFBs have separate licensing and
size concerns. Publish scripts and notes; regenerate artifacts locally.
