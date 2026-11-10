# Newt

[![codecov](https://codecov.io/gh/jordandelbar/newt/graph/badge.svg?token=S8KKBGDDJH)](https://codecov.io/gh/jordandelbar/newt)

## What it is

Open Inference Protocol compliant inference server over HTTP and gRPC for
FP32 models with one input and one or more outputs, batched on their first dimension.
It reads a Triton-style model repository (config.pbtxt plus numbered version folders),
with dynamic batching and hot reload through the repository API.

## Backends

- ONNX Runtime on CUDA by default (ort-cuda)
- ORT on CPU
- tract (pure Rust)
- TensorRT (tensorrt)

## Trivia

The name comes from a small language joke: triton in French means newt.
So English speakers now know what it is like to have an inference server
named after an amphibian.
