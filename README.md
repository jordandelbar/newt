<p align="center">
  <img src="docs/assets/newt.png" alt="Smooth black and orange newt logo" width="250">
</p>

<h1 align="center">Newt</h1>

<p align="center">
  <a href="https://codecov.io/gh/jordandelbar/newt"><img src="https://codecov.io/gh/jordandelbar/newt/graph/badge.svg?token=S8KKBGDDJH" alt="codecov"></a>
</p>

## What it is

Open Inference Protocol compliant inference server over HTTP and gRPC for
models with one or more named inputs and outputs of any numeric datatype, batched on
their first dimension, with fixed or dynamic dimensions after it.
It reads a Triton-style model repository (config.pbtxt plus numbered version folders),
with dynamic batching that groups requests by shape, and hot reload through the repository API.

## Backends

- ONNX Runtime on CUDA by default (ort-cuda)
- ORT on CPU
- tract (pure Rust)
- TensorRT (tensorrt)

## Trivia

The name comes from a small language joke: triton in French means newt.
So English speakers now know what it is like to have an inference server
named after an amphibian.
