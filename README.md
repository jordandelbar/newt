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

## Why newt

A small inference server for the models you already serve with Triton.
Point it at a Triton model repository and your existing clients, `perf_analyzer`
included, talk to it unchanged over HTTP and gRPC.

- **Small:** the CPU image is 86 MB and the TensorRT one under 200 MB. The full Triton
  image is about 20 GB.
- **Dynamic batching:** groups requests by shape, with queue limits and timeouts.
- **Hot reload:** load, reload or unload a model through the repository API without a
  restart. If a reload fails, the previous version keeps serving.
- **Observable:** Prometheus metrics at `/metrics`, OpenTelemetry tracing.
- **Triton-compatible:** same `config.pbtxt`, same Open Inference Protocol endpoints,
  plus Triton's `/config`. Fields newt does not support are reported at load, never
  silently ignored.

It serves stateless models: image classifiers and detectors, BERT-style encoders,
anything with named numeric inputs and outputs. LLM serving is out of scope.

## Documentation

The [user guide](https://jordandelbar.github.io/newt/) has a quickstart that serves a
model with Docker Compose and classifies an image, an animated tour of how batching
works, and the `config.pbtxt` fields newt reads.

## Backends

- ONNX Runtime on CUDA by default (ort-cuda)
- ORT on CPU
- tract (pure Rust)
- TensorRT (tensorrt), for engines built with TensorRT 10.14.1, the version in
  Triton 25.12 and 26.01. Any other version doesn't load: serve the ONNX model
  with ort-cuda instead.
