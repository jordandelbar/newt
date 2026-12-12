# Newt

Newt is an inference server that implements the
[Open Inference Protocol](https://github.com/kserve/open-inference-protocol), the HTTP
and gRPC API also used by Triton and KServe.
It reads a Triton-style [model repository](glossary.md#model-repository) (a `config.pbtxt` plus numbered version folders)
and groups incoming [requests](glossary.md#request) into [batches](glossary.md#batch) by
[shape](glossary.md#shape) before running them.

Supported [backends](glossary.md#backend):

- ONNX Runtime on CUDA
- ONNX Runtime on CPU
- tract, in pure Rust
- TensorRT

Also built in:

- Hot reload: load, reload or unload a model through the repository API, without
  restarting. If a reload fails, the previous version keeps serving.
- Prometheus metrics at `/metrics`.
- OpenTelemetry tracing, enabled by setting `OTEL_EXPORTER_OTLP_ENDPOINT`.

## Why newt

Newt is a lighter alternative to Triton: same model repository format, same API, with a
much smaller footprint. It fits edge devices, small or cheaper machines, and
teams who want to spend less on hardware for the models they already serve.
Triton is the reference server, but its container images weigh several gigabytes and
its [CPU and memory use are high compared to newt](benchmark.md).

It started as a learning project, to understand an inference server by building one.
It turned out fast enough to be worth sharing.

Newt serves stateless ONNX and TensorRT models that answer each request on its own:
vision models such as image classifiers or detectors, and BERT-style encoders for
classification or embeddings. Newt takes tensors, so text models get token IDs:
tokenizing happens on the client. Serving LLMs is out of scope, and newt does not aim
to become a general inference server.
