# Quickstart

## Model repository

Newt loads models from a folder, the [model repository](glossary.md#model-repository).
Each model has its own folder with a `config.pbtxt` and one numbered folder per version:

```text
model_repository/
└── mobilenet/
    ├── config.pbtxt
    └── 1/
        └── model.onnx
```

A `config.pbtxt` for that model:

```protobuf
{{#include ../examples/config.pbtxt}}
```

[Configuration](configuration.md) lists every field newt reads.

## Pick an image

Newt ships one image per [backend](glossary.md#backend), on `ghcr.io/jordandelbar/newt`:

| Tag | Runs on | Model file |
|---|---|---|
| `main-ort-cpu` | CPU, with ONNX Runtime | `model.onnx` |
| `main-tract` | CPU, with tract | `model.onnx` |
| `main-ort-cuda` | NVIDIA GPU, with ONNX Runtime | `model.onnx` |
| `main-tensorrt` | NVIDIA GPU, with TensorRT | TensorRT engine |
| `main-tensorrt-full` | NVIDIA GPU, with TensorRT | TensorRT engine |

`main-` images follow the `main` branch. Releases are tagged by version instead, for
example `0.1.0-ort-cpu`.

The two TensorRT images differ in the runtime they ship. `tensorrt` uses NVIDIA's lean
runtime, which is smaller but only loads engines built for it. If newt fails to load
your engine, use `tensorrt-full`.

## Run

Put this `compose.yaml` next to your `model_repository` folder:

```yaml
{{#include ../examples/compose.yaml}}
```

Then start it:

```sh
docker compose up
```

For a GPU image, the host needs the NVIDIA Container Toolkit, and the service has to
reserve the GPU:

```yaml
{{#include ../examples/compose.gpu.yaml}}
```

## Check it works

```sh
{{#include ../examples/requests.sh:health}}
```

Then ask for the model's metadata:

```sh
{{#include ../examples/requests.sh:metadata}}
```
