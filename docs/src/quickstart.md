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

This quickstart uses MobileNetV2, a small image classifier from the
[ONNX Model Zoo](https://github.com/onnx/models) (Apache-2.0, 14 MB). Download it into
that layout:

```sh
mkdir -p model_repository/mobilenet/1
```

```sh
curl -L -o model_repository/mobilenet/1/model.onnx \
  https://github.com/onnx/models/raw/4c46cd00fbdb7cd30b6c1c17ab54f2e1f4f7b177/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx
```

Then save this as `model_repository/mobilenet/config.pbtxt`:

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
| `main-tensorrt` | NVIDIA GPU, with TensorRT | `model.plan` |
| `main-tensorrt-full` | NVIDIA GPU, with TensorRT | `model.plan` |

`main-` images follow the `main` branch. Releases are tagged by version instead, for
example `0.1.0-ort-cpu`.

On a GPU, start with `ort-cuda`: it reads `model.onnx` as it is, so there is no
TensorRT version to match. The TensorRT images are for engines you already have, or to
squeeze out more speed. They only load engines built with TensorRT 10.14.1, and the two
differ in the runtime they ship. `tensorrt` uses NVIDIA's lean runtime, which is smaller
but only loads version compatible engines. `tensorrt-full` loads any engine built with
10.14.1. [Serve it with TensorRT](#serve-it-with-tensorrt) shows how to switch once the
rest works.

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

## Classify an image

Download the client script, a photo and the names of the 1000 classes the model knows:

```sh
curl -LO https://raw.githubusercontent.com/jordandelbar/newt/main/docs/examples/predict.py
curl -LO https://raw.githubusercontent.com/jordandelbar/newt/main/docs/src/newt.jpg
curl -LO https://github.com/onnx/models/raw/4c46cd00fbdb7cd30b6c1c17ab54f2e1f4f7b177/validated/vision/classification/synset.txt
```

![A smooth newt swimming at the surface of a pond](newt.jpg)

The script resizes the photo, sends it to newt and prints the three most likely
classes. It needs numpy and Pillow, installed here in a virtual environment:

```sh
python3 -m venv .venv
.venv/bin/pip install numpy pillow
.venv/bin/python predict.py newt.jpg
```

```text
 63.3%  common newt, Triturus vulgaris
 10.6%  eft
  7.3%  alligator lizard
```

The request itself is plain JSON, one input with its name, type, shape and values:

```python
{{#include ../examples/predict.py:request}}
```

Photo: *Lissotriton vulgaris (Smooth newt), Arnhem, the Netherlands*, by
Bj.schoenmakers, [CC0](https://commons.wikimedia.org/wiki/File:Lissotriton_vulgaris_(Smooth_newt),_Arnhem,_the_Netherlands.jpg).

## Serve it with TensorRT

The TensorRT images don't read `model.onnx`: they load an engine, built from it for
your GPU with TensorRT 10.14.1, the version newt ships. An engine built with any other
version, older or newer, doesn't load.

If you already serve the engine with Triton 25.12 or 26.01, it was built with TensorRT
10.14.1: copy its `model.plan` and use the `tensorrt-full` image. Otherwise, build one:

Download the build script next to `model_repository`:

```sh
curl -LO https://raw.githubusercontent.com/jordandelbar/newt/main/docs/examples/build-engine.sh
```

Then run it:

```sh
sh build-engine.sh
```

It builds `model_repository/mobilenet/1/model.plan` in a CUDA container, so you don't
need TensorRT installed, only the NVIDIA Container Toolkit. This is what it runs:

```sh
{{#include ../examples/build-engine.sh}}
```

The engine is built for batches of 1 to 8 rows, to match `max_batch_size: 8`, and it
only runs on GPUs of the same kind as the one that built it.

In `config.pbtxt`, set the platform to TensorRT:

```protobuf
platform: "tensorrt_plan"
```

Then switch the image in `compose.yaml` to `main-tensorrt`, keeping the GPU reservation,
and start it again:

```sh
docker compose up
```

`.venv/bin/python predict.py newt.jpg` should print the same classes as before, with close
percentages.
