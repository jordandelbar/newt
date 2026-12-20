#!/bin/sh
# Builds model_repository/mobilenet/1/model.plan for newt's TensorRT images
# (TensorRT 10.14.1, CUDA 13.0). The engine is version compatible, so the
# lean runtime in the `tensorrt` image can load it.
set -eu

docker run --rm --gpus all \
  -v "$PWD/model_repository/mobilenet/1:/m" \
  nvidia/cuda:13.0.2-base-ubuntu24.04 \
  bash -c '
    set -eu
    v=10.14.1.48-1+cuda13.0
    apt-get update
    apt-get install -y --no-install-recommends \
      libnvinfer-bin=$v libnvinfer10=$v libnvinfer-lean10=$v \
      libnvinfer-plugin10=$v libnvinfer-vc-plugin10=$v \
      libnvinfer-dispatch10=$v libnvonnxparsers10=$v
    /usr/src/tensorrt/bin/trtexec \
      --onnx=/m/model.onnx \
      --minShapes=input:1x3x224x224 \
      --optShapes=input:8x3x224x224 \
      --maxShapes=input:8x3x224x224 \
      --versionCompatible --excludeLeanRuntime \
      --saveEngine=/m/model.plan
  '
