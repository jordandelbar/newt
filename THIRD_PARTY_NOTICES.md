# Third-party notices

newt is licensed under MIT OR Apache-2.0 (see LICENSE-MIT and LICENSE-APACHE).
It includes the following third-party files, each under its own license.
Their original license headers are kept in the files.

## newt/proto/model_config.proto

Triton Inference Server model configuration schema, from
https://github.com/triton-inference-server/common (protobuf/model_config.proto).
Both Triton files are copied unchanged from commit 53b818bb1799.
BSD 3-Clause License:

```
Copyright 2018-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
 * Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.
 * Neither the name of NVIDIA CORPORATION nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Copyright (c) 2018, TensorFlow Authors. All rights reserved.
```

## newt/proto/grpc_service.proto

Triton Inference Server gRPC service definition, a superset of the KServe Open
Inference Protocol (v2), from https://github.com/triton-inference-server/common
(protobuf/grpc_service.proto). Copyright 2020-2024, NVIDIA CORPORATION &
AFFILIATES. Same BSD 3-Clause License as `model_config.proto` above.

## newt/proto/onnx.proto

ONNX model format definition, from https://github.com/onnx/onnx.
Copyright (c) ONNX Project Contributors. Licensed under the Apache License,
Version 2.0 (see LICENSE-APACHE).

## Not included in this repository

The TensorRT and CUDA SDKs are not part of this repository; they are fetched at
build time.

## Container images

The container images built from `dockerfiles/` contain more than newt's own
code. These components keep their own licenses and are not covered by newt's
MIT OR Apache-2.0 license.

- **tensorrt:** `libnvinfer_lean` is proprietary NVIDIA software under the
  [TensorRT Software License Agreement](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html).
  The CUDA runtime (`libcudart_static`) is linked into the `newt` binary and is
  under the [CUDA EULA](https://docs.nvidia.com/cuda/eula/).
- **ort-cuda:** the CUDA runtime, cuBLAS and cuRAND are proprietary NVIDIA
  software under the CUDA EULA; cuBLAS and cuRAND include third-party
  components whose notices are listed in Attachment B of that EULA. cuDNN is
  proprietary NVIDIA software under the
  [cuDNN Software License Agreement](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html).
  ONNX Runtime is linked into the `newt` binary, with its CUDA providers
  shipped alongside it; MIT License, Copyright (c) Microsoft Corporation.
- **ort-cpu:** ONNX Runtime is linked into the `newt` binary; MIT License,
  Copyright (c) Microsoft Corporation.

NVIDIA's components are licensed only for use on systems with NVIDIA GPUs and
only through newt; they may not be extracted and redistributed on their own.
