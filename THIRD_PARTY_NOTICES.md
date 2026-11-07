# Third-party notices

newt is licensed under MIT OR Apache-2.0 (see LICENSE-MIT and LICENSE-APACHE).
It includes the following third-party files, each under its own license.
Their original license headers are kept in the files.

## newt/proto/model_config.proto

Triton Inference Server model configuration schema, from
https://github.com/triton-inference-server/common (protobuf/model_config.proto).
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

## newt/proto/open_inference_grpc.proto

KServe Open Inference Protocol (v2) gRPC definition, from
https://github.com/kserve/open-inference-protocol.
Copyright 2023 The KServe Authors. Licensed under the Apache License,
Version 2.0 (see LICENSE-APACHE).

## newt/proto/onnx.proto

ONNX model format definition, from https://github.com/onnx/onnx.
Copyright (c) ONNX Project Contributors. Licensed under the Apache License,
Version 2.0 (see LICENSE-APACHE).

## Not included in this repository

TensorRT (headers and `libnvinfer_lean`) is used from a local installation at
build time and is not part of this repository. Container images that bundle
`libnvinfer_lean` are subject to NVIDIA's TensorRT license.
