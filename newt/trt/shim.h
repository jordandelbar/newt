#pragma once
#include <cstdint>
#include <memory>
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include "rust/cxx.h"

class TrtEngine {
    public:
        ~TrtEngine();
        std::unique_ptr<nvinfer1::IRuntime> runtime;
        std::unique_ptr<nvinfer1::ICudaEngine> engine;
        std::unique_ptr<nvinfer1::IExecutionContext> context;
        cudaStream_t stream = nullptr;
        cudaEvent_t uploaded = nullptr;
        cudaEvent_t done = nullptr;
        void* d_in = nullptr;
        void* d_out = nullptr;
        int32_t max_batch = 0;
        void* h_in = nullptr;
        void* h_out = nullptr;
        size_t in_len = 0;
        size_t out_len = 0;
};

std::unique_ptr<TrtEngine> load_engine(rust::Slice<const uint8_t> bytes);
rust::Slice<float> input_buffer(TrtEngine& e);
rust::Slice<const float> output_buffer(const TrtEngine& e);
void infer(TrtEngine& e, int32_t batch);

struct TensorDesc;

TensorDesc tensor_desc(const TrtEngine& e, int32_t index);

rust::String compute_capability();
