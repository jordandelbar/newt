#pragma once
#include "rust/cxx.h"
#include <NvInferRuntime.h>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

struct OutputBuffer {
    std::string name;
    void* device = nullptr;
    void* host = nullptr;
    size_t capacity = 0;
};

class TrtEngine {
  public:
    ~TrtEngine();
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    cudaEvent_t uploaded = nullptr;
    cudaEvent_t done = nullptr;
    std::string input_name;
    void* d_in = nullptr;
    void* h_in = nullptr;
    std::vector<OutputBuffer> outputs;
    int32_t max_batch = 0;
    size_t in_len = 0;
};

std::unique_ptr<TrtEngine> load_engine(rust::Slice<const uint8_t> bytes);
rust::Slice<uint8_t> input_buffer(TrtEngine& e);
rust::Slice<const float> output_buffer(const TrtEngine& e, size_t index);
int32_t io_tensor_count(const TrtEngine& e);
void infer(TrtEngine& e, int32_t batch);

struct TensorDesc;

TensorDesc tensor_desc(const TrtEngine& e, int32_t index);

rust::String compute_capability();
