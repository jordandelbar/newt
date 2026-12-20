#pragma once
#include "rust/cxx.h"
#include <NvInferRuntime.h>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

struct InputBuffer {
    std::string name;
    size_t bytes = 0;
};

struct OutputBuffer {
    std::string name;
    void* device = nullptr;
    size_t bytes = 0;
};

struct Slot {
    std::vector<void*> d_in;
    std::vector<void*> h_in;
    std::vector<void*> h_out;
    cudaEvent_t uploaded = nullptr;
    cudaEvent_t done = nullptr;
    std::vector<std::vector<int64_t>> out_dims;
};

class TrtEngine {
  public:
    ~TrtEngine();
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    cudaStream_t compute = nullptr;
    std::vector<InputBuffer> inputs;
    std::vector<OutputBuffer> outputs;
    Slot slots[2];
    int32_t max_batch = 0;
};

std::unique_ptr<TrtEngine> load_engine(rust::Slice<const uint8_t> bytes);
rust::Slice<uint8_t> input_buffer(TrtEngine& e, uint32_t slot, size_t index);
rust::Slice<const uint8_t> output_buffer(const TrtEngine& e, uint32_t slot, size_t index);
int32_t io_tensor_count(const TrtEngine& e);
void set_input_shape(TrtEngine& e, size_t index, rust::Slice<const int64_t> dims);
void enqueue(TrtEngine& e, uint32_t slot);
rust::Vec<int64_t> output_dims(const TrtEngine& e, uint32_t slot, size_t index);
int32_t max_batch(const TrtEngine& e);
bool is_done(const TrtEngine& e, uint32_t slot);
void wait(const TrtEngine& e, uint32_t slot);

struct TensorDesc;

TensorDesc tensor_desc(const TrtEngine& e, int32_t index);

rust::String compute_capability();
rust::String tensorrt_version();
