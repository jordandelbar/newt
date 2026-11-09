#include "shim.h"
#include "NvInferRuntimeBase.h"
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "newt/src/backend/tensorrt.rs.h"
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::fprintf(stderr, "tensorrt: %s\n", msg);
    }
} logger;

void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

cudaStream_t compute_stream() {
    static cudaStream_t s = [] {
        cudaStream_t s;
        check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        return s;
    }();
    return s;
}

int64_t volume(const nvinfer1::Dims& dims) {
    int64_t v = 1;
    for (int i = 0; i < dims.nbDims; i++)
        v *= dims.d[i];
    return v;
}
} // namespace

TrtEngine::~TrtEngine() {
    cudaFree(d_in);
    cudaFreeHost(h_in);
    for (auto& output : outputs) {
        cudaFree(output.device);
        cudaFreeHost(output.host);
    }
    if (stream)
        cudaStreamDestroy(stream);
    if (uploaded)
        cudaEventDestroy(uploaded);
    if (done)
        cudaEventDestroy(done);
}

std::unique_ptr<TrtEngine> load_engine(rust::Slice<const uint8_t> bytes) {
    auto e = std::make_unique<TrtEngine>();
    e->runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!e->runtime)
        throw std::runtime_error("cannot create runtime");
    e->engine.reset(e->runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!e->engine)
        throw std::runtime_error("cannot deserialize engine");
    e->context.reset(e->engine->createExecutionContext());
    if (!e->context)
        throw std::runtime_error("cannot create context");

    int32_t count = e->engine->getNbIOTensors();
    for (int32_t i = 0; i < count; i++) {
        const char* name = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            if (!e->input_name.empty())
                throw std::runtime_error("engine must have exactly one input");
            e->input_name = name;
        }
    }
    if (e->input_name.empty())
        throw std::runtime_error("engine has no input");
    const char* in = e->input_name.c_str();

    auto max_in = e->engine->getProfileShape(in, 0, nvinfer1::OptProfileSelector::kMAX);
    e->max_batch = max_in.d[0];
    check(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&e->uploaded, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&e->done, cudaEventDisableTiming | cudaEventBlockingSync));

    e->in_len = volume(max_in);
    size_t in_bytes = e->in_len * sizeof(float);
    check(cudaMalloc(&e->d_in, in_bytes));
    check(cudaMallocHost(&e->h_in, in_bytes));
    e->context->setTensorAddress(in, e->d_in);

    for (int32_t i = 0; i < count; i++) {
        const char* name = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT)
            continue;
        auto dims = e->engine->getTensorShape(name);
        dims.d[0] = e->max_batch;
        e->outputs.push_back(OutputBuffer{name});
        OutputBuffer& output = e->outputs.back();
        output.capacity = volume(dims);
        size_t out_bytes = output.capacity * sizeof(float);
        check(cudaMalloc(&output.device, out_bytes));
        check(cudaMallocHost(&output.host, out_bytes));
        e->context->setTensorAddress(name, output.device);
    }
    if (e->outputs.empty())
        throw std::runtime_error("engine has no output");
    return e;
}

rust::Slice<uint8_t> input_buffer(TrtEngine& e) {
    return {static_cast<uint8_t*>(e.h_in), e.in_len * sizeof(float)};
}

rust::Slice<const float> output_buffer(const TrtEngine& e, size_t index) {
    const OutputBuffer& output = e.outputs.at(index);
    return {static_cast<const float*>(output.host), output.capacity};
}

void infer(TrtEngine& e, int32_t batch) {
    if (batch < 1 || batch > e.max_batch)
        throw std::runtime_error("batch out of range");
    const char* in = e.input_name.c_str();
    auto dims = e.engine->getTensorShape(in);

    dims.d[0] = batch;
    if (!e.context->setInputShape(in, dims))
        throw std::runtime_error("bad input shape");

    size_t in_bytes = e.in_len / e.max_batch * batch * sizeof(float);
    cudaStream_t compute = compute_stream();

    check(cudaMemcpyAsync(e.d_in, e.h_in, in_bytes, cudaMemcpyHostToDevice, e.stream));
    check(cudaEventRecord(e.uploaded, e.stream));
    check(cudaStreamWaitEvent(compute, e.uploaded, 0));
    if (!e.context->enqueueV3(compute))
        throw std::runtime_error("enqueue failed");
    for (const auto& output : e.outputs) {
        size_t out_bytes = output.capacity / e.max_batch * batch * sizeof(float);
        check(cudaMemcpyAsync(output.host, output.device, out_bytes, cudaMemcpyDeviceToHost,
                              compute));
    }
    check(cudaEventRecord(e.done, compute));
    check(cudaEventSynchronize(e.done));
}

int32_t io_tensor_count(const TrtEngine& e) { return e.engine->getNbIOTensors(); }

TensorDesc tensor_desc(const TrtEngine& e, int32_t index) {
    const char* name = e.engine->getIOTensorName(index);
    if (e.engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT)
        throw std::runtime_error(std::string(name) +
                                 ": only float32 inputs and outputs are supported");

    TensorDesc d;
    d.name = rust::String(name);
    d.is_input = e.engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
    auto dims = e.engine->getTensorShape(name);
    for (int i = 0; i < dims.nbDims; i++)
        d.shape.push_back(dims.d[i]);
    return d;
}

rust::String compute_capability() {
    int major = 0, minor = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
    return rust::String(std::to_string(major) + "." + std::to_string(minor));
}
