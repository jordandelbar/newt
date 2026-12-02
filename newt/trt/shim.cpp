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

int64_t volume(const nvinfer1::Dims& dims) {
    int64_t v = 1;
    for (int i = 0; i < dims.nbDims; i++)
        v *= dims.d[i];
    return v;
}

const char* datatype_name(nvinfer1::DataType type) {
    switch (type) {
    case nvinfer1::DataType::kFLOAT: return "FP32";
    case nvinfer1::DataType::kHALF: return "FP16";
    case nvinfer1::DataType::kBF16: return "BF16";
    case nvinfer1::DataType::kINT64: return "INT64";
    case nvinfer1::DataType::kINT32: return "INT32";
    case nvinfer1::DataType::kINT8: return "INT8";
    case nvinfer1::DataType::kUINT8: return "UINT8";
    case nvinfer1::DataType::kBOOL: return "BOOL";
    default: throw std::runtime_error("unsupported datatype");
    }
}

size_t element_size(nvinfer1::DataType type) {
    switch (type) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kINT64: return 8;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16: return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL: return 1;
    default: throw std::runtime_error("unsupported datatype");
    }
}
} // namespace

TrtEngine::~TrtEngine() {
    for (auto& slot : slots)
        if (slot.done)
            cudaEventSynchronize(slot.done);
    for (auto& slot : slots) {
        for (void* device : slot.d_in)
            cudaFree(device);
        for (void* host : slot.h_in)
            cudaFreeHost(host);
        for (void* host : slot.h_out)
            cudaFreeHost(host);
        if (slot.uploaded)
            cudaEventDestroy(slot.uploaded);
        if (slot.done)
            cudaEventDestroy(slot.done);
    }
    for (auto& output : outputs)
        cudaFree(output.device);
    if (stream)
        cudaStreamDestroy(stream);
    if (compute)
        cudaStreamDestroy(compute);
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
        if (e->engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kINPUT)
            continue;
        auto max = e->engine->getProfileShape(name, 0, nvinfer1::OptProfileSelector::kMAX);
        if (e->inputs.empty())
            e->max_batch = max.d[0];
        else if (max.d[0] != e->max_batch)
            throw std::runtime_error("inputs disagree on the maximum batch");
        e->inputs.push_back(
            InputBuffer{name, volume(max) * element_size(e->engine->getTensorDataType(name))});
    }
    if (e->inputs.empty())
        throw std::runtime_error("engine has no input");

    check(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&e->compute, cudaStreamNonBlocking));

    for (int32_t i = 0; i < count; i++) {
        const char* name = e->engine->getIOTensorName(i);
        if (e->engine->getTensorIOMode(name) != nvinfer1::TensorIOMode::kOUTPUT)
            continue;
        auto dims = e->engine->getTensorShape(name);
        dims.d[0] = e->max_batch;
        e->outputs.push_back(OutputBuffer{name});
        OutputBuffer& output = e->outputs.back();
        output.bytes = volume(dims) * element_size(e->engine->getTensorDataType(name));
        check(cudaMalloc(&output.device, output.bytes));
        e->context->setTensorAddress(name, output.device);
    }
    if (e->outputs.empty())
        throw std::runtime_error("engine has no output");

    for (auto& slot : e->slots) {
        for (const auto& input : e->inputs) {
            void* device = nullptr;
            check(cudaMalloc(&device, input.bytes));
            slot.d_in.push_back(device);
            void* host = nullptr;
            check(cudaMallocHost(&host, input.bytes));
            slot.h_in.push_back(host);
        }
        for (const auto& output : e->outputs) {
            void* host = nullptr;
            check(cudaMallocHost(&host, output.bytes));
            slot.h_out.push_back(host);
        }
        check(cudaEventCreateWithFlags(&slot.uploaded, cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming | cudaEventBlockingSync));
    }
    return e;
}

rust::Slice<uint8_t> input_buffer(TrtEngine& e, uint32_t slot, size_t index) {
    return {static_cast<uint8_t*>(e.slots[slot].h_in.at(index)), e.inputs.at(index).bytes};
}

rust::Slice<const uint8_t> output_buffer(const TrtEngine& e, uint32_t slot, size_t index) {
    return {static_cast<const uint8_t*>(e.slots[slot].h_out.at(index)), e.outputs.at(index).bytes};
}

void enqueue(TrtEngine& e, uint32_t slot, int32_t batch) {
    if (batch < 1 || batch > e.max_batch)
        throw std::runtime_error("batch out of range");
    Slot& s = e.slots[slot];
    for (size_t i = 0; i < e.inputs.size(); i++) {
        const char* in = e.inputs[i].name.c_str();
        auto dims = e.engine->getTensorShape(in);
        dims.d[0] = batch;
        if (!e.context->setInputShape(in, dims))
            throw std::runtime_error("bad input shape");
        if (!e.context->setTensorAddress(in, s.d_in[i]))
            throw std::runtime_error("bad input address");
        size_t in_bytes = e.inputs[i].bytes / e.max_batch * batch;
        check(cudaMemcpyAsync(s.d_in[i], s.h_in[i], in_bytes, cudaMemcpyHostToDevice, e.stream));
    }
    cudaStream_t compute = e.compute;

    // One event for all inputs: compute starts once every upload has landed.
    check(cudaEventRecord(s.uploaded, e.stream));
    check(cudaStreamWaitEvent(compute, s.uploaded, 0));

    if (!e.context->enqueueV3(compute))
        throw std::runtime_error("enqueue failed");
    for (size_t i = 0; i < e.outputs.size(); i++) {
        size_t out_bytes = e.outputs[i].bytes / e.max_batch * batch;
        check(cudaMemcpyAsync(s.h_out[i], e.outputs[i].device, out_bytes, cudaMemcpyDeviceToHost,
                              compute));
    }
    check(cudaEventRecord(s.done, compute));
}

bool is_done(const TrtEngine& e, uint32_t slot) {
    return cudaEventQuery(e.slots[slot].done) == cudaSuccess;
}

void wait(const TrtEngine& e, uint32_t slot) { check(cudaEventSynchronize(e.slots[slot].done)); }

int32_t io_tensor_count(const TrtEngine& e) { return e.engine->getNbIOTensors(); }

TensorDesc tensor_desc(const TrtEngine& e, int32_t index) {
    const char* name = e.engine->getIOTensorName(index);
    TensorDesc d;
    d.name = rust::String(name);
    d.datatype = rust::String(datatype_name(e.engine->getTensorDataType(name)));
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
