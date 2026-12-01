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
        cudaFree(slot.d_in);
        cudaFreeHost(slot.h_in);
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
    check(cudaStreamCreateWithFlags(&e->compute, cudaStreamNonBlocking));
    e->in_bytes = volume(max_in) * element_size(e->engine->getTensorDataType(in));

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
        check(cudaMalloc(&slot.d_in, e->in_bytes));
        check(cudaMallocHost(&slot.h_in, e->in_bytes));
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

rust::Slice<uint8_t> input_buffer(TrtEngine& e, uint32_t slot) {
    return {static_cast<uint8_t*>(e.slots[slot].h_in), e.in_bytes};
}

rust::Slice<const uint8_t> output_buffer(const TrtEngine& e, uint32_t slot, size_t index) {
    return {static_cast<const uint8_t*>(e.slots[slot].h_out.at(index)), e.outputs.at(index).bytes};
}

void enqueue(TrtEngine& e, uint32_t slot, int32_t batch) {
    if (batch < 1 || batch > e.max_batch)
        throw std::runtime_error("batch out of range");
    Slot& s = e.slots[slot];
    const char* in = e.input_name.c_str();
    auto dims = e.engine->getTensorShape(in);
    dims.d[0] = batch;

    if (!e.context->setInputShape(in, dims))
        throw std::runtime_error("bad input shape");
    if (!e.context->setTensorAddress(in, s.d_in))
        throw std::runtime_error("bad input address");

    size_t in_bytes = e.in_bytes / e.max_batch * batch;
    cudaStream_t compute = e.compute;

    check(cudaMemcpyAsync(s.d_in, s.h_in, in_bytes, cudaMemcpyHostToDevice, e.stream));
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
