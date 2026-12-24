#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kHeader = 40;
constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;

struct Model {
    uint16_t scale_freq[256];
    uint16_t scale_cumulative[257];
    uint16_t code_freq[256][16];
    uint16_t code_cumulative[256][17];
    uint16_t codebooks[256][16];
    uint8_t symbol_counts[256];
    uint64_t scale_start;
    uint64_t code_start;
    uint64_t row_table;
    uint64_t scale_bytes;
    uint64_t code_bytes;
    uint32_t rows;
    uint32_t cols;
};

__host__ __device__ uint16_t u16(const uint8_t* p) {
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
}

__host__ __device__ uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

__host__ __device__ uint64_t u64(const uint8_t* p) {
    return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32;
}

void need(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    need(bool(in), "cannot open input");
    const auto end = in.tellg();
    need(end >= 0, "cannot size input");
    std::vector<uint8_t> data((size_t(end)));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    need(bool(in), "cannot read input");
    return data;
}

template <typename T>
void write_vector(const std::string& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output");
    out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
    if (!out) throw std::runtime_error("cannot write output");
}

Model parse(const std::vector<uint8_t>& data) {
    need(data.size() >= kHeader + 512, "truncated FP4ECR input");
    need(std::memcmp(data.data(), "FP4ECR2\0", 8) == 0, "CUDA decoder requires row-independent FP4ECR input");
    Model model{};
    model.rows = u32(data.data() + 8);
    model.cols = u32(data.data() + 12);
    const uint32_t contexts = u32(data.data() + 16);
    const uint32_t precision = u32(data.data() + 20);
    model.scale_bytes = u64(data.data() + 24);
    model.code_bytes = u64(data.data() + 32);
    need(model.rows && model.cols && model.cols <= 5120 && model.cols % 32 == 0, "invalid matrix geometry");
    need(precision == 12 && contexts >= 1 && contexts <= 256, "invalid entropy model");
    size_t position = kHeader;
    uint32_t sum = 0;
    for (size_t i = 0; i < 256; ++i) {
        model.scale_freq[i] = u16(data.data() + position);
        model.scale_cumulative[i] = uint16_t(sum);
        sum += model.scale_freq[i];
        position += 2;
    }
    model.scale_cumulative[256] = uint16_t(sum);
    need(sum == kTotal, "invalid scale frequencies");
    position += 514 + 1024;
    for (uint32_t c = 0; c < contexts; ++c) {
        need(position + 100 <= data.size(), "truncated quantizer table");
        const uint8_t scale = data[position];
        const uint8_t count = data[position + 1];
        need(count >= 1 && count <= 16 && model.symbol_counts[scale] == 0, "invalid or duplicate scale quantizer");
        model.symbol_counts[scale] = count;
        sum = 0;
        for (size_t i = 0; i < 16; ++i) {
            model.code_freq[scale][i] = u16(data.data() + position + 2 + 2 * i);
            model.code_cumulative[scale][i] = uint16_t(sum);
            sum += model.code_freq[scale][i];
        }
        model.code_cumulative[scale][16] = uint16_t(sum);
        need(sum == kTotal, "invalid code frequencies");
        for (size_t i = 0; i < count; ++i) model.codebooks[scale][i] = u16(data.data() + position + 68 + 2 * i);
        position += 100;
    }
    need(position <= data.size() && model.rows <= (data.size() - position) / 8, "truncated row table");
    model.row_table = position;
    position += 8 * size_t(model.rows);
    need(position <= data.size() && model.scale_bytes <= data.size() - position, "invalid scale stream bounds");
    model.scale_start = position;
    model.code_start = model.scale_start + model.scale_bytes;
    need(model.code_bytes == data.size() - model.code_start, "invalid code stream bounds");
    return model;
}

struct Rans {
    const uint8_t* data;
    uint64_t size;
    uint64_t position;
    uint32_t state;
    bool ok;

    __device__ Rans(const uint8_t* p, uint64_t n) : data(p), size(n), position(4), state(0), ok(n >= 4) {
        if (ok) state = u32(data);
    }

    __device__ void renormalize() {
        while (state < kInitial) {
            if (position >= size) {
                ok = false;
                return;
            }
            state = state << 8 | data[position++];
        }
    }

    __device__ void finish() {
        ok = ok && position == size && state == kInitial;
    }
};

__device__ uint16_t symbol_for(uint32_t slot, const uint16_t* cumulative, int count) {
    int lo = 0;
    int hi = count;
    while (lo < hi) {
        const int middle = (lo + hi) >> 1;
        if (cumulative[middle + 1] <= slot) lo = middle + 1;
        else hi = middle;
    }
    return uint16_t(lo);
}

template <bool Dot>
__global__ void decode_rows(const Model model, const uint8_t* input, uint8_t* symbols, float* weights,
                            const float* activation, float* dots, int* error) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= model.rows) return;
    const size_t entry = model.row_table + 8 * size_t(row);
    const uint32_t scale_offset = u32(input + entry);
    const uint32_t code_offset = u32(input + entry + 4);
    const uint32_t next_scale = row + 1 < model.rows ? u32(input + entry + 8) : uint32_t(model.scale_bytes);
    const uint32_t next_code = row + 1 < model.rows ? u32(input + entry + 12) : uint32_t(model.code_bytes);
    if (scale_offset > next_scale || next_scale > model.scale_bytes || code_offset > next_code || next_code > model.code_bytes) {
        atomicExch(error, 1);
        return;
    }
    uint8_t scales[160];
    Rans scale_stream(input + model.scale_start + scale_offset, next_scale - scale_offset);
    const uint32_t block_count = model.cols / 32;
    for (uint32_t i = 0; i < block_count; ++i) {
        const uint32_t slot = scale_stream.state & (kTotal - 1);
        const uint16_t symbol = symbol_for(slot, model.scale_cumulative, 256);
        if (symbol >= 256) {
            atomicExch(error, 1);
            return;
        }
        scales[i] = uint8_t(symbol);
        scale_stream.state = model.scale_freq[symbol] * (scale_stream.state >> 12) + slot - model.scale_cumulative[symbol];
        scale_stream.renormalize();
        if (!scale_stream.ok) {
            atomicExch(error, 1);
            return;
        }
    }
    scale_stream.finish();
    Rans code_stream(input + model.code_start + code_offset, next_code - code_offset);
    const size_t output = size_t(row) * model.cols;
    float sum = 0.0f;
    for (uint32_t i = 0; i < model.cols; ++i) {
        const uint8_t scale = scales[i / 32];
        const uint32_t slot = code_stream.state & (kTotal - 1);
        const uint16_t symbol = symbol_for(slot, model.code_cumulative[scale], 16);
        if (symbol >= model.symbol_counts[scale]) {
            atomicExch(error, 1);
            return;
        }
        const float centroid = __half2float(__ushort_as_half(model.codebooks[scale][symbol]));
        const float block_scale = ldexpf(1.0f, int(scale) - 127);
        const float weight = centroid * block_scale;
        if constexpr (Dot) {
            sum += weight * activation[i];
        } else {
            symbols[output + i] = uint8_t(symbol);
            weights[output + i] = weight;
        }
        code_stream.state = model.code_freq[scale][symbol] * (code_stream.state >> 12) + slot - model.code_cumulative[scale][symbol];
        code_stream.renormalize();
        if (!code_stream.ok) {
            atomicExch(error, 1);
            return;
        }
    }
    code_stream.finish();
    if constexpr (Dot) dots[row] = sum;
    if (!scale_stream.ok || !code_stream.ok) atomicExch(error, 1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: fp4ecs_cuda INPUT [--role gate|up|down] [--dot [--dot-out PATH]] [--symbols-out PATH] [--weights-out PATH] [--benchmark N]\n";
        return 2;
    }
    try {
        std::string symbols_out;
        std::string weights_out;
        std::string dots_out;
        std::string role = "gate";
        bool dot = false;
        int benchmark = 1;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--symbols-out" && i + 1 < argc) symbols_out = argv[++i];
            else if (arg == "--weights-out" && i + 1 < argc) weights_out = argv[++i];
            else if (arg == "--role" && i + 1 < argc) role = argv[++i];
            else if (arg == "--dot") dot = true;
            else if (arg == "--dot-out" && i + 1 < argc) dots_out = argv[++i];
            else if (arg == "--benchmark" && i + 1 < argc) benchmark = std::stoi(argv[++i]);
            else throw std::runtime_error("unknown or incomplete option: " + arg);
        }
        if (benchmark <= 0) throw std::runtime_error("benchmark count must be positive");
        if (dot && (!symbols_out.empty() || !weights_out.empty())) throw std::runtime_error("dot mode has no matrix output");
        auto input = read_file(argv[1]);
        if (input.size() >= 24 && std::memcmp(input.data(), "FP4ECX1\0", 8) == 0) {
            const uint32_t offsets[3] = {u32(input.data() + 8), u32(input.data() + 12), u32(input.data() + 16)};
            const uint32_t total = u32(input.data() + 20);
            const int role_index = role == "gate" ? 0 : role == "up" ? 1 : role == "down" ? 2 : -1;
            need(role_index >= 0 && total == input.size(), "invalid role or expert container");
            const uint32_t start = offsets[role_index];
            const uint32_t end = role_index == 2 ? total : offsets[role_index + 1];
            need(start < end && end <= total, "invalid expert role bounds");
            input = std::vector<uint8_t>(input.begin() + start, input.begin() + end);
        }
        const Model model = parse(input);
        uint8_t* device_input = nullptr;
        uint8_t* device_symbols = nullptr;
        float* device_weights = nullptr;
        float* device_activation = nullptr;
        float* device_dots = nullptr;
        int* device_error = nullptr;
        const size_t weight_count = size_t(model.rows) * model.cols;
        cuda_check(cudaMalloc(&device_input, input.size()), "allocate input");
        if (dot) {
            std::vector<float> activation(model.cols);
            for (uint32_t i = 0; i < model.cols; ++i) activation[i] = (int(i % 17) - 8) * 0.03125f;
            cuda_check(cudaMalloc(&device_activation, activation.size() * sizeof(float)), "allocate activation");
            cuda_check(cudaMalloc(&device_dots, model.rows * sizeof(float)), "allocate dot rows");
            cuda_check(cudaMemcpy(device_activation, activation.data(), activation.size() * sizeof(float), cudaMemcpyHostToDevice),
                       "copy activation");
        } else {
            cuda_check(cudaMalloc(&device_symbols, weight_count), "allocate symbols");
            cuda_check(cudaMalloc(&device_weights, weight_count * sizeof(float)), "allocate weights");
        }
        cuda_check(cudaMalloc(&device_error, sizeof(int)), "allocate error");
        cuda_check(cudaMemcpy(device_input, input.data(), input.size(), cudaMemcpyHostToDevice), "copy input");
        float checksum = 0.0f;
        cudaEvent_t start, stop;
        cuda_check(cudaEventCreate(&start), "create start event");
        cuda_check(cudaEventCreate(&stop), "create stop event");
        cuda_check(cudaEventRecord(start), "record start");
        for (int i = 0; i < benchmark; ++i) {
            cuda_check(cudaMemset(device_error, 0, sizeof(int)), "clear error");
            if (dot) {
                decode_rows<true><<<(model.rows + 127) / 128, 128>>>(
                    model, device_input, nullptr, nullptr, device_activation, device_dots, device_error);
            } else {
                decode_rows<false><<<(model.rows + 127) / 128, 128>>>(
                    model, device_input, device_symbols, device_weights, nullptr, nullptr, device_error);
            }
            cuda_check(cudaGetLastError(), "launch decoder");
            int error = 0;
            cuda_check(cudaMemcpy(&error, device_error, sizeof(int), cudaMemcpyDeviceToHost), "read decoder status");
            if (error) throw std::runtime_error("GPU stream validation failed");
            float value = 0.0f;
            if (dot) {
                cuda_check(cudaMemcpy(&value, device_dots + (i * 997) % model.rows, sizeof(float), cudaMemcpyDeviceToHost),
                           "read dot checksum");
            } else {
                cuda_check(cudaMemcpy(&value, device_weights + (i * 997) % weight_count, sizeof(float), cudaMemcpyDeviceToHost),
                           "read checksum");
            }
            checksum += value;
        }
        cuda_check(cudaEventRecord(stop), "record stop");
        cuda_check(cudaEventSynchronize(stop), "synchronize stop");
        float milliseconds = 0.0f;
        cuda_check(cudaEventElapsedTime(&milliseconds, start, stop), "measure decoder");
        if (!symbols_out.empty()) {
            std::vector<uint8_t> symbols(weight_count);
            cuda_check(cudaMemcpy(symbols.data(), device_symbols, symbols.size(), cudaMemcpyDeviceToHost), "copy symbols");
            write_vector(symbols_out, symbols);
        }
        if (!weights_out.empty()) {
            std::vector<float> weights(weight_count);
            cuda_check(cudaMemcpy(weights.data(), device_weights, weights.size() * sizeof(float), cudaMemcpyDeviceToHost),
                       "copy weights");
            write_vector(weights_out, weights);
        }
        if (!dots_out.empty()) {
            if (!dot) throw std::runtime_error("--dot-out requires --dot");
            std::vector<float> dots(model.rows);
            cuda_check(cudaMemcpy(dots.data(), device_dots, dots.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy dots");
            write_vector(dots_out, dots);
        }
        const double seconds = milliseconds / 1000.0;
        std::cout << std::setprecision(10)
                  << "{\"rows\":" << model.rows
                  << ",\"cols\":" << model.cols
                  << ",\"mode\":\"" << (dot ? "dot" : "weights") << "\""
                  << ",\"role\":\"" << role << "\""
                  << ",\"compressed_bytes\":" << input.size()
                  << ",\"actual_bpw\":" << 8.0 * input.size() / weight_count
                  << ",\"decode_ms_per_call\":" << milliseconds / benchmark
                  << ",\"compressed_mib_per_second\":" << input.size() * benchmark / seconds / 1048576.0
                  << ",\"decoded_gweights_per_second\":" << weight_count * benchmark / seconds / 1e9
                  << ",\"checksum\":" << checksum << "}\n";
        cudaFree(device_input);
        cudaFree(device_symbols);
        cudaFree(device_weights);
        cudaFree(device_activation);
        cudaFree(device_dots);
        cudaFree(device_error);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4ecs_cuda: " << e.what() << '\n';
        return 1;
    }
}
