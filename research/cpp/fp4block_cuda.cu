#include "basalt/kernels/cpu/fp4ecr_cpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;
constexpr int kLanes = 32;
#ifndef FP4_ROW_BLOCK
#define FP4_ROW_BLOCK 32
#endif
#ifndef FP4_BLOCK_THREADS
#define FP4_BLOCK_THREADS 1024
#endif
constexpr int kRowBlock = FP4_ROW_BLOCK;
constexpr int kBlockRecord = 12 + 2 * kLanes;

__device__ uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
__device__ uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32; }

struct Role {
    const uint8_t* data;
    uint32_t rows, cols;
    size_t block_table, scale_start, code_start;
    uint64_t scale_bytes, code_bytes;
};

__device__ Role role(const uint8_t* data) {
    Role r{};
    r.data = data;
    r.rows = u32(data + 8);
    r.cols = u32(data + 12);
    const uint32_t contexts = u32(data + 16);
    r.scale_bytes = u64(data + 24);
    r.code_bytes = u64(data + 32);
    r.block_table = 40 + 512 + 514 + 1024 + 100 * size_t(contexts);
    r.scale_start = r.block_table + kBlockRecord * (r.rows / kRowBlock);
    r.code_start = r.scale_start + r.scale_bytes;
    return r;
}

__device__ const uint8_t* record(const Role& r, uint8_t scale) {
    return r.data + u32(r.data + 40 + 512 + 514 + 4 * scale);
}

struct Rans {
    const uint8_t* data;
    size_t size, position = 4;
    uint32_t state;
    __device__ Rans(const uint8_t* p, size_t n) : data(p), size(n), state(n >= 4 ? u32(p) : 0) {}
    __device__ void renormalize() {
        while (position < size && state < kInitial) state = state << 8 | data[position++];
    }
    __device__ bool finish() const { return position == size && state == kInitial; }
};

__device__ void init_tables(const Role& r, uint16_t* tables) {
    uint16_t* scale_map = tables + (u32(r.data + 16) + 1) * kTotal;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) scale_map[i] = 0xffff;
    for (int symbol = threadIdx.x; symbol < 256; symbol += blockDim.x) {
        const uint16_t first = u16(r.data + 40 + 512 + 2 * symbol);
        const uint16_t last = u16(r.data + 40 + 512 + 2 * (symbol + 1));
        for (uint32_t j = first; j < last; ++j) tables[j] = uint16_t(symbol);
    }
    const uint32_t contexts = u32(r.data + 16);
    for (uint32_t c = 0; c < contexts; ++c) {
        const uint8_t* rec = r.data + 2090 + 100 * c;
        if (threadIdx.x == 0) scale_map[rec[0]] = uint16_t(c);
        for (int symbol = threadIdx.x; symbol < 16; symbol += blockDim.x) {
            const uint16_t first = u16(rec + 34 + 2 * symbol);
            const uint16_t last = u16(rec + 34 + 2 * (symbol + 1));
            for (uint32_t j = first; j < last; ++j) tables[(c + 1) * kTotal + j] = uint16_t(symbol);
        }
    }
    __syncthreads();
}

__device__ void decode_role(const Role& r, int block, const float* x0, const float* x1,
                            float* out0, float* out1, uint16_t* tables, int* error) {
    const int lane = threadIdx.x & 31;
    const size_t entry = r.block_table + kBlockRecord * size_t(block);
    const uint32_t scale_offset = u32(r.data + entry);
    const uint32_t code_offset = u32(r.data + entry + 4);
    const uint32_t scale_size = u32(r.data + entry + 8);
    Rans scales(r.data + r.scale_start + scale_offset, scale_size);
    uint32_t offset = code_offset;
    for (int i = 0; i < lane; ++i) offset += u16(r.data + entry + 12 + 2 * i);
    const uint32_t code_size = u16(r.data + entry + 12 + 2 * lane);
    Rans codes(r.data + r.code_start + offset, code_size);
    bool ok = scale_offset <= r.scale_bytes && scale_size <= r.scale_bytes - scale_offset &&
              offset <= r.code_bytes && code_size <= r.code_bytes - offset;
    const uint32_t blocks = r.cols / kLanes;
    for (int row = 0; row < kRowBlock; ++row) {
        float sum0 = 0.f, sum1 = 0.f;
        for (uint32_t b = 0; b < blocks; ++b) {
            int scale = 0;
            if (lane == 0) {
                const uint32_t slot = scales.state & (kTotal - 1);
                const uint16_t symbol = tables[slot];
                scale = symbol;
                const uint16_t freq = u16(r.data + 40 + 2 * symbol);
                const uint16_t cumulative = u16(r.data + 40 + 512 + 2 * symbol);
                scales.state = freq * (scales.state >> 12) + slot - cumulative;
                scales.renormalize();
            }
            scale = __shfl_sync(0xffffffffu, scale, 0);
            const uint8_t* rec = record(r, uint8_t(scale));
            const uint32_t context = tables[(u32(r.data + 16) + 1) * kTotal + scale];
            const uint32_t slot = codes.state & (kTotal - 1);
            const uint16_t symbol = tables[(context + 1) * kTotal + slot];
            const uint16_t freq = u16(rec + 2 + 2 * symbol);
            const uint16_t cumulative = u16(rec + 34 + 2 * symbol);
            const float centroid = __half2float(__ushort_as_half(u16(rec + 68 + 2 * symbol)));
            const float weight = centroid * ldexpf(1.0f, scale - 127);
            sum0 += weight * x0[b * kLanes + lane];
            sum1 += weight * x1[b * kLanes + lane];
            codes.state = freq * (codes.state >> 12) + slot - cumulative;
            codes.renormalize();
        }
        for (int delta = 16; delta; delta >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, delta);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, delta);
        }
        if (lane == 0) {
            out0[row] = sum0;
            out1[row] = sum1;
        }
    }
    if (lane == 0) ok = ok && scales.finish();
    ok = ok && codes.finish();
    if (!ok && lane == 0) atomicExch(error, 1);
}

__global__ void gu_kernel(const uint8_t* blob, const float* x0, const float* x1,
                          float* up0, float* up1, float* ff0, float* ff1, int* error) {
    extern __shared__ uint16_t tables[];
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const Role gate = role(blob + u32(blob + 8));
    const Role up = role(blob + u32(blob + 12));
    init_tables(gate, tables);
    decode_role(gate, warp, x0, x1, ff0 + warp * kRowBlock, ff1 + warp * kRowBlock, tables, error);
    __syncthreads();
    init_tables(up, tables);
    decode_role(up, warp, x0, x1, up0 + warp * kRowBlock, up1 + warp * kRowBlock, tables, error);
    if ((threadIdx.x & 31) == 0) {
        for (int row = 0; row < kRowBlock; ++row) {
            const int index = warp * kRowBlock + row;
            float g0 = ff0[index], u0 = up0[index], g1 = ff1[index], u1 = up1[index];
            g0 = fminf(g0, 10.f);
            u0 = fmaxf(fminf(u0, 10.f), -10.f);
            g1 = fminf(g1, 10.f);
            u1 = fmaxf(fminf(u1, 10.f), -10.f);
            ff0[index] = g0 / (1.f + expf(-g0)) * u0;
            ff1[index] = g1 / (1.f + expf(-g1)) * u1;
        }
    }
}

__global__ void down_kernel(const uint8_t* blob, const float* ff0, const float* ff1,
                            float* out0, float* out1, int* error) {
    extern __shared__ uint16_t tables[];
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const Role down = role(blob + u32(blob + 16));
    init_tables(down, tables);
    decode_role(down, warp, ff0, ff1, out0 + warp * kRowBlock, out1 + warp * kRowBlock, tables, error);
}

void ck(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template <typename T>
T* device_copy(const std::vector<T>& values) {
    T* out = nullptr;
    ck(cudaMalloc(&out, values.size() * sizeof(T)), "device allocation");
    ck(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "host-to-device copy");
    return out;
}

std::vector<uint8_t> read_bytes(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open expert");
    const auto end = in.tellg();
    if (end < 0) throw std::runtime_error("cannot size expert");
    std::vector<uint8_t> data(static_cast<size_t>(end));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (!in) throw std::runtime_error("cannot read expert");
    return data;
}

double relative_rms(const std::vector<float>& got, const std::vector<float>& want) {
    double error = 0.0, energy = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        error += double(got[i] - want[i]) * (got[i] - want[i]);
        energy += double(want[i]) * want[i];
    }
    return std::sqrt(error / energy);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "usage: fp4block_cuda ORIGINAL_FP4ECX BLOCK_FP4ECB REPETITIONS\n";
            return 2;
        }
        const auto original = read_bytes(argv[1]);
        const auto block = read_bytes(argv[2]);
        const int repetitions = std::stoi(argv[3]);
        if (repetitions <= 0) throw std::runtime_error("repetitions must be positive");
        std::vector<float> x0(5120), x1(5120);
        for (int i = 0; i < 5120; ++i) {
            x0[i] = (int(i % 17) - 8) * 0.03125f;
            x1[i] = (int((i + 3) % 17) - 8) * 0.03125f;
        }
        basalt::kernels::cpu::NativeFmt f{};
        f.n_embd = 5120;
        f.n_ff = 2304;
        f.bytes = original.size();
        f.swiglu_limit = 10.f;
        std::vector<float> want_ff0(2304), want_ff1(2304), want_out0(5120), want_out1(5120);
        const float* act[] = {x0.data(), x1.data()};
        float* ff[] = {want_ff0.data(), want_ff1.data()};
        float* out[] = {want_out0.data(), want_out1.data()};
        basalt::kernels::cpu::fp4ecr_gu_rows(f, original.data(), act, 2, ff, 0, 2304);
        basalt::kernels::cpu::fp4ecr_down_rows(f, original.data(), (const float* const*) ff, 2, out, 0, 5120);
        uint32_t max_contexts = 0;
        for (int i = 0; i < 3; ++i) {
            uint32_t offset, contexts;
            std::memcpy(&offset, block.data() + 8 + 4 * i, sizeof(offset));
            std::memcpy(&contexts, block.data() + offset + 16, sizeof(contexts));
            max_contexts = std::max(max_contexts, contexts);
        }
        const size_t shared_bytes = (size_t(max_contexts + 1) * kTotal + 256) * sizeof(uint16_t);
        std::cout << "row_block=" << kRowBlock << " threads=" << FP4_BLOCK_THREADS
                  << " max_contexts=" << max_contexts << " shared_bytes=" << shared_bytes << '\n';
        auto d_blob = device_copy(block);
        auto d_x0 = device_copy(x0);
        auto d_x1 = device_copy(x1);
        float *d_up0, *d_up1, *d_ff0, *d_ff1, *d_out0, *d_out1;
        for (auto p : {&d_up0, &d_up1, &d_ff0, &d_ff1}) ck(cudaMalloc(p, 2304 * sizeof(float)), "intermediate allocation");
        for (auto p : {&d_out0, &d_out1}) ck(cudaMalloc(p, 5120 * sizeof(float)), "output allocation");
        int* d_error;
        ck(cudaMalloc(&d_error, sizeof(int)), "error allocation");
        ck(cudaFuncSetAttribute(gu_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "gate/up shared memory");
        ck(cudaFuncSetAttribute(down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes), "down shared memory");
        auto run = [&] {
            gu_kernel<<<2304 / (kRowBlock * (FP4_BLOCK_THREADS / 32)), FP4_BLOCK_THREADS, shared_bytes>>>(
                d_blob, d_x0, d_x1, d_up0, d_up1, d_ff0, d_ff1, d_error);
            down_kernel<<<5120 / (kRowBlock * (FP4_BLOCK_THREADS / 32)), FP4_BLOCK_THREADS, shared_bytes>>>(
                d_blob, d_ff0, d_ff1, d_out0, d_out1, d_error);
        };
        ck(cudaMemset(d_error, 0, sizeof(int)), "error initialization");
        run();
        ck(cudaGetLastError(), "block kernel launch");
        ck(cudaDeviceSynchronize(), "block decode");
        int error = 0;
        ck(cudaMemcpy(&error, d_error, sizeof(int), cudaMemcpyDeviceToHost), "error copy");
        if (error) throw std::runtime_error("block stream validation failed");
        std::vector<float> got_ff0(2304), got_ff1(2304), got_out0(5120), got_out1(5120);
        ck(cudaMemcpy(got_ff0.data(), d_ff0, got_ff0.size() * sizeof(float), cudaMemcpyDeviceToHost), "gate/up copy");
        ck(cudaMemcpy(got_ff1.data(), d_ff1, got_ff1.size() * sizeof(float), cudaMemcpyDeviceToHost), "gate/up copy");
        ck(cudaMemcpy(got_out0.data(), d_out0, got_out0.size() * sizeof(float), cudaMemcpyDeviceToHost), "down copy");
        ck(cudaMemcpy(got_out1.data(), d_out1, got_out1.size() * sizeof(float), cudaMemcpyDeviceToHost), "down copy");
        std::vector<float> got_ff = got_ff0, want_ff = want_ff0, got_out = got_out0, want_out = want_out0;
        got_ff.insert(got_ff.end(), got_ff1.begin(), got_ff1.end());
        want_ff.insert(want_ff.end(), want_ff1.begin(), want_ff1.end());
        got_out.insert(got_out.end(), got_out1.begin(), got_out1.end());
        want_out.insert(want_out.end(), want_out1.begin(), want_out1.end());
        const double ff_rms = relative_rms(got_ff, want_ff), out_rms = relative_rms(got_out, want_out);
        std::cout << "gate_up_relative_rms=" << ff_rms << " down_relative_rms=" << out_rms << '\n';
        if (ff_rms > 1e-5 || out_rms > 1e-5) throw std::runtime_error("block GPU parity failed");
        cudaEvent_t begin, end;
        ck(cudaEventCreate(&begin), "event creation");
        ck(cudaEventCreate(&end), "event creation");
        for (int i = 0; i < 3; ++i) run();
        ck(cudaEventRecord(begin), "timing begin");
        for (int i = 0; i < repetitions; ++i) run();
        ck(cudaEventRecord(end), "timing end");
        ck(cudaEventSynchronize(end), "timing synchronization");
        float milliseconds = 0.f;
        ck(cudaEventElapsedTime(&milliseconds, begin, end), "event timing");
        std::cout << "block_gpu_ms=" << milliseconds / repetitions << " repetitions=" << repetitions << '\n';
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        cudaFree(d_blob);
        cudaFree(d_x0);
        cudaFree(d_x1);
        cudaFree(d_up0);
        cudaFree(d_up1);
        cudaFree(d_ff0);
        cudaFree(d_ff1);
        cudaFree(d_out0);
        cudaFree(d_out1);
        cudaFree(d_error);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4block_cuda: " << e.what() << '\n';
        return 1;
    }
}
