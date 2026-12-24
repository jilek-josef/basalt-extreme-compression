#include "basalt/kernels/fp4ecr_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::vector<uint8_t> bytes(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open input");
    const auto end = in.tellg();
    if (end < 0) throw std::runtime_error("cannot size input");
    std::vector<uint8_t> out((size_t(end)));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size()));
    if (!in) throw std::runtime_error("cannot read input");
    return out;
}

std::vector<float> floats(const char* path, size_t count) {
    const auto raw = bytes(path);
    if (raw.size() != count * sizeof(float)) throw std::runtime_error("reference size mismatch");
    std::vector<float> out(count);
    std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

template <typename T>
T* device_copy(const std::vector<T>& values) {
    T* out = nullptr;
    ck(cudaMalloc(&out, values.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return out;
}

float host_half(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(*reinterpret_cast<__half*>(&raw));
}

void compare(const std::vector<float>& got, const std::vector<float>& want, const char* name) {
    double error = 0.0, energy = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        error += double(got[i] - want[i]) * (got[i] - want[i]);
        energy += double(want[i]) * want[i];
    }
    const double rms = std::sqrt(error / energy);
    std::cout << name << " relative_rms=" << rms << '\n';
    if (rms > 1e-5) throw std::runtime_error(std::string(name) + " parity failed");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        using namespace basalt::kernels;
        if (!fp4ecr_expert_supported(216, 216, 5120, 2304)) throw std::runtime_error("format support failed");
        bool warp = false;
        int nt = 2, groups = 1;
        while (argc > 1) {
            const std::string option = argv[1];
            if (option == "--warp") { warp = true; --argc; ++argv; }
            else if (option == "--tokens" && argc > 2) { nt = std::atoi(argv[2]); argc -= 2; argv += 2; }
            else if (option == "--groups" && argc > 2) { groups = std::atoi(argv[2]); argc -= 2; argv += 2; }
            else break;
        }
        if (nt < 1 || nt > 8 || groups < 1 || groups > 8) {
            std::cerr << "tokens must be 1..8 and groups 1..8\n";
            return 2;
        }
        if (argc == 1) {
            std::cout << "fp4ecr GPU format: ok (real-expert parity takes BLOB [FF OUT])\n";
            return 0;
        }
        if (argc != 2 && argc != 4) {
            std::cerr << "usage: fp4ecr_gpu_parity BLOB [FF_REFERENCE OUT_REFERENCE]\n";
            return 2;
        }
        const auto blob = bytes(argv[1]);
        auto grouped = warp ? fp4ecr_expert_grouped_warp : fp4ecr_expert_grouped;
        std::vector<float> x(nt * 5120);
        for (int t = 0; t < nt; ++t)
            for (int i = 0; i < 5120; ++i) x[t * 5120 + i] = (int((i + 3 * t) % 17) - 8) * 0.03125f;
        std::vector<unsigned long long> ptr(groups);
        std::vector<int32_t> start(groups + 1), ng{groups}, dst(groups * nt), tok(groups * nt);
        for (int g = 0; g < groups; ++g) {
            start[g] = g * nt;
            for (int t = 0; t < nt; ++t) {
                dst[g * nt + t] = g * nt + t;
                tok[g * nt + t] = t;
            }
        }
        start[groups] = groups * nt;
        auto d_blob = device_copy(blob);
        std::fill(ptr.begin(), ptr.end(), (unsigned long long) d_blob);
        auto d_ptr = device_copy(ptr);
        auto d_start = device_copy(start);
        auto d_ng = device_copy(ng);
        auto d_dst = device_copy(dst);
        auto d_tok = device_copy(tok);
        auto d_x = device_copy(x);
        const size_t scratch_bytes = fp4ecr_expert_scratch_bytes(groups * nt, 2304);
        void* scratch = nullptr;
        float* out = nullptr;
        ck(cudaMalloc(&scratch, scratch_bytes), "allocate scratch");
        ck(cudaMalloc(&out, groups * nt * 5120 * sizeof(float)), "allocate output");
        cudaEvent_t begin, end;
        ck(cudaEventCreate(&begin), "event");
        ck(cudaEventCreate(&end), "event");
        ck(cudaEventRecord(begin), "record");
        grouped(5120, 2304, d_ptr, d_start, d_ng, d_dst, d_tok, groups, groups * nt, d_x, scratch, out, nullptr, 10.0f);
        ck(cudaEventRecord(end), "record");
        ck(cudaEventSynchronize(end), "synchronize");
        float milliseconds = 0.0f;
        ck(cudaEventElapsedTime(&milliseconds, begin, end), "elapsed");
        int kernel_error = 0;
        ck(cudaMemcpy(&kernel_error, (const uint8_t*) scratch + groups * nt * 2304 * sizeof(float), sizeof(int), cudaMemcpyDeviceToHost), "copy kernel error");
        std::cout << "fp4ecr grouped GPU " << (warp ? "warp" : "scalar") << " groups=" << groups << " nt=" << nt << " ms=" << milliseconds << " error=" << kernel_error << '\n';
        if (argc >= 2) {
            std::vector<float> got_ff(groups * nt * 2304), got_out(groups * nt * 5120);
            ck(cudaMemcpy(got_ff.data(), scratch, got_ff.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy ff");
            ck(cudaMemcpy(got_out.data(), out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy out");
            cpu::NativeFmt fmt{};
            fmt.n_embd = 5120;
            fmt.n_ff = 2304;
            fmt.bytes = blob.size();
            fmt.swiglu_limit = 10.0f;
            std::vector<float> want_ff(got_ff.size()), want_out(got_out.size());
            std::vector<const float*> cpu_x(nt);
            std::vector<float*> cpu_ff(nt), cpu_out(nt);
            for (int t = 0; t < nt; ++t) cpu_x[t] = x.data() + t * 5120;
            for (int g = 0; g < groups; ++g) {
                for (int t = 0; t < nt; ++t) {
                    cpu_ff[t] = want_ff.data() + (g * nt + t) * 2304;
                    cpu_out[t] = want_out.data() + (g * nt + t) * 5120;
                }
                cpu::fp4ecr_gu_rows(fmt, blob.data(), cpu_x.data(), nt, cpu_ff.data(), 0, 2304);
                cpu::fp4ecr_down_rows(fmt, blob.data(), cpu_ff.data(), nt, cpu_out.data(), 0, 5120);
            }
            compare(got_ff, want_ff, "gate/up CPU");
            compare(got_out, want_out, "down CPU");
            if (argc == 4 && groups == 1) {
                const auto file_ff = floats(argv[2], got_ff.size());
                const auto file_out = floats(argv[3], got_out.size());
                compare(got_ff, file_ff, "gate/up GPU");
                compare(got_out, file_out, "down GPU");
            }

            if (groups == 1) {
            uint16_t *d_gu = nullptr, *d_dn = nullptr;
            std::vector<uint16_t> gu(2 * 2304 * 5120), dn(5120 * 2304);
            ck(cudaMalloc(&d_gu, gu.size() * sizeof(uint16_t)), "allocate dequant gate/up");
            ck(cudaMalloc(&d_dn, dn.size() * sizeof(uint16_t)), "allocate dequant down");
            fp4ecr_dequant_gu_f16(5120, 2304, d_blob, d_gu, nullptr);
            fp4ecr_dequant_down_f16(5120, 2304, d_blob, d_dn, nullptr);
            ck(cudaMemcpy(gu.data(), d_gu, gu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy dequant gate/up");
            ck(cudaMemcpy(dn.data(), d_dn, dn.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "copy dequant down");
            std::vector<float> deq_ff(nt * 2304), deq_out(nt * 5120);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < 2304; ++r) {
                    double g = 0.0, u = 0.0;
                    for (int i = 0; i < 5120; ++i) {
                        g += double(host_half(gu[2 * (size_t) r * 5120 + i])) * x[t * 5120 + i];
                        u += double(host_half(gu[(2 * (size_t) r + 1) * 5120 + i])) * x[t * 5120 + i];
                    }
                    g = std::min(g, 10.0);
                    u = std::max(-10.0, std::min(u, 10.0));
                    deq_ff[t * 2304 + r] = float(g / (1.0 + std::exp(-g)) * u);
                }
                for (int r = 0; r < 5120; ++r) {
                    double sum = 0.0;
                    for (int i = 0; i < 2304; ++i) sum += double(host_half(dn[(size_t) r * 2304 + i])) * deq_ff[t * 2304 + i];
                    deq_out[t * 5120 + r] = float(sum);
                }
            }
            compare(deq_ff, want_ff, "gate/up FP16 dequant");
            compare(deq_out, want_out, "down FP16 dequant");
            cudaFree(d_gu);
            cudaFree(d_dn);
            }
        }
        cudaFree(d_blob);
        cudaFree(d_ptr);
        cudaFree(d_start);
        cudaFree(d_ng);
        cudaFree(d_dst);
        cudaFree(d_tok);
        cudaFree(d_x);
        cudaFree(scratch);
        cudaFree(out);
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4ecr_gpu_parity: " << e.what() << '\n';
        return 1;
    }
}
