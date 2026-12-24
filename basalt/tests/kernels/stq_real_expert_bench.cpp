#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

std::vector<uint8_t> read_bytes(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open expert blob");
    const auto end = in.tellg();
    if (end < 0) throw std::runtime_error("cannot size expert blob");
    std::vector<uint8_t> data((size_t) end);
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
    if (!in) throw std::runtime_error("cannot read expert blob");
    return data;
}

template <typename T>
T* device_copy(const std::vector<T>& values) {
    T* out = nullptr;
    ck(cudaMalloc(&out, values.size() * sizeof(T)), "device allocation");
    ck(cudaMemcpy(out, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "host-to-device copy");
    return out;
}

double relative_rms(const std::vector<float>& a, const std::vector<float>& b) {
    double error = 0.0, energy = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        error += double(a[i] - b[i]) * (a[i] - b[i]);
        energy += double(b[i]) * b[i];
    }
    return std::sqrt(error / energy);
}

std::vector<float> reference_output(const std::vector<float>& x, int nt, const std::vector<uint8_t>& blob,
                                    const basalt::kernels::cpu::NativeFmt& fmt, int H, int FF) {
    std::vector<float> gate((size_t) H * FF), up((size_t) H * FF), down((size_t) H * FF);
    basalt::kernels::cpu::stq_dequant_inner(fmt.gu_type, blob.data(), H, FF, gate.data());
    basalt::kernels::cpu::stq_dequant_inner(fmt.up_type, blob.data() + fmt.up_off, H, FF, up.data());
    basalt::kernels::cpu::stq_dequant_inner(fmt.d_type, blob.data() + fmt.down_off, FF, H, down.data());
    const uint8_t* vectors = blob.data() + blob.size() - fmt.tail;
    std::vector<float> out((size_t) nt * H);
    for (int t = 0; t < nt; ++t) {
        const std::vector<double> xd(x.begin() + t * H, x.begin() + (t + 1) * H);
        std::vector<double> g(FF), u(FF), h(FF);
        exl3_reference::matrix_d(gate, vectors, vectors + 2 * H, H, FF, xd.data(), g.data());
        exl3_reference::matrix_d(up, vectors + 2 * (H + FF), vectors + 2 * (2 * H + FF), H, FF, xd.data(), u.data());
        for (int r = 0; r < FF; ++r) {
            const double gc = std::min(g[(size_t) r], 10.0);
            const double uc = std::max(-10.0, std::min(u[(size_t) r], 10.0));
            h[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
        }
        std::vector<double> y(H);
        exl3_reference::matrix_d(down, vectors + 4 * (H + FF), vectors + 4 * (H + FF) + 2 * FF, FF, H,
                                 h.data(), y.data());
        for (int r = 0; r < H; ++r) out[(size_t) t * H + r] = float(y[(size_t) r]);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2 && argc != 3) {
            std::cout << "usage: stq_real_expert_bench REAL_PAIR1_EXPERT_BLOB [RATE_N]\n";
            return argc == 1 ? 0 : 2;
        }
        constexpr int H = 5120, FF = 2304;
        const int rate_n = argc == 3 ? std::stoi(argv[2]) : 44;
        if (rate_n < 24 || rate_n > 64 || rate_n % 2) throw std::runtime_error("RATE_N must be even and in 24..64");
        const int type = 192 + (rate_n - 24) / 2;
        const auto blob = read_bytes(argv[1]);
        basalt::kernels::cpu::NativeFmt fmt;
        std::string error;
        if (!basalt::kernels::cpu::native_fmt(type, type, H, FF, fmt, error, 10.0f, type))
            throw std::runtime_error(error);
        const auto layout = basalt::kernels::exl3_expert_layout(type, type, H, FF);
        if (layout.bytes != blob.size() || fmt.bytes != blob.size())
            throw std::runtime_error("the blob is not a full-geometry PAIR1 expert at the requested rate");
        auto d_blob = device_copy(blob);
        for (const auto& [groups, nt] : {std::pair<int, int>{1, 1}, {1, 2}, {1, 4}, {2, 2}, {4, 2}}) {
            std::vector<float> x(nt * H);
            for (int t = 0; t < nt; ++t)
                for (int i = 0; i < H; ++i) x[t * H + i] = (int((i + 3 * t) % 17) - 8) * 0.03125f;
            std::vector<unsigned long long> ptr(groups, (unsigned long long) d_blob);
            std::vector<int32_t> start(groups + 1), ng{groups}, dst(groups * nt), tok(groups * nt);
            for (int g = 0; g < groups; ++g) {
                start[g] = g * nt;
                for (int t = 0; t < nt; ++t) {
                    dst[g * nt + t] = g * nt + t;
                    tok[g * nt + t] = t;
                }
            }
            start[groups] = groups * nt;
            auto d_ptr = device_copy(ptr);
            auto d_start = device_copy(start);
            auto d_ng = device_copy(ng);
            auto d_dst = device_copy(dst);
            auto d_tok = device_copy(tok);
            auto d_x = device_copy(x);
            void* scratch = nullptr;
            float* out = nullptr;
            const size_t scratch_bytes = basalt::kernels::exl3_expert_scratch_bytes(groups * nt, H, FF);
            ck(cudaMalloc(&scratch, scratch_bytes), "scratch allocation");
            ck(cudaMalloc(&out, groups * nt * H * sizeof(float)), "output allocation");
            const auto run = [&] {
                basalt::kernels::exl3_expert_grouped(layout, d_ptr, d_start, d_ng, d_dst, d_tok, groups, groups * nt,
                                                     d_x, scratch, out, nullptr, groups, 10.0f);
            };
            run();
            ck(cudaGetLastError(), "grouped expert launch");
            std::vector<float> got(groups * nt * H), want(groups * nt * H);
            ck(cudaMemcpy(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "copy output");
            std::vector<const void*> cpu_x(nt), cpu_h(nt);
            std::vector<float*> cpu_ff(nt);
            std::vector<float> ff(groups * nt * FF);
            std::vector<float*> cpu_out(nt);
            for (int g = 0; g < groups; ++g) {
                for (int t = 0; t < nt; ++t) {
                    cpu_x[t] = x.data() + t * H;
                    cpu_ff[t] = ff.data() + (g * nt + t) * FF;
                    cpu_h[t] = cpu_ff[t];
                    cpu_out[t] = want.data() + (g * nt + t) * H;
                }
                basalt::kernels::cpu::native_gu_rows(fmt, blob.data(), cpu_x.data(), nt, cpu_ff.data(), 0, FF);
                basalt::kernels::cpu::native_down_rows(fmt, blob.data(), cpu_h.data(), nt, cpu_out.data(), 0, H);
            }
            const double rms = relative_rms(got, want);
            if (groups == 1) {
                const auto reference = reference_output(x, nt, blob, fmt, H, FF);
                const double gpu_ref = relative_rms(got, reference);
                const double cpu_ref = relative_rms(want, reference);
                std::cout << "STQ double-reference GPU=" << gpu_ref << " CPU=" << cpu_ref << '\n';
                if (gpu_ref > 1e-3 || cpu_ref > 1e-3) throw std::runtime_error("double-reference parity failed");
            }
            std::cout << "STQ parity groups=" << groups << " tokens=" << nt << " relative_rms=" << rms << '\n';
            if (rms > 1e-3) throw std::runtime_error("real STQ expert parity failed");
            cudaEvent_t begin, end;
            ck(cudaEventCreate(&begin), "create begin event");
            ck(cudaEventCreate(&end), "create end event");
            for (int i = 0; i < 3; ++i) run();
            ck(cudaEventRecord(begin), "begin timing");
            for (int i = 0; i < 20; ++i) run();
            ck(cudaEventRecord(end), "end timing");
            ck(cudaEventSynchronize(end), "synchronize timing");
            float milliseconds = 0.0f;
            ck(cudaEventElapsedTime(&milliseconds, begin, end), "elapsed timing");
            std::cout << "STQ real groups=" << groups << " tokens=" << nt << " ms=" << milliseconds / 20
                      << " relative_rms=" << rms << '\n';
            ck(cudaEventDestroy(begin), "destroy begin event");
            ck(cudaEventDestroy(end), "destroy end event");
            ck(cudaFree(d_ptr), "free pointers");
            ck(cudaFree(d_start), "free start");
            ck(cudaFree(d_ng), "free count");
            ck(cudaFree(d_dst), "free destinations");
            ck(cudaFree(d_tok), "free tokens");
            ck(cudaFree(d_x), "free activations");
            ck(cudaFree(scratch), "free scratch");
            ck(cudaFree(out), "free output");
        }
        ck(cudaFree(d_blob), "free expert");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "stq_real_expert_bench: " << e.what() << '\n';
        return 1;
    }
}
