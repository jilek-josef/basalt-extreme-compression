#include "basalt/kernels/cpu/fp4ecr_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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
        using namespace basalt::kernels::cpu;
        NativeFmt f;
        std::string err;
        if (!native_fmt(kFp4ecrType, kFp4ecrType, 5120, 2304, f, err, 10.0f)) throw std::runtime_error(err);
        if (f.gu_act != kNativeActF32 || f.d_act != kNativeActF32 || f.act_bytes != 5120 * sizeof(float) ||
            f.h_bytes != 2304 * sizeof(float)) throw std::runtime_error("FP4ECR format mismatch");
        if (argc == 1) {
            const std::string layout = "# experts v8\n0 216 216 0 64 216\n"
                                       "e 0 0 216 216 216 32\ne 0 1 216 216 216 64\n";
            if (!expert_layout_load_text(layout, 1, 2, err, 5120, 2304, 10.0f)) throw std::runtime_error(err);
            const ExpertLayout& loaded = expert_layout();
            if (loaded.total != 96 || loaded.blob_offset(0, 0) != 0 || loaded.blob_offset(0, 1) != 32 ||
                loaded.blob_size(0, 0) != 32 || loaded.blob_size(0, 1) != 64)
                throw std::runtime_error("FP4ECR v8 layout mismatch");
            if (expert_layout_load_text("# experts v8\n0 216 216 0 64 216\n", 1, 2, err, 5120, 2304, 10.0f))
                throw std::runtime_error("uniform FP4ECR layout was accepted");
            std::cout << "fp4ecr native_fmt and v8 layout: ok (real-expert parity takes BLOB [FF OUT])\n";
            return 0;
        }
        if (argc != 2 && argc != 4) {
            std::cerr << "usage: fp4ecr_parity BLOB [FF_REFERENCE OUT_REFERENCE]\n";
            return 2;
        }
        const auto blob = bytes(argv[1]);
        f.bytes = blob.size();
        constexpr int nt = 2;
        std::vector<float> x[nt];
        const float* act[nt];
        float* ff_ptr[nt];
        float* out_ptr[nt];
        std::vector<float> ff[nt], out[nt];
        for (int t = 0; t < nt; ++t) {
            x[t].resize(5120);
            for (int i = 0; i < 5120; ++i) x[t][i] = (int((i + 3 * t) % 17) - 8) * 0.03125f;
            act[t] = x[t].data();
            ff[t].resize(2304);
            out[t].resize(5120);
            ff_ptr[t] = ff[t].data();
            out_ptr[t] = out[t].data();
        }
        const auto start = std::chrono::steady_clock::now();
        native_gu_rows(f, blob.data(), (const void* const*) act, nt, ff_ptr, 0, 2304);
        native_down_rows(f, blob.data(), (const void* const*) ff_ptr, nt, out_ptr, 0, 5120);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "fp4ecr full expert nt=2 seconds=" << seconds << '\n';
        if (argc == 4) {
            auto want_ff = floats(argv[2], nt * 2304);
            auto want_out = floats(argv[3], nt * 5120);
            std::vector<float> got_ff;
            std::vector<float> got_out;
            for (int t = 0; t < nt; ++t) {
                got_ff.insert(got_ff.end(), ff[t].begin(), ff[t].end());
                got_out.insert(got_out.end(), out[t].begin(), out[t].end());
            }
            compare(got_ff, want_ff, "gate/up");
            compare(got_out, want_out, "down");
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4ecr_parity: " << e.what() << '\n';
        return 1;
    }
}
