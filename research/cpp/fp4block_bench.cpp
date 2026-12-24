#include "basalt/kernels/cpu/fp4ecr_cpu.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <array>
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
using basalt::kernels::cpu::NativeFmt;
using basalt::kernels::cpu::SwiGlu;

constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;
constexpr int kLanes = 32;
constexpr int kRowBlock = 32;
constexpr int kBlockRecord = 12 + 2 * kLanes;

uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32; }
void need(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

float half(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t exponent = (h >> 10) & 31;
    const uint32_t mantissa = h & 1023;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else return sign ? -std::ldexp(float(mantissa), -24) : std::ldexp(float(mantissa), -24);
    } else if (exponent == 31) bits = sign | 0x7f800000u | mantissa << 13;
    else bits = sign | (exponent + 112) << 23 | mantissa << 13;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct Model {
    std::array<uint16_t, 16> freq{};
    std::array<uint16_t, 17> cumulative{};
    std::array<float, 16> codebook{};
    std::vector<uint16_t> lookup;
};

struct ScaleModel {
    std::array<uint16_t, 256> freq{};
    std::array<uint16_t, 257> cumulative{};
    std::array<uint16_t, kTotal> lookup{};
};

struct Role {
    const uint8_t* data;
    size_t size;
    uint32_t rows, cols;
    size_t block_table, scale_start, code_start;
    uint64_t scale_bytes, code_bytes;
    ScaleModel scales;
    std::array<Model, 256> codes;

    Role(const uint8_t* p, size_t n) : data(p), size(n) {
        need(n >= 2090 && std::memcmp(data, "FP4ECB3\0", 8) == 0, "invalid block matrix");
        rows = u32(data + 8);
        cols = u32(data + 12);
        const uint32_t contexts = u32(data + 16);
        const uint32_t precision = u32(data + 20);
        scale_bytes = u64(data + 24);
        code_bytes = u64(data + 32);
        need(rows && cols && cols <= 5120 && rows % kRowBlock == 0 && cols % kLanes == 0,
             "invalid block geometry");
        need((precision & 0xffff) == 12 && precision >> 16 == kRowBlock && contexts >= 1 && contexts <= 256,
             "invalid block format");
        uint32_t sum = 0;
        for (int i = 0; i < 256; ++i) {
            scales.freq[i] = u16(data + 40 + 2 * i);
            scales.cumulative[i] = uint16_t(sum);
            for (uint32_t j = scales.cumulative[i]; j < sum + scales.freq[i]; ++j) scales.lookup[j] = uint16_t(i);
            sum += scales.freq[i];
        }
        scales.cumulative[256] = uint16_t(sum);
        need(sum == kTotal, "invalid block scale frequencies");
        size_t position = 2090;
        for (uint32_t c = 0; c < contexts; ++c) {
            need(position + 100 <= size, "truncated block model");
            const uint8_t scale = data[position];
            Model& model = codes[scale];
            need(model.lookup.empty(), "duplicate block context");
            model.lookup.resize(kTotal);
            sum = 0;
            for (int i = 0; i < 16; ++i) {
                model.freq[i] = u16(data + position + 2 + 2 * i);
                model.cumulative[i] = uint16_t(sum);
                for (uint32_t j = model.cumulative[i]; j < sum + model.freq[i]; ++j) model.lookup[j] = uint16_t(i);
                sum += model.freq[i];
                model.codebook[i] = half(u16(data + position + 68 + 2 * i));
            }
            model.cumulative[16] = uint16_t(sum);
            need(sum == kTotal, "invalid block code frequencies");
            position += 100;
        }
        block_table = position;
        scale_start = block_table + kBlockRecord * (rows / kRowBlock);
        code_start = scale_start + scale_bytes;
        need(code_start <= size && code_bytes == size - code_start, "invalid block stream bounds");
    }
};

struct Rans {
    const uint8_t* data = nullptr;
    size_t size = 0, position = 4;
    uint32_t state = 0;
    Rans() = default;
    Rans(const uint8_t* p, size_t n) : data(p), size(n) {
        need(n >= 4, "truncated block rANS stream");
        state = u32(data);
    }
    void renormalize() {
        while (state < kInitial) {
            need(position < size, "truncated block rANS data");
            state = state << 8 | data[position++];
        }
    }
    void finish() const { need(position == size && state == kInitial, "invalid block rANS termination"); }
};

const std::array<float, 256> kScalePowers = [] {
    std::array<float, 256> out{};
    for (int i = 0; i < 256; ++i) out[i] = std::ldexp(1.0f, i - 127);
    return out;
}();

void block_row(const Role& role, int first, const float* const* act, int nt, float* const* output,
               std::vector<float>& weights) {
    const size_t entry = role.block_table + kBlockRecord * size_t(first / kRowBlock);
    const uint32_t scale_offset = u32(role.data + entry);
    const uint32_t code_offset = u32(role.data + entry + 4);
    const uint32_t scale_size = u32(role.data + entry + 8);
    need(scale_offset <= role.scale_bytes && scale_size <= role.scale_bytes - scale_offset, "invalid block scale offset");
    need(code_offset <= role.code_bytes, "invalid block code offset");
    Rans scales(role.data + role.scale_start + scale_offset, scale_size);
    std::array<Rans, kLanes> streams{};
    uint32_t next_code = code_offset;
    for (int lane = 0; lane < kLanes; ++lane) {
        const uint32_t bytes = u16(role.data + entry + 12 + 2 * lane);
        need(next_code <= role.code_bytes && bytes <= role.code_bytes - next_code, "invalid block lane offset");
        streams[lane] = Rans(role.data + role.code_start + next_code, bytes);
        next_code += bytes;
    }
    const uint32_t blocks = role.cols / kLanes;
    std::array<uint8_t, kRowBlock * 160> scale_values{};
    for (int r = 0; r < kRowBlock; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint32_t slot = scales.state & (kTotal - 1);
            const uint16_t symbol = role.scales.lookup[slot];
            scale_values[r * blocks + b] = uint8_t(symbol);
            scales.state = role.scales.freq[symbol] * (scales.state >> 12) + slot - role.scales.cumulative[symbol];
            scales.renormalize();
        }
    }
    scales.finish();
    for (int r = 0; r < kRowBlock; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t scale = scale_values[r * blocks + b];
            const Model& model = role.codes[scale];
            need(!model.lookup.empty(), "missing block codebook");
            for (int lane = 0; lane < kLanes; ++lane) {
                Rans& stream = streams[lane];
                const uint32_t slot = stream.state & (kTotal - 1);
                const uint16_t symbol = model.lookup[slot];
                weights[b * kLanes + lane] = model.codebook[symbol] * kScalePowers[scale];
                stream.state = model.freq[symbol] * (stream.state >> 12) + slot - model.cumulative[symbol];
                stream.renormalize();
            }
        }
        std::array<float, 8> sums{};
        for (uint32_t i = 0; i < role.cols; ++i) {
            const float weight = weights[i];
            for (int t = 0; t < nt; ++t) sums[t] += weight * act[t][i];
        }
        for (int t = 0; t < nt; ++t) output[t][r] = sums[t];
    }
    for (Rans& stream : streams) stream.finish();
}

void block_gu(const NativeFmt& f, const uint8_t* blob, size_t bytes, const float* const* act, int nt,
              float* const* ff) {
    const uint32_t gate_offset = u32(blob + 8), up_offset = u32(blob + 12), down_offset = u32(blob + 16);
    Role gate(blob + gate_offset, up_offset - gate_offset), up(blob + up_offset, down_offset - up_offset);
    std::vector<float> weights(f.n_embd);
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    std::vector<float> g(nt * kRowBlock), u(nt * kRowBlock);
    std::vector<float*> gp(nt), up_out(nt);
    for (int t = 0; t < nt; ++t) { gp[t] = g.data() + t * kRowBlock; up_out[t] = u.data() + t * kRowBlock; }
    for (int first = 0; first < f.n_ff; first += kRowBlock) {
        block_row(gate, first, act, nt, gp.data(), weights);
        block_row(up, first, act, nt, up_out.data(), weights);
        for (int r = 0; r < kRowBlock; ++r)
            for (int t = 0; t < nt; ++t) ff[t][first + r] = swiglu(glu, g[t * kRowBlock + r], u[t * kRowBlock + r]);
    }
}

void block_down(const NativeFmt& f, const uint8_t* blob, size_t bytes, const float* const* act, int nt,
                float* const* out) {
    const uint32_t down_offset = u32(blob + 16), total = u32(blob + 20);
    Role down(blob + down_offset, total - down_offset);
    std::vector<float> weights(f.n_ff);
    std::vector<float*> destination(nt);
    for (int first = 0; first < f.n_embd; first += kRowBlock) {
        for (int t = 0; t < nt; ++t) destination[t] = out[t] + first;
        block_row(down, first, act, nt, destination.data(), weights);
    }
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

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 5) {
            std::cerr << "usage: fp4block_bench ORIGINAL_FP4ECX BLOCK_FP4ECB [REPETITIONS] [--baseline]\n";
            return 2;
        }
        const auto original = read_bytes(argv[1]);
        const auto block = read_bytes(argv[2]);
        const int repetitions = argc >= 4 ? std::stoi(argv[3]) : 4;
        const bool baseline_only = argc == 5 && std::string(argv[4]) == "--baseline";
        if (repetitions <= 0) throw std::runtime_error("repetitions must be positive");
        constexpr int nt = 2;
        NativeFmt f{};
        f.n_embd = 5120;
        f.n_ff = 2304;
        f.bytes = original.size();
        f.swiglu_limit = 10.f;
        std::vector<float> x[nt], reference_ff[nt], reference_out[nt], ff[nt], out[nt];
        const float* act[nt];
        float* ff_ptr[nt];
        float* out_ptr[nt];
        float* ref_ff_ptr[nt];
        float* ref_out_ptr[nt];
        for (int t = 0; t < nt; ++t) {
            x[t].resize(5120);
            for (int i = 0; i < 5120; ++i) x[t][i] = (int((i + 3 * t) % 17) - 8) * 0.03125f;
            reference_ff[t].resize(2304);
            reference_out[t].resize(5120);
            ff[t].resize(2304);
            out[t].resize(5120);
            act[t] = x[t].data();
            ref_ff_ptr[t] = reference_ff[t].data();
            ref_out_ptr[t] = reference_out[t].data();
            ff_ptr[t] = ff[t].data();
            out_ptr[t] = out[t].data();
        }
        auto run_original = [&] {
            basalt::kernels::cpu::fp4ecr_gu_rows(f, original.data(), act, nt, ref_ff_ptr, 0, 2304);
            basalt::kernels::cpu::fp4ecr_down_rows(f, original.data(), (const float* const*) ref_ff_ptr, nt,
                                                   ref_out_ptr, 0, 5120);
        };
        auto run_block = [&] {
            block_gu(f, block.data(), block.size(), act, nt, ff_ptr);
            block_down(f, block.data(), block.size(), (const float* const*) ff_ptr, nt, out_ptr);
        };
        run_original();
        if (!baseline_only) {
            run_block();
            double error = 0.0, energy = 0.0;
            size_t different = 0;
            for (int t = 0; t < nt; ++t) {
                for (int i = 0; i < 2304; ++i) {
                    error += double(ff[t][i] - reference_ff[t][i]) * (ff[t][i] - reference_ff[t][i]);
                    energy += double(reference_ff[t][i]) * reference_ff[t][i];
                    different += ff[t][i] != reference_ff[t][i];
                }
                for (int i = 0; i < 5120; ++i) {
                    error += double(out[t][i] - reference_out[t][i]) * (out[t][i] - reference_out[t][i]);
                    energy += double(reference_out[t][i]) * reference_out[t][i];
                    different += out[t][i] != reference_out[t][i];
                }
            }
            std::cout << "parity_relative_rms=" << std::sqrt(error / energy) << " different_values=" << different << '\n';
            size_t ff_different = 0, out_different = 0;
            for (int i = 0; i < 2304; ++i) ff_different += ff[0][i] != reference_ff[0][i];
            for (int i = 0; i < 5120; ++i) out_different += out[0][i] != reference_out[0][i];
            std::cout << "ff_different=" << ff_different << " out_different=" << out_different << '\n';
        }
        std::vector<double> baseline, candidate;
        for (int r = 0; r < repetitions; ++r) {
            if (r % 2 == 0 || baseline_only) {
                auto start = std::chrono::steady_clock::now();
                run_original();
                baseline.push_back(seconds_since(start));
                if (!baseline_only) {
                    start = std::chrono::steady_clock::now();
                    run_block();
                    candidate.push_back(seconds_since(start));
                }
            } else {
                auto start = std::chrono::steady_clock::now();
                run_block();
                candidate.push_back(seconds_since(start));
                start = std::chrono::steady_clock::now();
                run_original();
                baseline.push_back(seconds_since(start));
            }
        }
        std::cout << "original_bytes=" << original.size() << " block_bytes=" << block.size()
                  << " repetitions=" << repetitions << '\n';
        std::cout << "original_seconds=";
        for (double value : baseline) std::cout << value << ',';
        std::cout << "\nblock_seconds=";
        for (double value : candidate) std::cout << value << ',';
        std::cout << '\n';
        if (!baseline_only) {
            const double a = median(baseline), b = median(candidate);
            std::cout << "original_median_seconds=" << a << " block_median_seconds=" << b
                      << " speedup=" << a / b << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4block_bench: " << e.what() << '\n';
        return 1;
    }
}
