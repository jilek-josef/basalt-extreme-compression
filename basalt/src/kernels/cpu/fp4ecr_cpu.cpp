#include "basalt/kernels/cpu/fp4ecr_cpu.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;
constexpr size_t kExpertHeader = 24;
constexpr size_t kMatrixHeader = 40;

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
        if (mantissa == 0) {
            bits = sign;
        } else {
            const float value = std::ldexp(float(mantissa), -24);
            return sign ? -value : value;
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | mantissa << 13;
    } else {
        bits = sign | (exponent + 112) << 23 | mantissa << 13;
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

struct ScaleModel {
    std::array<uint16_t, 256> freq{};
    std::array<uint16_t, 257> cumulative{};
    std::vector<uint16_t> lookup = std::vector<uint16_t>(kTotal);
};

struct ContextModel {
    std::array<uint16_t, 16> freq{};
    std::array<uint16_t, 17> cumulative{};
    std::vector<uint16_t> lookup;
};

template <size_t N>
void finish_model(std::array<uint16_t, N>& freq, std::array<uint16_t, N + 1>& cumulative,
                  std::vector<uint16_t>& lookup) {
    uint32_t sum = 0;
    for (size_t i = 0; i < N; ++i) {
        cumulative[i] = uint16_t(sum);
        sum += freq[i];
        for (uint32_t j = cumulative[i]; j < sum; ++j) lookup[j] = uint16_t(i);
    }
    cumulative[N] = uint16_t(sum);
    need(sum == kTotal, "fp4ecr: invalid rANS frequencies");
}

struct Role {
    const uint8_t* data;
    size_t size;
    uint32_t rows, cols;
    size_t row_table, scale_start, code_start;
    uint64_t scale_bytes, code_bytes;
    ScaleModel scales;
    std::array<ContextModel, 256> codes;
    std::array<std::array<float, 16>, 256> codebooks{};
    std::array<uint8_t, 256> symbol_counts{};

    Role(const uint8_t* p, size_t n) : data(p), size(n) {
        need(n >= kMatrixHeader + 512 && std::memcmp(data, "FP4ECR2\0", 8) == 0, "fp4ecr: invalid matrix header");
        rows = u32(data + 8);
        cols = u32(data + 12);
        const uint32_t contexts = u32(data + 16);
        const uint32_t precision = u32(data + 20);
        scale_bytes = u64(data + 24);
        code_bytes = u64(data + 32);
        need(rows && cols && cols <= 5120 && cols % 32 == 0 && precision == 12, "fp4ecr: invalid matrix geometry");
        need(contexts >= 1 && contexts <= 256, "fp4ecr: invalid context count");
        for (size_t i = 0; i < 256; ++i) scales.freq[i] = u16(data + kMatrixHeader + 2 * i);
        finish_model(scales.freq, scales.cumulative, scales.lookup);
        size_t position = kMatrixHeader + 512 + 514 + 1024;
        for (uint32_t c = 0; c < contexts; ++c) {
            need(position + 100 <= size, "fp4ecr: truncated quantizer");
            const uint8_t scale = data[position];
            const uint8_t count = data[position + 1];
            need(count >= 1 && count <= 16 && codes[scale].lookup.empty(), "fp4ecr: invalid scale quantizer");
            symbol_counts[scale] = count;
            ContextModel& model = codes[scale];
            model.lookup.resize(kTotal);
            for (size_t i = 0; i < 16; ++i) model.freq[i] = u16(data + position + 2 + 2 * i);
            finish_model(model.freq, model.cumulative, model.lookup);
            for (size_t i = 0; i < count; ++i) codebooks[scale][i] = half(u16(data + position + 68 + 2 * i));
            position += 100;
        }
        need(position <= size && rows <= (size - position) / 8, "fp4ecr: truncated row table");
        row_table = position;
        position += 8 * size_t(rows);
        need(position <= size && scale_bytes <= size - position, "fp4ecr: invalid scale stream bounds");
        scale_start = position;
        code_start = scale_start + scale_bytes;
        need(code_bytes == size - code_start, "fp4ecr: invalid code stream bounds");
    }
};

std::array<Role, 3> roles(const uint8_t* blob, size_t size) {
    need(size >= kExpertHeader && std::memcmp(blob, "FP4ECX1\0", 8) == 0, "fp4ecr: invalid expert header");
    const uint32_t gate = u32(blob + 8), up = u32(blob + 12), down = u32(blob + 16), total = u32(blob + 20);
    need(gate == kExpertHeader && gate < up && up < down && down < total && total <= size, "fp4ecr: invalid expert offsets");
    return {Role(blob + gate, up - gate), Role(blob + up, down - up), Role(blob + down, total - down)};
}

struct Rans {
    const uint8_t* data;
    size_t size, position = 4;
    uint32_t state;
    Rans(const uint8_t* p, size_t n) : data(p), size(n) {
        need(n >= 4, "fp4ecr: truncated rANS stream");
        state = u32(data);
    }
    void renormalize() {
        while (state < kInitial) {
            need(position < size, "fp4ecr: truncated rANS stream");
            state = state << 8 | data[position++];
        }
    }
    void finish() const { need(position == size && state == kInitial, "fp4ecr: invalid rANS termination"); }
};

const std::array<float, 256> kScalePowers = [] {
    std::array<float, 256> out{};
    for (int i = 0; i < 256; ++i) out[i] = std::ldexp(1.0f, i - 127);
    return out;
}();

void dot_row(const Role& role, uint32_t row, const float* const* act, int nt, float* sums) {
    need(row < role.rows, "fp4ecr: row out of range");
    std::fill(sums, sums + nt, 0.f);
    const size_t entry = role.row_table + 8 * size_t(row);
    const uint32_t scale_offset = u32(role.data + entry), code_offset = u32(role.data + entry + 4);
    const uint32_t next_scale = row + 1 < role.rows ? u32(role.data + entry + 8) : uint32_t(role.scale_bytes);
    const uint32_t next_code = row + 1 < role.rows ? u32(role.data + entry + 12) : uint32_t(role.code_bytes);
    need(scale_offset <= next_scale && next_scale <= role.scale_bytes, "fp4ecr: invalid scale row offsets");
    need(code_offset <= next_code && next_code <= role.code_bytes, "fp4ecr: invalid code row offsets");
    uint8_t scale_values[160];
    Rans scales(role.data + role.scale_start + scale_offset, next_scale - scale_offset);
    const uint32_t blocks = role.cols / 32;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t slot = scales.state & (kTotal - 1);
        const uint16_t symbol = role.scales.lookup[slot];
        scale_values[i] = uint8_t(symbol);
        scales.state = role.scales.freq[symbol] * (scales.state >> 12) + slot - role.scales.cumulative[symbol];
        scales.renormalize();
    }
    scales.finish();
    Rans codes(role.data + role.code_start + code_offset, next_code - code_offset);
    for (uint32_t i = 0; i < role.cols; ++i) {
        const uint8_t scale = scale_values[i / 32];
        const ContextModel& model = role.codes[scale];
        need(!model.lookup.empty(), "fp4ecr: missing scale quantizer");
        const uint32_t slot = codes.state & (kTotal - 1);
        const uint16_t symbol = model.lookup[slot];
        need(symbol < role.symbol_counts[scale], "fp4ecr: invalid quantized symbol");
        const float weight = role.codebooks[scale][symbol] * kScalePowers[scale];
        for (int t = 0; t < nt; ++t) sums[t] += weight * act[t][i];
        codes.state = model.freq[symbol] * (codes.state >> 12) + slot - model.cumulative[symbol];
        codes.renormalize();
    }
    codes.finish();
}

}  // namespace

void fp4ecr_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                    int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    auto expert = roles(blob, f.bytes);
    Role& gate = expert[0];
    Role& up = expert[1];
    need(r0 >= 0 && r1 <= int(gate.rows) && r1 <= int(up.rows) && gate.cols == up.cols &&
             gate.cols == uint32_t(f.n_embd) && gate.rows == uint32_t(f.n_ff) && up.rows == uint32_t(f.n_ff),
         "fp4ecr: gate/up geometry mismatch");
    const SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
    thread_local std::vector<float> g, u;
    g.resize(nt);
    u.resize(nt);
    for (int r = r0; r < r1; ++r) {
        dot_row(gate, r, act, nt, g.data());
        dot_row(up, r, act, nt, u.data());
        for (int t = 0; t < nt; ++t) ff[t][r] = swiglu(glu, g[t], u[t]);
    }
}

void fp4ecr_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* out,
                      int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    auto expert = roles(blob, f.bytes);
    Role& down = expert[2];
    need(r0 >= 0 && r1 <= int(down.rows) && down.cols == uint32_t(f.n_ff) && down.rows == uint32_t(f.n_embd),
         "fp4ecr: down geometry mismatch");
    thread_local std::vector<float> sums;
    sums.resize(nt);
    for (int r = r0; r < r1; ++r) {
        dot_row(down, r, act, nt, sums.data());
        for (int t = 0; t < nt; ++t) out[t][r] = sums[t];
    }
}

}  // namespace basalt::kernels::cpu
