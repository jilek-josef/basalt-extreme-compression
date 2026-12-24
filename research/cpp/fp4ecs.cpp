#include "fp4ecs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fp4ecs {
namespace {

constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;
constexpr size_t kHeader = 40;

uint16_t u16(const uint8_t* p) {
    return uint16_t(p[0]) | uint16_t(p[1]) << 8;
}

uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

uint64_t u64(const uint8_t* p) {
    return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32;
}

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
            const float signed_value = sign ? -value : value;
            float out;
            std::memcpy(&out, &signed_value, sizeof(out));
            return out;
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
    std::vector<uint16_t> lookup;
};

struct ContextModel {
    std::array<uint16_t, 16> freq{};
    std::array<uint16_t, 17> cumulative{};
    std::vector<uint16_t> lookup;
    bool used = false;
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
    need(sum == kTotal, "invalid rANS frequencies");
}

struct Rans {
    const uint8_t* data;
    size_t size;
    size_t position = 4;
    uint32_t state;

    Rans(const uint8_t* p, size_t n) : data(p), size(n) {
        need(n >= 4, "truncated rANS stream");
        state = u32(data);
    }

    void renormalize() {
        while (state < kInitial) {
            need(position < size, "truncated rANS stream");
            state = state << 8 | data[position++];
        }
    }

    void finish() const {
        need(position == size && state == kInitial, "invalid rANS termination");
    }
};

}  // namespace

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

Matrix decode(const std::vector<uint8_t>& data) {
    return decode(data.data(), data.size());
}

Matrix decode(const uint8_t* data, size_t size) {
    need(size >= kHeader + 512, "truncated FP4ECS input");
    Matrix out;
    const bool single = std::memcmp(data, "FP4ECS1\0", 8) == 0;
    out.row_independent = std::memcmp(data, "FP4ECR2\0", 8) == 0;
    need(single || out.row_independent, "invalid FP4ECS magic");
    out.rows = u32(data + 8);
    out.cols = u32(data + 12);
    const uint32_t contexts = u32(data + 16);
    const uint32_t precision = u32(data + 20);
    const uint64_t scale_bytes = u64(data + 24);
    const uint64_t code_bytes = u64(data + 32);
    need(out.rows && out.cols && out.cols % 32 == 0 && precision == 12, "invalid FP4ECS geometry");
    need(contexts >= 1 && contexts <= 256, "invalid FP4ECS context count");
    ScaleModel scale_model;
    std::array<ContextModel, 256> code_models;
    for (size_t i = 0; i < 256; ++i) scale_model.freq[i] = u16(data + kHeader + 2 * i);
    scale_model.lookup.resize(kTotal);
    finish_model(scale_model.freq, scale_model.cumulative, scale_model.lookup);
    size_t position = kHeader + 512 + (out.row_independent ? 514 + 1024 : 0);
    for (uint32_t c = 0; c < contexts; ++c) {
        if (out.row_independent) need(position + 100 <= size, "truncated quantizer table");
        else need(position + 2 <= size, "truncated quantizer table");
        const uint8_t scale = data[position];
        const uint8_t count = data[position + 1];
        need(count >= 1 && count <= 16 && !code_models[scale].used, "invalid scale quantizer");
        need(out.symbol_counts[scale] == 0, "duplicate scale quantizer");
        out.symbol_counts[scale] = count;
        ContextModel& model = code_models[scale];
        model.used = true;
        model.lookup.resize(kTotal);
        if (out.row_independent) {
            for (size_t i = 0; i < 16; ++i) model.freq[i] = u16(data + position + 2 + 2 * i);
            finish_model(model.freq, model.cumulative, model.lookup);
            for (size_t i = 0; i < count; ++i) out.codebooks[scale][i] = half(u16(data + position + 68 + 2 * i));
            position += 100;
        } else {
            position += 2;
            need(position + 4 * count <= size, "truncated scale quantizer");
            for (size_t i = 0; i < count; ++i) model.freq[i] = u16(data + position + 2 * i);
            position += 2 * count;
            finish_model(model.freq, model.cumulative, model.lookup);
            for (size_t i = 0; i < count; ++i) out.codebooks[scale][i] = half(u16(data + position + 2 * i));
            position += 2 * count;
        }
    }
    size_t row_table = 0;
    if (out.row_independent) {
        need(position <= size && out.rows <= (size - position) / 8, "truncated FP4ECR row table");
        row_table = position;
        position += 8 * size_t(out.rows);
    }
    need(position <= size && scale_bytes <= size - position, "invalid scale stream bounds");
    const size_t scale_start = position;
    const size_t code_start = scale_start + size_t(scale_bytes);
    need(code_bytes == size - code_start, "invalid code stream bounds");
    const size_t scale_count = size_t(out.rows) * (out.cols / 32);
    const size_t weight_count = size_t(out.rows) * out.cols;
    out.scales.resize(scale_count);
    out.symbols.resize(weight_count);

    auto decode_scales = [&](const uint8_t* stream, size_t bytes, size_t count, uint8_t* destination) {
        Rans rans(stream, bytes);
        for (size_t i = 0; i < count; ++i) {
            const uint32_t slot = rans.state & (kTotal - 1);
            const uint16_t symbol = scale_model.lookup[slot];
            destination[i] = uint8_t(symbol);
            rans.state = scale_model.freq[symbol] * (rans.state >> 12) + slot - scale_model.cumulative[symbol];
            rans.renormalize();
        }
        rans.finish();
    };
    auto decode_codes = [&](const uint8_t* stream, size_t bytes, const uint8_t* scale_values, size_t count,
                            uint8_t* destination) {
        Rans rans(stream, bytes);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t scale = scale_values[i / 32];
            const ContextModel& model = code_models[scale];
            need(model.used, "missing scale quantizer");
            const uint32_t slot = rans.state & (kTotal - 1);
            const uint16_t symbol = model.lookup[slot];
            need(symbol < out.symbol_counts[scale], "invalid quantized symbol");
            destination[i] = uint8_t(symbol);
            rans.state = model.freq[symbol] * (rans.state >> 12) + slot - model.cumulative[symbol];
            rans.renormalize();
        }
        rans.finish();
    };

    if (out.row_independent) {
        std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1)
        for (int64_t row = 0; row < out.rows; ++row) {
            try {
                const size_t entry = row_table + 8 * row;
                const uint32_t scale_offset = u32(data + entry);
                const uint32_t code_offset = u32(data + entry + 4);
                const uint32_t next_scale = row + 1 < out.rows ? u32(data + entry + 8) : uint32_t(scale_bytes);
                const uint32_t next_code = row + 1 < out.rows ? u32(data + entry + 12) : uint32_t(code_bytes);
                need(scale_offset <= next_scale && next_scale <= scale_bytes, "invalid scale row offsets");
                need(code_offset <= next_code && next_code <= code_bytes, "invalid code row offsets");
                uint8_t* scale_values = out.scales.data() + row * (out.cols / 32);
                decode_scales(data + scale_start + scale_offset, next_scale - scale_offset, out.cols / 32, scale_values);
                decode_codes(data + code_start + code_offset, next_code - code_offset, scale_values, out.cols,
                             out.symbols.data() + row * out.cols);
            } catch (...) {
#pragma omp critical
                {
                    if (!error) error = std::current_exception();
                }
            }
        }
        if (error) std::rethrow_exception(error);
    } else {
        decode_scales(data + scale_start, size_t(scale_bytes), scale_count, out.scales.data());
        decode_codes(data + code_start, size_t(code_bytes), out.scales.data(), weight_count, out.symbols.data());
    }
    return out;
}

std::vector<float> Matrix::weights() const {
    std::vector<float> out(symbols.size());
#pragma omp parallel for schedule(static)
    for (int64_t block = 0; block < int64_t(scales.size()); ++block) {
        const uint8_t scale_index = scales[block];
        const float scale = std::ldexp(1.0f, int(scale_index) - 127);
        for (size_t j = 0; j < 32; ++j) {
            const size_t i = block * 32 + j;
            out[i] = codebooks[scale_index][symbols[i]] * scale;
        }
    }
    return out;
}

}  // namespace fp4ecs
