#include "basalt/kernels/cpu/vpair_reader.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

uint32_t load32(const uint8_t* p) {
    uint32_t value;
    std::memcpy(&value, p, 4);
    return value;
}

uint64_t load64(const uint8_t* p) {
    uint64_t value;
    std::memcpy(&value, p, 8);
    return value;
}

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open VPAIR001 stream");
    const auto size = input.tellg();
    if (size < 0) throw std::runtime_error("cannot determine VPAIR001 size");
    std::vector<uint8_t> data(static_cast<size_t>(size));
    input.seekg(0);
    if (size && !input.read(reinterpret_cast<char*>(data.data()), size)) throw std::runtime_error("cannot read VPAIR001 stream");
    return data;
}

}  // namespace

VpairMatrix vpair_read(const std::string& path) {
    std::vector<uint8_t> data = read_bytes(path);
    if (data.size() < 32 || std::memcmp(data.data(), "VPAIR001", 8) != 0) throw std::runtime_error("invalid VPAIR001 magic");
    const uint32_t raw_rows = load32(data.data() + 8), raw_cols = load32(data.data() + 12);
    const uint32_t tile_count = load32(data.data() + 16), rate_count = load32(data.data() + 20);
    if (raw_rows == 0 || raw_cols == 0 || raw_rows > 0x7fffffffu || raw_cols > 0x7fffffffu || raw_rows % 128 ||
        raw_cols % 128 || raw_cols > basalt::kernels::cpu::kExl3MaxN || rate_count != 5 ||
        uint64_t(raw_rows / 16) * (raw_cols / 16) != tile_count) {
        throw std::runtime_error("invalid VPAIR001 geometry");
    }
    const int rows = int(raw_rows), cols = int(raw_cols);
    for (int option = 0; option < 5; ++option) {
        const int rate = data[24 + option];
        if (rate < 24 || rate > 64 || rate % 2 || (option > 0 && rate != data[24 + option - 1] + 2)) {
            throw std::runtime_error("unsupported VPAIR001 rate alphabet");
        }
    }
    if (data[29] != 0 || data[30] != 0 || data[31] != 0) throw std::runtime_error("invalid VPAIR001 alphabet padding");
    const uint64_t minimum_size = 32ull + tile_count + 5ull * 8 + 2ull * (raw_rows + raw_cols);
    if (data.size() < minimum_size) throw std::runtime_error("truncated VPAIR001 stream");
    VpairMatrix matrix{rows, cols, data, std::vector<size_t>(tile_count), std::vector<uint8_t>(tile_count),
                       std::vector<uint8_t>(data.begin() + (data.size() - 2 * (size_t(rows) + cols)), data.end())};
    std::vector<bool> seen(tile_count, false);
    size_t position = 32;
    for (size_t tile = 0; tile < tile_count; ++tile) {
        const uint8_t option = data[position++];
        if (option > 4) throw std::runtime_error("invalid VPAIR001 rate selection");
        matrix.options[tile] = option;
    }
    for (int option = 0; option < 5; ++option) {
        if (position + 8 > data.size()) throw std::runtime_error("truncated VPAIR001 rate run");
        const uint64_t payload_bytes = load64(data.data() + position);
        position += 8;
        uint64_t consumed = 0;
        const int rate = data[24 + option];
        while (consumed < payload_bytes) {
            if (position + 4 + 2 * rate > data.size()) throw std::runtime_error("truncated VPAIR001 tile payload");
            const uint32_t tile = load32(data.data() + position);
            position += 4;
            if (tile >= tile_count || matrix.options[tile] != option) throw std::runtime_error("VPAIR001 rate/tile mismatch");
            if (seen[tile]) throw std::runtime_error("duplicate VPAIR001 tile");
            seen[tile] = true;
            matrix.offsets[tile] = position;
            position += 2 * rate;
            consumed += 4 + 2 * rate;
        }
        if (consumed != payload_bytes) throw std::runtime_error("VPAIR001 rate run length mismatch");
    }
    for (bool present : seen) if (!present) throw std::runtime_error("missing VPAIR001 tile");
    if (position + 2 * size_t(rows + cols) != data.size()) throw std::runtime_error("VPAIR001 has missing or trailing scales");
    return matrix;
}

}  // namespace basalt::kernels::cpu

static int vpair_rows_file_impl(const char* path, const int16_t* qi, const float* d, int nt, float* out,
                                size_t* workspace_bytes, char* error, size_t error_size) {
    try {
        if (!path || !qi || !d || !out || !workspace_bytes || nt < 1 || nt > basalt::kernels::cpu::kExl3MaxTokens) {
            throw std::runtime_error("invalid VPAIR001 row arguments");
        }
        basalt::kernels::cpu::VpairMatrix matrix = basalt::kernels::cpu::vpair_read(path);
        const int n_in = matrix.cols, n_out = matrix.rows;
        std::vector<basalt::kernels::cpu::Exl3Act> activations(nt);
        std::vector<basalt::kernels::cpu::Exl3Act const*> a(nt);
        std::vector<float*> output(nt);
        for (int t = 0; t < nt; ++t) {
            std::memcpy(activations[t].qi, qi + size_t(t) * n_in, n_in * sizeof(int16_t));
            std::memcpy(activations[t].d, d + size_t(t) * (n_in / 128), (n_in / 128) * sizeof(float));
            a[t] = &activations[t];
            output[t] = out + size_t(t) * n_out;
        }
        std::vector<uint8_t> rates(matrix.options.size());
        for (size_t tile = 0; tile < rates.size(); ++tile) rates[tile] = matrix.data[24 + matrix.options[tile]];
        const basalt::kernels::cpu::Exl3Isa isa = basalt::kernels::cpu::exl3_isa_ok(basalt::kernels::cpu::Exl3Isa::avx2)
            ? basalt::kernels::cpu::Exl3Isa::avx2 : basalt::kernels::cpu::Exl3Isa::scalar;
        basalt::kernels::cpu::stq_rows_variable(isa, matrix.data.data(), matrix.offsets.data(), rates.data(), n_in,
                                                a.data(), nt, output.data(), 0, n_out);
        *workspace_bytes = matrix.data.size() + matrix.offsets.size() * sizeof(size_t) + matrix.options.size() +
                           matrix.scales.size() + activations.size() * sizeof(basalt::kernels::cpu::Exl3Act) +
                           size_t(nt) * n_out * sizeof(float) + rates.size() + a.size() * sizeof(a[0]) +
                           output.size() * sizeof(output[0]);
        if (error && error_size) error[0] = 0;
        return 0;
    } catch (const std::exception& exception) {
        if (error && error_size) {
            std::strncpy(error, exception.what(), error_size - 1);
            error[error_size - 1] = 0;
        }
        return 1;
    }
}

extern "C" int vpair_rows_file(const char* path, const int16_t* qi, const float* d, int nt, float* out,
                               size_t* workspace_bytes, char* error, size_t error_size) {
    return vpair_rows_file_impl(path, qi, d, nt, out, workspace_bytes, error, error_size);
}

