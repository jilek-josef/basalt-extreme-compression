#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>
#include <zlib.h>
#include "basalt/kernels/f16_bits.hpp"

namespace {

constexpr uint32_t kRansL = 1u << 23;

struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};

constexpr PairRow kRows[21] = {
    {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u}, {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},
    {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u}, {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},
    {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u}, {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu}, {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu}, {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},
    {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu}, {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u}, {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
    {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},
};

uint32_t load32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

uint16_t load16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }
float f32(uint16_t h) { return basalt::kernels::f32_from_f16(h); }
uint16_t f16(float x) { return basalt::kernels::f16_from_f32(x); }

uint16_t half_sum_scaled(uint32_t h) {
    const float lo = f32(uint16_t(h));
    const float hi = f32(uint16_t(h >> 16));
    const float sum = lo + hi;
    const uint16_t rounded = f16(sum);
    const float scaled = f32(rounded) * 4096.0f;
    return f16(scaled);
}

uint16_t window16(const uint8_t* tile, int n, int e) {
    const int nw = n / 2;
    const int hi = (e - 1) / 32, lo = (hi + nw - 1) % nw;
    const uint64_t v = (uint64_t(load32(tile + 4 * lo)) << 32) | load32(tile + 4 * hi);
    return uint16_t(v >> ((hi + 1) * 32 - e));
}

struct RansModel {
    int precision = 0;
    uint32_t total = 0;
    std::vector<uint32_t> freq, cumulative, lookup;

    RansModel(const uint8_t* data, size_t count) {
        if (count == 0) throw std::runtime_error("empty rANS alphabet");
        freq.resize(count);
        cumulative.resize(count + 1);
        for (size_t i = 0; i < count; ++i) freq[i] = load16(data + 2 * i);
    }

    void initialize(int p) {
        precision = p;
        if (precision < 8 || precision > 16) throw std::runtime_error("unsupported rANS precision");
        total = 1u << precision;
        uint64_t raw_total = 0;
        for (uint32_t f : freq) raw_total += f;
        if (raw_total == 0) throw std::runtime_error("empty rANS histogram");
        std::vector<double> ideal(freq.size());
        uint64_t sum = 0;
        for (size_t i = 0; i < freq.size(); ++i) {
            ideal[i] = double(freq[i]) * total / raw_total;
            const uint32_t original = freq[i];
            freq[i] = original ? std::max(1u, uint32_t(ideal[i])) : 0;
            sum += freq[i];
        }
        while (sum < total) {
            size_t best = 0;
            for (size_t i = 1; i < freq.size(); ++i)
                if (freq[i] && ideal[i] - freq[i] > ideal[best] - freq[best]) best = i;
            ++freq[best];
            ++sum;
        }
        while (sum > total) {
            size_t best = freq.size();
            for (size_t i = 0; i < freq.size(); ++i)
                if (freq[i] > 1 && (best == freq.size() || (freq[i] - ideal[i]) / freq[i] >
                                                          (freq[best] - ideal[best]) / freq[best])) best = i;
            if (best == freq.size()) throw std::runtime_error("rANS normalization failed");
            --freq[best];
            --sum;
        }
        if (sum != total) throw std::runtime_error("invalid rANS histogram total");
        lookup.resize(total);
        for (size_t symbol = 0; symbol < freq.size(); ++symbol) {
            cumulative[symbol + 1] = cumulative[symbol] + freq[symbol];
            if (freq[symbol] == 0 && cumulative[symbol + 1] != cumulative[symbol])
                throw std::runtime_error("invalid rANS cumulative frequencies");
            for (uint32_t slot = cumulative[symbol]; slot < cumulative[symbol + 1]; ++slot) lookup[slot] = symbol;
        }
    }

    size_t decode(const uint8_t* data, size_t size, std::vector<uint16_t>& out) const {
        if (size < 4) throw std::runtime_error("truncated rANS stream");
        uint32_t x = load32(data);
        size_t position = 4;
        const uint32_t mask = total - 1;
        for (uint16_t& symbol : out) {
            const uint32_t slot = x & mask;
            symbol = lookup[slot];
            const uint32_t f = freq[symbol];
            if (f == 0) throw std::runtime_error("rANS symbol with zero probability");
            x = f * (x >> precision) + slot - cumulative[symbol];
            while (x < kRansL) {
                if (position >= size) throw std::runtime_error("truncated rANS payload");
                x = (x << 8) | data[position++];
            }
        }
        if (x != kRansL) throw std::runtime_error("invalid rANS termination at " + std::to_string(position) + "/" + std::to_string(size) + " state " + std::to_string(x));
        return position;
    }
};

struct MapResult {
    std::vector<uint16_t> selection;
    size_t bytes = 0;
};

MapResult decode_map(const uint8_t* data, size_t size, size_t tile_count, size_t rate_count) {
    const size_t header = 2 * rate_count + 1;
    if (size < header + 4 || rate_count == 0) throw std::runtime_error("truncated rate map");
    RansModel model(data, rate_count);
    model.initialize(data[2 * rate_count]);
    MapResult result;
    result.selection.resize(tile_count);
    result.bytes = header + model.decode(data + header, size - header, result.selection);
    return result;
}

const std::array<int, 256>& permutation() {
    static const auto p = [] {
        std::array<int, 256> out{};
        const int pattern[8][2] = {{0, 0}, {1, 0}, {8, 0}, {9, 0}, {0, 8}, {1, 8}, {8, 8}, {9, 8}};
        for (int t = 0; t < 32; ++t) {
            const int r0 = (t % 4) * 2, c0 = t / 4;
            for (int j = 0; j < 8; ++j) out[t * 8 + j] = (r0 + pattern[j][0]) * 16 + c0 + pattern[j][1];
        }
        return out;
    }();
    return p;
}

void decode_tile(const uint8_t* packed, int rate, const std::array<uint16_t, 128>& states,
                 std::array<float, 256>& out) {
    const PairRow& row = kRows[(rate - 24) / 2];
    const auto& perm = permutation();
    for (int j = 0; j < 128; ++j) {
        const uint16_t cw = window16(packed, rate, ((2 * j + 2) * rate) >> 4);
        const_cast<std::array<uint16_t, 128>&>(states)[j] = cw;
        const uint32_t product = uint32_t(cw) * row.mult;
        out[perm[2 * j]] = f32(half_sum_scaled(product & row.mask0));
        out[perm[2 * j + 1]] = f32(half_sum_scaled(rotl32(product, row.rot) & row.mask1));
    }
}

void fwht(std::vector<float>& values, int rows, int cols) {
    if (cols % 128) throw std::runtime_error("Hadamard dimension is not divisible by 128");
    std::vector<float> copy(128);
    const float scale = 1.0f / std::sqrt(128.0f);
    for (int row = 0; row < rows; ++row) {
        float* x = values.data() + size_t(row) * cols;
        for (int block = 0; block < cols; block += 128) {
            float* v = x + block;
            for (int h = 1; h < 128; h *= 2) {
                for (int base = 0; base < 128; base += 2 * h) {
                    for (int j = 0; j < h; ++j) {
                        const float a = v[base + j], b = v[base + h + j];
                        v[base + j] = a + b;
                        v[base + h + j] = a - b;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) v[i] *= scale;
        }
    }
}

void untile(const std::vector<float>& tiles, int rows, int cols, std::vector<float>& inner) {
    inner.resize(size_t(rows) * cols);
    const int tile_cols = cols / 16;
    for (int tile = 0; tile < rows / 16 * tile_cols; ++tile) {
        const int br = (tile / tile_cols) * 16, bc = (tile % tile_cols) * 16;
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 16; ++j) inner[size_t(br + i) * cols + bc + j] = tiles[size_t(tile) * 256 + 16 * i + j];
    }
}

struct Result {
    std::vector<float> public_weights;
    std::vector<uint16_t> suh, svh;
    std::vector<uint16_t> selection;
    size_t rate_map_bytes = 0, representation_map_bytes = 0, trellis_bytes = 0, workspace_bytes = 0;
};

Result decode_stream(const std::vector<uint8_t>& data, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128) throw std::runtime_error("invalid matrix geometry");
    if (data.size() < 4) throw std::runtime_error("truncated stream");
    const size_t scale_bytes = load32(data.data());
    const size_t tile_count = size_t(rows / 16) * (cols / 16);
    MapResult rates = decode_map(data.data() + 4, data.size() - 4, tile_count, 5);
    if (rates.bytes + 4 > data.size()) throw std::runtime_error("rate map overruns stream");
    MapResult representations = decode_map(data.data() + 4 + rates.bytes, data.size() - 4 - rates.bytes, tile_count, 2);
    for (uint16_t flag : representations.selection)
        if (flag != 0) throw std::runtime_error("custom representation is not fixed-table input");
    size_t position = 4 + rates.bytes + representations.bytes;
    Result result;
    result.selection = std::move(rates.selection);
    result.representation_map_bytes = representations.bytes;
    result.rate_map_bytes = rates.bytes;
    std::vector<float> tiles(size_t(tile_count) * 256);
    std::vector<uint16_t> states(128);
    for (size_t tile = 0; tile < tile_count; ++tile) {
        const int option = result.selection[tile];
        if (option > 4) throw std::runtime_error("unsupported PAIR1 rate option in stream");
        const int rate = 24 + 2 * option;
        const size_t nbytes = 2 * size_t(rate);
        if (position + nbytes > data.size()) throw std::runtime_error("truncated PAIR1 payload");
        std::array<uint16_t, 128> tile_states{};
        std::array<float, 256> decoded{};
        decode_tile(data.data() + position, rate, tile_states, decoded);
        std::copy(decoded.begin(), decoded.end(), tiles.begin() + tile * 256);
        position += nbytes;
        result.trellis_bytes += nbytes;
    }
    if (position + scale_bytes != data.size()) throw std::runtime_error("missing or trailing scale bytes");
    const size_t raw_scale_bytes = 2 * size_t(rows + cols);
    result.suh.resize(rows);
    result.svh.resize(cols);
    std::vector<uint8_t> raw(raw_scale_bytes);
    uLongf output_size = raw_scale_bytes;
    if (uncompress(raw.data(), &output_size, data.data() + position, scale_bytes) != Z_OK || output_size != raw_scale_bytes)
        throw std::runtime_error("invalid compressed scales");
    std::memcpy(result.suh.data(), raw.data(), 2 * rows);
    std::memcpy(result.svh.data(), raw.data() + 2 * rows, 2 * cols);
    std::vector<float> inner(size_t(rows) * cols);
    untile(tiles, rows, cols, inner);
    std::vector<float> transposed(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) transposed[size_t(c) * rows + r] = inner[size_t(r) * cols + c];
    fwht(transposed, cols, rows);
    inner = transposed;
    transposed.resize(size_t(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) transposed[size_t(r) * cols + c] = inner[size_t(c) * rows + r];
    inner = transposed;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) inner[size_t(r) * cols + c] *= f32(result.suh[r]);
    fwht(inner, rows, cols);
    result.public_weights = std::move(inner);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) result.public_weights[size_t(r) * cols + c] *= f32(result.svh[c]);
    result.workspace_bytes = data.size() + tiles.size() * sizeof(float) + inner.size() * sizeof(float) +
                             transposed.size() * sizeof(float) + result.public_weights.size() * sizeof(float) +
                             raw.size() + result.suh.size() * 2 + result.svh.size() * 2 + 5 * 2 + 2 * 2;
    return result;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open stream");
    const auto size = input.tellg();
    if (size < 0) throw std::runtime_error("cannot determine stream size");
    std::vector<uint8_t> data(static_cast<size_t>(size));
    input.seekg(0);
    if (size && !input.read(reinterpret_cast<char*>(data.data()), size)) throw std::runtime_error("cannot read stream");
    return data;
}

}  // namespace

#ifndef FIXED_STREAM_ENTRY
#define FIXED_STREAM_ENTRY main
#endif

int FIXED_STREAM_ENTRY(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 6) {
            std::cerr << "usage: native_fixed_stream STREAM ROWS COLS [OUTPUT_F32] [OUTPUT_SCALES]\n";
            return 2;
        }
        const std::string path = argv[1];
        const int rows = std::stoi(argv[2]), cols = std::stoi(argv[3]);
        const auto data = read_file(path);
        const auto started = std::chrono::steady_clock::now();
        Result result = decode_stream(data, rows, cols);
        const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (argc >= 5) {
            std::ofstream output(argv[4], std::ios::binary);
            output.write(reinterpret_cast<const char*>(result.public_weights.data()),
                         result.public_weights.size() * sizeof(float));
            if (!output) throw std::runtime_error("cannot write reconstruction");
        }
        if (argc == 6) {
            std::ofstream output(argv[5], std::ios::binary);
            output.write(reinterpret_cast<const char*>(result.suh.data()), result.suh.size() * sizeof(uint16_t));
            output.write(reinterpret_cast<const char*>(result.svh.data()), result.svh.size() * sizeof(uint16_t));
            if (!output) throw std::runtime_error("cannot write scales");
        }
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "{\"stream\":\"" << path << "\",\"rows\":" << rows << ",\"cols\":" << cols
                  << ",\"stream_bytes\":" << data.size() << ",\"rate_map_bytes\":" << result.rate_map_bytes
                  << ",\"representation_map_bytes\":" << result.representation_map_bytes
                  << ",\"trellis_bytes\":" << result.trellis_bytes << ",\"workspace_bytes\":" << result.workspace_bytes
                  << ",\"decode_ms\":" << milliseconds << ",\"max_rss_kb\":" << usage.ru_maxrss << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "native_fixed_stream: " << error.what() << "\n";
        return 1;
    }
}
