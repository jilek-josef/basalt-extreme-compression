#define FIXED_STREAM_ENTRY fixed_stream_full_main
#define VARIABLE_READER_ENTRY native_variable_reader_main
#include "native_variable_reader.cpp"

namespace {

uint64_t load64(const uint8_t* p) {
    uint64_t value;
    std::memcpy(&value, p, 8);
    return value;
}

int32_t int_half_signed(uint16_t raw, uint16_t mask_abs) {
    const int32_t x = int32_t(raw & mask_abs);
    const int32_t u = x + (x > 2048 ? x - 2048 : 0);
    const int32_t mag = u + (u > 4096 ? u - 4096 : 0);
    return (raw & 0x8000u) ? -mag : mag;
}

void decode_tile_i32(const uint8_t* tile, int rate, int32_t* wq) {
    const PairRow& row = kRows[(rate - 24) / 2];
    const uint16_t m0_lo = uint16_t(row.mask0 & 0x0fffu), m0_hi = uint16_t((row.mask0 >> 16) & 0x0fffu);
    const uint16_t m1_lo = uint16_t(row.mask1 & 0x0fffu), m1_hi = uint16_t((row.mask1 >> 16) & 0x0fffu);
    for (int j = 0; j < 128; ++j) {
        const uint16_t cw = window16(tile, rate, ((2 * j + 2) * rate) >> 4);
        const uint32_t product = uint32_t(cw) * row.mult;
        const uint32_t rotated = rotl32(product, row.rot);
        const int32_t w0 = int_half_signed(uint16_t(product), m0_lo) + int_half_signed(uint16_t(product >> 16), m0_hi);
        const int32_t w1 = int_half_signed(uint16_t(rotated), m1_lo) + int_half_signed(uint16_t(rotated >> 16), m1_hi);
        const int input = 2 * ((j / 4) % 4) + 8 * (j % 2);
        const int output = j / 16 + 8 * ((j % 4) / 2);
        wq[16 * input + output] = w0;
        wq[16 * (input + 1) + output] = w1;
    }
}

struct VariableMatrix {
    int rows = 0, cols = 0;
    std::vector<uint8_t> data;
    std::vector<size_t> offsets;
    std::vector<uint8_t> options;
};

VariableMatrix read_vpair(const std::string& path) {
    const auto data = read_file(path);
    if (data.size() < 32 || std::memcmp(data.data(), "VPAIR001", 8) != 0) throw std::runtime_error("invalid VPAIR magic");
    const int rows = int(load32(data.data() + 8)), cols = int(load32(data.data() + 12));
    const uint32_t tile_count = load32(data.data() + 16), rate_count = load32(data.data() + 20);
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128 || tile_count != uint32_t(rows / 16 * (cols / 16)) || rate_count != 5)
        throw std::runtime_error("invalid VPAIR geometry");
    const std::array<uint8_t, 8> expected{24, 26, 28, 30, 32, 0, 0, 0};
    if (std::memcmp(data.data() + 24, expected.data(), 8) != 0) throw std::runtime_error("unsupported VPAIR rate alphabet");
    VariableMatrix matrix{rows, cols, data, std::vector<size_t>(tile_count), std::vector<uint8_t>(tile_count)};
    size_t position = 32;
    for (size_t tile = 0; tile < tile_count; ++tile) {
        const uint8_t option = data[position++];
        if (option > 4) throw std::runtime_error("invalid VPAIR rate selection");
        matrix.options[tile] = option;
    }
    for (int option = 0; option < 5; ++option) {
        if (position + 8 > data.size()) throw std::runtime_error("truncated VPAIR rate run");
        const uint64_t payload_bytes = load64(data.data() + position);
        position += 8;
        uint64_t consumed = 0;
        const int rate = 24 + 2 * option;
        while (consumed < payload_bytes) {
            if (position + 4 + 2 * rate > data.size()) throw std::runtime_error("truncated VPAIR tile payload");
            const uint32_t tile = load32(data.data() + position);
            position += 4;
            if (tile >= tile_count || matrix.options[tile] != option) throw std::runtime_error("VPAIR rate/tile mismatch");
            matrix.offsets[tile] = position;
            position += 2 * rate;
            consumed += 4 + 2 * rate;
        }
        if (consumed != payload_bytes) throw std::runtime_error("VPAIR rate run length mismatch");
    }
    if (position + 2 * size_t(rows + cols) != data.size()) throw std::runtime_error("VPAIR has missing or trailing scales");
    return matrix;
}

std::vector<float> variable_rows(const VariableMatrix& matrix, const std::vector<int16_t>& qi,
                                 const std::vector<float>& d, int nt, size_t* workspace) {
    const int n_in = matrix.cols, n_out = matrix.rows;
    if (nt <= 0 || nt > 8 || qi.size() != size_t(nt) * n_in || d.size() != size_t(nt) * (n_in / 128))
        throw std::runtime_error("invalid activation geometry");
    std::vector<float> output(size_t(nt) * n_out, 0.0f);
    int32_t wq[256];
    for (int band = 0; band < n_out / 16; ++band) {
        float acc[8][16] = {};
        for (int b = 0; b < n_in / 128; ++b) {
            float blk[8][16][4] = {};
            for (int kh = 0; kh < 4; ++kh) {
                int32_t qacc[8][16][4] = {};
                for (int k = 2 * kh; k < 2 * kh + 2; ++k) {
                    const int kt = 8 * b + k;
                    const int tile = band * (n_in / 16) + kt;
                    decode_tile_i32(matrix.data.data() + matrix.offsets[tile], 24 + 2 * matrix.options[tile], wq);
                    for (int t = 0; t < nt; ++t) {
                        const int16_t* q = qi.data() + size_t(t) * n_in + 16 * kt;
                        for (int o = 0; o < 16; ++o) {
                            qacc[t][o][0] += wq[16 * 0 + o] * q[0] + wq[16 * 1 + o] * q[1] +
                                             wq[16 * 4 + o] * q[4] + wq[16 * 5 + o] * q[5];
                            qacc[t][o][1] += wq[16 * 2 + o] * q[2] + wq[16 * 3 + o] * q[3] +
                                             wq[16 * 6 + o] * q[6] + wq[16 * 7 + o] * q[7];
                            qacc[t][o][2] += wq[16 * 8 + o] * q[8] + wq[16 * 9 + o] * q[9] +
                                             wq[16 * 12 + o] * q[12] + wq[16 * 13 + o] * q[13];
                            qacc[t][o][3] += wq[16 * 10 + o] * q[10] + wq[16 * 11 + o] * q[11] +
                                             wq[16 * 14 + o] * q[14] + wq[16 * 15 + o] * q[15];
                        }
                    }
                }
                for (int t = 0; t < nt; ++t)
                    for (int o = 0; o < 16; ++o)
                        for (int lane = 0; lane < 4; ++lane) blk[t][o][lane] += float(qacc[t][o][lane]);
            }
            for (int t = 0; t < nt; ++t) {
                const float scale = d[size_t(t) * (n_in / 128) + b] / 4096.0f;
                for (int o = 0; o < 16; ++o) {
                    const float sum = (blk[t][o][0] + blk[t][o][2]) + (blk[t][o][1] + blk[t][o][3]);
                    acc[t][o] = std::fma(sum, scale, acc[t][o]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            for (int o = 0; o < 16; ++o) output[size_t(t) * n_out + 16 * band + o] = acc[t][o];
    }
    *workspace = matrix.data.size() + matrix.offsets.size() * sizeof(size_t) + matrix.options.size() +
                 qi.size() * sizeof(int16_t) + d.size() * sizeof(float) + output.size() * sizeof(float) + sizeof(wq);
    return output;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            std::cerr << "usage: native_variable_rows CONVERTED_VPAIR OUTPUT_F32\n";
            return 2;
        }
        VariableMatrix matrix = read_vpair(argv[1]);
        std::vector<int16_t> qi(2 * matrix.cols);
        std::vector<float> d(2 * (matrix.cols / 128));
        uint32_t state = 0x12345678u;
        auto next = [&] {
            state = state * 1664525u + 1013904223u;
            return state;
        };
        for (int16_t& value : qi) value = int16_t(int(next() % 2001) - 1000);
        for (float& value : d) value = 0.5f + float(next() % 1000) / 1000.0f;
        const auto started = std::chrono::steady_clock::now();
        size_t workspace = 0;
        const auto output = variable_rows(matrix, qi, d, 2, &workspace);
        const double milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        std::ofstream file(argv[2], std::ios::binary);
        file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float));
        if (!file) throw std::runtime_error("cannot write row output");
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        std::cout << "{\"rows\":" << matrix.rows << ",\"cols\":" << matrix.cols << ",\"tokens\":2"
                  << ",\"workspace_bytes\":" << workspace << ",\"decode_ms\":" << milliseconds
                  << ",\"max_rss_kb\":" << usage.ru_maxrss << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "native_variable_rows: " << error.what() << "\n";
        return 1;
    }
}
