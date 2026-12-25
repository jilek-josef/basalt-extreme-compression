#include "basalt/kernels/cpu/vpair_reader.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace cpu = basalt::kernels::cpu;

void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "vpair_rows_test: %s\n", message);
        std::abort();
    }
}

void same_bits(const std::vector<float>& expected, const std::vector<float>& actual, const char* message) {
    require(expected.size() == actual.size() &&
            std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0, message);
}

void activation(int n_in, std::vector<int16_t>& qi, std::vector<float>& d) {
    uint32_t state = 0x12345678u;
    auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return state;
    };
    qi.resize(2 * n_in);
    d.resize(2 * (n_in / 128));
    for (int16_t& value : qi) value = int16_t(int(next() % 2001) - 1000);
    for (float& value : d) value = 0.5f + float(next() % 1000) / 1000.0f;
}

void write_u32(std::ofstream& output, uint32_t value) { output.write(reinterpret_cast<const char*>(&value), 4); }
void write_u64(std::ofstream& output, uint64_t value) { output.write(reinterpret_cast<const char*>(&value), 8); }

void write_vpair(const std::string& path, bool mixed, int first_rate = 24) {
    constexpr int rows = 128, cols = 128, tiles = 64;
    std::ofstream output(path, std::ios::binary);
    output.write("VPAIR001", 8);
    write_u32(output, rows);
    write_u32(output, cols);
    write_u32(output, tiles);
    write_u32(output, 5);
    const uint8_t alphabet[8] = {uint8_t(first_rate), uint8_t(first_rate + 2), uint8_t(first_rate + 4),
                                 uint8_t(first_rate + 6), uint8_t(first_rate + 8), 0, 0, 0};
    output.write(reinterpret_cast<const char*>(alphabet), 8);
    for (int tile = 0; tile < tiles; ++tile) {
        const uint8_t option = mixed ? tile % 5 : 2;
        output.write(reinterpret_cast<const char*>(&option), 1);
    }
    for (int option = 0; option < 5; ++option) {
        const int rate = first_rate + 2 * option;
        std::vector<uint32_t> indices;
        for (int pair = 0; pair < rows / 32; ++pair) {
            for (int kt = 0; kt < cols / 16; ++kt) {
                for (int phase = 0; phase < 2; ++phase) {
                    const uint32_t tile = (2 * pair + phase) * (cols / 16) + kt;
                    const uint8_t selected = mixed ? tile % 5 : 2;
                    if (selected == option) indices.push_back(tile);
                }
            }
        }
        write_u64(output, indices.size() * (4 + 2 * rate));
        for (uint32_t tile : indices) {
            write_u32(output, tile);
            std::vector<uint8_t> payload(2 * rate, uint8_t(tile + option));
            output.write(reinterpret_cast<const char*>(payload.data()), payload.size());
        }
    }
    std::vector<uint8_t> scales(2 * (rows + cols), 0);
    output.write(reinterpret_cast<const char*>(scales.data()), scales.size());
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    std::vector<uint8_t> data(static_cast<size_t>(size));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(data.data()), size);
    return data;
}

void expect_rejected(const std::string& name, const std::vector<uint8_t>& data) {
    const std::string path = "vpair_bad_test.vpair";
    {
        std::ofstream output(path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(data.data()), data.size());
    }
    bool rejected = false;
    try {
        (void) cpu::vpair_read(path);
    } catch (const std::exception&) {
        rejected = true;
    }
    std::remove(path.c_str());
    require(rejected, name.c_str());
}

void malformed_tests(const std::string& valid_path) {
    const std::vector<uint8_t> valid = read_file(valid_path);
    expect_rejected("short magic accepted", {'b', 'a', 'd'});
    expect_rejected("truncated header accepted", std::vector<uint8_t>(valid.begin(), valid.begin() + 20));
    expect_rejected("truncated options accepted", std::vector<uint8_t>(valid.begin(), valid.begin() + 40));
    expect_rejected("truncated scales accepted", std::vector<uint8_t>(valid.begin(), valid.end() - 1));
    std::vector<uint8_t> changed = valid;
    changed.push_back(0);
    expect_rejected("trailing byte accepted", changed);
    changed = valid;
    changed[32] = 5;
    expect_rejected("invalid rate option accepted", changed);
    changed = valid;
    changed[8] = 0;
    expect_rejected("invalid geometry accepted", changed);
    changed = valid;
    changed[96] = 1;
    expect_rejected("invalid rate-run length accepted", changed);
    changed = valid;
    changed[104] = 5;
    expect_rejected("duplicate tile accepted", changed);
    changed = valid;
    size_t position = 96;
    for (int option = 0; option < 4; ++option) {
        uint64_t bytes = 0;
        std::memcpy(&bytes, valid.data() + position, 8);
        position += 8 + bytes;
    }
    changed = valid;
    std::memset(changed.data() + position, 0, 8);
    expect_rejected("missing tile accepted", changed);
}

void random_activation(std::vector<cpu::Exl3Act>& acts, int n_in, std::mt19937& rng, bool extreme) {
    for (cpu::Exl3Act& act : acts) {
        for (int i = 0; i < n_in; ++i) {
            act.qi[i] = extreme ? (i % 2 ? -16384 : 16384) : int16_t(int32_t(rng() % 32769) - 16384);
        }
        for (int b = 0; b < n_in / 128; ++b) {
            act.d[b] = extreme && b == 0 ? 0.0f : float(rng() % 1000 + 1) / 1000.0f;
        }
    }
}

void constant_rate_tests() {
    if (!cpu::exl3_isa_ok(cpu::Exl3Isa::avx2)) return;
    constexpr int n_in = 128, n_out = 128, tiles = 64;
    std::mt19937 rng(7123);
    std::vector<cpu::Exl3Act> acts(2);
    random_activation(acts, n_in, rng, false);
    const cpu::Exl3Act* a[] = {&acts[0], &acts[1]};
    for (int rate = cpu::kStqPairMinN; rate <= cpu::kStqPairMaxN; rate += 2) {
        std::vector<uint8_t> bare(tiles * 2 * rate);
        for (uint8_t& value : bare) value = uint8_t(rng());
        std::vector<uint8_t> rates(tiles, rate);
        std::vector<size_t> offsets(tiles);
        for (int band = 0; band < 8; ++band)
            for (int kt = 0; kt < 8; ++kt)
                offsets[band * 8 + kt] = (size_t) ((band / 2) * 8 + kt) * 4 * rate + (band % 2) * 2 * rate;
        std::vector<float> expected(2 * n_out), actual(2 * n_out);
        float* out_expected[] = {expected.data(), expected.data() + n_out};
        float* out_actual[] = {actual.data(), actual.data() + n_out};
        const int type = cpu::kStqPairTypeBase + (rate - 24) / 2;
        cpu::stq_rows(cpu::Exl3Isa::scalar, type, bare.data(), n_in, a, 2, out_expected, 0, n_out);
        cpu::stq_rows_variable(cpu::Exl3Isa::scalar, bare.data(), nullptr, rates.data(), n_in, a, 2, out_actual, 0, n_out);
        same_bits(expected, actual, "constant scalar variable mismatch");
        cpu::stq_rows_variable(cpu::Exl3Isa::avx2, bare.data(), nullptr, rates.data(), n_in, a, 2, out_actual, 0, n_out);
        same_bits(expected, actual, "constant AVX2 variable mismatch");
        cpu::exl3_detail::stq_rows_variable_avx2(bare.data(), offsets.data(), rates.data(), n_in, a, 2, out_actual, 0, n_out);
        same_bits(expected, actual, "constant base AVX2 offset mismatch");
        cpu::stq_rows(cpu::Exl3Isa::avx2, type, bare.data(), n_in, a, 2, out_actual, 0, n_out);
        same_bits(expected, actual, "stock AVX2 constant control changed");
        if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx512)) {
            cpu::stq_rows(cpu::Exl3Isa::avx512, type, bare.data(), n_in, a, 2, out_actual, 0, n_out);
            same_bits(expected, actual, "stock AVX-512 constant control changed");
            cpu::stq_rows_variable(cpu::Exl3Isa::avx512, bare.data(), nullptr, rates.data(), n_in, a, 2,
                                   out_actual, 0, n_out);
            same_bits(expected, actual, "AVX-512-dispatch variable control mismatch");
        }
    }
    std::printf("vpair_rows_test: all 21 constant rates match scalar and stock SIMD controls\n");
}

void randomized_tests() {
    if (!cpu::exl3_isa_ok(cpu::Exl3Isa::avx2)) return;
    constexpr int n_in = 128, n_out = 128, tiles = 64;
    for (int seed = 0; seed < 5; ++seed) {
        std::mt19937 rng(9000 + seed);
        std::vector<uint8_t> data, rates(tiles);
        std::vector<size_t> offsets(tiles);
        for (int tile = 0; tile < tiles; ++tile) {
            const int rate = 24 + 2 * ((tile * 11 + seed * 7) % 21);
            rates[tile] = uint8_t(rate);
            offsets[tile] = data.size();
            for (int i = 0; i < 2 * rate; ++i) data.push_back(uint8_t(rng()));
        }
        std::vector<cpu::Exl3Act> acts(cpu::kExl3MaxTokens);
        random_activation(acts, n_in, rng, seed == 4);
        for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
            const cpu::Exl3Act* a[cpu::kExl3MaxTokens];
            std::vector<float> expected(nt * n_out), actual(nt * n_out);
            float* out_expected[cpu::kExl3MaxTokens];
            float* out_actual[cpu::kExl3MaxTokens];
            for (int t = 0; t < nt; ++t) {
                a[t] = &acts[t];
                out_expected[t] = expected.data() + t * n_out;
                out_actual[t] = actual.data() + t * n_out;
            }
            cpu::stq_rows_variable(cpu::Exl3Isa::scalar, data.data(), offsets.data(), rates.data(), n_in, a, nt,
                                   out_expected, 0, n_out);
            cpu::stq_rows_variable(cpu::Exl3Isa::avx2, data.data(), offsets.data(), rates.data(), n_in, a, nt,
                                   out_actual, 0, n_out);
            same_bits(expected, actual, "random mixed-rate AVX2 mismatch");
            cpu::exl3_detail::stq_rows_variable_avx2(data.data(), offsets.data(), rates.data(), n_in, a, nt,
                                                      out_actual, 0, n_out);
            same_bits(expected, actual, "random mixed-rate base AVX2 mismatch");
            for (int t = 0; t < nt; ++t) {
                if (t != 0 && t != nt / 2 && t != nt - 1) continue;
                std::vector<float> alone(n_out);
                float* single_out[] = {alone.data()};
                cpu::stq_rows_variable(cpu::Exl3Isa::avx2, data.data(), offsets.data(), rates.data(), n_in, a + t, 1,
                                       single_out, 0, n_out);
                require(std::memcmp(alone.data(), expected.data() + t * n_out, n_out * sizeof(float)) == 0,
                        "token output depends on batch position");
            }
        }
        const cpu::Exl3Act* a[] = {&acts[0], &acts[1]};
        for (const auto& range : {std::pair<int, int>{0, 16}, {16, 48}, {32, 128}, {64, 80}}) {
            std::vector<float> expected(2 * n_out, -77.0f), actual(2 * n_out, -77.0f);
            float* out_expected[] = {expected.data(), expected.data() + n_out};
            float* out_actual[] = {actual.data(), actual.data() + n_out};
            cpu::stq_rows_variable(cpu::Exl3Isa::scalar, data.data(), offsets.data(), rates.data(), n_in, a, 2,
                                   out_expected, range.first, range.second);
            cpu::stq_rows_variable(cpu::Exl3Isa::avx2, data.data(), offsets.data(), rates.data(), n_in, a, 2,
                                   out_actual, range.first, range.second);
            same_bits(expected, actual, "row-range AVX2 mismatch");
        }
    }
    std::printf("vpair_rows_test: randomized mixed rates, q15 extremes, token positions and row ranges are bit-exact\n");
}

void self_test() {
    const std::string path = "vpair_rows_test.vpair";
    write_vpair(path, true);
    std::vector<int16_t> qi;
    std::vector<float> d;
    activation(128, qi, d);
    std::vector<float> output(2 * 128);
    size_t workspace = 0;
    char error[256];
    if (vpair_rows_file(path.c_str(), qi.data(), d.data(), 2, output.data(), &workspace, error, sizeof error) != 0 ||
        workspace == 0) {
        std::fprintf(stderr, "vpair_rows_file failed: %s\n", error);
        std::abort();
    }
    require(vpair_rows_file(path.c_str(), qi.data(), d.data(), 0, output.data(), &workspace, error, sizeof error) != 0,
            "zero-token call accepted");
    require(vpair_rows_file(path.c_str(), qi.data(), d.data(), 9, output.data(), &workspace, error, sizeof error) != 0,
            "oversized token call accepted");
    std::printf("vpair_rows_test: mixed-rate C API passed, workspace %zu bytes\n", workspace);
    const std::string alternate_path = "vpair_alternate_test.vpair";
    write_vpair(alternate_path, true, 32);
    cpu::VpairMatrix alternate = cpu::vpair_read(alternate_path);
    require(alternate.data[24] == 32 && alternate.data[25] == 34 && alternate.data[26] == 36 &&
            alternate.data[27] == 38 && alternate.data[28] == 40, "32-40 alphabet rejected");
    workspace = 0;
    if (vpair_rows_file(alternate_path.c_str(), qi.data(), d.data(), 2, output.data(), &workspace, error, sizeof error) != 0 ||
        workspace == 0) {
        std::fprintf(stderr, "vpair_rows_file alternate alphabet failed: %s\n", error);
        std::abort();
    }
    std::printf("vpair_rows_test: 32-40 alphabet and row execution passed\n");
    const std::string constant_path = "vpair_constant_test.vpair";
    write_vpair(constant_path, false);
    cpu::VpairMatrix matrix = cpu::vpair_read(constant_path);
    cpu::Exl3Act activation_data[2]{};
    for (int t = 0; t < 2; ++t) {
        std::memcpy(activation_data[t].qi, qi.data() + 128 * t, 128 * sizeof(int16_t));
        activation_data[t].d[0] = d[t];
    }
    cpu::Exl3Act const* a[] = {&activation_data[0], &activation_data[1]};
    float* outputs[] = {output.data(), output.data() + 128};
    std::vector<uint8_t> bare(64 * 56);
    size_t bare_index = 0;
    for (int pair = 0; pair < 4; ++pair)
        for (int kt = 0; kt < 8; ++kt)
            for (int phase = 0; phase < 2; ++phase) {
                const size_t tile = (2 * pair + phase) * 8 + kt;
                std::memcpy(bare.data() + bare_index++ * 56, matrix.data.data() + matrix.offsets[tile], 56);
            }
    cpu::stq_rows(cpu::Exl3Isa::scalar, cpu::kStqPairTypeBase + 2, bare.data(), 128, a, 2, outputs, 0, 128);
    std::vector<float> expected = output;
    std::vector<uint8_t> rates(64, 28);
    cpu::stq_rows_variable(cpu::Exl3Isa::scalar, matrix.data.data(), matrix.offsets.data(), rates.data(), 128, a, 2,
                           outputs, 0, 128);
    same_bits(expected, output, "constant-rate scalar parity failed");
    cpu::stq_rows_variable(cpu::Exl3Isa::avx2, matrix.data.data(), matrix.offsets.data(), rates.data(), 128, a, 2,
                           outputs, 0, 128);
    same_bits(expected, output, "constant-rate AVX2 parity failed");
    std::printf("vpair_rows_test: mixed container and constant-rate parity passed\n");
    malformed_tests(path);
    std::printf("vpair_rows_test: malformed inputs rejected\n");
    constant_rate_tests();
    randomized_tests();
    std::remove(path.c_str());
    std::remove(alternate_path.c_str());
    std::remove(constant_path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        self_test();
        return 0;
    }
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: vpair_rows_test CONVERTED_VPAIR OUTPUT_F32 [OUTPUT_SCALES]\n");
        return 2;
    }
    cpu::VpairMatrix matrix = cpu::vpair_read(argv[1]);
    std::vector<int16_t> qi;
    std::vector<float> d;
    activation(matrix.cols, qi, d);
    std::vector<float> output(2 * matrix.rows);
    size_t workspace = 0;
    char error[256];
    if (vpair_rows_file(argv[1], qi.data(), d.data(), 2, output.data(), &workspace, error, sizeof error) != 0) {
        std::fprintf(stderr, "vpair_rows_file failed: %s\n", error);
        return 1;
    }
    std::ofstream file(argv[2], std::ios::binary);
    file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float));
    if (argc == 4) {
        std::ofstream scales(argv[3], std::ios::binary);
        scales.write(reinterpret_cast<const char*>(matrix.scales.data()), matrix.scales.size());
    }
    std::printf("{\"workspace_bytes\":%zu}\n", workspace);
    return 0;
}
