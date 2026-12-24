#include "basalt/kernels/cpu/vpair_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Timing {
    double milliseconds = 0.0;
    double gb_per_second = 0.0;
    std::vector<double> samples;
};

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

Timing timing_from_samples(std::vector<double> samples, size_t bytes) {
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double ms = sorted[sorted.size() / 2];
    return {ms, bytes / ms / 1e6, std::move(samples)};
}

template<class F>
Timing time_calls(int iterations, size_t bytes, F&& call) {
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto started = std::chrono::steady_clock::now();
        call();
        samples.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
    }
    return timing_from_samples(std::move(samples), bytes);
}

template<class A, class B>
std::pair<Timing, Timing> time_abba(int iterations, size_t bytes, A&& scalar, B&& vector) {
    std::vector<double> a, b;
    for (int i = 0; i < iterations; ++i) {
        for (int pass = 0; pass < 2; ++pass) {
            const auto a0 = std::chrono::steady_clock::now();
            scalar();
            const auto b0 = std::chrono::steady_clock::now();
            a.push_back(std::chrono::duration<double, std::milli>(b0 - a0).count());
            vector();
            const auto b1 = std::chrono::steady_clock::now();
            b.push_back(std::chrono::duration<double, std::milli>(b1 - b0).count());
            vector();
            const auto a1 = std::chrono::steady_clock::now();
            b.push_back(std::chrono::duration<double, std::milli>(a1 - b1).count());
            scalar();
            const auto a2 = std::chrono::steady_clock::now();
            a.push_back(std::chrono::duration<double, std::milli>(a2 - a1).count());
        }
    }
    return {timing_from_samples(std::move(a), bytes), timing_from_samples(std::move(b), bytes)};
}

void print_samples(const char* name, const Timing& scalar, const Timing& vector) {
    std::printf("\"%s_scalar_samples_ms\":[", name);
    for (size_t i = 0; i < scalar.samples.size(); ++i) std::printf("%s%.6f", i ? "," : "", scalar.samples[i]);
    std::printf("],\"%s_avx2_samples_ms\":[", name);
    for (size_t i = 0; i < vector.samples.size(); ++i) std::printf("%s%.6f", i ? "," : "", vector.samples[i]);
    std::printf("]");
}

void constant_control(int iterations) {
    constexpr int n_in = 5120, n_out = 2304, tiles = n_in / 16 * (n_out / 16), rate = 28;
    std::vector<uint8_t> bare(size_t(tiles) * (2 * rate), 0);
    std::vector<size_t> offsets(tiles);
    std::vector<uint8_t> options(tiles, rate);
    std::vector<int16_t> qi;
    std::vector<float> d;
    activation(n_in, qi, d);
    basalt::kernels::cpu::Exl3Act acts[2];
    for (int t = 0; t < 2; ++t) {
        std::memcpy(acts[t].qi, qi.data() + t * n_in, n_in * sizeof(int16_t));
        std::memcpy(acts[t].d, d.data() + t * (n_in / 128), (n_in / 128) * sizeof(float));
    }
    basalt::kernels::cpu::Exl3Act const* a[] = {&acts[0], &acts[1]};
    std::vector<float> output(2 * n_out);
    float* out[] = {output.data(), output.data() + n_out};
    for (size_t tile = 0; tile < offsets.size(); ++tile) offsets[tile] = tile * (2 * rate);
    basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::scalar, bare.data(), offsets.data(),
                                            options.data(), n_in, a, 2, out, 0, n_out);
    const std::vector<float> expected = output;
    std::vector<float> actual(2 * n_out);
    float* vector_out[] = {actual.data(), actual.data() + n_out};
    const auto timings = time_abba(iterations, bare.size(), [&] {
        basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::scalar, bare.data(), offsets.data(),
                                                options.data(), n_in, a, 2, out, 0, n_out);
    }, [&] {
        basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::avx2, bare.data(), offsets.data(),
                                                options.data(), n_in, a, 2, vector_out, 0, n_out);
    });
    const Timing& variable = timings.first;
    const Timing& variable_avx2 = timings.second;
    if (std::memcmp(expected.data(), actual.data(), output.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "constant-rate AVX2 parity failed\n");
        std::abort();
    }
    const Timing single = time_calls(iterations, bare.size(), [&] {
        basalt::kernels::cpu::stq_rows(basalt::kernels::cpu::Exl3Isa::scalar,
                                       basalt::kernels::cpu::kStqPairTypeBase + 2, bare.data(), n_in, a, 2, out, 0, n_out);
    });
    if (std::memcmp(expected.data(), output.data(), output.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "constant-rate parity failed\n");
        std::abort();
    }
    const Timing avx2 = time_calls(iterations, bare.size(), [&] {
        basalt::kernels::cpu::stq_rows(basalt::kernels::cpu::Exl3Isa::avx2,
                                       basalt::kernels::cpu::kStqPairTypeBase + 2, bare.data(), n_in, a, 2, out, 0, n_out);
    });
    const Timing avx512 = time_calls(iterations, bare.size(), [&] {
        basalt::kernels::cpu::stq_rows(basalt::kernels::cpu::Exl3Isa::avx512,
                                       basalt::kernels::cpu::kStqPairTypeBase + 2, bare.data(), n_in, a, 2, out, 0, n_out);
    });
    std::printf("{\"constant_scalar_variable_ms\":%.6f,\"constant_avx2_variable_ms\":%.6f,"
                "\"constant_single_scalar_ms\":%.6f,\"constant_variable_gb_s\":%.6f,"
                "\"constant_avx2_variable_gb_s\":%.6f,\"constant_single_gb_s\":%.6f,"
                "\"constant_single_avx2_ms\":%.6f,\"constant_single_avx512_ms\":%.6f,"
                "\"constant_single_avx2_gb_s\":%.6f,\"constant_single_avx512_gb_s\":%.6f,",
                variable.milliseconds, variable_avx2.milliseconds, single.milliseconds, variable.gb_per_second,
                variable_avx2.gb_per_second, single.gb_per_second, avx2.milliseconds, avx512.milliseconds,
                avx2.gb_per_second, avx512.gb_per_second);
    print_samples("constant_abba", variable, variable_avx2);
    std::printf("}\n");
}

void variable_benchmark(const std::string& path, int iterations) {
    basalt::kernels::cpu::VpairMatrix matrix = basalt::kernels::cpu::vpair_read(path);
    std::vector<int16_t> qi;
    std::vector<float> d;
    activation(matrix.cols, qi, d);
    basalt::kernels::cpu::Exl3Act acts[2];
    for (int t = 0; t < 2; ++t) {
        std::memcpy(acts[t].qi, qi.data() + t * matrix.cols, matrix.cols * sizeof(int16_t));
        std::memcpy(acts[t].d, d.data() + t * (matrix.cols / 128), (matrix.cols / 128) * sizeof(float));
    }
    basalt::kernels::cpu::Exl3Act const* a[] = {&acts[0], &acts[1]};
    std::vector<float> output(2 * matrix.rows);
    float* out[] = {output.data(), output.data() + matrix.rows};
    std::vector<uint8_t> rates(matrix.options.size());
    for (size_t tile = 0; tile < rates.size(); ++tile) rates[tile] = uint8_t(24 + 2 * matrix.options[tile]);
    basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::scalar, matrix.data.data(),
                                            matrix.offsets.data(), rates.data(), matrix.cols, a, 2, out, 0, matrix.rows);
    const std::vector<float> expected = output;
    std::vector<float> actual(2 * matrix.rows);
    float* vector_out[] = {actual.data(), actual.data() + matrix.rows};
    const auto timings = time_abba(iterations, matrix.data.size(), [&] {
        basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::scalar, matrix.data.data(),
                                                matrix.offsets.data(), rates.data(), matrix.cols, a, 2, out, 0, matrix.rows);
    }, [&] {
        basalt::kernels::cpu::stq_rows_variable(basalt::kernels::cpu::Exl3Isa::avx2, matrix.data.data(),
                                                matrix.offsets.data(), rates.data(), matrix.cols, a, 2, vector_out, 0, matrix.rows);
    });
    const Timing& timing = timings.first;
    const Timing& vector = timings.second;
    if (std::memcmp(expected.data(), actual.data(), output.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "mixed-rate AVX2 parity failed\n");
        std::abort();
    }
    const size_t workspace = matrix.data.size() + matrix.offsets.size() * sizeof(size_t) + matrix.options.size() +
                             matrix.scales.size() + sizeof(acts) + output.size() * sizeof(float) + rates.size() +
                             sizeof(a) + sizeof(out);
    std::printf("{\"mixed_scalar_variable_ms\":%.6f,\"mixed_scalar_variable_gb_s\":%.6f,"
                "\"mixed_avx2_variable_ms\":%.6f,\"mixed_avx2_variable_gb_s\":%.6f,\"workspace_bytes\":%zu,",
                timing.milliseconds, timing.gb_per_second, vector.milliseconds, vector.gb_per_second, workspace);
    print_samples("mixed_abba", timing, vector);
    std::printf("}\n");
}

}  // namespace

int main(int argc, char** argv) {
    const int iterations = argc > 1 ? std::stoi(argv[1]) : 5;
    constant_control(iterations);
    if (argc > 2) variable_benchmark(argv[2], iterations);
    return 0;
}
