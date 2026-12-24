#include "fp4ecs.hpp"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
void write_vector(const std::string& path, const std::vector<T>& values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open output");
    out.write(reinterpret_cast<const char*>(values.data()), std::streamsize(values.size() * sizeof(T)));
    if (!out) throw std::runtime_error("cannot write output");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: fp4ecs_decoder INPUT [--symbols-out PATH] [--weights-out PATH] [--benchmark N]\n";
        return 2;
    }
    try {
        std::string symbols_out;
        std::string weights_out;
        int benchmark = 1;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--symbols-out" && i + 1 < argc) symbols_out = argv[++i];
            else if (arg == "--weights-out" && i + 1 < argc) weights_out = argv[++i];
            else if (arg == "--benchmark" && i + 1 < argc) benchmark = std::stoi(argv[++i]);
            else throw std::runtime_error("unknown or incomplete option: " + arg);
        }
        if (benchmark <= 0) throw std::runtime_error("benchmark count must be positive");
        const auto input = fp4ecs::read_file(argv[1]);
        fp4ecs::Matrix matrix;
        const auto start = std::chrono::steady_clock::now();
        double checksum = 0.0;
        for (int i = 0; i < benchmark; ++i) {
            matrix = fp4ecs::decode(input);
            const auto reconstructed = matrix.weights();
            checksum += reconstructed.empty() ? 0.0 : reconstructed[(i * 997) % reconstructed.size()];
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!symbols_out.empty()) write_vector(symbols_out, matrix.symbols);
        if (!weights_out.empty()) {
            const auto weights = matrix.weights();
            write_vector(weights_out, weights);
        }
        const double weights = double(matrix.rows) * matrix.cols;
        std::cout << std::setprecision(10)
                  << "{\"rows\":" << matrix.rows
                  << ",\"cols\":" << matrix.cols
                  << ",\"row_independent\":" << (matrix.row_independent ? "true" : "false")
                  << ",\"compressed_bytes\":" << input.size()
                  << ",\"actual_bpw\":" << 8.0 * input.size() / weights
                  << ",\"decode_seconds_total\":" << seconds
                  << ",\"decode_ms_per_call\":" << seconds * 1000.0 / benchmark
                  << ",\"compressed_mib_per_second\":" << input.size() * benchmark / seconds / 1048576.0
                  << ",\"decoded_gweights_per_second\":" << weights * benchmark / seconds / 1e9
                  << ",\"checksum\":" << checksum << "}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "fp4ecs_decoder: " << e.what() << '\n';
        return 1;
    }
}
