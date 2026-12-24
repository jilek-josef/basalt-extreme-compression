#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

struct VpairMatrix {
    int rows = 0, cols = 0;
    std::vector<uint8_t> data;
    std::vector<size_t> offsets;
    std::vector<uint8_t> options;
    std::vector<uint8_t> scales;
};

VpairMatrix vpair_read(const std::string& path);

}  // namespace basalt::kernels::cpu

extern "C" int vpair_rows_file(const char* path, const int16_t* qi, const float* d, int nt, float* out,
                               size_t* workspace_bytes, char* error, size_t error_size);
