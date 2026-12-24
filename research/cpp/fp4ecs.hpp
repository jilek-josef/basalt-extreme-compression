#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp4ecs {

struct Matrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    bool row_independent = false;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> symbols;
    std::array<std::array<float, 16>, 256> codebooks{};
    std::array<uint8_t, 256> symbol_counts{};

    std::vector<float> weights() const;
};

Matrix decode(const uint8_t* data, size_t size);
Matrix decode(const std::vector<uint8_t>& data);
std::vector<uint8_t> read_file(const char* path);

}  // namespace fp4ecs
