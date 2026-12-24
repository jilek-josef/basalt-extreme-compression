#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>

namespace basalt::kernels::cpu {

inline constexpr int kFp4ecrType = 216;
inline bool fp4ecr_supported(int type) noexcept { return type == kFp4ecrType; }

void fp4ecr_gu_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* ff,
                    int r0, int r1);
void fp4ecr_down_rows(const NativeFmt& f, const uint8_t* blob, const float* const* act, int nt, float* const* out,
                      int r0, int r1);

}  // namespace basalt::kernels::cpu
