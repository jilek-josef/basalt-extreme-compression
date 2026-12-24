#pragma once

#include "basalt/kernels/cpu/fp4ecr_cpu.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

inline constexpr int kFp4ecrMaxTokens = 8;

bool fp4ecr_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
size_t fp4ecr_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff);

void fp4ecr_expert_grouped(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                           const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                           const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                           void* scratch, float* out, void* stream, float swiglu_limit = 0.0f);

void fp4ecr_expert_grouped_warp(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, float swiglu_limit = 0.0f);

void fp4ecr_dequant_gu_f16(int64_t n_embd, int64_t n_ff, const void* blob, uint16_t* dst, void* stream);
void fp4ecr_dequant_down_f16(int64_t n_embd, int64_t n_ff, const void* blob, uint16_t* dst, void* stream);

}  // namespace basalt::kernels
