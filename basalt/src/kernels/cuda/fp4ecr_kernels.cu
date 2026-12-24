#include "basalt/kernels/fp4ecr_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr uint32_t kTotal = 4096;
constexpr uint32_t kInitial = 1u << 23;
constexpr int kMaxTokens = kFp4ecrMaxTokens;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ uint16_t u16(const uint8_t* p) { return uint16_t(p[0]) | uint16_t(p[1]) << 8; }
__device__ uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}
__device__ uint64_t u64(const uint8_t* p) { return uint64_t(u32(p)) | uint64_t(u32(p + 4)) << 32; }

size_t align_256(size_t n) { return (n + 255) & ~size_t(255); }

struct Role {
    const uint8_t* data;
    uint32_t rows, cols;
    size_t row_table, scale_start, code_start;
    uint64_t scale_bytes, code_bytes;
};

__device__ Role role(const uint8_t* data) {
    Role r{};
    r.data = data;
    r.rows = u32(data + 8);
    r.cols = u32(data + 12);
    const uint32_t contexts = u32(data + 16);
    r.scale_bytes = u64(data + 24);
    r.code_bytes = u64(data + 32);
    r.row_table = 40 + 512 + 514 + 1024 + 100 * size_t(contexts);
    r.scale_start = r.row_table + 8 * size_t(r.rows);
    r.code_start = r.scale_start + r.scale_bytes;
    return r;
}

__device__ const uint8_t* record(const Role& role, uint8_t scale) {
    const uint32_t offset = u32(role.data + 40 + 512 + 514 + 4 * scale);
    return role.data + offset;
}

struct Rans {
    const uint8_t* data;
    size_t size, position = 4;
    uint32_t state;
    bool ok;

    __device__ Rans(const uint8_t* p, size_t n) : data(p), size(n), ok(n >= 4) {
        if (ok) state = u32(data);
        else state = 0;
    }
    __device__ void renormalize() {
        while (ok && state < kInitial) {
            if (position >= size) {
                ok = false;
                break;
            }
            state = state << 8 | data[position++];
        }
    }
    __device__ void finish() { ok = ok && position == size && state == kInitial; }
};

__device__ uint16_t symbol_for(uint32_t slot, const uint8_t* cumulative, int count) {
    int lo = 0, hi = count;
    while (lo < hi) {
        const int middle = (lo + hi) >> 1;
        if (u16(cumulative + 2 * (middle + 1)) <= slot) lo = middle + 1;
        else hi = middle;
    }
    return uint16_t(lo);
}

__device__ void decode_row(const Role& role, uint32_t row, const float* const* act, int nt, float* sums,
                           uint16_t* half_out, bool* ok) {
    for (int t = 0; t < nt; ++t) sums[t] = 0.0f;
    const size_t entry = role.row_table + 8 * size_t(row);
    const uint32_t scale_offset = u32(role.data + entry), code_offset = u32(role.data + entry + 4);
    const uint32_t next_scale = row + 1 < role.rows ? u32(role.data + entry + 8) : uint32_t(role.scale_bytes);
    const uint32_t next_code = row + 1 < role.rows ? u32(role.data + entry + 12) : uint32_t(role.code_bytes);
    if (scale_offset > next_scale || next_scale > role.scale_bytes || code_offset > next_code || next_code > role.code_bytes) {
        *ok = false;
        return;
    }
    uint8_t scale_values[160];
    Rans scales(role.data + role.scale_start + scale_offset, next_scale - scale_offset);
    const uint32_t blocks = role.cols / 32;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t slot = scales.state & (kTotal - 1);
        const uint16_t symbol = symbol_for(slot, role.data + 40 + 512, 256);
        scale_values[i] = uint8_t(symbol);
        const uint16_t freq = u16(role.data + 40 + 2 * symbol);
        const uint16_t cumulative = u16(role.data + 40 + 512 + 2 * symbol);
        scales.state = freq * (scales.state >> 12) + slot - cumulative;
        scales.renormalize();
    }
    scales.finish();
    Rans codes(role.data + role.code_start + code_offset, next_code - code_offset);
    for (uint32_t i = 0; i < role.cols; ++i) {
        const uint8_t scale = scale_values[i / 32];
        const uint8_t* rec = record(role, scale);
        const uint32_t slot = codes.state & (kTotal - 1);
        const uint16_t symbol = symbol_for(slot, rec + 34, 16);
        const uint16_t freq = u16(rec + 2 + 2 * symbol);
        const uint16_t cumulative = u16(rec + 34 + 2 * symbol);
        const float centroid = __half2float(__ushort_as_half(u16(rec + 68 + 2 * symbol)));
        const float weight = centroid * ldexpf(1.0f, int(scale) - 127);
        if (half_out) half_out[i] = __half_as_ushort(__float2half_rn(weight));
        else for (int t = 0; t < nt; ++t) sums[t] += weight * act[t][i];
        codes.state = freq * (codes.state >> 12) + slot - cumulative;
        codes.renormalize();
    }
    codes.finish();
    *ok = *ok && scales.ok && codes.ok;
}

__device__ uint16_t scale_symbol_warp(uint32_t slot, const uint8_t* freq, const uint8_t* cumulative,
                                      uint16_t& selected_freq, uint16_t& selected_cumulative) {
    const int lane = threadIdx.x & 31;
    uint16_t symbol = 0;
    for (int base = 0; base < 256; base += 32) {
        const int i = base + lane;
        const uint16_t f = u16(freq + 2 * i);
        const uint16_t c = u16(cumulative + 2 * i);
        const int count = __popc(__ballot_sync(0xffffffffu, slot >= c));
        if (count > 0) {
            symbol = uint16_t(base + count - 1);
            selected_freq = __shfl_sync(0xffffffffu, f, count - 1);
            selected_cumulative = __shfl_sync(0xffffffffu, c, count - 1);
        }
        if (count < 32) break;
    }
    return symbol;
}

template <int NT>
__device__ void decode_row_warp(const Role& role, uint32_t row, const float* const* act, float* sums, bool* ok) {
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < NT; ++t) sums[t] = 0.0f;
    const size_t entry = role.row_table + 8 * size_t(row);
    const uint32_t scale_offset = u32(role.data + entry), code_offset = u32(role.data + entry + 4);
    const uint32_t next_scale = row + 1 < role.rows ? u32(role.data + entry + 8) : uint32_t(role.scale_bytes);
    const uint32_t next_code = row + 1 < role.rows ? u32(role.data + entry + 12) : uint32_t(role.code_bytes);
    if (scale_offset > next_scale || next_scale > role.scale_bytes || code_offset > next_code || next_code > role.code_bytes) {
        *ok = false;
        return;
    }
    uint8_t scale_values[5];
    Rans scales(role.data + role.scale_start + scale_offset, next_scale - scale_offset);
    const uint32_t blocks = role.cols / 32;
    for (uint32_t i = 0; i < blocks; ++i) {
        const uint32_t slot = scales.state & (kTotal - 1);
        uint16_t freq, cumulative;
        const uint16_t symbol = scale_symbol_warp(slot, role.data + 40, role.data + 40 + 512, freq, cumulative);
        if ((i & 31) == lane) scale_values[i >> 5] = uint8_t(symbol);
        scales.state = freq * (scales.state >> 12) + slot - cumulative;
        scales.renormalize();
    }
    scales.finish();
    Rans codes(role.data + role.code_start + code_offset, next_code - code_offset);
    for (uint32_t block = 0; block < blocks; ++block) {
        const int scale = __shfl_sync(0xffffffffu, int(scale_values[block >> 5]), block & 31);
        const uint8_t* rec = record(role, uint8_t(scale));
        const unsigned int freq_lane = lane < 16 ? u16(rec + 2 + 2 * lane) : 0;
        const unsigned int cumulative_lane = lane < 16 ? u16(rec + 34 + 2 * lane) : 0;
        const unsigned int centroid_lane = lane < 16 ? u16(rec + 68 + 2 * lane) : 0;
        float weight = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const uint32_t slot = codes.state & (kTotal - 1);
            const int symbol = __popc(__ballot_sync(0xffffffffu, slot >= cumulative_lane) & 0xffffu) - 1;
            const uint16_t freq = __shfl_sync(0xffffffffu, freq_lane, symbol);
            const uint16_t cumulative = __shfl_sync(0xffffffffu, cumulative_lane, symbol);
            const uint16_t centroid = __shfl_sync(0xffffffffu, centroid_lane, symbol);
            if (lane == j) weight = __half2float(__ushort_as_half(centroid)) * ldexpf(1.0f, scale - 127);
            codes.state = freq * (codes.state >> 12) + slot - cumulative;
            codes.renormalize();
        }
        for (int t = 0; t < NT; ++t) sums[t] += weight * act[t][block * 32 + lane];
    }
    codes.finish();
    *ok = *ok && scales.ok && codes.ok;
    for (int t = 0; t < NT; ++t)
        for (int offset = 16; offset; offset >>= 1) sums[t] += __shfl_xor_sync(0xffffffffu, sums[t], offset);
}

template <int NT>
__global__ void gu_warp_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_tok,
                               const float* x, float* h, int n_embd, int n_ff, float limit, int* error) {
    const int group = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_ff) return;
    const int first = grp_start[group], last = grp_start[group + 1], nt = last - first;
    if (nt > kMaxTokens) {
        if (lane == 0) atomicExch(error, row + 1);
        return;
    }
    if (nt == 0) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[group];
    const Role gate = role(blob + u32(blob + 8));
    const Role up = role(blob + u32(blob + 12));
    const float* acts[NT];
    float gs[NT] = {}, us[NT] = {};
    for (int t = 0; t < NT; ++t) acts[t] = x + (size_t) ent_tok[first + min(t, nt - 1)] * n_embd;
    bool ok = true;
    decode_row_warp<NT>(gate, row, acts, gs, &ok);
    decode_row_warp<NT>(up, row, acts, us, &ok);
    if (!ok) {
        if (lane == 0) atomicExch(error, row + 1);
        return;
    }
    if (lane == 0)
        for (int e = first; e < last; ++e) {
            float g = gs[e - first], u = us[e - first];
            if (limit > 0.0f) {
                g = fminf(g, limit);
                u = fmaxf(fminf(u, limit), -limit);
            }
            h[(size_t) e * n_ff + row] = g / (1.0f + expf(-g)) * u;
        }
}

template <int NT>
__global__ void down_warp_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_dst,
                                 const float* h, float* out, int n_embd, int n_ff, int* error) {
    const int group = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n_embd) return;
    const int first = grp_start[group], last = grp_start[group + 1], nt = last - first;
    if (nt > kMaxTokens) {
        if (lane == 0) atomicExch(error, row + 1);
        return;
    }
    if (nt == 0) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[group];
    const Role down = role(blob + u32(blob + 16));
    const float* acts[NT];
    float sums[NT] = {};
    for (int t = 0; t < NT; ++t) acts[t] = h + (size_t) (first + min(t, nt - 1)) * n_ff;
    bool ok = true;
    decode_row_warp<NT>(down, row, acts, sums, &ok);
    if (!ok) {
        if (lane == 0) atomicExch(error, row + 1);
        return;
    }
    if (lane == 0)
        for (int e = first; e < last; ++e) out[(size_t) ent_dst[e] * n_embd + row] = sums[e - first];
}

template <int NT>
void warp_launch(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                 void* scratch, float* out, cudaStream_t st, float limit) {
    float* h = (float*) scratch;
    int* error = (int*) ((uint8_t*) scratch + align_256((size_t) cap_entries * n_ff * sizeof(float)));
    cudaMemsetAsync(error, 0, sizeof(int), st);
    gu_warp_kernel<NT><<<dim3((unsigned) ((n_ff + 7) / 8), (unsigned) cap_groups), 256, 0, st>>>(
        grp_ptr, grp_start, ent_tok, x, h, (int) n_embd, (int) n_ff, limit, error);
    down_warp_kernel<NT><<<dim3((unsigned) ((n_embd + 7) / 8), (unsigned) cap_groups), 256, 0, st>>>(
        grp_ptr, grp_start, ent_dst, h, out, (int) n_embd, (int) n_ff, error);
}

void grouped_warp(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                  int64_t cap_entries, const float* x, void* scratch, float* out, void* stream, float limit) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if (cap_entries == 1)
        warp_launch<1>(n_embd, n_ff, grp_ptr, grp_start, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out, st, limit);
    else if (cap_entries == 2)
        warp_launch<2>(n_embd, n_ff, grp_ptr, grp_start, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out, st, limit);
    else if (cap_entries <= 4)
        warp_launch<4>(n_embd, n_ff, grp_ptr, grp_start, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out, st, limit);
    else
        warp_launch<8>(n_embd, n_ff, grp_ptr, grp_start, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out, st, limit);
    (void) n_groups;
    check("fp4ecr_expert_grouped_warp");
}

__global__ void dequant_gu_kernel(const uint8_t* blob, uint16_t* dst, int n_embd, int n_ff, int* error) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_ff) return;
    const Role gate = role(blob + u32(blob + 8));
    const Role up = role(blob + u32(blob + 12));
    bool ok = true;
    decode_row(gate, row, nullptr, 0, nullptr, dst + 2 * (size_t) row * n_embd, &ok);
    decode_row(up, row, nullptr, 0, nullptr, dst + (2 * (size_t) row + 1) * n_embd, &ok);
    if (!ok) atomicExch(error, 1);
}

__global__ void dequant_down_kernel(const uint8_t* blob, uint16_t* dst, int n_embd, int n_ff, int* error) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n_embd) return;
    const Role down = role(blob + u32(blob + 16));
    bool ok = true;
    decode_row(down, row, nullptr, 0, nullptr, dst + (size_t) row * n_ff, &ok);
    if (!ok) atomicExch(error, 1);
}

}  // namespace

bool fp4ecr_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return cpu::fp4ecr_supported(gu_type) && cpu::fp4ecr_supported(d_type) && n_embd > 0 && n_ff > 0 &&
           n_embd <= 5120 && n_ff <= 5120 && n_embd % 32 == 0 && n_ff % 32 == 0;
}

size_t fp4ecr_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) {
    return align_256((size_t) cap_entries * n_ff * sizeof(float)) + align_256(sizeof(int));
}

void fp4ecr_expert_grouped(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                           const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                           const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                           void* scratch, float* out, void* stream, float swiglu_limit) {
    grouped_warp(n_embd, n_ff, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out,
                 stream, swiglu_limit);
}

void fp4ecr_expert_grouped_warp(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const float* x,
                                void* scratch, float* out, void* stream, float swiglu_limit) {
    grouped_warp(n_embd, n_ff, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x, scratch, out,
                 stream, swiglu_limit);
}

void fp4ecr_dequant_gu_f16(int64_t n_embd, int64_t n_ff, const void* blob, uint16_t* dst, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    int* error = nullptr;
    cudaMallocAsync(&error, sizeof(int), st);
    cudaMemsetAsync(error, 0, sizeof(int), st);
    dequant_gu_kernel<<<(unsigned) ((n_ff + 127) / 128), 128, 0, st>>>((const uint8_t*) blob, dst, (int) n_embd,
                                                                       (int) n_ff, error);
    cudaFreeAsync(error, st);
    check("fp4ecr_dequant_gu_f16");
}

void fp4ecr_dequant_down_f16(int64_t n_embd, int64_t n_ff, const void* blob, uint16_t* dst, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    int* error = nullptr;
    cudaMallocAsync(&error, sizeof(int), st);
    cudaMemsetAsync(error, 0, sizeof(int), st);
    dequant_down_kernel<<<(unsigned) ((n_embd + 127) / 128), 128, 0, st>>>((const uint8_t*) blob, dst, (int) n_embd,
                                                                           (int) n_ff, error);
    cudaFreeAsync(error, st);
    check("fp4ecr_dequant_down_f16");
}

}  // namespace basalt::kernels
