#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace {

struct SideSums {
    double energy;
    double error;
    double dot;
    double norm;
};

__device__ __forceinline__ double tree8(const double values[8]) {
    return ((values[0] + values[1]) + (values[2] + values[3])) +
           ((values[4] + values[5]) + (values[6] + values[7]));
}

__device__ __forceinline__ SideSums side_half(const float* x, const uint16_t* states,
                                               const float* w0, const float* w1, const int* inverse,
                                               int offset) {
    double energy[8] = {}, error[8] = {}, dot[8] = {}, norm[8] = {};
#pragma unroll
    for (int i = 0; i < 128; ++i) {
        const int index = offset + i;
        const int position = inverse[index];
        const int state = states[position >> 1];
        const double original = x[index];
        const double value = (position & 1) ? w1[state] : w0[state];
        const double delta = value - original;
        energy[i & 7] += original * original;
        error[i & 7] += delta * delta;
        dot[i & 7] += original * value;
        norm[i & 7] += value * value;
    }
    return {tree8(energy), tree8(error), tree8(dot), tree8(norm)};
}

__device__ __forceinline__ SideSums side_sums(const float* x, const uint16_t* states,
                                               const float* w0, const float* w1, const int* inverse) {
    const SideSums first = side_half(x, states, w0, w1, inverse, 0);
    const SideSums second = side_half(x, states, w0, w1, inverse, 128);
    return {first.energy + second.energy, first.error + second.error,
            first.dot + second.dot, first.norm + second.norm};
}

__global__ void select_kernel(const float* original, const uint16_t* full_states, const uint16_t* short_states,
                              size_t tile_count, double cosine_weight, const float* w0, const float* w1,
                              const int* permutation, const int* inverse_permutation,
                              uint16_t* selected_states, float* selected_tiles,
                              double* full_scores, double* short_scores, int* changed) {
    const size_t tile = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tile >= tile_count) return;
    const float* x = original + tile * 256;
    const uint16_t* full = full_states + tile * 128;
    const uint16_t* shortened = short_states + tile * 128;
    const SideSums full_metrics = side_sums(x, full, w0, w1, inverse_permutation);
    const SideSums short_metrics = side_sums(x, shortened, w0, w1, inverse_permutation);
    const double energy = full_metrics.energy;
    const double full_error = full_metrics.error;
    const double short_error = short_metrics.error;
    const double full_dot = full_metrics.dot;
    const double short_dot = short_metrics.dot;
    const double full_norm = full_metrics.norm;
    const double short_norm = short_metrics.norm;
    auto score = [cosine_weight, energy](double error, double dot, double norm) {
        const double mse = energy > 0.0 ? error / energy : 0.0;
        const double denominator = sqrt(energy * norm);
        const double cosine = denominator > 0.0 ? fmax(-1.0, fmin(1.0, dot / denominator)) : 1.0;
        return mse + cosine_weight * (1.0 - cosine);
    };
    const double full_score = score(full_error, full_dot, full_norm);
    const double short_score = score(short_error, short_dot, short_norm);
    const bool use_full = full_score < short_score;
    const uint16_t* chosen = use_full ? full : shortened;
    full_scores[tile] = full_score;
    short_scores[tile] = short_score;
    if (use_full) atomicAdd(changed, 1);
    for (int j = 0; j < 128; ++j) {
        const int state = chosen[j];
        selected_states[tile * 128 + j] = state;
        selected_tiles[tile * 256 + permutation[2 * j]] = w0[state];
        selected_tiles[tile * 256 + permutation[2 * j + 1]] = w1[state];
    }
}

struct Context {
    float* original = nullptr;
    uint16_t* full_states = nullptr;
    uint16_t* short_states = nullptr;
    uint16_t* selected_states = nullptr;
    float* selected_tiles = nullptr;
    double* full_scores = nullptr;
    double* short_scores = nullptr;
    int* changed = nullptr;
    float* w0 = nullptr;
    float* w1 = nullptr;
    int* permutation = nullptr;
    int* inverse_permutation = nullptr;
    size_t capacity = 0;
    cudaStream_t stream = nullptr;
    bool tables_ready = false;
    ~Context() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(original);
        cudaFree(full_states);
        cudaFree(short_states);
        cudaFree(selected_states);
        cudaFree(selected_tiles);
        cudaFree(full_scores);
        cudaFree(short_scores);
        cudaFree(changed);
        cudaFree(w0);
        cudaFree(w1);
        cudaFree(permutation);
        cudaFree(inverse_permutation);
        if (stream) cudaStreamDestroy(stream);
    }
};

Context context;
std::mutex context_mutex;

}  // namespace

extern "C" int pair1_cosine_select(const float* original, const uint16_t* full_states,
                                    const uint16_t* short_states, size_t tile_count, double cosine_weight,
                                    const float* w0, const float* w1, const int* permutation,
                                    const int* inverse_permutation, uint16_t* selected_states, float* selected_tiles,
                                    double* full_scores, double* short_scores, int* changed_out) {
    if (!original || !full_states || !short_states || !w0 || !w1 || !permutation || !inverse_permutation ||
        !selected_states ||
        !selected_tiles || !full_scores || !short_scores || !changed_out || tile_count == 0) return 1;
    std::lock_guard<std::mutex> lock(context_mutex);
    if (!context.stream && cudaStreamCreateWithFlags(&context.stream, cudaStreamNonBlocking) != cudaSuccess) return 2;
    if (!context.w0 && (cudaMalloc(&context.w0, 65536 * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&context.w1, 65536 * sizeof(float)) != cudaSuccess ||
                        cudaMalloc(&context.permutation, 256 * sizeof(int)) != cudaSuccess ||
                        cudaMalloc(&context.inverse_permutation, 256 * sizeof(int)) != cudaSuccess)) return 3;
    if (tile_count > context.capacity) {
        context.capacity = 0;
        cudaFree(context.original);
        cudaFree(context.full_states);
        cudaFree(context.short_states);
        cudaFree(context.selected_states);
        cudaFree(context.selected_tiles);
        cudaFree(context.full_scores);
        cudaFree(context.short_scores);
        cudaFree(context.changed);
        context.original = nullptr;
        context.full_states = context.short_states = context.selected_states = nullptr;
        context.selected_tiles = nullptr;
        context.full_scores = context.short_scores = nullptr;
        context.changed = nullptr;
        if (cudaMalloc(&context.original, tile_count * 256 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&context.full_states, tile_count * 128 * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&context.short_states, tile_count * 128 * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&context.selected_states, tile_count * 128 * sizeof(uint16_t)) != cudaSuccess ||
            cudaMalloc(&context.selected_tiles, tile_count * 256 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&context.full_scores, tile_count * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&context.short_scores, tile_count * sizeof(double)) != cudaSuccess ||
            cudaMalloc(&context.changed, sizeof(int)) != cudaSuccess) return 4;
        context.capacity = tile_count;
    }
    if (!context.tables_ready) {
        if (cudaMemcpyAsync(context.w0, w0, 65536 * sizeof(float), cudaMemcpyHostToDevice, context.stream) != cudaSuccess ||
            cudaMemcpyAsync(context.w1, w1, 65536 * sizeof(float), cudaMemcpyHostToDevice, context.stream) != cudaSuccess ||
            cudaMemcpyAsync(context.permutation, permutation, 256 * sizeof(int), cudaMemcpyHostToDevice,
                            context.stream) != cudaSuccess ||
            cudaMemcpyAsync(context.inverse_permutation, inverse_permutation, 256 * sizeof(int), cudaMemcpyHostToDevice,
                            context.stream) != cudaSuccess) return 5;
        context.tables_ready = true;
    }
    if (cudaMemcpyAsync(context.original, original, tile_count * 256 * sizeof(float), cudaMemcpyHostToDevice,
                        context.stream) != cudaSuccess ||
        cudaMemcpyAsync(context.full_states, full_states, tile_count * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice,
                        context.stream) != cudaSuccess ||
        cudaMemcpyAsync(context.short_states, short_states, tile_count * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice,
                        context.stream) != cudaSuccess ||
        cudaMemsetAsync(context.changed, 0, sizeof(int), context.stream) != cudaSuccess) return 6;
    select_kernel<<<unsigned((tile_count + 127) / 128), 128, 0, context.stream>>>(
        context.original, context.full_states, context.short_states, tile_count, cosine_weight,
        context.w0, context.w1, context.permutation, context.inverse_permutation,
        context.selected_states, context.selected_tiles,
        context.full_scores, context.short_scores, context.changed);
    if (cudaGetLastError() != cudaSuccess) return 7;
    if (cudaMemcpyAsync(selected_states, context.selected_states, tile_count * 128 * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, context.stream) != cudaSuccess ||
        cudaMemcpyAsync(selected_tiles, context.selected_tiles, tile_count * 256 * sizeof(float),
                        cudaMemcpyDeviceToHost, context.stream) != cudaSuccess ||
        cudaMemcpyAsync(full_scores, context.full_scores, tile_count * sizeof(double), cudaMemcpyDeviceToHost,
                        context.stream) != cudaSuccess ||
        cudaMemcpyAsync(short_scores, context.short_scores, tile_count * sizeof(double), cudaMemcpyDeviceToHost,
                        context.stream) != cudaSuccess ||
        cudaMemcpyAsync(changed_out, context.changed, sizeof(int), cudaMemcpyDeviceToHost, context.stream) != cudaSuccess ||
        cudaStreamSynchronize(context.stream) != cudaSuccess) return 8;
    return 0;
}
