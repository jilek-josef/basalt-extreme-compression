#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace {
struct DecodeContext {
    cudaStream_t stream = nullptr;
    uint16_t* states = nullptr;
    float* tiles = nullptr;
    float* tables[21] = {};
    int* permutation = nullptr;
    size_t capacity = 0;
};

DecodeContext context;
std::mutex context_mutex;

__global__ void decode_pairs(const uint16_t* states, const float* table, const int* permutation,
                             float* output, size_t pair_count) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pair_count) return;
    const uint16_t codeword = states[index];
    const size_t tile = index >> 7;
    const size_t pair = index & 127;
    output[tile * 256 + permutation[pair * 2]] = table[codeword * 2];
    output[tile * 256 + permutation[pair * 2 + 1]] = table[codeword * 2 + 1];
}

int allocate(size_t tile_count) {
    if (context.capacity >= tile_count) return 0;
    if (context.states) cudaFree(context.states);
    if (context.tiles) cudaFree(context.tiles);
    context.states = nullptr;
    context.tiles = nullptr;
    context.capacity = 0;
    if (cudaMalloc(&context.states, tile_count * 128 * sizeof(uint16_t)) != cudaSuccess) return 2;
    if (cudaMalloc(&context.tiles, tile_count * 256 * sizeof(float)) != cudaSuccess) return 3;
    context.capacity = tile_count;
    return 0;
}
}

extern "C" int morax_decode_states(const uint16_t* states, size_t tile_count, int rate_n,
                                    const float* table, const int* permutation, float* output) {
    if (!states || !table || !permutation || !output || tile_count == 0 || rate_n < 24 || rate_n > 64 || rate_n % 2) return 1;
    std::lock_guard<std::mutex> lock(context_mutex);
    if (!context.stream && cudaStreamCreateWithFlags(&context.stream, cudaStreamNonBlocking) != cudaSuccess) return 4;
    if (int status = allocate(tile_count)) return status;
    if (!context.permutation) {
        if (cudaMalloc(&context.permutation, 256 * sizeof(int)) != cudaSuccess) return 5;
        if (cudaMemcpyAsync(context.permutation, permutation, 256 * sizeof(int), cudaMemcpyHostToDevice,
                            context.stream) != cudaSuccess) return 6;
    }
    const int table_index = (rate_n - 24) / 2;
    if (!context.tables[table_index]) {
        if (cudaMalloc(&context.tables[table_index], 65536 * 2 * sizeof(float)) != cudaSuccess) return 7;
        if (cudaMemcpyAsync(context.tables[table_index], table, 65536 * 2 * sizeof(float), cudaMemcpyHostToDevice,
                            context.stream) != cudaSuccess) return 8;
    }
    if (cudaMemcpyAsync(context.states, states, tile_count * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice,
                        context.stream) != cudaSuccess) return 9;
    const size_t pair_count = tile_count * 128;
    decode_pairs<<<unsigned((pair_count + 255) / 256), 256, 0, context.stream>>>(
        context.states, context.tables[table_index], context.permutation, context.tiles, pair_count);
    if (cudaGetLastError() != cudaSuccess) return 10;
    if (cudaMemcpyAsync(output, context.tiles, tile_count * 256 * sizeof(float), cudaMemcpyDeviceToHost,
                        context.stream) != cudaSuccess) return 11;
    return cudaStreamSynchronize(context.stream) == cudaSuccess ? 0 : 12;
}
