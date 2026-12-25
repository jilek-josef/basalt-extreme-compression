// PAIR1 weight-only trellis encoding, derived from Sushi's MIT pair_search.zig.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

constexpr int kStates = 65536;
constexpr int kStride = 8192;
constexpr int kThreads = 1024;
constexpr int kBatch = 1024;
constexpr size_t kTwoSharedBytes = 4 * kStride * sizeof(__half) + 2 * 256 * sizeof(float) +
                                   2 * kThreads * (sizeof(float) + sizeof(int)) +
                                   (2 * 128 + 2 * 256) * sizeof(uint16_t) + 2 * sizeof(int);

struct PairRow {
    uint32_t mult;
    int rot;
    uint32_t mask0, mask1;
};

__constant__ PairRow kRows[] = {
    {0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03}, {0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03},
    {0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03}, {0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03},
    {0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03}, {0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE},
    {0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE}, {0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE},
    {0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE}, {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE},
    {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE}, {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE},
    {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE}, {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE},
    {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE}, {0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE},
    {0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE}, {0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89},
    {0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9}, {0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9},
    {0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9},
};

__device__ int perm(int t) {
    const int tile = t >> 3, j = t & 7;
    const int r = (tile & 3) * 2 + (j & 1) + ((j & 2) ? 8 : 0);
    const int c = (tile >> 2) + ((j & 4) ? 8 : 0);
    return r * 16 + c;
}

__device__ __half half_cost(uint32_t x) {
    const __half_raw a{uint16_t(x)}, b{uint16_t(x >> 16)};
    const __half sum = __hadd(*reinterpret_cast<const __half*>(&a), *reinterpret_cast<const __half*>(&b));
    return __hmul(sum, __float2half_rn(4096.0f));
}

__global__ void pair1_codebook(int n, float* w0, float* w1) {
    const int cw = blockIdx.x * blockDim.x + threadIdx.x;
    if (cw >= kStates) return;
    const PairRow row = kRows[(n - 24) / 2];
    const uint32_t product = uint32_t(cw) * row.mult;
    const uint32_t rotated = (product << row.rot) | (product >> (32 - row.rot));
    w0[cw] = __half2float(half_cost(product & row.mask0));
    w1[cw] = __half2float(half_cost(rotated & row.mask1));
}

__global__ void pair1_encode(int n, int pin_pass, const float* input, uint16_t* output, float* recon,
                             const float* w0, const float* w1, uint8_t* back_all) {
    __shared__ __half cost[2][kStride];
    __half* previous = cost[0];
    __half* current = cost[1];
    __shared__ float tile[256], reduce_value[kThreads];
    __shared__ int reduce_index[kThreads];
    __shared__ uint16_t pairs[128], states[256];
    __shared__ int pin_shared;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile_index = blockIdx.x;
    const PairRow row = kRows[(n - 24) / 2];
    uint8_t* back = back_all + size_t(tile_index) * 128 * kStride;
    for (int i = threadIdx.x; i < 256; i += kThreads) tile[i] = input[size_t(tile_index) * 256 + perm(i)];
    __syncthreads();
    int pin = 0;
    bool pinned = false;
    for (int pass = 0; pass < 2; ++pass) {
        const int steps = pass == 0 ? 2 * pin_pass : 128;
        const int roll = pass == 0 ? 128 - pin_pass : 0;
        for (int step = 0; step < steps; ++step) {
            const int pi = (step + roll) & 127;
            const int kc = (((pi + 1) * n >> 3) - (pi * n >> 3));
            const int kn = (((pi + 2) * n >> 3) - ((pi + 1) * n >> 3));
            const int sb = 16 - kn, edges = 1 << sb, kk = 1 << kn;
            const float t0 = tile[2 * pi], t1 = tile[2 * pi + 1];
            for (int edge = threadIdx.x; edge < edges; edge += kThreads) {
                float best = 65504.0f;
                int selected = 0;
                for (int a = 0; a < kk; ++a) {
                    const int cw = (a << sb) | edge;
                    const uint32_t product = uint32_t(cw) * row.mult;
                    const uint32_t rotated = (product << row.rot) | (product >> (32 - row.rot));
                    const float cw0 = __half2float(half_cost(product & row.mask0));
                    const float cw1 = __half2float(half_cost(rotated & row.mask1));
                    const float d0 = cw0 - t0, d1 = cw1 - t1;
                    float error = step == 0 ? fmaf(d1, d1, d0 * d0)
                                            : fmaf(d1, d1, fmaf(d0, d0, __half2float(previous[cw >> kc])));
                    if (step == 0) error = fminf(error, 65504.0f);
                    if (step == 0 && pinned && (cw >> kc) != pin) error = 65504.0f;
                    if (error < best) {
                        best = error;
                        selected = a;
                    }
                }
                current[edge] = __float2half_rn(best);
                back[pi * kStride + edge] = uint8_t(selected);
            }
            __syncthreads();
            __half* swap = previous;
            previous = current;
            current = swap;
        }
        if (pass == 0) {
            const int closing = 1 << (16 - (((roll + steps + 1) * n >> 3) - ((roll + steps) * n >> 3)));
            float best = 65504.0f;
            int index = 0;
            for (int e = threadIdx.x; e < closing; e += kThreads) {
                const float v = __half2float(previous[e]);
                if (v < best) {
                    best = v;
                    index = e;
                }
            }
            for (int offset = 16; offset; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, best, offset);
                const int other_index = __shfl_down_sync(0xffffffffu, index, offset);
                if (other < best || (other == best && other_index < index)) {
                    best = other;
                    index = other_index;
                }
            }
            if (lane == 0) {
                reduce_value[warp] = best;
                reduce_index[warp] = index;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                best = reduce_value[0];
                index = reduce_index[0];
                for (int w = 1; w < kThreads / 32; ++w) {
                    if (reduce_value[w] < best || (reduce_value[w] == best && reduce_index[w] < index)) {
                        best = reduce_value[w];
                        index = reduce_index[w];
                    }
                }
                pin_shared = index;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int edge = pass == 0 ? pin_shared : pin;
            for (int st = steps; st > 0;) {
                --st;
                const int pi = (st + roll) & 127;
                const int sb = 16 - (((pi + 2) * n >> 3) - ((pi + 1) * n >> 3));
                const int cw = (int(back[pi * kStride + edge]) << sb) | edge;
                edge = cw >> (((pi + 1) * n >> 3) - (pi * n >> 3));
                if (pass == 1) pairs[pi] = uint16_t(cw);
                else if (pi == 0) break;
            }
            if (pass == 0) pin_shared = edge;
        }
        __syncthreads();
        pin = pin_shared;
        pinned = true;
    }
    for (int j = threadIdx.x; j < 128; j += kThreads) {
        const int c = pairs[j], prev = pairs[(j + 127) & 127];
        const int ke = ((2 * j + 1) * n >> 4) - (2 * j * n >> 4);
        const int ko = ((2 * j + 2) * n >> 4) - ((2 * j + 1) * n >> 4);
        states[2 * j] = uint16_t(((prev << ke) | ((c >> ko) & ((1 << ke) - 1))) & 0xffff);
        states[2 * j + 1] = uint16_t(c);
        if (recon) {
            recon[size_t(tile_index) * 256 + perm(2 * j)] = w0[c];
            recon[size_t(tile_index) * 256 + perm(2 * j + 1)] = w1[c];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint16_t* out = output + size_t(tile_index) * n;
        for (int i = 0; i < n; ++i) out[i] = 0;
        for (int t = 0; t < 256; ++t) {
            const int end = (t + 1) * n >> 4;
            const int k = end - (t * n >> 4);
            for (int b = 0; b < k; ++b) {
                const int p = end - k + b;
                const int word = (p / 32) * 2 + (p % 32 < 16 ? 1 : 0);
                out[word] |= uint16_t(((states[t] >> (k - 1 - b)) & 1) << (15 - p % 16));
            }
        }
    }
}

__global__ void pair1_encode_two(int n, int pin_pass, const float* input, uint16_t* output, float* recon,
                                 const float* w0, const float* w1, uint8_t* back_all) {
    extern __shared__ uint8_t shared_bytes[];
    __half* cost = reinterpret_cast<__half*>(shared_bytes);
    __half* previous[2] = {cost, cost + 2 * kStride};
    __half* current[2] = {cost + kStride, cost + 3 * kStride};
    float* tile = reinterpret_cast<float*>(cost + 4 * kStride);
    float* reduce_value = tile + 2 * 256;
    int* reduce_index = reinterpret_cast<int*>(reduce_value + 2 * kThreads);
    uint16_t* pairs = reinterpret_cast<uint16_t*>(reduce_index + 2 * kThreads);
    uint16_t* states = pairs + 2 * 128;
    int* pin_shared = reinterpret_cast<int*>(states + 2 * 256);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tile_index = blockIdx.x * 2;
    const PairRow row = kRows[(n - 24) / 2];
    for (int t = 0; t < 2; ++t) {
        for (int i = threadIdx.x; i < 256; i += kThreads) tile[t * 256 + i] = input[size_t(tile_index + t) * 256 + perm(i)];
        pin_shared[t] = 0;
    }
    __syncthreads();
    int pin[2] = {0, 0};
    bool pinned = false;
    for (int pass = 0; pass < 2; ++pass) {
        const int steps = pass == 0 ? 2 * pin_pass : 128;
        const int roll = pass == 0 ? 128 - pin_pass : 0;
        for (int step = 0; step < steps; ++step) {
            const int pi = (step + roll) & 127;
            const int kc = (((pi + 1) * n >> 3) - (pi * n >> 3));
            const int kn = (((pi + 2) * n >> 3) - ((pi + 1) * n >> 3));
            const int sb = 16 - kn, edges = 1 << sb, kk = 1 << kn;
            for (int edge = threadIdx.x; edge < edges; edge += kThreads) {
                float best[2] = {65504.0f, 65504.0f};
                int selected[2] = {0, 0};
                for (int a = 0; a < kk; ++a) {
                    const int cw = (a << sb) | edge;
                    const uint32_t product = uint32_t(cw) * row.mult;
                    const uint32_t rotated = (product << row.rot) | (product >> (32 - row.rot));
                    const float cw0 = __half2float(half_cost(product & row.mask0));
                    const float cw1 = __half2float(half_cost(rotated & row.mask1));
                    for (int t = 0; t < 2; ++t) {
                        const float d0 = cw0 - tile[t * 256 + 2 * pi], d1 = cw1 - tile[t * 256 + 2 * pi + 1];
                        float error = step == 0 ? fmaf(d1, d1, d0 * d0)
                                                : fmaf(d1, d1, fmaf(d0, d0, __half2float(previous[t][cw >> kc])));
                        if (step == 0) error = fminf(error, 65504.0f);
                        if (step == 0 && pinned && (cw >> kc) != pin[t]) error = 65504.0f;
                        if (error < best[t]) {
                            best[t] = error;
                            selected[t] = a;
                        }
                    }
                }
                for (int t = 0; t < 2; ++t) current[t][edge] = __float2half_rn(best[t]);
                if (n <= 32) {
                    back_all[(size_t(tile_index >> 1) * 128 + pi) * kStride + edge] = uint8_t(selected[0] | (selected[1] << 4));
                } else {
                    for (int t = 0; t < 2; ++t)
                        back_all[(size_t(tile_index + t) * 128 + pi) * kStride + edge] = uint8_t(selected[t]);
                }
            }
            __syncthreads();
            for (int t = 0; t < 2; ++t) {
                __half* swap = previous[t];
                previous[t] = current[t];
                current[t] = swap;
            }
        }
        if (pass == 0) {
            const int closing = 1 << (16 - (((roll + steps + 1) * n >> 3) - ((roll + steps) * n >> 3)));
            for (int t = 0; t < 2; ++t) {
                float best = 65504.0f;
                int index = 0;
                for (int e = threadIdx.x; e < closing; e += kThreads) {
                    const float v = __half2float(previous[t][e]);
                    if (v < best) {
                        best = v;
                        index = e;
                    }
                }
                for (int offset = 16; offset; offset >>= 1) {
                    const float other = __shfl_down_sync(0xffffffffu, best, offset);
                    const int other_index = __shfl_down_sync(0xffffffffu, index, offset);
                    if (other < best || (other == best && other_index < index)) {
                        best = other;
                        index = other_index;
                    }
                }
                if (lane == 0) {
                    reduce_value[t * kThreads + warp] = best;
                    reduce_index[t * kThreads + warp] = index;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    best = reduce_value[t * kThreads];
                    index = reduce_index[t * kThreads];
                    for (int w = 1; w < kThreads / 32; ++w) {
                        if (reduce_value[t * kThreads + w] < best || (reduce_value[t * kThreads + w] == best && reduce_index[t * kThreads + w] < index)) {
                            best = reduce_value[t * kThreads + w];
                            index = reduce_index[t * kThreads + w];
                        }
                    }
                    pin_shared[t] = index;
                }
                __syncthreads();
            }
        }
        if (threadIdx.x == 0) {
            for (int t = 0; t < 2; ++t) {
                int edge = pass == 0 ? pin_shared[t] : pin[t];
                for (int st = steps; st > 0;) {
                    --st;
                    const int pi = (st + roll) & 127;
                    const int sb = 16 - (((pi + 2) * n >> 3) - ((pi + 1) * n >> 3));
                    const int decision = n <= 32
                        ? (back_all[(size_t(tile_index >> 1) * 128 + pi) * kStride + edge] >> (4 * t)) & 15
                        : back_all[(size_t(tile_index + t) * 128 + pi) * kStride + edge];
                    const int cw = (decision << sb) | edge;
                    edge = cw >> (((pi + 1) * n >> 3) - (pi * n >> 3));
                    if (pass == 1) pairs[t * 128 + pi] = uint16_t(cw);
                    else if (pi == 0) break;
                }
                if (pass == 0) pin_shared[t] = edge;
            }
        }
        __syncthreads();
        for (int t = 0; t < 2; ++t) pin[t] = pin_shared[t];
        pinned = true;
    }
    for (int t = 0; t < 2; ++t) {
        for (int j = threadIdx.x; j < 128; j += kThreads) {
            const int c = pairs[t * 128 + j], prev = pairs[t * 128 + ((j + 127) & 127)];
            const int ke = ((2 * j + 1) * n >> 4) - (2 * j * n >> 4);
            const int ko = ((2 * j + 2) * n >> 4) - ((2 * j + 1) * n >> 4);
            states[t * 256 + 2 * j] = uint16_t(((prev << ke) | ((c >> ko) & ((1 << ke) - 1))) & 0xffff);
            states[t * 256 + 2 * j + 1] = uint16_t(c);
            if (recon) {
                recon[size_t(tile_index + t) * 256 + perm(2 * j)] = w0[c];
                recon[size_t(tile_index + t) * 256 + perm(2 * j + 1)] = w1[c];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int t = 0; t < 2; ++t) {
            uint16_t* out = output + size_t(tile_index + t) * n;
            for (int i = 0; i < n; ++i) out[i] = 0;
            for (int s = 0; s < 256; ++s) {
                const int end = (s + 1) * n >> 4;
                const int k = end - (s * n >> 4);
                for (int b = 0; b < k; ++b) {
                    const int p = end - k + b;
                    const int word = (p / 32) * 2 + (p % 32 < 16 ? 1 : 0);
                    out[word] |= uint16_t(((states[t * 256 + s] >> (k - 1 - b)) & 1) << (15 - p % 16));
                }
            }
        }
    }
}

struct Context {
    int rate = 0;
    float* w0 = nullptr;
    float* w1 = nullptr;
    float* input = nullptr;
    float* recon = nullptr;
    uint16_t* output = nullptr;
    uint8_t* back = nullptr;
    cudaStream_t stream = nullptr;
    ~Context() {
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(w0);
        cudaFree(w1);
        cudaFree(input);
        cudaFree(recon);
        cudaFree(output);
        cudaFree(back);
        if (stream) cudaStreamDestroy(stream);
    }
};

Context context;
std::mutex context_mutex;

int allocate(int n) {
    if (!context.stream && cudaStreamCreateWithFlags(&context.stream, cudaStreamNonBlocking) != cudaSuccess) return 5;
    if (context.rate != n) {
        cudaFree(context.w0);
        cudaFree(context.w1);
        context.w0 = context.w1 = nullptr;
        if (cudaMalloc(&context.w0, kStates * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&context.w1, kStates * sizeof(float)) != cudaSuccess) return 6;
        pair1_codebook<<<(kStates + 255) / 256, 256, 0, context.stream>>>(n, context.w0, context.w1);
        context.rate = n;
    }
    if (!context.input && (cudaMalloc(&context.input, kBatch * 256 * sizeof(float)) != cudaSuccess ||
                           cudaMalloc(&context.recon, kBatch * 256 * sizeof(float)) != cudaSuccess ||
                           cudaMalloc(&context.output, kBatch * 64 * sizeof(uint16_t)) != cudaSuccess ||
                           cudaMalloc(&context.back, size_t(kBatch) * 128 * kStride)) ) return 7;
    if (context.rate != n) return 8;
    return cudaGetLastError() == cudaSuccess ? 0 : 9;
}

}  // namespace

extern "C" int fullpin_encode_tiles(uint32_t rate_n, const float* input, size_t n_tiles,
                                     uint16_t* output, float* recon, size_t workers, uint32_t pin_pass) {
    if (rate_n % 2 || rate_n < 24 || rate_n > 64 || workers == 0 || pin_pass == 0 || pin_pass > 64) return 1;
    std::lock_guard<std::mutex> lock(context_mutex);
    const int status = allocate(int(rate_n));
    if (status) return status;
    if (cudaFuncSetAttribute(pair1_encode_two, cudaFuncAttributeMaxDynamicSharedMemorySize, kTwoSharedBytes) != cudaSuccess) return 14;
    for (size_t first = 0; first < n_tiles; first += kBatch) {
        const int count = int(std::min<size_t>(kBatch, n_tiles - first));
        if (cudaMemcpyAsync(context.input, input + first * 256, count * 256 * sizeof(float), cudaMemcpyHostToDevice,
                            context.stream) != cudaSuccess) return 10;
        if (count > 1)
            pair1_encode_two<<<count / 2, kThreads, kTwoSharedBytes, context.stream>>>(int(rate_n), int(pin_pass), context.input, context.output, recon ? context.recon : nullptr,
                                                      context.w0, context.w1, context.back);
        if (count & 1) {
            const size_t last = size_t(count - 1);
            pair1_encode<<<1, kThreads, 0, context.stream>>>(int(rate_n), int(pin_pass), context.input + last * 256, context.output + last * rate_n,
                                          recon ? context.recon + last * 256 : nullptr, context.w0, context.w1,
                                          context.back + last * 128 * kStride);
        }
        if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(context.stream) != cudaSuccess) return 11;
        if (cudaMemcpyAsync(output + first * rate_n, context.output, count * rate_n * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                            context.stream) != cudaSuccess) return 12;
        if (recon && cudaMemcpyAsync(recon + first * 256, context.recon, count * 256 * sizeof(float), cudaMemcpyDeviceToHost,
                                     context.stream) != cudaSuccess) return 13;
        if (cudaStreamSynchronize(context.stream) != cudaSuccess) return 11;
    }
    return 0;
}

extern "C" int stq_copy_codebook(uint32_t rate_n, float* w0, float* w1) {
    std::lock_guard<std::mutex> lock(context_mutex);
    const int status = allocate(int(rate_n));
    if (status) return status;
    if (cudaMemcpyAsync(w0, context.w0, kStates * sizeof(float), cudaMemcpyDeviceToHost, context.stream) != cudaSuccess) return 15;
    if (cudaMemcpyAsync(w1, context.w1, kStates * sizeof(float), cudaMemcpyDeviceToHost, context.stream) != cudaSuccess) return 16;
    return cudaStreamSynchronize(context.stream) == cudaSuccess ? 0 : 17;
}
