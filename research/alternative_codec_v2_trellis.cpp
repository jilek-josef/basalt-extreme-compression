#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <thread>
#include <vector>

namespace {
constexpr int kGroups = 64;
constexpr int kTileValues = 256;
constexpr float kInf = 65504.0f;

struct Search {
    int rate;
    int pin_pass;
    int stride;
    int ks[8];
    std::vector<uint16_t> costs[2];
    std::vector<uint8_t> back;

    Search(int n, int pin) : rate(n), pin_pass(pin) {
        int minimum = 16;
        for (int j = 0; j < 8; ++j) {
            ks[j] = (((j + 1) * 4 * rate) >> 4) - ((j * 4 * rate) >> 4);
            minimum = std::min(minimum, ks[j]);
        }
        stride = 1 << (16 - minimum);
        costs[0].resize(stride);
        costs[1].resize(stride);
        back.resize(kGroups * stride);
    }

    void run(const float* x, const float* weights, const float* codebooks, uint16_t* out) {
        int pin = 0;
        bool pinned = false;
        for (int pass = 0; pass < 2; ++pass) {
            const int steps = pass == 0 ? 2 * pin_pass : kGroups;
            const int roll = pass == 0 ? kGroups - pin_pass : 0;
            uint16_t* previous = costs[0].data();
            uint16_t* current = costs[1].data();
            for (int step = 0; step < steps; ++step) {
                const int pi = (step + roll) & (kGroups - 1);
                const int kc = ks[pi & 7];
                const int kn = ks[(pi + 1) & 7];
                const int sb = 16 - kn;
                const int edges = 1 << sb;
                const int fresh_count = 1 << kn;
                const float* table = codebooks + (pi & 1) * 65536 * 4;
                const float* target = x + 4 * pi;
                const float* w = weights ? weights + 4 * pi : nullptr;
                uint8_t* row = back.data() + pi * stride;
                for (int edge = 0; edge < edges; ++edge) {
                    float best = step == 0 ? kInf : std::numeric_limits<float>::infinity();
                    uint8_t parent = 0;
                    for (int fresh = 0; fresh < fresh_count; ++fresh) {
                        const int cw = (fresh << sb) | edge;
                        const float* values = table + 4 * cw;
                        float error = step == 0 ? 0.0f : _cvtsh_ss(previous[cw >> kc]);
                        for (int column = 0; column < 4; ++column) {
                            const float d = values[column] - target[column];
                            const float weight = w ? w[column] : 1.0f;
                            error = std::fma(d * d, weight, error);
                        }
                        if (step == 0) {
                            error = std::min(error, kInf);
                            if (pinned && (cw >> kc) != pin) error = kInf;
                        }
                        if (error < best) {
                            best = error;
                            parent = uint8_t(fresh);
                        }
                    }
                    current[edge] = _cvtss_sh(best, _MM_FROUND_TO_NEAREST_INT);
                    row[edge] = parent;
                }
                std::swap(previous, current);
            }
            int edge = pin;
            if (pass == 0) {
                const int closing = 1 << (16 - ks[(roll + steps) & 7]);
                edge = 0;
                for (int i = 1; i < closing; ++i) {
                    if (previous[i] < previous[edge]) edge = i;
                }
            }
            int st = steps;
            while (st > 0) {
                --st;
                const int pi = (st + roll) & (kGroups - 1);
                const int sb = 16 - ks[(pi + 1) & 7];
                const int cw = (int(back[pi * stride + edge]) << sb) | edge;
                edge = cw >> ks[pi & 7];
                if (pass == 1) out[pi] = uint16_t(cw);
                else if (pi == 0) break;
            }
            pin = edge;
            pinned = true;
        }
    }
};
}

extern "C" int alternative_codec_v2_quad_encode(uint32_t rate_n, const float* tiles, size_t tile_count,
        const float* codebooks, const float* weights, uint16_t* output, uint32_t pin_pass, uint32_t workers) {
    if (rate_n != 28 || !tiles || !codebooks || !output || pin_pass == 0 || pin_pass > 64 || workers == 0) return 1;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto work = [&] {
        try {
            Search search(static_cast<int>(rate_n), static_cast<int>(pin_pass));
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= tile_count) return;
                search.run(tiles + index * kTileValues, weights ? weights + index * kTileValues : nullptr,
                           codebooks, output + index * kGroups);
            }
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> threads;
    const uint32_t count = std::min<uint32_t>(workers, tile_count);
    threads.reserve(count > 1 ? count - 1 : 0);
    try {
        for (uint32_t i = 1; i < count; ++i) threads.emplace_back(work);
        work();
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
    }
    for (auto& thread : threads) thread.join();
    return failed.load(std::memory_order_relaxed) ? 2 : 0;
}
