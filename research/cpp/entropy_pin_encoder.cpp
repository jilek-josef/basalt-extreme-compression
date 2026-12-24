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
constexpr int kPairs = 128;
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
        int minimum = 8;
        for (int j = 0; j < 8; ++j) {
            ks[j] = ((j + 1) * rate / 8) - (j * rate / 8);
            minimum = std::min(minimum, ks[j]);
        }
        stride = 1 << (16 - minimum);
        costs[0].resize(stride);
        costs[1].resize(stride);
        back.resize(kPairs * stride);
    }

    void run(const float* x, const float* w0, const float* w1, const float* penalties,
             float lambda, int context_shift, uint16_t* out) {
        int pin = 0;
        bool pinned = false;
        for (int pass = 0; pass < 2; ++pass) {
            const int steps = pass == 0 ? 2 * pin_pass : kPairs;
            const int roll = pass == 0 ? kPairs - pin_pass : 0;
            uint16_t* previous = costs[0].data();
            uint16_t* current = costs[1].data();
            for (int step = 0; step < steps; ++step) {
                const int pi = (step + roll) & (kPairs - 1);
                const int kc = ks[pi & 7];
                const int kn = ks[(pi + 1) & 7];
                const int sb = 16 - kn;
                const int edges = 1 << sb;
                const int fresh_count = 1 << kn;
                const float t0 = x[2 * pi], t1 = x[2 * pi + 1];
                uint8_t* row = back.data() + pi * stride;
                for (int edge = 0; edge < edges; ++edge) {
                    float best = step == 0 ? kInf : std::numeric_limits<float>::infinity();
                    uint8_t parent = 0;
                    for (int fresh = 0; fresh < fresh_count; ++fresh) {
                        const int cw = (fresh << sb) | edge;
                        const float d0 = w0[cw] - t0, d1 = w1[cw] - t1;
                        const int branch = cw & ((1 << kc) - 1);
                        const int context = ((cw >> kc) >> context_shift) & 255;
                        const float penalty = penalties == nullptr || pi == 0 ? 0.0f :
                            lambda * penalties[((pi & 7) * 256 + context) * 16 + branch];
                        float error;
                        if (step == 0) {
                            error = std::min(std::fma(d1, d1, std::fma(d0, d0, penalty)), kInf);
                            if (pinned && (cw >> kc) != pin) error = kInf;
                        } else {
                            const float prior = _cvtsh_ss(previous[cw >> kc]);
                            error = std::fma(d1, d1, std::fma(d0, d0, prior + penalty));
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
                for (int i = 1; i < closing; ++i) {
                    if (previous[i] < previous[edge]) edge = i;
                }
            }
            int st = steps;
            while (st > 0) {
                --st;
                const int pi = (st + roll) & (kPairs - 1);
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

extern "C" int entropy_pin_encode(uint32_t rate_n, const float* tiles, size_t tile_count,
                                  const float* w0, const float* w1, const float* penalties,
                                  float lambda, uint32_t context_shift, uint16_t* output,
                                  uint32_t pin_pass, uint32_t workers) {
    if (rate_n % 2 || rate_n < 24 || rate_n > 64 || !tiles || !w0 || !w1 || !output ||
        pin_pass == 0 || pin_pass > 64 || workers == 0 || context_shift > 8 ||
        !std::isfinite(lambda) || lambda < 0) return 1;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    auto work = [&] {
        try {
            Search search(static_cast<int>(rate_n), static_cast<int>(pin_pass));
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t index = next.fetch_add(1, std::memory_order_relaxed);
                if (index >= tile_count) return;
                search.run(tiles + index * kTileValues, w0, w1, penalties, lambda,
                           static_cast<int>(context_shift), output + index * kPairs);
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
