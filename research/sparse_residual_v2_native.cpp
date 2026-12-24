#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include <cblas.h>

namespace {
struct RepairEntry {
    double ratio;
    int64_t tile;
    int64_t option;
    int64_t current;
};

bool operator<(const RepairEntry& a, const RepairEntry& b) {
    if (a.ratio < b.ratio) return true;
    if (a.ratio > b.ratio) return false;
    if (a.tile != b.tile) return a.tile < b.tile;
    if (a.option != b.option) return a.option < b.option;
    return a.current < b.current;
}

void repair_push(std::vector<RepairEntry>& heap, const RepairEntry& entry) {
    heap.push_back(entry);
    size_t pos = heap.size() - 1;
    while (pos > 0) {
        const size_t parent_pos = (pos - 1) >> 1;
        if (!(heap[pos] < heap[parent_pos])) break;
        std::swap(heap[pos], heap[parent_pos]);
        pos = parent_pos;
    }
}

RepairEntry repair_pop(std::vector<RepairEntry>& heap) {
    RepairEntry result = heap.front();
    heap[0] = heap.back();
    heap.pop_back();
    if (!heap.empty()) {
        size_t pos = 0;
        const RepairEntry moved = heap[0];
        while (true) {
            size_t child = 2 * pos + 1;
            if (child >= heap.size()) break;
            if (child + 1 < heap.size() && heap[child + 1] < heap[child]) ++child;
            heap[pos] = heap[child];
            pos = child;
        }
        heap[pos] = moved;
    }
    return result;
}

void push_repair_candidate(std::vector<RepairEntry>& heap, size_t tile, bool upgrade,
                           const double* deltas, const int64_t* rates,
                           size_t rate_count, const int64_t* selection) {
    const int64_t current = selection[tile];
    bool found = false;
    RepairEntry best{};
    for (size_t option = 0; option < rate_count; ++option) {
        const int64_t difference = rates[option] - rates[current];
        if ((upgrade && difference <= 0) || (!upgrade && difference >= 0)) continue;
        const RepairEntry candidate{
            (deltas[tile * rate_count + option] - deltas[tile * rate_count + current]) /
                double(difference < 0 ? -difference : difference),
            int64_t(tile), int64_t(option), current};
        if (!found || candidate < best) {
            best = candidate;
            found = true;
        }
    }
    if (found) repair_push(heap, best);
}

std::vector<RepairEntry> repair_heap(const double* deltas, const int64_t* rates,
                                     size_t tile_count, size_t rate_count,
                                     const int64_t* selection, bool upgrade) {
    std::vector<RepairEntry> heap;
    for (size_t tile = 0; tile < tile_count; ++tile) {
        push_repair_candidate(heap, tile, upgrade, deltas, rates, rate_count, selection);
    }
    return heap;
}
class NativePool {
public:
    NativePool() = default;
    NativePool(const NativePool&) = delete;
    NativePool& operator=(const NativePool&) = delete;
    ~NativePool() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
            ++generation;
            work.notify_all();
        }
        for (std::thread& thread : threads) thread.join();
    }

    void run(size_t count, int workers, const std::function<void(size_t)>& function) {
        const int thread_count = std::min<int>(workers, int(count));
        if (thread_count <= 1) {
            for (size_t i = 0; i < count; ++i) function(i);
            return;
        }
        std::unique_lock<std::mutex> run_lock(run_mutex);
        std::unique_lock<std::mutex> lock(mutex);
        while (int(threads.size()) < thread_count) {
            const int id = int(threads.size());
            threads.emplace_back([this, id] { work_loop(id); });
        }
        active_threads = int(threads.size());
        this->function = function;
        this->count = count;
        this->workers = thread_count;
        pending = thread_count - 1;
        ++generation;
        work.notify_all();
        lock.unlock();
        for (size_t i = 0; i < count / thread_count; ++i) function(i);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
    }

private:
    void work_loop(int id) {
        size_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex);
            work.wait(lock, [&] { return stop || generation != seen; });
            if (stop) return;
            seen = generation;
            lock.unlock();
            if (id > 0 && id < workers) {
                const size_t begin = count * id / workers, end = count * (id + 1) / workers;
                for (size_t i = begin; i < end; ++i) function(i);
                lock.lock();
                if (--pending == 0) done.notify_one();
            }
        }
    }

    std::vector<std::thread> threads;
    std::mutex run_mutex, mutex;
    std::condition_variable work, done;
    std::function<void(size_t)> function;
    size_t count = 0, generation = 0;
    int workers = 0, active_threads = 0, pending = 0;
    bool stop = false;
};

NativePool native_pool;

template<class Function>
void parallel_rows(size_t count, int workers, Function&& function) {
    native_pool.run(count, workers, function);
}

void fwht_rows(float* values, size_t count, int width, int workers) {
    parallel_rows(count, workers, [&](size_t row) {
        float* data = values + row * width;
        for (int block = 0; block < width; block += 128) {
            float* v = data + block;
            for (int h = 1; h < 128; h <<= 1) {
                for (int i = 0; i < 128; i += h << 1) {
                    for (int j = i; j < i + h; ++j) {
                        const float a = v[j], b = v[j + h];
                        v[j] = a + b;
                        v[j + h] = a - b;
                    }
                }
            }
            for (int i = 0; i < 128; ++i) v[i] *= 0x1.6a09e6p-4f;
        }
    });
}

float load_half(uint16_t raw) {
    _Float16 value;
    std::memcpy(&value, &raw, sizeof(value));
    return float(value);
}

}  // namespace

extern "C" int sparse_pack_states(const uint16_t* states, size_t tile_count, int rate_n, uint16_t* output) {
    if (!states || !output || rate_n % 2 || rate_n < 24 || rate_n > 64) return 1;
    std::fill(output, output + tile_count * rate_n, uint16_t{0});
    for (size_t tile = 0; tile < tile_count; ++tile) {
        const uint16_t* row = states + tile * 128;
        uint16_t* out = output + tile * rate_n;
        for (int t = 0; t < 128; ++t) {
            const int previous = (2 * t * rate_n) >> 4;
            const int end = ((t + 1) * 2 * rate_n) >> 4;
            const int k = end - previous;
            const uint32_t cw = row[t];
            for (int b = 0; b < k; ++b) {
                const int p = end - k + b;
                const int half = (p / 32) * 2 + (p % 32 < 16 ? 1 : 0);
                const uint16_t bit = uint16_t((cw >> (k - 1 - b)) & 1);
                out[half] |= uint16_t(bit << (15 - p % 16));
            }
        }
    }
    return 0;
}

namespace {
void lagrangian_impl(const double* deltas, const int64_t* rates, size_t tile_count, size_t rate_count,
                     int64_t target_words, int64_t* selection, int workers) {
    double high = 1.0;
    for (size_t tile = 0; tile < tile_count; ++tile) {
        for (size_t j = 0; j + 1 < rate_count; ++j) {
            const double numerator = -(deltas[tile * rate_count + j + 1] - deltas[tile * rate_count + j]);
            const double slope = numerator / double(rates[j + 1] - rates[j]);
            if (slope > 0.0 && slope * 2.0 > high) high = slope * 2.0;
        }
    }
    double low = 0.0;
    std::vector<int64_t> candidate(tile_count);
    parallel_rows(tile_count, workers, [&](size_t tile) {
        size_t best = 0;
        for (size_t j = 1; j < rate_count; ++j) {
            if (deltas[tile * rate_count + j] < deltas[tile * rate_count + best]) best = j;
        }
        selection[tile] = int64_t(best);
    });
    for (int iteration = 0; iteration < 60; ++iteration) {
        const double middle = (low + high) / 2.0;
        parallel_rows(tile_count, workers, [&](size_t tile) {
            size_t best = 0;
            double best_value = deltas[tile * rate_count] + middle * double(rates[0]);
            for (size_t j = 1; j < rate_count; ++j) {
                const double value = deltas[tile * rate_count + j] + middle * double(rates[j]);
                if (value < best_value) {
                    best_value = value;
                    best = j;
                }
            }
            candidate[tile] = int64_t(best);
        });
        int64_t words = 0;
        for (size_t tile = 0; tile < tile_count; ++tile) words += rates[candidate[tile]];
        if (words > target_words) {
            low = middle;
        } else {
            high = middle;
            std::copy(candidate.begin(), candidate.end(), selection);
        }
    }
}
}

extern "C" void sparse_lagrangian_selection(const double* deltas, const int64_t* rates,
                                            size_t tile_count, size_t rate_count,
                                            int64_t target_words, int64_t* selection) {
    lagrangian_impl(deltas, rates, tile_count, rate_count, target_words, selection, 1);
}

extern "C" void sparse_lagrangian_selection_workers(const double* deltas, const int64_t* rates,
                                                    size_t tile_count, size_t rate_count,
                                                    int64_t target_words, int64_t* selection, int workers) {
    if (workers <= 0 || workers > 64) {
        sparse_lagrangian_selection(deltas, rates, tile_count, rate_count, target_words, selection);
        return;
    }
    lagrangian_impl(deltas, rates, tile_count, rate_count, target_words, selection, workers);
}

extern "C" int sparse_repair_selection(const double* deltas, const int64_t* rates,
                                       size_t tile_count, size_t rate_count,
                                       int64_t target_words, int64_t* selection) {
    if (!deltas || !rates || !selection || rate_count == 0) return 1;
    int64_t current_words = 0;
    for (size_t tile = 0; tile < tile_count; ++tile) current_words += rates[selection[tile]];
    if (current_words > target_words) {
        std::vector<RepairEntry> heap = repair_heap(deltas, rates, tile_count, rate_count, selection, false);
        while (current_words > target_words && !heap.empty()) {
            const RepairEntry entry = repair_pop(heap);
            const int64_t old = selection[entry.tile];
            if (old != entry.current || rates[entry.option] >= rates[old]) continue;
            current_words += rates[entry.option] - rates[old];
            selection[entry.tile] = entry.option;
            push_repair_candidate(heap, entry.tile, false, deltas, rates, rate_count, selection);
        }
    } else if (current_words < target_words) {
        std::vector<RepairEntry> heap = repair_heap(deltas, rates, tile_count, rate_count, selection, true);
        while (current_words < target_words && !heap.empty()) {
            const RepairEntry entry = repair_pop(heap);
            const int64_t old = selection[entry.tile];
            const int64_t added = rates[entry.option] - rates[old];
            if (old != entry.current || added <= 0) continue;
            if (current_words + added > target_words) continue;
            current_words += added;
            selection[entry.tile] = entry.option;
            push_repair_candidate(heap, entry.tile, true, deltas, rates, rate_count, selection);
        }
    }
    current_words = 0;
    for (size_t tile = 0; tile < tile_count; ++tile) current_words += rates[selection[tile]];
    return current_words > target_words ? 2 : 0;
}

extern "C" int sparse_inverse_regularize(const float* inner, const uint16_t* suh, const uint16_t* svh,
                                         int rows, int cols, int workers, float* output) {
    if (!inner || !suh || !svh || !output || rows <= 0 || cols <= 0 || rows % 128 || cols % 128 ||
        workers <= 0 || workers > 64) return 1;
    const size_t total = size_t(rows) * cols;
    std::vector<float> work(total);
    parallel_rows(total, workers, [&](size_t index) {
        const size_t row = index / cols, col = index % cols;
        work[col * rows + row] = inner[index];
    });
    fwht_rows(work.data(), cols, rows, workers);
    parallel_rows(total, workers, [&](size_t index) {
        const size_t row = index / cols, col = index % cols;
        output[index] = work[col * rows + row] * load_half(suh[row]);
    });
    fwht_rows(output, rows, cols, workers);
    parallel_rows(total, workers, [&](size_t index) {
        output[index] *= load_half(svh[index % cols]);
    });
    return 0;
}

namespace {
struct ScoreWorkspace {
    std::vector<double> left_residual = std::vector<double>(64 * 16 * 128);
    std::vector<double> g = std::vector<double>(64 * 16 * 16);
    std::vector<double> ad = std::vector<double>(16 * 16);
    std::vector<double> db = std::vector<double>(16 * 16);
    std::vector<double> delta = std::vector<double>(16 * 16);
};

double pairwise_products(const double* a, const double* b) {
    double halves[2];
    for (int half = 0; half < 2; ++half) {
        const double* x = a + 128 * half;
        const double* y = b + 128 * half;
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = x[j] * y[j];
        for (int i = 8; i < 128; i += 8) {
            for (int j = 0; j < 8; ++j) r[j] += x[i + j] * y[i + j];
        }
        halves[half] = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    }
    return halves[0] + halves[1];
}
}

extern "C" int sparse_score_block(const double* left, const double* right, const double* a, const double* b,
                                  const double* residual, int residual_cols, const float* baseline,
                                  const float* alternatives, const int64_t* indices, int alternative_count,
                                  int tile_count, double* output) {
    if (!left || !right || !a || !b || !residual || !baseline || !alternatives || !indices || !output ||
        alternative_count <= 0 || tile_count <= 0 || residual_cols <= 0 || residual_cols % 128) return 1;
    thread_local ScoreWorkspace workspace;
    for (int p = 0; p < 64; ++p) {
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 16, 128, 128, 1.0,
                    left + p * 128 * 16, 16, residual, residual_cols, 0.0,
                    workspace.left_residual.data() + p * 16 * 128, 128);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 16, 16, 128, 1.0,
                    workspace.left_residual.data() + p * 16 * 128, 128, right + p * 16 * 128, 128, 0.0,
                    workspace.g.data() + p * 16 * 16, 16);
    }
    for (int p = 0; p < 64; ++p) {
        const size_t tile = size_t(indices[p]);
        for (int option = 0; option < alternative_count; ++option) {
            const float* alt = alternatives + (size_t(option) * tile_count + tile) * 256;
            const float* base = baseline + tile * 256;
            if (std::memcmp(alt, base, 256 * sizeof(float)) == 0) {
                output[tile * alternative_count + option] = 0.0;
                continue;
            }
            for (int i = 0; i < 256; ++i) workspace.delta[i] = double(float(alt[i] - base[i]));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 16, 16, 16, 1.0,
                        a + p * 256, 16, workspace.delta.data(), 16, 0.0, workspace.ad.data(), 16);
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 16, 16, 16, 1.0,
                        workspace.delta.data(), 16, b + p * 256, 16, 0.0, workspace.db.data(), 16);
            const double linear = pairwise_products(workspace.g.data() + p * 256, workspace.delta.data());
            const double quadratic = pairwise_products(workspace.ad.data(), workspace.db.data());
            output[tile * alternative_count + option] = 2.0 * linear + quadratic;
        }
    }
    return 0;
}
