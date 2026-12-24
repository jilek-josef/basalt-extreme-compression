#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

constexpr uint32_t kInitial = 1u << 23;

size_t encode(const uint16_t* symbols, size_t count, const uint16_t* contexts, const uint32_t* freq,
              const uint32_t* cumulative, uint32_t precision, uint8_t* out, size_t capacity) {
    if (count > (capacity - 4) / 3) return 0;
    const uint32_t total = 1u << precision;
    const uint64_t threshold_base = (kInitial >> precision) << 8;
    std::vector<uint8_t> emitted;
    emitted.reserve(count / 8 + 16);
    uint32_t state = kInitial;
    for (size_t i = count; i-- > 0;) {
        const uint32_t context = contexts ? contexts[i] : 0;
        const size_t freq_index = contexts ? (size_t(context) << 4) | symbols[i] : symbols[i];
        const size_t cumulative_index = contexts ? context * 17 + symbols[i] : symbols[i];
        const uint32_t f = freq[freq_index];
        if (f == 0) return 0;
        const uint64_t threshold = threshold_base * f;
        while (state >= threshold) {
            emitted.push_back(uint8_t(state));
            state >>= 8;
        }
        state = (state / f) * total + state % f + cumulative[cumulative_index];
    }
    out[0] = uint8_t(state);
    out[1] = uint8_t(state >> 8);
    out[2] = uint8_t(state >> 16);
    out[3] = uint8_t(state >> 24);
    for (size_t i = 0; i < emitted.size(); ++i) out[4 + i] = emitted[emitted.size() - 1 - i];
    return emitted.size() + 4;
}

}  // namespace

extern "C" {

size_t fp4_rans_encode_static(const uint16_t* symbols, size_t count, const uint32_t* freq,
                              const uint32_t* cumulative, uint32_t precision, uint8_t* out, size_t capacity) {
    return encode(symbols, count, nullptr, freq, cumulative, precision, out, capacity);
}

size_t fp4_rans_encode_context(const uint16_t* symbols, const uint16_t* contexts, size_t count,
                               const uint32_t* freq, const uint32_t* cumulative, uint32_t precision,
                               uint8_t* out, size_t capacity) {
    return encode(symbols, count, contexts, freq, cumulative, precision, out, capacity);
}

}  // extern "C"
