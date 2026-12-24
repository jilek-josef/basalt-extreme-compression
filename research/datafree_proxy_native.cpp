#include <cstddef>
#include <cstdint>
#include <cmath>

extern "C" int datafree_full_to_short_block(const double* left, const double* right,
        const double* a, const double* b, const int64_t* indices,
        const uint16_t* short_states, const float* short_tiles,
        uint16_t* states, float* tiles, double* residual,
        int rows, int cols, int br, int bc,
        const double* row_sqrt, const double* col_sqrt) {
    if (!left || !right || !a || !b || !indices || !short_states || !short_tiles ||
        !states || !tiles || !residual) return 1;
    int accepted = 0;
    double temp[16 * 128];
    double g[16 * 128];
    double delta[16 * 16];
    double ad[16 * 16];
    double db[16 * 16];
    double public_delta[128 * 128];
    for (int p = 0; p < 64; ++p) {
        const int64_t tile = indices[p];
        bool same = true;
        for (int j = 0; j < 128; ++j) {
            if (states[tile * 128 + j] != short_states[tile * 128 + j]) { same = false; break; }
        }
        if (same) continue;
        for (int i = 0; i < 256; ++i) delta[i] = double(short_tiles[tile * 256 + i] - tiles[tile * 256 + i]);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 128; ++j) {
                double sum = 0.0;
                for (int k = 0; k < 128; ++k) {
                    double value = residual[(br + k) * cols + bc + j];
                    if (row_sqrt) value *= row_sqrt[br + k];
                    if (col_sqrt) value *= col_sqrt[bc + j];
                    sum += left[k * 16 + i] * value;
                }
                temp[i * 128 + j] = sum;
            }
        }
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                double gs = 0.0, ads = 0.0, dbs = 0.0;
                for (int k = 0; k < 128; ++k) gs += temp[i * 128 + k] * right[j * 128 + k];
                for (int k = 0; k < 16; ++k) {
                    ads += a[i * 16 + k] * delta[k * 16 + j];
                    dbs += delta[i * 16 + k] * b[k * 16 + j];
                }
                g[i * 128 + j] = gs;
                ad[i * 16 + j] = ads;
                db[i * 16 + j] = dbs;
            }
        }
        double score = 0.0;
        for (int i = 0; i < 256; ++i) score += 2.0 * g[i] * delta[i] + ad[i] * db[i];
        if (score < -1e-12) {
            for (int j = 0; j < 128; ++j) states[tile * 128 + j] = short_states[tile * 128 + j];
            for (int j = 0; j < 256; ++j) tiles[tile * 256 + j] = short_tiles[tile * 256 + j];
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 16; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < 16; ++k) sum += left[i * 16 + k] * delta[k * 16 + j];
                    temp[i * 16 + j] = sum;
                }
            }
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) {
                    double sum = 0.0;
                    for (int k = 0; k < 16; ++k) sum += temp[i * 16 + k] * right[j * 128 + k];
                    public_delta[i * 128 + j] = sum;
                }
            }
            for (int i = 0; i < 128; ++i) {
                for (int j = 0; j < 128; ++j) residual[(br + i) * cols + bc + j] += public_delta[i * 128 + j];
            }
            ++accepted;
        }
    }
    return accepted;
}
