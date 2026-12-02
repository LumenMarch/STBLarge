// Conversion-time landing index. One record: row bases, then little-endian
// uint32 side offsets every eight native tiles, including the final sentinel.
#pragma once
#include "kc10_layout.h"
#include <cstring>
namespace kc11 {
inline uint64_t record_bytes(int rows, int k) {
    return rows + 4 * (kc10::layout(rows, k, false).tiles / 8 + 1);
}
inline void index_matrix(const uint8_t *w, int rows, int k, uint8_t *record) {
    for (int r = 0; r < rows; ++r) {
        int h[16]{}, best = -1;
        for (int i = 0; i < k; ++i) ++h[(w[uint64_t(r)*k+i] >> 3) & 15];
        for (int b = 0; b <= 8; ++b) {
            int hits = 0;
            for (int e = b; e < b+8; ++e) hits += h[e];
            if (hits > best) best = hits, record[r] = uint8_t(8*b);
        }
    }
    uint32_t used = 0;
    const auto tiles = kc10::layout(rows, k, false).tiles;
    for (uint64_t t = 0; t < tiles; ++t) {
        if (t % 8 == 0) std::memcpy(record+rows+(t/8)*4, &used, 4);
        const int row = int(t/(k/128))*8, col = int(t%(k/128))*128;
        for (int l = 0; l < 32; ++l) {
            const int r = row+l/4, b = record[r];
            int n = 0;
            for (int q = 0; q < 8; ++q)
                for (int j = 0; j < 4; ++j) {
                    const unsigned v = w[uint64_t(r)*k + col+16*q+4*(l%4)+j];
                    n += ((v ^ (((v-b)&63)+b)) >> 6) & 1;
                }
            used += n < 3 ? n : 4;
        }
    }
    std::memcpy(record+rows+tiles/8*4, &used, 4);
}
} // namespace kc11
