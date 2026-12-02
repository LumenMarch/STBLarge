// STBL_F12_RES on GLM-5.3-Flash: the prefill decode's per-thread routine (stbl/models/glm5_next/res_dec.h, the body of
// k_glm_wv12_dec) against the wv12 encoder and wv12::decode_block on the host: random BF16 matrices (normal values, outliers that
// escape, zeros, a row of one value), every (row, lane) decoded and compared value for value with the matrix. Exit 0: all equal.
//   c++ -O2 -std=c++17 -Istbl scripts/f12/glm_res_dec_test.cpp -o glm_res_dec_test && ./glm_res_dec_test
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <cmath>
#include <random>
#include <vector>

#include "core/wv12_format.h"
#include "models/glm5_next/res_dec.h"

static uint16_t bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

int main() {
    std::mt19937_64 rng(20261126);
    const int shapes[][2] = {{4, 512}, {8, 1024}, {64, 4096}, {128, 8192}, {256, 4096}};
    int bad = 0;
    uint64_t escs = 0, vals = 0;
    for (const auto &sh : shapes) {
        const int rows = sh[0], k = sh[1];
        for (int trial = 0; trial < 3; trial++) {
            std::normal_distribution<float> nd(0.f, trial == 2 ? 1.f : 0.02f);
            std::vector<uint16_t> w((size_t)rows * k);
            for (size_t i = 0; i < w.size(); i++) {
                float v = nd(rng);
                if (rng() % 97 == 0) v *= 1e4f;    // escapes above the window
                if (rng() % 101 == 0) v *= 1e-6f;  // and below
                if (rng() % 211 == 0) v = 0.f;
                w[i] = bf16(v);
            }
            for (int c = 0; c < k; c++) w[(size_t)(rows - 1) * k + c] = bf16(0.5f);  // a row of one value
            std::vector<uint8_t> blk;
            uint64_t esc = 0;
            if (!wv12::encode_block(w.data(), rows, k, blk, esc)) {
                printf("%dx%d trial %d: encode refused (a lane past 255 escapes)\n", rows, k, trial);
                continue;
            }
            const uint8_t *rec = blk.data() + wv12::dense_bytes(rows, k);
            const uint16_t *e = (const uint16_t *)(rec + (uint64_t)rows * wv12::kRec);
            std::vector<uint16_t> out(w.size(), 0xdead), ref(w.size());
            for (int r = 0; r < rows; r++)
                for (int lane = 31; lane >= 0; lane--) glm_res_dec_lane(out.data(), blk.data(), rec, e, k, r, lane);
            const bool ok_ref = wv12::decode_block(blk.data(), rows, k, esc, ref.data()) && ref == w;
            const bool ok = out == w;
            escs += esc, vals += w.size();
            if (!ok || !ok_ref) bad++;
            printf("%dx%d trial %d: %llu escapes, routine %s, decode_block %s\n", rows, k, trial, (unsigned long long)esc, ok ? "equal" : "DIFFERS",
                   ok_ref ? "equal" : "DIFFERS");
        }
    }
    printf("glm_res_dec_test: %llu values, %llu escapes, %s\n", (unsigned long long)vals, (unsigned long long)escs, bad ? "FAIL" : "all equal");
    return bad ? 1 : 0;
}
