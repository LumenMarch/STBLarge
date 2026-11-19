// ops/gemv_mx6.cuh: what other compile units use of ops/gemv_mx6.cu (S10): the MXFP6 codes (ops/draft_screen.cu).
#pragma once
#include "ops/common.cuh"

// ---- MXFP6 copy of the output head for the certified screening (model.cu, STBL_HEAD_MX6) ----------------------------
// E2M3 codes (sign, 2 exponent bits with bias 1, 3 mantissa bits: magnitudes 0 .. 7.5) with an E8M0 scale per 32 values of
// a row, quantized from the BF16 rows (scale 2^ceil(log2(amax / 7.5)), at most 2^114; values rounded to nearest even).
// Three planes: lo [rows][k / 2] bytes, each code's low 4 bits (e0 m2 m1 m0); hi [rows][k / 4], its sign and e1; the scales
// [rows][k / 32]. In 32-bit word w of a lo row (values 8w .. 8w + 7), value 8w + 2p + h (p < 4, h < 2) sits at bits
// 4p + 16h .. + 3; in word v of a hi row (values 16v .. 16v + 15), value 16v + 2p + h (p < 8) has e1 at bit
// p % 4 + 8 (p / 4) + 16h and its sign 4 bits above. So a pair of values becomes an f16x2 by two shifts and a mask: as f16
// bits, sign << 15 | e1 e0 m2 m1 m0 << 7 is the E2M3 value times 2^-14 (subnormals included), exact in f32, and
// the scale byte s + 14 as an f32 exponent gives the value times its scale, exact.
__device__ __forceinline__ float2 mx6_pair(uint32_t lo, int pl, uint32_t hi, int ph, float s) {  // pl < 4, ph < 8
    const int sl = 7 - 4 * pl, sh = 11 - (ph & 3) - 8 * (ph >> 2);
    const uint32_t b = ((sl >= 0 ? lo << sl : lo >> -sl) & 0x07800780u) | ((hi << sh) & 0x88008800u);
    __half2 h;
    memcpy(&h, &b, 4);
    const float2 f = __half22float2(h);
    return make_float2(f.x * s, f.y * s);
}
__device__ __forceinline__ float mx6_scale(uint8_t s) { return __uint_as_float((uint32_t)(s + 14) << 23); }

// Value i of row r (the GEMV's weight, exactly).
__device__ __forceinline__ float mx6_value(const uint8_t *q6, int rows, int k, int r, int i) {
    const size_t rk = (size_t)rows * k;
    const uint32_t L = ((const uint32_t *)(q6 + (size_t)r * (k / 2)))[i / 8];
    const uint32_t H = ((const uint32_t *)(q6 + rk / 2 + (size_t)r * (k / 4)))[i / 16];
    const float2 f = mx6_pair(L, (i % 8) / 2, H, (i % 16) / 2, mx6_scale(q6[rk / 2 + rk / 4 + (size_t)r * (k / 32) + i / 32]));
    return (i & 1) ? f.y : f.x;
}
