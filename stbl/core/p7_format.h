// core/p7_format.h: a fixed-width 7-bit form of an FP8 e4m3 matrix with 128 x 128 block scales (GLM-5.3-Flash's experts), for
// measuring (a kernel benchmark on GLM-5.3-Flash's experts): the expert kernel would read it from the cache and rebuild the exact FP8 bytes as it stages
// them in shared memory (ops/gemv_fp8_b128_p7.cu). Lossless: decode(encode(w)) == w byte for byte, every byte value included.
//
// A value v (e4m3: sign 1, exponent 4, mantissa 3) is a 4-bit nibble (sign << 3 | mantissa) and a 3-bit index: exponent - base
// when it lies in base .. base + 6 (base: the row's window, the 7 consecutive exponents that hold most of the row's values), else
// 7 (an escape: the value's byte is stored whole in the exception stream).
// Matrix [rows][k], k % 128 == 0, nblk = k / 128:
//   codes  [rows][nblk][112]: per 128-value block, 64 bytes of nibbles (value j of the block: byte j / 2, low nibble for even j)
//          then 48 bytes of indices: 4 chunks of 32 values, chunk c at 64 + 12 c, value i of the chunk at bits 3 i .. 3 i + 2 of
//          the chunk's 96-bit little-endian word. A row is 7 k / 8 bytes.
//   base   [rows] uint8
//   rowoff [rows + 1] uint32: the row's first escape in exc (escapes in row order)
//   cur    [rows][nblk] uint16 (format 2 only): escapes in the row before block kb
//   exc    [rowoff[rows]] uint8: the escaped values' bytes, in row order (row, then position)
// Format 1 stores 1 byte per escape and finds a block's first escape by counting (the kernel's prefix sums); format 2 adds the
// 2-byte cursor per 128 values.
#pragma once
#include <stdint.h>
#include <string.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace p7 {

constexpr int kB = 128, kBlk = 112, kNib = 64;

inline int exp_of(uint8_t v) { return (v >> 3) & 15; }
inline uint8_t nib_of(uint8_t v) { return (uint8_t)(((v >> 4) & 8) | (v & 7)); }

// The window's base for a row: the 7 consecutive exponents (base 0 .. 9) holding the most values; ties: the lowest base.
inline int pick_base(const uint8_t *row, int k) {
    uint32_t h4[4][16] = {};  // four interleaved histograms: consecutive values mostly share a bin
    int i = 0;
    for (; i + 4 <= k; i += 4)
        h4[0][exp_of(row[i])]++, h4[1][exp_of(row[i + 1])]++, h4[2][exp_of(row[i + 2])]++, h4[3][exp_of(row[i + 3])]++;
    for (; i < k; i++) h4[0][exp_of(row[i])]++;
    uint32_t h[16];
    for (int e = 0; e < 16; e++) h[e] = h4[0][e] + h4[1][e] + h4[2][e] + h4[3][e];
    int best = 0;
    uint32_t bc = 0;
    for (int b = 0; b <= 9; b++) {
        uint32_t c = 0;
        for (int e = b; e < b + 7; e++) c += h[e];
        if (c > bc) bc = c, best = b;
    }
    return best;
}

// Rows r0 .. r1 - 1 of w [rows][k] into the matrix's arrays. exc_at: where row r0's escapes start in exc (rowoff[r0] is set to it;
// the caller runs the rows in order, or knows the counts). Returns the escapes written. cur may be null (format 1). exc needs one
// byte of room past the last escape (every value is stored at exc[ne], ne advancing only for an escape).
inline uint32_t encode_rows(const uint8_t *w, int k, int r0, int r1, uint8_t *codes, uint8_t *base, uint32_t *rowoff, uint16_t *cur,
                            uint8_t *exc, uint32_t exc_at) {
    const int nblk = k / kB;
    uint8_t nibt[256];
    for (int v = 0; v < 256; v++) nibt[v] = nib_of((uint8_t)v);
    uint32_t ne = exc_at;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = w + (size_t)r * k;
        const int b = pick_base(row, k);
        uint8_t li[256];  // the row's index of each byte value (7: an escape)
        for (int v = 0; v < 256; v++) {
            const int d = exp_of((uint8_t)v) - b;
            li[v] = (uint8_t)(d >= 0 && d < 7 ? d : 7);
        }
        base[r] = (uint8_t)b, rowoff[r] = ne;
        uint8_t *cr = codes + (size_t)r * nblk * kBlk;
        const uint32_t row0 = ne;
        for (int kb = 0; kb < nblk; kb++) {
            if (cur) cur[(size_t)r * nblk + kb] = (uint16_t)(ne - row0);
            const uint8_t *v = row + (size_t)kb * kB;
            uint8_t *blk = cr + (size_t)kb * kBlk;
            for (int j = 0; j < kB / 2; j++) blk[j] = (uint8_t)(nibt[v[2 * j]] | nibt[v[2 * j + 1]] << 4);
            for (int c = 0; c < 4; c++) {
                uint64_t lo = 0, hi = 0;  // the chunk's 96-bit word
                const uint8_t *x = v + c * 32;
#pragma GCC unroll 32
                for (int i = 0; i < 32; i++) {
                    const uint64_t idx = li[x[i]];
                    const int p = 3 * i;
                    if (p < 64) lo |= idx << p;
                    if (p + 3 > 64) hi |= p >= 64 ? idx << (p - 64) : idx >> (64 - p);
                    exc[ne] = x[i], ne += idx == 7;
                }
                memcpy(blk + kNib + 12 * c, &lo, 8);
                memcpy(blk + kNib + 12 * c + 8, &hi, 4);
            }
        }
    }
    if (r1 > r0) rowoff[r1] = ne;
    return ne - exc_at;
}

#if defined(__ARM_NEON)
// encode_rows with NEON, the same bytes out (scripts/p7/p7cpu checks it against encode_rows). base_in: the rows' bases already
// chosen (scheme 2's converter can store them beside the coded experts), or null: chosen here (pick_base).
inline uint32_t encode_rows_neon(const uint8_t *w, int k, int r0, int r1, uint8_t *codes, uint8_t *base, uint32_t *rowoff, uint16_t *cur,
                                 uint8_t *exc, uint32_t exc_at, const uint8_t *base_in = nullptr) {
    const int nblk = k / kB;
    uint32_t ne = exc_at;
    const uint8x16_t m15 = vdupq_n_u8(15), m7 = vdupq_n_u8(7), m8 = vdupq_n_u8(8);
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = w + (size_t)r * k;
        const int b = base_in ? base_in[r] : pick_base(row, k);
        const uint8x16_t bv = vdupq_n_u8((uint8_t)b);
        base[r] = (uint8_t)b, rowoff[r] = ne;
        uint8_t *cr = codes + (size_t)r * nblk * kBlk;
        const uint32_t row0 = ne;
        for (int kb = 0; kb < nblk; kb++) {
            if (cur) cur[(size_t)r * nblk + kb] = (uint16_t)(ne - row0);
            const uint8_t *v = row + (size_t)kb * kB;
            uint8_t *blk = cr + (size_t)kb * kBlk;
            for (int c = 0; c < 4; c++) {
                const uint8x16_t x0 = vld1q_u8(v + 32 * c), x1 = vld1q_u8(v + 32 * c + 16);
                // nibbles (sign << 3 | mantissa), two a byte
                const uint8x16_t n0 = vorrq_u8(vandq_u8(vshrq_n_u8(x0, 4), m8), vandq_u8(x0, m7));
                const uint8x16_t n1 = vorrq_u8(vandq_u8(vshrq_n_u8(x1, 4), m8), vandq_u8(x1, m7));
                const uint16x8_t p0 = vreinterpretq_u16_u8(n0), p1 = vreinterpretq_u16_u8(n1);
                vst1_u8(blk + 16 * c, vmovn_u16(vorrq_u16(p0, vshrq_n_u16(p0, 4))));
                vst1_u8(blk + 16 * c + 8, vmovn_u16(vorrq_u16(p1, vshrq_n_u16(p1, 4))));
                // indices: min(exponent - base, 7) (an exponent below base wraps past 7)
                const uint8x16_t i0 = vminq_u8(vsubq_u8(vandq_u8(vshrq_n_u8(x0, 3), m15), bv), m7);
                const uint8x16_t i1 = vminq_u8(vsubq_u8(vandq_u8(vshrq_n_u8(x1, 3), m15), bv), m7);
                // 3 bits each: pairs -> 6 bits a u16, -> 12 bits a u32, -> 24 bits a u64 (8 values)
                uint16x8_t a0 = vreinterpretq_u16_u8(i0), a1 = vreinterpretq_u16_u8(i1);
                a0 = vorrq_u16(vandq_u16(a0, vdupq_n_u16(7)), vshrq_n_u16(a0, 5)), a1 = vorrq_u16(vandq_u16(a1, vdupq_n_u16(7)), vshrq_n_u16(a1, 5));
                uint32x4_t b0 = vreinterpretq_u32_u16(a0), b1 = vreinterpretq_u32_u16(a1);
                b0 = vorrq_u32(vandq_u32(b0, vdupq_n_u32(0x3f)), vshrq_n_u32(b0, 10)), b1 = vorrq_u32(vandq_u32(b1, vdupq_n_u32(0x3f)), vshrq_n_u32(b1, 10));
                uint64x2_t c0 = vreinterpretq_u64_u32(b0), c1 = vreinterpretq_u64_u32(b1);
                c0 = vorrq_u64(vandq_u64(c0, vdupq_n_u64(0xfff)), vshrq_n_u64(c0, 20)), c1 = vorrq_u64(vandq_u64(c1, vdupq_n_u64(0xfff)), vshrq_n_u64(c1, 20));
                const uint64_t z0 = vgetq_lane_u64(c0, 0), z1 = vgetq_lane_u64(c0, 1), z2 = vgetq_lane_u64(c1, 0), z3 = vgetq_lane_u64(c1, 1);
                const uint64_t lo = z0 | z1 << 24 | z2 << 48, hi = z2 >> 16 | z3 << 8;
                memcpy(blk + kNib + 12 * c, &lo, 8);
                const uint32_t h32 = (uint32_t)hi;
                memcpy(blk + kNib + 12 * c + 8, &h32, 4);
                // escapes, in order: a 4-bit-a-byte mask of idx == 7
                for (int hf = 0; hf < 2; hf++) {
                    const uint8x16_t e = vceqq_u8(hf ? i1 : i0, m7);
                    uint64_t mk = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(e), 4)), 0);
                    const uint8_t *src = v + 32 * c + 16 * hf;
                    while (mk) {
                        const int j = __builtin_ctzll(mk) >> 2;
                        exc[ne++] = src[j];
                        mk &= ~(0xfull << (4 * j));
                    }
                }
            }
        }
    }
    if (r1 > r0) rowoff[r1] = ne;
    return ne - exc_at;
}
#endif

// Escapes a matrix will have (for sizing exc before encoding).
inline uint64_t count_escapes(const uint8_t *w, int rows, int k) {
    uint64_t n = 0;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = w + (size_t)r * k;
        const int b = pick_base(row, k);
        for (int i = 0; i < k; i++) {
            const int d = exp_of(row[i]) - b;
            n += d < 0 || d >= 7;
        }
    }
    return n;
}

inline uint32_t idx_at(const uint8_t *blk, int j) {  // value j (0..127) of a block
    uint32_t wd[3];
    memcpy(wd, blk + kNib + 12 * (j / 32), 12);
    const int p = 3 * (j % 32);
    uint32_t v = wd[p >> 5] >> (p & 31);
    if ((p & 31) > 29) v |= wd[(p >> 5) + 1] << (32 - (p & 31));
    return v & 7;
}

// The plain row-order decode (the reference; the kernel's order is simulated in scripts/p7/test_p7.py).
inline void decode_rows(const uint8_t *codes, const uint8_t *base, const uint32_t *rowoff, const uint8_t *exc, int k, int r0, int r1,
                        uint8_t *w) {
    const int nblk = k / kB;
    for (int r = r0; r < r1; r++) {
        uint32_t e = rowoff[r];
        const uint8_t *cr = codes + (size_t)r * nblk * kBlk;
        for (int kb = 0; kb < nblk; kb++) {
            const uint8_t *blk = cr + (size_t)kb * kBlk;
            for (int j = 0; j < kB; j++) {
                const uint32_t idx = idx_at(blk, j);
                const uint8_t nb = (uint8_t)((blk[j / 2] >> (4 * (j & 1))) & 15);
                w[(size_t)r * k + kb * kB + j] = idx == 7 ? exc[e++] : (uint8_t)((nb >> 3) << 7 | (base[r] + idx) << 3 | (nb & 7));
            }
        }
    }
}

}  // namespace p7
