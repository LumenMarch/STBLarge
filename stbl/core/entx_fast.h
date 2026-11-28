// entx_fast.h: variants of entx_format.h's dense X (x64) CPU decoder, byte for byte the same output (notes
// scripts/glm/gdec-1127/计划-第四版-2026-11-27.md §2). entx_format.h stays as is (md5 8e183ce0); this header only adds.
//   tail (t): ent's 4-way loop leaves a stream once one of the four has < 16 values left; x64 streams hold 1024 values (ent's 16 Ki),
//             so the single-symbol tail is 16x the share. Here the tail keeps the multi-symbol table while >= 4 values are left
//             (a lookup writes 4 bytes and moves <= 3: never past the stream's end), then single symbols for the last <= 3.
//   join (j): entx joins every 4 streams' 4 Ki exponents at once, writing 128 bytes every 1 KiB of the output; here a sub-block's
//             S streams are decoded into tmp (64 Ki) first and joined in one pass with the output and the raw plane in order (as
//             ent::decode_sub does), so that the stores are whole consecutive lines.
// Sparse X (S < 32) is entx::decode_unit as is.
#pragma once
#include "entx_format.h"

namespace entxf {

// entx::dec4 with the multi-symbol tail.
static inline void dec4t(const uint8_t *const qs[4], uint32_t L, const ent::Table &t, uint8_t *tmp) {
    const uint8_t *q[4] = {qs[0], qs[1], qs[2], qs[3]};
    uint8_t *o[4], *e[4];
    uint64_t b[4] = {0, 0, 0, 0};
    unsigned c[4] = {0, 0, 0, 0};
    for (int s = 0; s < 4; s++) o[s] = tmp + (uint64_t)s * L, e[s] = tmp + (uint64_t)(s + 1) * L;
#define ENTXF_REFILL(s) (b[s] |= ent::rd64(q[s]) << c[s], q[s] += (63 - c[s]) >> 3, c[s] |= 56)
    while (o[0] + 16 <= e[0] && o[1] + 16 <= e[1] && o[2] + 16 <= e[2] && o[3] + 16 <= e[3]) {
        for (int s = 0; s < 4; s++) ENTXF_REFILL(s);
        for (int k = 0; k < 5; k++)
            for (int s = 0; s < 4; s++) {
                const uint64_t x = t.tm[b[s] & ((1u << ent::kMaxLen) - 1)];
                const unsigned nb = (x >> 32) & 0xff;
                memcpy(o[s], &x, 4);
                o[s] += (x >> 40) & 0xff, b[s] >>= nb, c[s] -= nb;
            }
    }
    for (int s = 0; s < 4; s++) {
        while (o[s] + 4 <= e[s]) {  // a refill holds >= 56 bits: 5 lookups of <= 11
            ENTXF_REFILL(s);
            for (int k = 0; k < 5 && o[s] + 4 <= e[s]; k++) {
                const uint64_t x = t.tm[b[s] & ((1u << ent::kMaxLen) - 1)];
                const unsigned nb = (x >> 32) & 0xff;
                memcpy(o[s], &x, 4);
                o[s] += (x >> 40) & 0xff, b[s] >>= nb, c[s] -= nb;
            }
        }
        while (o[s] < e[s]) {
            ENTXF_REFILL(s);
            const unsigned x = t.t1[b[s] & ((1u << ent::kMaxLen) - 1)];
            *o[s]++ = (uint8_t)x, b[s] >>= x >> 8, c[s] -= x >> 8;
        }
    }
#undef ENTXF_REFILL
}

// One group of 32 values: exponents e[0..31], raw nibbles r[0..15] -> d[0..31] (entx::join4's step).
static inline void join1(const uint8_t *e, const uint8_t *r, uint8_t *d) {
#if defined(ENT_NEON)
    const uint8x16_t m15 = vdupq_n_u8(15), m8 = vdupq_n_u8(8), m7 = vdupq_n_u8(7);
    const uint8x16_t rb = vld1q_u8(r), ra = vandq_u8(rb, m15), rc = vshrq_n_u8(rb, 4);
    const uint8x16_t s0 = vld1q_u8(e), s1 = vld1q_u8(e + 16);
    vst1q_u8(d, vorrq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(ra, m8), 4), vshlq_n_u8(s0, 3)), vandq_u8(ra, m7)));
    vst1q_u8(d + 16, vorrq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(rc, m8), 4), vshlq_n_u8(s1, 3)), vandq_u8(rc, m7)));
#else
    for (int k = 0; k < 16; k++) {
        const uint8_t rb = r[k], lo = rb & 15, hi = rb >> 4;
        d[k] = (uint8_t)((lo & 8) << 4 | e[k] << 3 | (lo & 7));
        d[16 + k] = (uint8_t)((hi & 8) << 4 | e[16 + k] << 3 | (hi & 7));
    }
#endif
}

// entx::decode_unit with the tail (tail) and / or the in-order join (join) for dense X; tmp: kSub + 16 bytes.
static inline void decode_unit(const uint8_t *p, const ent::PieceHdr &h, const ent::Table &t, uint32_t S, uint32_t nr, int u, uint8_t *out,
                               uint8_t *tmp, bool tail, bool join) {
    if (S < 32) return entx::decode_unit(p, h, t, S, nr, u, out, tmp);
    const uint32_t L = entx::kSub / S, G = L / 32;
    const uint8_t *sub = p + h.off[u], *data = sub + 4 * S + 4 + nr;
    uint16_t end[256];
    memcpy(end, sub, 2 * S);
    const uint8_t *raw = p + (((uint64_t)(data - p) + end[S - 1] + 15) & ~15ull);
    uint8_t *dst = out + (uint64_t)u * entx::kSub;
    for (uint32_t s0 = 0; s0 < S; s0 += 4) {
        const uint8_t *q[4];
        for (int i = 0; i < 4; i++) q[i] = data + (s0 + i ? end[s0 + i - 1] : 0);
        uint8_t *at = join ? tmp + (uint64_t)s0 * L : tmp;
        if (tail) dec4t(q, L, t, at);
        else entx::dec4(q, L, t, at);
        if (!join) entx::join4(tmp, L, raw, dst, (s0 / 32) * 32 * G + s0 % 32, G);
    }
    if (join)  // group gi = 32 G c + 32 j + l of the sub-block: stream s = 32 c + l, its exponents at tmp + s L + 32 j
        for (uint32_t c = 0, gi = 0; c < S / 32; c++)
            for (uint32_t j = 0; j < G; j++)
                for (uint32_t l = 0; l < 32; l++, gi++) join1(tmp + (uint64_t)(32 * c + l) * L + 32 * j, raw + 16ull * gi, dst + 32ull * gi);
}

}  // namespace entxf
