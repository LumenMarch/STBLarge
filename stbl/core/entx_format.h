// entx_format.h: the X layout of STBL_ENT pieces (GPU entropy decode, second stage; scripts/lossless/gdec-1127/设计-进引擎-2026-11-27.md)
// on the CPU: its encoder (the converter, entxconv.cpp) and its decoder (the engine's decode threads, for demand pieces and fall-backs).
// Lossless: the same code table and the same code words as ent_format.h; only which values a code stream codes changes, so that a
// GPU warp's 32 lanes read 512 consecutive raw-plane bytes and write 1 KiB of output a step. Decoded, a piece is the checkpoint's
// bytes. Byte for byte the formats the GPU microbenchmark measured (gdec_host.h encode_xs / encode with xl; stblarge-gdec-bench-1127).
// Self-contained besides ent_format.h and p7_format.h (the x64 side data); every function static inline (ent_format.h's rule).
// Destination in the engine tree when it goes in: stbl/core/entx_format.h (next to core/ent_format.h); the decode threads call it from
// stbl/ent_decode.cpp (host compiler, -O3: the NEON join).
//
// A piece: ent::PieceHdr with magic kMagicX | S, the table, n = 2 Mi values, nsub = 32, crc, off[32]; then by S:
//   sparse X (S = 4, "x4"; also 16): S spans of 32 streams x L = 64 Ki / S values (a span = W = 32 / S sub-blocks; off[] of each of
//     its sub-blocks = the span's start): u16 len[32] (each stream's bytes) | the 32 streams | zero bytes to a 16-byte boundary
//     (from the piece's start) | the span's raw plane (16 L bytes). Stream l codes the span's groups (32 values) 32 g + l, g < L / 32.
//     The 7-bit side data (row bases, escape counts) lives beside the piece, as for ent_format.h's pieces.
//   dense X (S = 64, "x64"; also 128 / 256): per sub-block (4-aligned) u16 end[S] (stream s ends at data + end[s]) | u32 esc0 |
//     u16 epre[S] | u8 base[nr] (nr = 64 Ki / k rows: the decoder is told it) | data: the streams | zero bytes to a 16-byte boundary
//     | the raw plane (32 KiB). Stream s = 32 c + l codes the sub-block's groups c 32 G + 32 g + l (G = L / 32, L = 64 Ki / S).
//     esc0 / epre / base are the 7-bit form's side data (GPU only; the FP8 decode skips them).
//   Raw plane (both): byte q of each 32 values = nibble of value q | nibble of value q + 16 << 4, nibble = sign << 3 | mantissa.
// Decode units: a piece is 32 units of 64 Ki values, any unit decodable alone (the engine cuts a piece into work items by units as
// it does by sub-blocks): sparse X unit u = streams 4 (u % 8) .. + 3 of span u / 8 (S = 4; S = 16: 16 streams of span u / 2);
// dense X unit = sub-block. A unit's values are not contiguous in the piece for sparse X (stream l's groups are 1 KiB apart).
#pragma once
#include <stdint.h>
#include <string.h>

#include <vector>

#include "ent_format.h"
#include "p7_format.h"

namespace entx {

constexpr uint32_t kMagicX = 0x47580000u;  // "GX" << 16 | S
constexpr uint32_t kVals = 2u << 20, kSub = 1u << 16, kNSub = 32, kUnits = 32;

// ---- encoder ----
static inline void put_stream(const uint8_t *v, const ent::Table &t, uint64_t a, uint32_t L, uint32_t g0, uint8_t *&w) {  // groups g0 + 32 g
    uint64_t acc = 0;
    int nb = 0;
    for (uint32_t j = 0; j < L; j++) {
        const int sym = (v[a + 32 * (g0 + 32 * (j / 32)) + j % 32] >> 3) & 15;
        acc |= (uint64_t)t.code[sym] << nb, nb += t.len[sym];
        while (nb >= 8) *w++ = (uint8_t)acc, acc >>= 8, nb -= 8;
    }
    if (nb) *w++ = (uint8_t)acc;
}
static inline void put_raw(const uint8_t *v, uint64_t a, uint64_t n, uint8_t *w) {
    for (uint64_t i = 0; i < n; i += 32)
        for (int q = 0; q < 16; q++) {
            const uint8_t x = v[a + i + q], y = v[a + i + q + 16];
            w[i / 2 + q] = (uint8_t)((((x >> 4) & 8) | (x & 7)) | (((y >> 4) & 8) | (y & 7)) << 4);
        }
}

// The 7-bit side data of a matrix [rows][k] (dense X only): each row's base (p7::pick_base) and cum[i] = escapes among values 0 .. i - 1.
static inline void side(const uint8_t *w, uint32_t rows, uint32_t k, std::vector<uint8_t> &base, std::vector<uint32_t> &cum) {
    base.resize(rows), cum.assign((size_t)rows * k + 1, 0);
    uint32_t n = 0;
    for (uint32_t r = 0; r < rows; r++) {
        base[r] = (uint8_t)p7::pick_base(w + (size_t)r * k, (int)k);
        for (uint32_t i = 0; i < k; i++) {
            cum[(size_t)r * k + i] = n;
            n += ((uint32_t)((w[(size_t)r * k + i] >> 3) & 15) - base[r]) >= 7;
        }
    }
    cum[(size_t)rows * k] = n;
}

// Piece v (kVals values) coded as X with S streams (4 / 16 sparse, 64 / 128 / 256 dense) and table t (number id; crc: CRC32C of v).
// Dense X also takes v's place in its matrix (v0: first value; rows of 2^lgk) and the matrix's side data. out: 2 x kVals bytes.
// Returns the bytes, 0 when a stream does not fit the u16 lengths / cursors.
static inline uint64_t encode(const uint8_t *v, const ent::Table &t, uint16_t id, uint32_t crc, uint32_t S, uint8_t *out, uint32_t v0 = 0,
                              uint32_t lgk = 0, const uint8_t *mbase = nullptr, const uint32_t *mcum = nullptr) {
    ent::PieceHdr h;
    memset(&h, 0, sizeof h);
    h.magic = kMagicX | S, h.table = id, h.n = kVals, h.crc = crc, h.nsub = kNSub;
    uint8_t *o = out + sizeof h;
    const uint32_t L = kSub / S;
    if (S < 32) {
        const uint32_t W = 32 / S;
        for (uint32_t p = 0; p < S; p++) {
            const uint64_t a = (uint64_t)p * 32 * L;
            for (uint32_t k = 0; k < W; k++) h.off[p * W + k] = (uint32_t)(o - out);
            uint8_t *w = o + 64;
            for (uint32_t l = 0; l < 32; l++) {
                uint8_t *w0 = w;
                put_stream(v, t, a, L, l, w);
                if (w - w0 > 65535) return 0;
                const uint16_t n16 = (uint16_t)(w - w0);
                memcpy(o + 2 * l, &n16, 2);
            }
            while ((w - out) & 15) *w++ = 0;
            put_raw(v, a, 32ull * L, w);
            o = w + 16ull * L;
        }
    } else {
        const uint32_t G = L / 32, nr = kSub >> lgk;
        for (uint32_t sb = 0; sb < kNSub; sb++) {
            const uint64_t a = (uint64_t)sb * kSub;
            while ((o - out) & 3) *o++ = 0;
            h.off[sb] = (uint32_t)(o - out);
            uint8_t *sub = o, *data = o + 4 * S + 4 + nr, *w = data;
            const uint32_t mv = v0 + (uint32_t)a;
            for (uint32_t s = 0; s < S; s++) {
                const uint32_t g0 = (s / 32) * 32 * G + s % 32;  // the stream's first group in the sub-block
                put_stream(v, t, a, L, g0, w);
                if (w - data > 65535) return 0;
                const uint16_t e16 = (uint16_t)(w - data), ep = (uint16_t)(mcum[mv + 32 * g0] - mcum[mv]);
                memcpy(sub + 2 * s, &e16, 2);
                memcpy(sub + 2 * S + 4 + 2 * s, &ep, 2);
            }
            memcpy(sub + 2 * S, &mcum[mv], 4);
            memcpy(sub + 4 * S + 4, mbase + (mv >> lgk), nr);
            while ((w - out) & 15) *w++ = 0;
            put_raw(v, a, kSub, w);
            o = w + kSub / 2;
        }
    }
    memcpy(out, &h, sizeof h);
    return (uint64_t)(o - out);
}

// ---- decoder ----
// The header of an X piece of `bytes` bytes with S streams (nr: rows a sub-block, dense X only), checked: magic, counts, every span /
// sub-block's streams and raw plane inside the piece with the reader's slack. False when it is not one.
static inline bool header(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, ent::PieceHdr &h) {
    if (bytes < sizeof h) return false;
    memcpy(&h, p, sizeof h);
    if (h.magic != (kMagicX | S) || h.n != kVals || h.nsub != kNSub || (S != 4 && S != 16 && S != 64 && S != 128 && S != 256)) return false;
    const uint32_t L = kSub / S;
    if (S < 32) {
        const uint32_t W = 32 / S;
        for (uint32_t sp = 0; sp < S; sp++) {
            const uint64_t at = h.off[sp * W];
            for (uint32_t k = 1; k < W; k++)
                if (h.off[sp * W + k] != at) return false;
            if (at < sizeof h || at + 64 > bytes) return false;
            uint64_t tot = 0;
            for (uint32_t l = 0; l < 32; l++) {
                uint16_t n16;
                memcpy(&n16, p + at + 2 * l, 2);
                tot += n16;
            }
            const uint64_t raw = (at + 64 + tot + 15) & ~15ull;
            if (raw + 16ull * L > bytes || (sp + 1 < S && raw + 16ull * L != h.off[(sp + 1) * W])) return false;
        }
    } else {
        for (uint32_t sb = 0; sb < kNSub; sb++) {
            const uint64_t at = h.off[sb], data = at + 4 * S + 4 + nr;
            if (at < sizeof h || (at & 3) || data > bytes) return false;
            uint16_t prev = 0;
            for (uint32_t s = 0; s < S; s++) {
                uint16_t e16;
                memcpy(&e16, p + at + 2 * s, 2);
                if (e16 < prev) return false;
                prev = e16;
            }
            const uint64_t raw = (data + prev + 15) & ~15ull;
            if (raw + kSub / 2 > bytes || (sb + 1 < kNSub && ((raw + kSub / 2 + 3) & ~3ull) != h.off[sb + 1])) return false;
        }
    }
    return true;
}

// Four streams of L values each (q: their starts; the reader may look up to 8 bytes past each) into tmp + s L: ent::decode_sub's
// loop as is (the multi-symbol table, 4-way interleave).
static inline void dec4(const uint8_t *const qs[4], uint32_t L, const ent::Table &t, uint8_t *tmp) {
    const uint8_t *q[4] = {qs[0], qs[1], qs[2], qs[3]};
    uint8_t *o[4], *e[4];
    uint64_t b[4] = {0, 0, 0, 0};
    unsigned c[4] = {0, 0, 0, 0};
    for (int s = 0; s < 4; s++) o[s] = tmp + (uint64_t)s * L, e[s] = tmp + (uint64_t)(s + 1) * L;
#define ENTX_REFILL(s) (b[s] |= ent::rd64(q[s]) << c[s], q[s] += (63 - c[s]) >> 3, c[s] |= 56)
    while (o[0] + 16 <= e[0] && o[1] + 16 <= e[1] && o[2] + 16 <= e[2] && o[3] + 16 <= e[3]) {
        for (int s = 0; s < 4; s++) ENTX_REFILL(s);
        for (int k = 0; k < 5; k++)
            for (int s = 0; s < 4; s++) {
                const uint64_t x = t.tm[b[s] & ((1u << ent::kMaxLen) - 1)];
                const unsigned nb = (x >> 32) & 0xff;
                memcpy(o[s], &x, 4);
                o[s] += (x >> 40) & 0xff, b[s] >>= nb, c[s] -= nb;
            }
    }
    for (int s = 0; s < 4; s++)
        while (o[s] < e[s]) {
            ENTX_REFILL(s);
            const unsigned x = t.t1[b[s] & ((1u << ent::kMaxLen) - 1)];
            *o[s]++ = (uint8_t)x, b[s] >>= x >> 8, c[s] -= x >> 8;
        }
#undef ENTX_REFILL
}

// FP8 bytes of 4 streams' groups: stream i's group j has its exponents at ex + i L + 32 j, its raw bytes at raw + 16 gi, its output at
// dst + 32 gi, gi = g0 + i + 32 j (the 4 streams are consecutive lanes: a step writes 128 consecutive bytes).
static inline void join4(const uint8_t *ex, uint32_t L, const uint8_t *raw, uint8_t *dst, uint32_t g0, uint32_t n32) {
#if defined(ENT_NEON)
    const uint8x16_t m15 = vdupq_n_u8(15), m8 = vdupq_n_u8(8), m7 = vdupq_n_u8(7);
#endif
    for (uint32_t j = 0; j < n32; j++)
        for (uint32_t i = 0; i < 4; i++) {
            const uint64_t gi = g0 + i + 32ull * j;
            const uint8_t *e = ex + (uint64_t)i * L + 32 * j, *r = raw + 16 * gi;
            uint8_t *d = dst + 32 * gi;
#if defined(ENT_NEON)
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
}

// Unit u (0 .. 31) of an X piece (header h, checked by header()) into out (the piece's kVals bytes; the unit writes only its own
// values); tmp: kSub + 16 bytes. S = 4: four streams of a span; S >= 64: a sub-block (S / 4 quartets of its streams). nr: dense X only.
static inline void decode_unit(const uint8_t *p, const ent::PieceHdr &h, const ent::Table &t, uint32_t S, uint32_t nr, int u, uint8_t *out,
                               uint8_t *tmp) {
    const uint32_t L = kSub / S;
    if (S < 32) {  // units a span ups = 32 / S (8 for S = 4), quartets a unit nq = S / 4 (1 for S = 4)
        const uint32_t W = 32 / S, ups = kUnits / S, nq = 8 / ups, sp = (uint32_t)u / ups;
        const uint8_t *spb = p + h.off[sp * W], *data = spb + 64;
        uint32_t st[33];
        st[0] = 0;
        for (uint32_t l = 0; l < 32; l++) {
            uint16_t n16;
            memcpy(&n16, spb + 2 * l, 2);
            st[l + 1] = st[l] + n16;
        }
        const uint8_t *raw = p + (((uint64_t)(data - p) + st[32] + 15) & ~15ull);
        uint8_t *dst = out + (uint64_t)sp * 32 * L;
        for (uint32_t qi = 0; qi < nq; qi++) {
            const uint32_t l0 = 4 * ((u % ups) * nq + qi);
            const uint8_t *q[4] = {data + st[l0], data + st[l0 + 1], data + st[l0 + 2], data + st[l0 + 3]};
            dec4(q, L, t, tmp);
            join4(tmp, L, raw, dst, l0, L / 32);
        }
    } else {
        const uint32_t G = L / 32;
        const uint8_t *sub = p + h.off[u], *data = sub + 4 * S + 4 + nr;
        uint16_t end[256];
        memcpy(end, sub, 2 * S);
        const uint8_t *raw = p + (((uint64_t)(data - p) + end[S - 1] + 15) & ~15ull);
        uint8_t *dst = out + (uint64_t)u * kSub;
        for (uint32_t s0 = 0; s0 < S; s0 += 4) {
            const uint8_t *q[4];
            for (int i = 0; i < 4; i++) q[i] = data + (s0 + i ? end[s0 + i - 1] : 0);
            dec4(q, L, t, tmp);
            join4(tmp, L, raw, dst, (s0 / 32) * 32 * G + s0 % 32, G);
        }
    }
}

// A whole X piece of `bytes` bytes into out (kVals bytes); tables[h.table] must exist. False when it is not one.
static inline bool decode(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, const ent::Table *tables, int ntables, uint8_t *out,
                          uint8_t *tmp) {
    ent::PieceHdr h;
    if (!header(p, bytes, S, nr, h) || h.table >= ntables) return false;
    for (uint32_t u = 0; u < kUnits; u++) decode_unit(p, h, tables[h.table], S, nr, (int)u, out, tmp);
    return true;
}

}  // namespace entx
