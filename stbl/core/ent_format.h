// The entropy-coded form of FP8 e4m3 expert weights (STBL_ENT; design: notes 设计-GLM无损熵编码-2026-11-23.md): lossless, the
// 4 exponent bits of every value Huffman-coded, its sign and 3 mantissa bits kept as a raw nibble. Decoded, a piece gives back
// the checkpoint's bytes exactly. Shared by the converter (stbl/entconv.cpp), the engine (core/ent_store.cu: the load check and
// the decode threads, through stbl/ent_decode.cpp) and the tests (scripts/ent/). Self-contained; included at file scope
// (stbl/model.cu: at its end, where nvcc compiles it without NEON; the hot decode is in the host-compiled stbl/ent_decode.cpp).
//
// Units (the same coding as scripts/lossless/lossless.c's hufm, measured 11-23):
//   piece      kPiece = 2 MiB of decoded bytes (the engine's read piece), decodable alone;
//   sub-block  kSubVals = 64 Ki values of a piece, decodable alone (several threads share a piece by sub-blocks); a piece has
//              ceil(n / kSubVals) of them, at most kMaxSubs.
// A coded piece:
//   PieceHdr   magic, the code table's number, the values n, the sub-blocks, CRC32C of the decoded bytes, each sub-block's
//              offset from the piece's start;
//   sub-block  u32 len[4] (bytes of 4 interleaved bit streams), the streams (stream s codes values s*len/4 .. (s+1)*len/4 - 1,
//              LSB first, canonical codes, at most kMaxLen bits), then the raw plane: len / 2 bytes, byte q of each 32 values
//              = nibble of value q | nibble of value q + 16 << 4, a nibble = sign << 3 | 3 mantissa bits.
// Values per sub-block must be a multiple of 64 (pieces of other sizes are stored as is; the converter's choice).
// A code table (one per layer and matrix kind) is the 16 exponent symbols' code lengths; every symbol has one (lengths 1..11),
// so any piece can be coded with any table.
#pragma once
#include <stdint.h>
#include <string.h>

#include <vector>
#if defined(__ARM_NEON) && !defined(__CUDACC__)  // NEON in host compilers only (the engine decodes in stbl/ent_decode.cpp)
#define ENT_NEON 1
#include <arm_neon.h>
#endif

// Every function here is static inline: each compile unit that includes this header (stbl/model.cu, built with __CUDACC__ and
// so without the NEON path, and stbl/ent_decode.cpp, with it) keeps its own copy, never one shared weak symbol the linker picks.
namespace ent {

constexpr uint32_t kVersion = 1;
constexpr uint32_t kMagic = 0x31544e45u;  // "ENT1"
constexpr uint64_t kPiece = 2ull << 20;
constexpr uint64_t kSubVals = 1ull << 16;
constexpr int kMaxSubs = 32;
constexpr int kMaxLen = 11;
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kSlack = 16;  // the stream reader looks up to 8 bytes past a stream (into the next one or the raw plane)

struct PieceHdr {
    uint32_t magic;
    uint16_t table;
    uint16_t nsub;
    uint32_t n;        // values (= decoded bytes)
    uint32_t crc;      // CRC32C of the decoded bytes
    uint32_t off[kMaxSubs];  // each sub-block's offset from the piece's start
};
static_assert(sizeof(PieceHdr) == 144, "ent piece header");

struct Table {
    uint8_t len[16] = {};
    uint32_t code[16] = {};  // bit-reversed canonical codes (LSB first)
    uint16_t t1[1 << kMaxLen] = {};  // next kMaxLen bits -> symbol | length << 8
    uint64_t tm[1 << kMaxLen] = {};  // up to 3 symbols a lookup: bytes 0..2 symbols, bits 32..39 bits used, 40..47 symbols
};

// Code lengths (1..kMaxLen) for the 16 exponents from their counts; every symbol gets a code (counts + 1), the longest at most
// kMaxLen (counts halved until it fits).
static inline void build_lengths(const uint64_t *count16, uint8_t *len) {
    uint64_t f[16];
    for (int s = 0; s < 16; s++) f[s] = count16[s] + 1;
    for (;;) {
        uint64_t w[32];
        int par[32], alive[32], nn = 16;
        for (int s = 0; s < 16; s++) w[s] = f[s], par[s] = -1, alive[s] = 1;
        for (int m = 0; m < 15; m++) {
            int a = -1, b = -1;
            for (int i = 0; i < nn; i++) {
                if (!alive[i]) continue;
                if (a < 0 || w[i] < w[a]) b = a, a = i;
                else if (b < 0 || w[i] < w[b]) b = i;
            }
            alive[a] = alive[b] = 0, par[a] = par[b] = nn, w[nn] = w[a] + w[b], par[nn] = -1, alive[nn] = 1, nn++;
        }
        int mx = 0;
        for (int s = 0; s < 16; s++) {
            int d = 0;
            for (int x = s; par[x] >= 0; x = par[x]) d++;
            len[s] = (uint8_t)d, mx = d > mx ? d : mx;
        }
        if (mx <= kMaxLen) return;
        for (int s = 0; s < 16; s++) f[s] = (f[s] >> 1) | 1;
    }
}

// The table from code lengths (canonical codes, the decode tables). False when the lengths are not a code (0 or > kMaxLen, or
// not a complete prefix code).
static inline bool build_table(const uint8_t *len, Table &t) {
    uint64_t kraft = 0;
    for (int s = 0; s < 16; s++) {
        if (!len[s] || len[s] > kMaxLen) return false;
        kraft += 1ull << (kMaxLen - len[s]);
    }
    if (kraft != 1ull << kMaxLen) return false;
    memcpy(t.len, len, 16);
    uint32_t c = 0;
    int prev = 0;
    for (int l = 1; l <= kMaxLen; l++)
        for (int s = 0; s < 16; s++)
            if (len[s] == l) {
                c <<= (l - prev), prev = l;
                uint32_t r = 0;
                for (int b = 0; b < l; b++) r |= ((c >> b) & 1) << (l - 1 - b);
                t.code[s] = r, c++;
            }
    for (int s = 0; s < 16; s++)
        for (uint32_t i = t.code[s]; i < (1u << kMaxLen); i += 1u << len[s]) t.t1[i] = (uint16_t)(s | len[s] << 8);
    for (uint32_t w = 0; w < (1u << kMaxLen); w++) {
        uint32_t e = t.t1[w], l = e >> 8, syms = e & 255, nb = l, ns = 1, rem = kMaxLen - l, x = w >> l;
        for (int k = 0; k < 2; k++) {
            const uint32_t e2 = t.t1[x], l2 = e2 >> 8;
            if (!l2 || l2 > rem) break;
            syms |= (e2 & 255) << (8 * ns), nb += l2, ns++, rem -= l2, x >>= l2;
        }
        t.tm[w] = syms | (uint64_t)nb << 32 | (uint64_t)ns << 40;
    }
    return true;
}

static inline void count(const uint8_t *v, uint64_t n, uint64_t *count16) {
    for (uint64_t i = 0; i < n; i++) count16[(v[i] >> 3) & 15]++;
}

static inline bool piece_codable(uint64_t n) { return n > 0 && n % 64 == 0 && (n + kSubVals - 1) / kSubVals <= (uint64_t)kMaxSubs; }

// The largest a coded piece of n values can be (the converter's buffer): header, per sub-block 16 bytes, the streams at
// kMaxLen bits a value with a byte of rounding each, the raw planes.
static inline uint64_t max_coded(uint64_t n) { return sizeof(PieceHdr) + (n + kSubVals - 1) / kSubVals * (16 + 4) + n * kMaxLen / 8 + n / 2 + kSlack; }

// Codes v (n values, piece_codable) with table t (number `id`) into out (max_coded(n) bytes); returns the coded bytes.
// crc: CRC32C of the n decoded bytes (the caller's; the header carries it).
static inline uint64_t encode(const uint8_t *v, uint64_t n, const Table &t, uint16_t id, uint32_t crc, uint8_t *out) {
    PieceHdr h;
    memset(&h, 0, sizeof h);
    h.magic = kMagic, h.table = id, h.n = (uint32_t)n, h.crc = crc, h.nsub = (uint16_t)((n + kSubVals - 1) / kSubVals);
    uint8_t *o = out + sizeof h;
    for (int sb = 0; sb < h.nsub; sb++) {
        const uint64_t a = sb * kSubVals, len = n - a < kSubVals ? n - a : kSubVals;
        h.off[sb] = (uint32_t)(o - out);
        uint32_t ln[4];
        uint8_t *w = o + 16;
        for (int s = 0; s < 4; s++) {
            uint8_t *w0 = w;
            uint64_t acc = 0;
            int nb = 0;
            for (uint64_t i = a + s * len / 4; i < a + (s + 1) * len / 4; i++) {
                const int sym = (v[i] >> 3) & 15;
                acc |= (uint64_t)t.code[sym] << nb, nb += t.len[sym];
                while (nb >= 8) *w++ = (uint8_t)acc, acc >>= 8, nb -= 8;
            }
            if (nb) *w++ = (uint8_t)acc;
            ln[s] = (uint32_t)(w - w0);
        }
        memcpy(o, ln, 16);
        for (uint64_t i = 0; i < len; i += 32)
            for (int q = 0; q < 16; q++) {
                const uint8_t x = v[a + i + q], y = v[a + i + q + 16];
                w[i / 2 + q] = (uint8_t)((((x >> 4) & 8) | (x & 7)) | (((y >> 4) & 8) | (y & 7)) << 4);
            }
        o = w + len / 2;
    }
    memcpy(out, &h, sizeof h);
    return (uint64_t)(o - out);
}

// The header of a coded piece of `bytes` bytes, checked (magic, counts, offsets inside it, and every sub-block's streams and
// raw plane inside it with the reader's slack); false when it is not one.
static inline bool header(const uint8_t *p, uint64_t bytes, PieceHdr &h) {
    if (bytes < sizeof h) return false;
    memcpy(&h, p, sizeof h);
    if (h.magic != kMagic || !piece_codable(h.n) || h.nsub != (h.n + kSubVals - 1) / kSubVals) return false;
    for (int sb = 0; sb < h.nsub; sb++) {
        const uint64_t len = h.n - sb * kSubVals < kSubVals ? h.n - sb * kSubVals : kSubVals;
        if (h.off[sb] < sizeof h || (uint64_t)h.off[sb] + 16 > bytes) return false;
        uint32_t ln[4];
        memcpy(ln, p + h.off[sb], 16);
        const uint64_t end = (uint64_t)h.off[sb] + 16 + (uint64_t)ln[0] + ln[1] + ln[2] + ln[3] + len / 2;
        if (end > bytes || (sb + 1 < h.nsub && end != h.off[sb + 1])) return false;
    }
    return true;
}

static inline uint64_t rd64(const uint8_t *p) {
    uint64_t x;
    memcpy(&x, p, 8);
    return x;
}

// Sub-block sb of a coded piece (header h, checked) into out + sb * kSubVals; tmp: kSubVals + 16 bytes of scratch. The stream
// reader may read up to 8 bytes past the piece's last stream: the raw plane follows it.
static inline void decode_sub(const uint8_t *p, const PieceHdr &h, const Table &t, int sb, uint8_t *out, uint8_t *tmp) {
    const uint64_t a = sb * kSubVals, len = h.n - a < kSubVals ? h.n - a : kSubVals;
    const uint8_t *in = p + h.off[sb];
    uint32_t ln[4];
    memcpy(ln, in, 16);
    const uint8_t *q[4];
    uint8_t *o[4], *e[4];
    uint64_t b[4] = {0, 0, 0, 0};
    unsigned c[4] = {0, 0, 0, 0};
    q[0] = in + 16;
    for (int s = 0; s < 4; s++) {
        if (s) q[s] = q[s - 1] + ln[s - 1];
        o[s] = tmp + s * len / 4, e[s] = tmp + (s + 1) * len / 4;
    }
    const uint8_t *raw = q[3] + ln[3];
#define ENT_REFILL(s) (b[s] |= rd64(q[s]) << c[s], q[s] += (63 - c[s]) >> 3, c[s] |= 56)
    while (o[0] + 16 <= e[0] && o[1] + 16 <= e[1] && o[2] + 16 <= e[2] && o[3] + 16 <= e[3]) {
        for (int s = 0; s < 4; s++) ENT_REFILL(s);
        for (int k = 0; k < 5; k++)
            for (int s = 0; s < 4; s++) {
                const uint64_t x = t.tm[b[s] & ((1u << kMaxLen) - 1)];
                const unsigned nb = (x >> 32) & 0xff;
                memcpy(o[s], &x, 4);
                o[s] += (x >> 40) & 0xff, b[s] >>= nb, c[s] -= nb;
            }
    }
    for (int s = 0; s < 4; s++)
        while (o[s] < e[s]) {
            ENT_REFILL(s);
            const unsigned x = t.t1[b[s] & ((1u << kMaxLen) - 1)];
            *o[s]++ = (uint8_t)x, b[s] >>= x >> 8, c[s] -= x >> 8;
        }
#undef ENT_REFILL
    uint8_t *dst = out + a;
#if defined(ENT_NEON)
    const uint8x16_t m15 = vdupq_n_u8(15), m8 = vdupq_n_u8(8), m7 = vdupq_n_u8(7);
    for (uint64_t i = 0; i < len; i += 32) {
        const uint8x16_t rb = vld1q_u8(raw + i / 2), ra = vandq_u8(rb, m15), rc = vshrq_n_u8(rb, 4);
        const uint8x16_t s0 = vld1q_u8(tmp + i), s1 = vld1q_u8(tmp + i + 16);
        vst1q_u8(dst + i, vorrq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(ra, m8), 4), vshlq_n_u8(s0, 3)), vandq_u8(ra, m7)));
        vst1q_u8(dst + i + 16, vorrq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(rc, m8), 4), vshlq_n_u8(s1, 3)), vandq_u8(rc, m7)));
    }
#else
    for (uint64_t i = 0; i < len; i += 32)
        for (int k = 0; k < 16; k++) {
            const uint8_t rb = raw[i / 2 + k], lo = rb & 15, hi = rb >> 4;
            dst[i + k] = (uint8_t)((lo & 8) << 4 | tmp[i + k] << 3 | (lo & 7));
            dst[i + 16 + k] = (uint8_t)((hi & 8) << 4 | tmp[i + 16 + k] << 3 | (hi & 7));
        }
#endif
}

// A whole coded piece of `bytes` bytes into out (its n bytes); tables[h.table] must exist. False when it is not a coded piece
// or names a table outside ntables.
static inline bool decode(const uint8_t *p, uint64_t bytes, const Table *tables, int ntables, uint8_t *out, uint8_t *tmp) {
    PieceHdr h;
    if (!header(p, bytes, h) || h.table >= ntables) return false;
    for (int sb = 0; sb < h.nsub; sb++) decode_sub(p, h, tables[h.table], sb, out, tmp);
    return true;
}

}  // namespace ent
