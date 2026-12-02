// Hy4-flash's Engram rows of a position (header only, plain C++: the recipe and scripts/hy4_v1/engram_rows.cpp include it).
// HYV4FlashEngramLayer.hash_ngrams (Transformers PR #50903 c2ec850 modeling_hy_v4_flash.py) on the n-gram tokens
// HYV4FlashTextModel.build_ngram_tokens gives (the token, then the ones before it, the pad id where the sequence has none):
//   compressed = lookup_table[token] (tokens past the table: lookup_table[pad_id]);
//   mixed[k] = compressed[k] * multiplier[k] (int64; the multipliers keep it in range);
//   n-gram size s (2 .. max): mix = mixed[0] ^ ... ^ mixed[s - 1], head i of that size: mix % its prime;
// plus the head's first row in the shared table (HYV4FlashEngramEmbedding.head_offsets: the primes before it, summed).
#pragma once
#include <stdint.h>

#include <algorithm>
#include <vector>

struct HyEngramHash {
    const int32_t *lookup = nullptr;  // lookup_table [n]
    int64_t lookup_n = 0;
    int64_t pad = 0;                  // engram_pad_id (a raw token id)
    int ngram = 3, heads = 8;         // max n-gram size, heads per n-gram size
    const uint64_t *mult = nullptr;   // [ngram]: this layer's multipliers
    const uint64_t *primes = nullptr; // [(ngram - 1) heads]: this layer's head moduli, n-gram size 2 first
    const uint64_t *off = nullptr;    // [(ngram - 1) heads]: each head's first row

    // Rows [(ngram - 1) heads] of position p of the token history hist (raw ids, hist[0 .. p]).
    void rows(const int64_t *hist, int64_t p, int64_t *out) const {
        int64_t mixed[8];
        for (int k = 0; k < ngram; k++) {
            const int64_t tok = p - k >= 0 ? hist[p - k] : pad;
            const int64_t c = lookup[tok >= 0 && tok < lookup_n ? tok : pad];
            mixed[k] = (int64_t)((uint64_t)c * mult[k]);
        }
        int64_t mix = mixed[0];
        for (int s = 2; s <= ngram; s++) {
            mix ^= mixed[s - 1];
            for (int h = 0; h < heads; h++) {
                const int i = (s - 2) * heads + h;
                out[i] = (int64_t)((uint64_t)mix % primes[i] + off[i]);
            }
        }
    }
};

// NumPy's np.random.default_rng(seed).integers(0, high, size=n, dtype=np.int64) for a seed < 2^32 and 2^32 < high < 2^63:
// SeedSequence (numpy/random/bit_generator.pyx: hashmix / mix over a pool of 4 words, generate_state(4, uint64)), PCG64
// (numpy/random/src/pcg64: pcg64_set_seed, the 128-bit LCG with the XSL-RR output), and the bounded draw of
// random_bounded_uint64_fill (Lemire's method, bounded_lemire_uint64). HYV4FlashEngramLayer.draw_hash_multipliers draws the
// Engram multipliers this way; scripts/hy4_v1 checks it against NumPy.
inline std::vector<int64_t> hy_numpy_integers(uint32_t seed, int64_t high, int n) {
    typedef unsigned __int128 u128;
    const uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
    const uint32_t MIX_L = 0xca01f9ddu, MIX_R = 0x4973f715u;
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t v) {
        v ^= hc;
        hc *= MULT_A;
        v *= hc;
        v ^= v >> 16;
        return v;
    };
    auto mix = [](uint32_t x, uint32_t y) {
        uint32_t r = MIX_L * x - MIX_R * y;
        r ^= r >> 16;
        return r;
    };
    uint32_t pool[4];
    for (int i = 0; i < 4; i++) pool[i] = hashmix(i == 0 ? seed : 0u);  // the entropy of an int seed < 2^32: [seed]
    for (int s = 0; s < 4; s++)
        for (int d = 0; d < 4; d++)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    uint32_t w[8];
    uint32_t hb = INIT_B;
    for (int i = 0; i < 8; i++) {
        uint32_t v = pool[i % 4];
        v ^= hb;
        hb *= MULT_B;
        v *= hb;
        v ^= v >> 16;
        w[i] = v;
    }
    uint64_t val[4];
    for (int i = 0; i < 4; i++) val[i] = (uint64_t)w[2 * i] | (uint64_t)w[2 * i + 1] << 32;
    const u128 mult = ((u128)2549297995355413924ULL << 64) + 4865540595714422341ULL;
    const u128 initstate = ((u128)val[0] << 64) + val[1], initseq = ((u128)val[2] << 64) + val[3];
    u128 state = 0;
    const u128 inc = (initseq << 1) | 1;
    state = state * mult + inc;
    state += initstate;
    state = state * mult + inc;
    auto next64 = [&] {
        state = state * mult + inc;
        const uint64_t x = (uint64_t)(state >> 64) ^ (uint64_t)state;
        const unsigned r = (unsigned)(state >> 122);
        return (x >> r) | (x << ((64 - r) & 63));
    };
    const uint64_t rng = (uint64_t)high - 1, excl = rng + 1;
    std::vector<int64_t> out;
    for (int i = 0; i < n; i++) {
        u128 m = (u128)next64() * excl;
        uint64_t left = (uint64_t)m;
        if (left < excl) {
            const uint64_t threshold = (UINT64_MAX - rng) % excl;
            while (left < threshold) m = (u128)next64() * excl, left = (uint64_t)m;
        }
        out.push_back((int64_t)(m >> 64));
    }
    return out;
}

// HYV4FlashEngramLayer.draw_hash_multipliers: seed engram_seed + 10007 * layer_id (the 1-based engram_layer_ids entry), half_bound =
// max(1, int64 max // compressed_vocab // 2), multipliers = 2 * drawn + 1.
inline std::vector<uint64_t> hy_hash_multipliers(int64_t seed, int64_t layer_id, int ngram, int64_t compressed_vocab) {
    const int64_t half = std::max<int64_t>(1, INT64_MAX / compressed_vocab / 2);
    std::vector<uint64_t> m;
    for (int64_t d : hy_numpy_integers((uint32_t)(seed + 10007 * layer_id), half, ngram)) m.push_back((uint64_t)d * 2 + 1);
    return m;
}
