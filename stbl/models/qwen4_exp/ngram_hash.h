// Qwen3.8-Flash-Next's n-gram hash (Qwen4ExpTextNGramEmbedding.forward, modeling_qwen4_exp.py @ 812d96e): the 16 table rows of a
// position from its token and the two before it. Host-only and self-contained (scripts and tests include it on its own), so it
// includes nothing but <stdint.h> and calls no kernel. Included by stbl/model.cu at file scope (core/parts.h STBL_PART_GLOBAL).
#pragma once
#include <stdint.h>

struct QwNgramHash {
    const int64_t *mult = nullptr;  // layer_multipliers [ngram]
    const int64_t *vsz = nullptr;   // ngram_heads_vocab_sizes [(ngram - 1) heads] (primes)
    const int64_t *off = nullptr;   // ngram_heads_offsets [(ngram - 1) heads]
    int ngram = 3, heads = 8;       // ngram_size, heads_per_ngram
    int64_t eos = 0;                // the token that starts a new segment

    // The context token `shift` positions before position p of the token history hist (hist[i] the token at position i): the
    // eos token when position p - shift is before the sequence or before the segment p is in (_shift_right_ignore_eos: a
    // segment starts after each eos token at a position before p; an eos token at p itself does not cut its own context).
    int64_t ctx(const int64_t *hist, int64_t p, int shift) const {
        for (int s = 1; s <= shift; s++)
            if (p - s < 0 || hist[p - s] == eos) return eos;
        return hist[p - shift];
    }

    // The (ngram - 1) heads rows of position p into rows[]: per n-gram size g = 2 .. ngram, mix = t0 m0 ^ t1 m1 ^ .. (int64 products,
    // two's complement wrap), head h's row = torch.remainder(mix, vsz[h]) + off[h] (the remainder takes the divisor's sign).
    void rows(const int64_t *hist, int64_t p, int64_t *out) const {
        int64_t t[8];
        for (int s = 0; s < ngram && s < 8; s++) t[s] = s ? ctx(hist, p, s) : hist[p];
        for (int g = 2; g <= ngram; g++) {
            uint64_t mix = (uint64_t)t[0] * (uint64_t)mult[0];
            for (int s = 1; s < g; s++) mix ^= (uint64_t)t[s] * (uint64_t)mult[s];
            for (int h = 0; h < heads; h++) {
                const int i = (g - 2) * heads + h;
                int64_t r = (int64_t)mix % vsz[i];
                if (r != 0 && (r < 0) != (vsz[i] < 0)) r += vsz[i];
                out[i] = r + off[i];
            }
        }
    }
};
