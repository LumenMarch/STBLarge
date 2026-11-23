// Hy4-flash, no GPU: the Engram rows of HyEngramHash (models/hy_v4_flash/engram_hash.h, what the recipe reads) for check.py's
// token sequences, printed for check.py to compare with its line-by-line transcription of the reference hash.
// Input (stdin): "lookup N PAD NGRAM HEADS" + N values; per Engram layer "layer LAYER_ID SEED VOCAB PRIMES[(NGRAM - 1) HEADS]"
// (the multipliers drawn here, hy_hash_multipliers: NumPy's default_rng in C++); then "seq L t0 .. tL-1" lines. Output: per
// layer "mult layer m0 .. m(NGRAM - 1)", then per layer, sequence and position: "layer seq pos row0 .. row(NGRAM - 1) HEADS - 1".
#include <stdio.h>

#include <iostream>
#include <string>
#include <vector>

#include "models/hy_v4_flash/engram_hash.h"

int main() {
    std::string tag;
    int64_t n, pad;
    int ngram, heads;
    std::cin >> tag >> n >> pad >> ngram >> heads;
    std::vector<int32_t> lookup(n);
    for (auto &v : lookup) std::cin >> v;
    const int per = (ngram - 1) * heads;
    std::vector<std::vector<uint64_t>> mult, primes, off;
    std::vector<std::vector<int64_t>> seqs;
    while (std::cin >> tag) {
        if (tag == "layer") {
            int64_t lid, seed, vocab;
            std::cin >> lid >> seed >> vocab;
            mult.push_back(hy_hash_multipliers(seed, lid, ngram, vocab)), primes.emplace_back(per), off.emplace_back(per);
            uint64_t at = 0;
            for (int i = 0; i < per; i++) std::cin >> primes.back()[i], off.back()[i] = at, at += primes.back()[i];
        } else if (tag == "seq") {
            int len;
            std::cin >> len;
            seqs.emplace_back(len);
            for (auto &v : seqs.back()) std::cin >> v;
        }
    }
    std::vector<int64_t> rows(per);
    for (size_t li = 0; li < mult.size(); li++) {
        printf("mult %zu", li);
        for (uint64_t x : mult[li]) printf(" %llu", (unsigned long long)x);
        printf("\n");
    }
    for (size_t li = 0; li < mult.size(); li++) {
        HyEngramHash e;
        e.lookup = lookup.data(), e.lookup_n = n, e.pad = pad, e.ngram = ngram, e.heads = heads;
        e.mult = mult[li].data(), e.primes = primes[li].data(), e.off = off[li].data();
        for (size_t s = 0; s < seqs.size(); s++)
            for (int64_t p = 0; p < (int64_t)seqs[s].size(); p++) {
                e.rows(seqs[s].data(), p, rows.data());
                printf("%zu %zu %lld", li, s, (long long)p);
                for (int64_t r : rows) printf(" %lld", (long long)r);
                printf("\n");
            }
    }
    return 0;
}
