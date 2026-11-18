// V1 (generic-engine migration, design 6): the routing weights, old against new, bit for bit, on score rows.
//
// The rows: a STBL_GUESS_LOG file (any build, GPU: header int32 layers, experts, top-k, float32 bias [layers][experts];
// per forward and layer il: int32 il, n, first position, routed ids [n][top-k], uint8 uncached [2][experts], float32 the
// stale-router scores of layers il + 1 and il + 2 [n][experts] each). Those are real sqrt-softplus router outputs; each
// non-zero row is routed with the bias of its layer. Without a file: deterministic synthetic rows plus edge cases
// (ties, equal rows, tiny and huge scores).
//
// Old: the engine's expressions as they stand on main (moe / wave_launch / the prefill: w = s; w /= sum + 1e-20f;
// w *= scale; the DSpark draft: s / (sum + 1e-20f) * scale), with top-k of s + bias, ties to the lower index, and the sum
// in rank order. New: built with -DROUTER_SPEC='"<tree>/stbl/core/router.h"' (S4 on; run_v1.sh does), route_new() calls
// the engine's route_weight with a RouterSpec of that scale; without it, the two old forms against each other.
// Build as the engine's host code is built (nvcc's host compiler: g++ -O2 -std=c++17, no -ffast-math, ISO mode so no
// FP contraction): g++ -O2 -std=c++17 route_weights.cpp -o route_weights. Usage: route_weights [GUESS_LOG] [--scale S]
// (default 1.5, routed_scaling_factor). Exit 0 when every weight agrees bit for bit.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef ROUTER_SPEC
#include ROUTER_SPEC
#endif

// core/moe_sched.cu top_k, verbatim
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}

// moe(): the sum in rank order, then per routed expert w = s; w /= sum + 1e-20f; w *= scale
void route_old(const float *sc, const std::vector<int> &order, float scale, float *w) {
    float sum = 0.f;
    for (size_t i = 0; i < order.size(); i++) sum += sc[order[i]];
    for (size_t i = 0; i < order.size(); i++) {
        float wt = sc[order[i]];
        wt /= sum + 1e-20f;
        wt *= scale;
        w[i] = wt;
    }
}

// ds_moe() (DSpark): the same in one expression
void route_old_ds(const float *sc, const std::vector<int> &order, float scale, float *w) {
    float sum = 0.f;
    for (size_t i = 0; i < order.size(); i++) sum += sc[order[i]];
    for (size_t i = 0; i < order.size(); i++) w[i] = sc[order[i]] / (sum + 1e-20f) * scale;
}

void route_new(const float *sc, const std::vector<int> &order, float scale, float *w) {
#ifdef ROUTER_SPEC
    RouterSpec r;
    r.scale = scale;
    float sum = 0.f;  // in rank order, as moe() / wave_launch / the prefill / ds_moe add them
    for (size_t i = 0; i < order.size(); i++) sum += sc[order[i]];
    for (size_t i = 0; i < order.size(); i++) w[i] = route_weight(r, sc[order[i]], sum);
#else
    route_old_ds(sc, order, scale, w);
#endif
}

struct Stats {
    uint64_t rows = 0, weights = 0, bad = 0;
};

void check_row(const float *sc, const std::vector<float> &bias, int E, int K, float scale, Stats &st) {
    const std::vector<int> order = top_k(sc, bias, E, K);
    std::vector<float> a(K), b(K);
    route_old(sc, order, scale, a.data());
    route_new(sc, order, scale, b.data());
    st.rows++, st.weights += K;
    for (int i = 0; i < K; i++)
        if (memcmp(&a[i], &b[i], 4)) {
            if (st.bad++ < 10) fprintf(stderr, "differs: row %llu rank %d expert %d: %.9g vs %.9g\n", (unsigned long long)st.rows, i, order[i], a[i], b[i]);
        }
}

int main(int argc, char **argv) {
    std::string path;
    float scale = 1.5f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--scale") && i + 1 < argc) scale = (float)atof(argv[++i]);
        else path = argv[i];
    }
    Stats st;
    if (!path.empty()) {
        FILE *f = fopen(path.c_str(), "rb");
        if (!f) return fprintf(stderr, "cannot open %s\n", path.c_str()), 2;
        int hdr[3];
        if (fread(hdr, 4, 3, f) != 3) return fprintf(stderr, "short header\n"), 2;
        const int L = hdr[0], E = hdr[1], K = hdr[2];
        std::vector<std::vector<float>> bias(L, std::vector<float>(E));
        for (auto &b : bias)
            if (fread(b.data(), 4, E, f) != (size_t)E) return fprintf(stderr, "short bias\n"), 2;
        for (int rec[3]; fread(rec, 4, 3, f) == 3;) {
            const int il = rec[0], n = rec[1];
            std::vector<int> ids((size_t)n * K);
            std::vector<uint8_t> cold(2 * (size_t)E);
            std::vector<float> s((size_t)2 * n * E);
            if (fread(ids.data(), 4, ids.size(), f) != ids.size() || fread(cold.data(), 1, cold.size(), f) != cold.size() ||
                fread(s.data(), 4, s.size(), f) != s.size())
                return fprintf(stderr, "truncated record\n"), 2;
            for (int d = 0; d < 2; d++) {
                if (il + 1 + d >= L) continue;
                for (int j = 0; j < n; j++) {
                    const float *row = s.data() + ((size_t)d * n + j) * E;
                    if (std::all_of(row, row + E, [](float x) { return x == 0.f; })) continue;  // not written (STBL_LENS off etc.)
                    check_row(row, bias[il + 1 + d], E, K, scale, st);
                }
            }
        }
        fclose(f);
    } else {
        const int E = 384, K = 6;
        std::mt19937 rng(20261118);
        std::normal_distribution<float> nd(0.f, 2.f);
        std::uniform_real_distribution<float> ud(-0.05f, 0.05f);
        std::vector<float> bias(E), row(E);
        for (int r = 0; r < 20000; r++) {
            for (int e = 0; e < E; e++) {
                const float x = nd(rng);
                row[e] = sqrtf(log1pf(expf(x)));  // sqrt(softplus): the router's scores
                bias[e] = r % 3 ? ud(rng) : 0.f;
            }
            if (r % 97 == 0) std::fill(row.begin(), row.end(), row[0]);  // all tied
            if (r % 89 == 0) row[3] = row[5] = row[7];                    // a tie inside the top
            if (r % 83 == 0)
                for (float &v : row) v *= 1e-30f;                          // sum near the 1e-20 guard
            if (r % 79 == 0)
                for (float &v : row) v *= 1e30f;
            check_row(row.data(), bias, E, K, scale, st);
        }
    }
    printf("route_weights: %llu rows, %llu weights, %llu differ (scale %g)\n", (unsigned long long)st.rows,
           (unsigned long long)st.weights, (unsigned long long)st.bad, scale);
    return st.bad || !st.rows ? 1 : 0;
}
