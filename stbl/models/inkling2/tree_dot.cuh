// Inkling 2: a dot product summed in the order of a GPU library's GEMM, given as a summation tree (W, tile, comb): lane l < W
// adds the products k = s + l, s + l + W, ... of each tile [s, s + tile) by fma from 0, the tiles' sums onto its total in K
// order; the W totals then in lane order (comb 0) or by xor halving W / 2, ..., 1 as lane 0 sees it (comb 1). (1, K, 0) is fma
// from 0 in K order. ab(k, a, b) gives the k-th pair. W <= 32.
#pragma once

template <class F>
__device__ float ik_tree_dot(F ab, int K, int W, int tile, int comb) {
    float part[32];
    for (int l = 0; l < W; l++) {
        float tot = 0.f;
        bool first = true;
        for (int s = 0; s < K; s += tile) {
            const int e = s + tile < K ? s + tile : K;
            float acc = 0.f;
            for (int k = s + l; k < e; k += W) {
                float a, b;
                ab(k, a, b);
                acc = __fmaf_rn(a, b, acc);
            }
            tot = first ? acc : __fadd_rn(tot, acc);
            first = false;
        }
        part[l] = tot;
    }
    if (comb == 1) {
        for (int off = W / 2; off > 0; off /= 2)
            for (int l = 0; l < off; l++) part[l] = __fadd_rn(part[l], part[l + off]);
        return part[0];
    }
    float r = part[0];
    for (int l = 1; l < W; l++) r = __fadd_rn(r, part[l]);
    return r;
}
