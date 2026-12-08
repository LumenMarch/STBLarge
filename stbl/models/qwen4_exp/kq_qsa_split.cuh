// The arithmetic of b12x's Qwen sparse GQA (attention/paged/_selected_forward.py: the selected-position forward with kv_warps
// 2, its split partials and _SparseGqaMergeKernel; attention/_shared/contiguous/softmax.py's online softmax with arch 120;
// _shared/cute/ops.py's reductions) and of its representative scores (attention/qsa/_score_cute.py's MMA path), as functions a
// host build can run too: models/qwen4_exp/kernels_qsa.cu's split kernels call them per thread, and a host driver calls the same
// code to check it against a transcription of the reference. Only the data movement stays in the kernels.
//
// A tile is 32 selected columns (16 kv_warps 2). Per (row, kv head, split) the split takes tiles split, split + splits, ...
// of the 65 that cover the 2,051 selection columns (b12x kernel lines 720-801). Per tile: S = Q K^T by 16 chained m16n8k16
// BF16 MMAs (dims 16 k .. 16 k + 15, from zero), columns past the selection -inf; one warp's lane holds rows g = lane / 4 and
// g + 8, the columns qsa_col(lane % 4, i), i = 0..7; the online softmax below; P = bf16(exp) times V by 2 chained MMAs (tokens
// 0..15, 16..31) onto O times the row scale. Then per split O times rcp.approx(sum) (fp32 partial) and its log-sum-exp, or with
// one split O times it rounded to BF16 (the direct entry of prefills over 64 rows); the merge weighs the partials by
// ex2((lse - max) log2e) and adds them in b12x's order (split s with s + 32, then a pairwise tree over the 32 lanes).
//
// Where the reference's instructions are not in its source (the CuTe DSL compiler decides them) the choice is a template
// argument: kFma, whether `a * b + c` contracts into fma (STBL_QW_QSA_FMA; unset, as STBL_QW_FMA for the other CuTe ports). The rest is fixed:
// ex2 / rcp / lg2 approximate with ftz (the merge's own ex2 is inline asm in the source), the merge's 1 / x IEEE (no fast-math
// division), the packed f32x2 adds of the row sum separate.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__CUDA__)
#define QSA_HD __host__ __device__ __forceinline__
#else
#define QSA_HD inline
#endif

namespace qsa {

constexpr int kTile = 32, kTiles = 65, kSelW = 2051, kRows = 16;  // tile columns; tiles over the 2,051 selection columns
constexpr float kSl2 = 1.4426950408889634f * 0.0625f;              // the score scale: fp32(1/16) * fp32(log2e), exact
constexpr float kLog2e = 1.4426950408889634f, kLn2 = 0.6931471805599453f;
constexpr float kIdxScale = 0.0883883461356163f;                    // fp32(1 / sqrt(128))

// fp32 primitives: the instruction on the device; on the host a stand-in (exact multiply / add / fma with -ffp-contract=off;
// ex2 / rcp / lg2 through double, rounded once, ftz on input and output). The host stand-ins are not the hardware's
// approximations: a host run checks the order and the rounding points, not those instructions' values.
QSA_HD float ftz(float x) { return fabsf(x) < 1.17549435e-38f ? copysignf(0.f, x) : x; }
#ifdef __CUDA_ARCH__
QSA_HD float mul(float a, float b) { return __fmul_rn(a, b); }
QSA_HD float add(float a, float b) { return __fadd_rn(a, b); }
QSA_HD float sub(float a, float b) { return __fsub_rn(a, b); }
QSA_HD float fma_(float a, float b, float c) { return __fmaf_rn(a, b, c); }
QSA_HD float div_(float a, float b) { return __fdiv_rn(a, b); }
QSA_HD float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
QSA_HD float rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
QSA_HD float lg2(float x) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
QSA_HD float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
#else
QSA_HD float mul(float a, float b) { return a * b; }
QSA_HD float add(float a, float b) { return a + b; }
QSA_HD float sub(float a, float b) { return a - b; }
QSA_HD float fma_(float a, float b, float c) { return fmaf(a, b, c); }
QSA_HD float div_(float a, float b) { return a / b; }
QSA_HD float ex2(float x) { return ftz((float)exp2((double)ftz(x))); }
QSA_HD float rcp(float x) { return ftz((float)(1.0 / (double)ftz(x))); }
QSA_HD float lg2(float x) { return (float)log2((double)ftz(x)); }
QSA_HD float bf(float x) {  // round to nearest even (NaN kept quiet)
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) u |= 0x00400000u;
    else u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    memcpy(&x, &u, 4);
    return x;
}
#endif
QSA_HD float fmx(float a, float b) { return fmaxf(a, b); }
template <bool kFma>
QSA_HD float mad(float a, float b, float c) { return kFma ? fma_(a, b, c) : add(mul(a, b), c); }

// The host's stand-in for one m16n8k16 BF16 MMA element: d = c + sum_k a_k b_k (products exact), summed in double in k order
// and rounded once. The device runs the instruction itself; what it does inside is the hardware's (an item to measure).
QSA_HD float mma16_host(float c, const float *a, const float *b) {
    double s = 0.0;
    for (int k = 0; k < 16; k++) s += (double)a[k] * (double)b[k];
    return (float)(s + (double)c);
}

// The selection column of value i (0..7) of quad lane q in a 32-column tile: n8 block i / 2, column 2 q + i % 2.
QSA_HD int col(int q, int i) { return 8 * (i >> 1) + 2 * q + (i & 1); }

// Splits of a role (vLLM's rows of the call: 1 -> 64, 2..4 -> 32, 5..64 -> 16, over 64 -> the direct entry, one split).
QSA_HD int tiles_of(int split, int splits) { return (kTiles - split + splits - 1) / splits; }
QSA_HD int tile_at(int split, int splits, int i) { return split + i * splits; }

// A lane's 8 values of one row: its max (softmax.py:64-68 with ops.fmax_reduce's arch >= 100, size 8 branch; with the running
// max unless first). The quad's max follows (any order: max is exact).
QSA_HD float tmax(const float *v, float run, bool first) {
    float m0 = first ? fmx(v[0], v[1]) : fmx(fmx(run, v[0]), v[1]);
    const float m1 = fmx(v[2], v[3]), m2 = fmx(v[4], v[5]), m3 = fmx(v[6], v[7]);
    m0 = fmx(m0, m1);
    return fmx(fmx(m0, m2), m3);
}

// After the quad's max mx (the row's new running max; prev: the old one): v becomes exp2(v sl2 - mx' sl2) (mx' = 0 when mx
// is -inf), sum this lane's running sum (ops.fadd_reduce's packed branch: (sum r + v0, v1), (v2, v3), (v4, v5), (v6, v7);
// [0] + [1], [2] + [3], [0] + [2]; x + y); returns the row scale exp2((prev - mx') sl2), 1 on the first tile.
template <bool kFma>
QSA_HD float texp(float *v, float mx, float prev, float &sum, bool first) {
    const float m = mx == -INFINITY ? 0.f : mx;
    const float ms = mul(m, kSl2);
    for (int i = 0; i < 8; i++) v[i] = ex2(kFma ? fma_(v[i], kSl2, -ms) : sub(mul(v[i], kSl2), ms));
    float r = 1.f, x0 = v[0], y0 = v[1];
    if (!first) {
        r = ex2(mul(sub(prev, m), kSl2));
        x0 = add(mul(sum, r), v[0]);
        y0 = add(0.f, v[1]);
    }
    const float x = add(add(x0, v[2]), add(v[4], v[6])), y = add(add(y0, v[3]), add(v[5], v[7]));
    sum = add(x, y);
    return r;
}

// The row's sum (the quad's four running sums by the butterfly over lanes q ^ 1, then q ^ 2: quad_sum) and its raw max: the
// output scale rcp.approx(sum) (1 for a zero or NaN sum) and the log-sum-exp ((max sl2 + lg2(sum)) ln2; -inf for a zero or NaN
// sum; softmax.py:102-138).
QSA_HD float quad_sum(float a, float b, float c, float d) { return add(add(a, b), add(c, d)); }
template <bool kFma>
QSA_HD void finish(float tot, float mx, float &scale, float &lse) {
    const bool z = tot == 0.f || tot != tot;
    const float safe = z ? 1.f : tot;
    scale = rcp(safe);
    lse = z ? -INFINITY : mul(mad<kFma>(mx, kSl2, lg2(safe)), kLn2);
}

// The merge's weights of one head (lane l: splits l and l + 32): w[s] = ex2((lse[s] - max) log2e) (0 for -inf), the inverse
// of their sum (lane-local (0 + w_l) + w_{l+32}, then the butterfly over offsets 1, 2, 4, 8, 16; IEEE 1 / x, 0 when not > 0).
QSA_HD float merge_weights(const float *lse, int splits, float *w) {
    float mx = -INFINITY;
    for (int s = 0; s < splits; s++) mx = fmx(mx, lse[s]);
    float d[32];
    for (int l = 0; l < 32; l++) {
        d[l] = 0.f;
        for (int k = 0; k < 2; k++) {
            const int s = l + 32 * k;
            const float x = s < splits && lse[s] > -INFINITY ? ex2(mul(sub(lse[s], mx), kLog2e)) : 0.f;
            if (s < 64) w[s] = x;
            d[l] = add(d[l], x);
        }
    }
    for (int o = 1; o < 32; o <<= 1) {
        float e[32];
        for (int l = 0; l < 32; l++) e[l] = add(d[l], d[l ^ o]);
        for (int l = 0; l < 32; l++) d[l] = e[l];
    }
    return d[0] > 0.f ? div_(1.f, d[0]) : 0.f;
}
// One merge lane's pair (split l, and l + 32 when there is one): (0 + p_l w_l) + p_{l+32} w_{l+32}.
template <bool kFma>
QSA_HD float merge_pair(int l, int splits, const float *p, size_t ps, const float *w) {
    float t = 0.f;
    if (l < splits) t = mad<kFma>(p[(size_t)l * ps], w[l], t);
    if (l + 32 < splits) t = mad<kFma>(p[(size_t)(l + 32) * ps], w[l + 32], t);
    return t;
}
// The 32 pairs' tree (stage k adds lane 2^k ahead into every 2^(k+1)-th) times the inverse (merge_sum), rounded to BF16.
QSA_HD float merge_sum(float *t, float inv) {
    for (int k = 0; k < 5; k++)
        for (int l = 0; l < 32; l += 2 << k) t[l] = add(t[l], t[l + (1 << k)]);
    return mul(t[0], inv);
}
QSA_HD float merge_tree(float *t, float inv) { return bf(merge_sum(t, inv)); }

// _score_cute.py's representative score (lines 151-171) from the 4 heads' dots d (8 chained m16n8k16 MMAs over the 128 dims,
// a group a row, a head a column): relu each, added from 0 in head order, times fp32(1 / sqrt(128)).
QSA_HD float idx_score(const float *d) {
    float s = 0.f;
    for (int h = 0; h < 4; h++) s = add(s, fmx(d[h], 0.f));
    return mul(s, kIdxScale);
}

// b12x's final order of the chosen groups (_copy_stable_topk_kernel: keys score bits << 32 | ~id, sorted descending): the
// place of entry i among cnt (score bits u[], group g[]): how many have a larger score, or the same and a smaller group.
QSA_HD int rank(const uint32_t *u, const int *g, int cnt, int i) {
    int r = 0;
    for (int k = 0; k < cnt; k++) r += u[k] > u[i] || (u[k] == u[i] && g[k] < g[i]);
    return r;
}

}  // namespace qsa
