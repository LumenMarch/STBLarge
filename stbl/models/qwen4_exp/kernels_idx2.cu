// STBL_QW_IDX2 (unset: off; the 4-bit checkpoint's recipe sets 1 where it is unset, load.cu qw_keep_on): the QSA indexer's group scores and selection in the form without b12x's column order and without the
// MMA scores (kernels_qsa.cu stbl_qw_idx_select, form 0), bit for bit its kq_idx_score and kq_idx_select<false>.
// kq_idx2_score: a warp a group as there, but for every position of the call: the group's pooled key is read once and dotted with each
// position's query in kq_idx_score's order (lane l sums dims l, l + 32, l + 64, l + 96, the butterfly, relu, the heads added from 0,
// times fp32(1 / sqrt(128))); kq_idx_score reads the key again for each position.
// kq_idx2_select: kq_idx_select<false> with each radix round's digit found by one warp instead of thread 0's walk down the 256 counts:
// lane l holds digits 255 - 8 l .. 248 - 8 l, the lanes' counts added from the top (digit 0 left out: the walk stops there), the
// first lane whose running count reaches the need walks its own 8 digits as thread 0 does. The same digit and cut, integer sums.
// A compile unit of its own: kernels_qsa.cu's stbl_qw_idx_select calls in when the switch is on.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"

#include <stdio.h>
#include <string.h>

#include <stdexcept>
#include <string>

namespace {

constexpr int kI2Ih = 4, kI2Id = 128, kI2TopG = 512, kI2SelCap = KQ_SEL_CAP, kI2MaxN = 8;
constexpr float kI2Scale = 0.0883883461356163f;  // fp32(1 / sqrt(128)), as kernels_qsa.cu's kIdxScale

// score [j][gcap] for j < n, g < (p_j + 1) / 4 (p_j = pos0 + j; the leaf's column lc: lp, as kernels_qsa.cu's kernels take it); 8
// groups a block (a warp each), every position's query in shared memory.
__global__ void __launch_bounds__(256) kq_idx2_score(float *score, const float *iq, const float *gk, int pos0, int gcap, int n, int lc, int lp) {
    pdl_wait();
    __shared__ float qs[kI2MaxN * kI2Ih * kI2Id];
    for (int i = threadIdx.x; i < n * kI2Ih * kI2Id; i += 256) qs[i] = iq[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, g = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (g >= (pos0 + n) / 4) return;
    const float *kr = gk + (size_t)g * kI2Id;
    float kv[4];
#pragma unroll
    for (int e = 0; e < 4; e++) kv[e] = kr[lane + 32 * e];
    for (int j = 0; j < n; j++) {
        if (g >= ((j == lc ? lp : pos0 + j) + 1) / 4) continue;  // the whole warp: one g
        const float *q = qs + j * kI2Ih * kI2Id;
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < kI2Ih; h++) {
            float a = 0.f;
#pragma unroll
            for (int e = 0; e < 4; e++) a = __fadd_rn(a, __fmul_rn(q[h * kI2Id + lane + 32 * e], kv[e]));
            sc = __fadd_rn(sc, fmaxf(bfly_sum(a), 0.f));
        }
        if (lane == 0) score[(size_t)j * gcap + g] = __fmul_rn(sc, kI2Scale);
    }
}

// kernels_qsa.cu's block_scan: inclusive count of the flags before and at each thread of a 1024-thread block; the total into *tot.
__device__ __forceinline__ int i2_block_scan(bool f, int *wsum, int *tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const unsigned b = __ballot_sync(0xffffffffu, f);
    const int in = __popc(b & (0xffffffffu >> (31 - lane)));
    if (lane == 31) wsum[w] = in;
    __syncthreads();
    if (w == 0) {
        int v = wsum[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += u;
        }
        wsum[lane] = v;
    }
    __syncthreads();
    const int r = in + (w ? wsum[w - 1] : 0);
    if (threadIdx.x == 0) *tot = wsum[31];
    __syncthreads();
    return r;
}

// kq_idx_select<false> (kernels_qsa.cu) with the digit search of each round in warp 0.
__global__ void __launch_bounds__(1024) kq_idx2_select(int *sel, int *nsel, const float *score, int pos0, int gcap, int lc, int lp) {
    pdl_wait();
    __shared__ int hist[256], wsum[32], tot, cut;
    __shared__ unsigned pref;
    const int j = blockIdx.x, p = j == lc ? lp : pos0 + j, G = (p + 1) / 4, t = threadIdx.x;
    const float *sc = score + (size_t)j * gcap;
    int *out = sel + (size_t)j * kI2SelCap;
    unsigned prefix = 0, mask = 0;
    int need = kI2TopG;
    if (G > kI2TopG) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            for (int g = t; g < G; g += 1024) {
                const unsigned u = __float_as_uint(sc[g]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
            }
            __syncthreads();
            if (t < 32) {
                int s = 0;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int d = 255 - 8 * t - i;
                    if (d > 0) s += hist[d];
                }
                int inc = s;
                for (int o = 1; o < 32; o <<= 1) {
                    const int u = __shfl_up_sync(0xffffffffu, inc, o);
                    if (t >= o) inc += u;
                }
                const unsigned hit = __ballot_sync(0xffffffffu, inc >= need);
                const int L = hit ? __ffs(hit) - 1 : 31;
                if (t == L) {
                    int above = inc - s, dg = 255 - 8 * L;
                    for (int i = 0; i < 8 && dg > 0 && above + hist[dg] < need; i++, dg--) above += hist[dg];
                    cut = need - above;
                    pref = prefix | ((unsigned)dg << shift);
                }
            }
            __syncthreads();
            need = cut, prefix = pref, mask |= 255u << shift;
            __syncthreads();
        }
    }
    int base = 0, eq0 = 0;
    for (int g0 = 0; g0 < G; g0 += 1024) {
        const int g = g0 + t;
        bool take = g < G;
        if (G > kI2TopG) {
            const unsigned u = g < G ? __float_as_uint(sc[g]) : 0u;
            const bool eq = g < G && u == prefix;
            const int er = i2_block_scan(eq, wsum, &tot) - 1 + eq0;
            eq0 += tot;
            take = g < G && (u > prefix || (eq && er < need));
        }
        const int at = i2_block_scan(take, wsum, &tot) - 1 + base;
        if (take)
#pragma unroll
            for (int e = 0; e < 4; e++) out[4 * at + e] = 4 * g + e;
        base += tot;
    }
    for (int e = 4 * G + t; e <= p; e += 1024) out[4 * base + e - 4 * G] = e;
    if (t == 0) nsel[j] = 4 * base + p + 1 - 4 * G;
}

}  // namespace

extern "C" {

// STBL_QW_IDX2: unset, empty or "0" off, "1" on (read once; the first call with it on prints a line); any other value refused.
int stbl_qw_idx2_on() {
    static const int v = [] {
        const char *e = getenv("STBL_QW_IDX2");
        if (!e || !e[0] || !strcmp(e, "0")) return 0;
        if (strcmp(e, "1")) throw std::runtime_error(std::string("STBL_QW_IDX2=") + e + ": 0 or 1");
        fprintf(stderr, "stbl: STBL_QW_IDX2: 1 (the QSA indexer's scores a key read once for every position, the selection's digits by a warp)\n");
        return 1;
    }();
    return v;
}

// stbl_qw_idx_select's form 0 (sel, nsel, score, gcap, iq, gk, pos0, n, lc, lp as there; it checked the leaf's) with kq_idx2_score and
// kq_idx2_select. Returns 0 (nothing queued) for n outside 1 .. 8.
int stbl_qw_idx2(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, cudaStream_t st, int lc,
                 int lp) {
    if (n <= 0 || n > kI2MaxN) return 0;
    const int gmax = (pos0 + n) / 4;
    if (gmax > kI2TopG) {
        if (!score || gcap < gmax) throw std::runtime_error("stbl_qw_idx2: the score scratch holds fewer groups than are visible");
        launch(kq_idx2_score, GRID(gmax, 8), 256, 0, st, score, iq, gk, pos0, gcap, n, lc, lp);
    }
    launch(kq_idx2_select, n, 1024, 0, st, sel, nsel, (const float *)score, pos0, gcap, lc, lp);
    return 1;
}

}  // extern "C"
