// ops/attn_mqa.cuh: what other compile units use of ops/attn_mqa.cu (S10): the sparse attention's scores kernel and its
// shapes (ops/prefill_attn.cu instantiates it on its rows).
#pragma once
#include "ops/common.cuh"
#include "ops/fp4_kv.cuh"

namespace {

// Sparse decode attention: q [heads][d]; idx picks rows (-1 = none) from the window cache kv1 (idx < n1)
// or the compressed cache kv2 (row idx - n1); sink per head.
// Probabilities are rounded to bf16 before the value product, output rounded to bf16. One block per head.
// Sparse attention in two launches with the arithmetic of the one-block-per-head kernel: k_attn_scores
// computes every (head, pick) dot product by one warp (lane-strided products added by the warp tree) into
// g_attn_sc; k_attn_out takes kAttnHeads heads and 256 output dims per block, adds the exps in index order and
// accumulates each output dim over the picks in order, loading 32 picks ahead of the additions.
constexpr int kAttnMax = 64 * 1024;  // heads x picks

// kScoreHeads heads x 16 picks per block, one pick per warp at a time: the kv row is loaded once and
// dotted with each head's q (staged in shared memory), each dot added as the reference does.
constexpr int kScoreHeads = 8;

// Query blockIdx.z (q + z * qstride; scores at rows.scores(z)) reads the rows `rows` gives for it.
template <class R, int PB = 16, bool Kv2Fp4 = false>  // PB picks per block
__global__ void k_attn_scores(R rows, const float *q, size_t qstride, int d, float scale, int l2_on = 1) {
    pdl_wait();
    const uint64_t pol = l2_pol_el(l2_on);
    extern __shared__ float qs[];  // [kScoreHeads][d]
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;  // several queries: the grid of the longest list
    q += blockIdx.z * qstride;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * kScoreHeads, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < kScoreHeads * d; i += blockDim.x) qs[i] = q[(size_t)h0 * d + i];
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int t = blockIdx.y * PB + threadIdx.x / 32; t < t_end; t += blockDim.x / 32) {
        const float *row = rows.row(t);
        float v[16];  // d <= 512
        if (row)
#pragma unroll
            for (int c = 0; c < 16; c++) v[c] = lane + c * 32 < d ? kv_load1<Kv2Fp4>(row, lane + c * 32, d, pol) : 0.f;
        for (int hh = 0; hh < kScoreHeads; hh++) {
            float a = 0.f;
            if (row)
#pragma unroll
                for (int c = 0; c < 16; c++)
                    if (lane + c * 32 < d) a += qs[hh * d + lane + c * 32] * v[c];
            a = warp_sum(a);
            if (lane == 0) g_sc[(size_t)(h0 + hh) * n_idx + t] = row ? a * scale : -INFINITY;
        }
    }
}

// k_attn_out with the same arithmetic in fewer instructions per pick, and the exps added off the critical path: the picks
// with a row (idx >= 0; the others add nothing) listed once per block in order with their row pointers and the 4 heads'
// bf16(exp) side by side (one 16-byte read per pick), each head's maximum by one warp (max is exact, so any order gives the
// same value), and the exps of each head added in index order by one thread of an extra warp while the other warps
// accumulate their output dims over the listed picks in order.
constexpr int kAttnDims = 256;  // output dims per block (blockDim.x = kAttnDims + 32)

}  // namespace
