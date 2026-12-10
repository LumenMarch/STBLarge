// Inkling 2 (models/inkling2/kernels_*.cu): the C entry points of its kernels. Activations are fp32 device buffers (BF16
// values where the official tensor is BF16); small fp32 weights (norm weights, clip scales, convolution taps) are fp32 copies
// of the checkpoint's values. Where the official order of a sum is the GPU library's, a parameter picks the order.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// RMSNorm over rows of dim: out = round?(w * (x * rsqrt(mean(x^2) + eps))), w null = no weight. The sum of squares in the order
// of a block reduction `lanes` wide (a power of two), loads of 4 consecutive values (vec 1, dim a multiple of 4) or 4 loads
// `lanes` apart (vec 0); mean = sum * fp32(1 / dim).
void stbl_ik_rms(float *out, const float *x, const float *w, int rows, int dim, float eps, int lanes, int vec, int round_bf16,
                 cudaStream_t st);
// L2 clip of rows of dim (row r uses scale row r % heads; scale null = none): h = x (* scale), f = min(thr / (|h| + 1e-6), 1),
// out = round?(h f); |h| = sqrt of the sum of h^2 in the order of stbl_ik_rms with vec 0, each step fma(h, h, acc) (fma 1) or
// acc + fp32(h h); thr / d as one division (recip 0) or fp32(1 / d) * thr (recip 1).
void stbl_ik_l2clip(float *out, const float *x, const float *scale, int rows, int heads, int dim, float thr, int lanes, int fma,
                    int recip, int round_bf16, cudaStream_t st);
// Position scale of n values, per_pos a position from pos0: out = bf16(x (1 + alpha log(max((pos + 1) fp32(1 / n_floor), 1)))).
void stbl_ik_logscale(float *out, const float *x, int n, int per_pos, int pos0, float alpha, int n_floor, cudaStream_t st);
// Static causal depthwise convolution of n positions x [n][C] with taps w [C][K] (w[c][K - 1] on the current position):
// out = bf16((sum_k w x + x) fp32(1 / sqrt(K + 1))), the taps oldest first from 0, fma (fma 1) or separate multiply and add.
// state [K - 1][C] (oldest first) holds the inputs before x and takes the last K - 1 of [state; x]; null = none before x.
void stbl_ik_sconv(float *out, float *state, const float *x, const float *w, int n, int C, int K, int fma, cudaStream_t st);
// Dynamic causal convolution: tap (t, c, lag) = static_w[lag][c] + wdyn[t][head(c) K + lag] (lag 0 = the current position),
// out = bf16((sum_lag x[t - lag] tap + x) fp32(1 / sqrt(2K + 1))), the products rounded, summed lag 0 first in order (pair 0)
// or as a tree of adjacent pairs (pair 1, K a power of two); state as stbl_ik_sconv.
void stbl_ik_dconv(float *out, float *state, const float *x, const float *wdyn, const float *static_w, int n, int C, int heads,
                   int K, int pair, cudaStream_t st);
// The router's choice from fp32 logits [rows][E]: scores = 1 / (1 + exp(-logit)) (written to scores when not null), the k
// largest scores + bias (ties to the smaller id), weights = score / (sum + 1e-20) * scale. order 0: by key descending, 1: by id
// ascending; sum_mode 0: in that order, 1: tree of adjacent pairs, 2: halving tree (k a power of two for 1 and 2).
void stbl_ik_route(int *idx, float *w, float *scores, const float *logits, const float *bias, int rows, int E, int k, float scale,
                   int order, int sum_mode, cudaStream_t st);
// out = tanh(x fp32(1 / cap)) cap.
void stbl_ik_softcap(float *out, const float *x, size_t n, float cap, cudaStream_t st);
// Relative position bias [heads][Sq][Sk]: dist = (qpos0 + q) - (kpos0 + k); 0 <= dist < extent: bf16(sum_d rs[q][h][d] proj[d][dist])
// (fp32, d ascending, fma), else 0.
void stbl_ik_relbias(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int d_rel, int extent, int qpos0,
                     int kpos0, cudaStream_t st);

#ifdef __cplusplus
}
#endif
