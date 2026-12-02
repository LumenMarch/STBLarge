// GLM-5.3-Flash's own kernels (models/glm5_next/kernels_*.cu, a compile unit each): what only this recipe uses. Activations are
// fp32 device buffers holding BF16 values where the reference has BF16 tensors; each kernel states the reference arithmetic it
// follows (Transformers @ 671aa77 modeling_glm5_next.py with its pure-torch fallbacks, models/glm5_next/recipe.cu). Included
// by stbl/model.cu after kernels.h.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- mHC (kernels_mhc.cu): Glm5NextTextHyperConnection on n positions' streams S [n][hc][dim] (BF16 values)
// mix[r] = F.linear(x * fp32(rsqrt(mean(x^2) + eps)), fn.float())[r] over the flattened hc dim stream (fn BF16 [mix][hc dim]);
// pre = sigmoid(mix * scale[0] + base) + hc_eps; post = 2 sigmoid(mix * scale[1] + base); comb = softmax_row(mix * scale[2] +
// base) + hc_eps, then a column normalization and iters - 1 (row, column) ones, each x / (sum + hc_eps). pre / post [n][hc],
// comb [n][hc][hc] (row i, column j as the reference's view). part: scratch of n (mix + 1) floats.
void stbl_glm_hc_coef(float *pre, float *post, float *comb, const float *S, const void *fn, const float *scale, const float *base,
                      int hc, int dim, int iters, float eps, float hc_eps, int n, float *part, cudaStream_t st);
// The pre coefficients alone (the mixes' first hc rows), as stbl_glm_hc_coef gives them (the look-ahead lens).
void stbl_glm_hc_pre_only(float *pre, const float *S, const void *fn, const float *scale, const float *base, int hc, int dim, float eps,
                          float hc_eps, int n, float *part, cudaStream_t st);
// The block's merge: S_out[i] = bf16(bf16(bf16(post[i]) * x) + bf16(sum over j of bf16(comb[j][i]) * S_in[j])) (the reference's
// post.to(bf16) * out + matmul(comb.to(bf16)^T, residual), in BF16); x [n][dim]. S_out may be S_in.
void stbl_glm_hc_post(float *S_out, const float *S_in, const float *x, const float *post, const float *comb, int hc, int dim, int n,
                      cudaStream_t st);
// Glm5NextTextHyperHead: out [n][dim] = bf16((S0 + S1 + S2 + S3) * (1 / hc)) (torch mean of BF16 in fp32).
void stbl_glm_hc_mean(float *out, const float *S, int hc, int dim, int n, cudaStream_t st);

// ---- KDA (kernels_kda.cu): Glm5NextTextLinearAttention, recurrent path (recurrent_kimi_delta_attention) for every position
// The causal short convolution with SiLU on n positions pos0 ..: x [3][n][ch / 3] (the q, k, v projections, BF16 values; channel
// c of position j is x[c / (ch / 3)][j][c % (ch / 3)]), w [ch][kw]
// (the checkpoint's BF16 values: under the FP8 quantizer conv1d stays BF16, ref/glm-ref progress 2-3); ring [R][ch]: the
// convolution inputs of position p in row p % R (zeros before position 0; the history is read before any row is written).
// out[j][c] = bf16(silu(bf16(sum over t of w[c][t] * in(pos0 + j - (kw - 1) + t)))) (the BF16 conv's fp32 sums, BF16 output,
// silu in BF16); write: the positions' inputs go into the ring (the last R of them).
void stbl_glm_kda_conv(float *out, float *ring, const float *x, const float *w, int ch, int kw, int n, int pos0, int R, int write,
                       cudaStream_t st);
// Per position and head the recurrence's inputs, into rec [n][heads][kRecRow] (kRecRow = 3 hd + 4): k = l2norm(k) (fp32,
// sqrt(sum k^2 + 1e-6)), g = lower * sigmoid(exp(A_log[h]) * (fb + dt_bias)) (fp32), v, beta = fp32(bf16(sigmoid(b))); and
// q = l2norm(q) * hd^-0.5 into qn [n][heads][hd]. qkv [n][3 heads hd] (conv outputs), fb [n][heads hd], b [n][heads].
void stbl_glm_kda_prep(float *rec, float *qn, const float *qkv, const float *fb, const float *b, const float *A_log, const float *dt,
                       float lower, int heads, int hd, int n, cudaStream_t st);
// The recurrence of every head (state S [heads][hd k][hd v], fp32): first the `fold` positions of rec_old (records as
// stbl_glm_kda_prep writes them), then the n positions of rec_new with qn, each: S *= exp(g) (per key row), m = S^T k,
// delta = beta (v - m), S += k delta^T, o = S^T q (o [n][heads][hd], BF16 values). S is written back with the fold applied, and
// with commit also the n new positions (commit 0: they stay recorded in rec_new; the next call folds them). write 0: nothing
// written but o (the stall-time guess). n positions of one call give bit for bit what n calls of one position give.
void stbl_glm_kda_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o, int n, int commit,
                      int write, int heads, int hd, cudaStream_t st);
int stbl_glm_kda_rec_row(int hd);
// Glm5NextTextRMSNormGated: out = bf16(w * (x * rsqrt(mean(x^2) + eps)) * sigmoid(gate)) per head of hd (fp32), x / gate
// [n][heads hd] BF16 values, w [hd] fp32.
void stbl_glm_gated_norm(float *out, const float *x, const float *gate, const float *w, int heads, int hd, float eps, int n,
                         cudaStream_t st);

// ---- misc (kernels_misc.cu)
// nn.LayerNorm(hd, eps) on BF16 rows (weight, bias BF16 values in fp32): out = bf16((x - mean) * rsqrt(var + eps) * w + b), the
// mean and the biased variance in fp32 (two passes); into BF16 storage out16 + r * os.
void stbl_glm_layer_norm16(uint16_t *out16, size_t os, const float *x, size_t xs, const float *w, const float *b, int rows, int dim,
                           float eps, cudaStream_t st);
// k-pool groups g0 .. g0 + count - 1 (tokens 4 g .. 4 g + 3) of the BF16 index keys tk and gate scores tg (token t in row
// t % R; R 0: row t) [rows][d]: per
// channel the softmax over the 4 slots of (tg + ape) in fp32, the probabilities BF16, pool = bf16(sum over slots of
// bf16(prob * key)) into out [g][d] (fp32 BF16 values); d = 128.
void stbl_glm_pool4(float *out, const uint16_t *tk, const uint16_t *tg, const float *ape, int g0, int count, int d, int R,
                    cudaStream_t st);
// The FP8 SwiGLU of GLM's MLPs and experts: cnt rows of inter values, mid = bf16(bf16(silu(min(g, limit))) * clamp(u, +-limit)),
// then quantized for the down projection as QA128 into row c of mid (row stride ld floats >= stbl_qa128_floats(inter)); g, u
// rows ld apart too. inter % 128 == 0.
void stbl_glm_swiglu_q(float *mid, const float *g, const float *u, size_t ld, int cnt, int inter, float limit, cudaStream_t st);
// q rows of src [q][width] (BF16 values) into eo + yi[q] * width as BF16 (yi on the device).
void stbl_glm_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st);
// out = bf16(a + b), n values (the residual adds of the draft head's layer).
void stbl_glm_add_bf16(float *out, const float *a, const float *b, int n, cudaStream_t st);

// ---- STBL_F12_RES (kernels_res.cu): a rows x k wv12 block (core/wv12_format.h: dense, the row records rec, the escapes esc) back
// into its BF16 matrix out [rows][k], as wv12::decode_block gives it (the prefill's sub-chunks past kMaxPos positions). 0 = shape
// not covered (rows % 4, k % 512).
int stbl_glm_wv12_decode(uint16_t *out, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, cudaStream_t st);

#ifdef __cplusplus
}
#endif
