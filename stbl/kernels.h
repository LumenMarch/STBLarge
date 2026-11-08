// STBLarge DeepSeek-V4.1 kernels (see kernels.cu). Activations are fp32 device buffers.
#pragma once
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st);
// dst = act_quant_fp8(src), out of place.
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st);
void stbl_act_quant_fp4(float *x, int n, int block, int e4m3_scale, cudaStream_t st);
void stbl_round_bf16(float *x, int n, cudaStream_t st);
void stbl_scale_bf16(float *x, float a, int n, cudaStream_t st);

void stbl_gemv_fp8(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out,
                   cudaStream_t st);
void stbl_gemv_mxfp4(float *y, const void *w, const float *x, int rows, int k, cudaStream_t st);
// n <= kMxBatch matrices of one shape in one launch, each computed as by stbl_gemv_mxfp4.
enum { kMxBatch = 16 };
void stbl_gemv_mxfp4_batch(float *const *y, const void *const *w, const float *const *x, int n, int rows, int k,
                           cudaStream_t st);
// n <= kMxBatch matrices w[j], matrix j with ncol[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]; each
// column bit for bit as stbl_gemv_mxfp4.
void stbl_gemv_mxfp4_cols(const void *const *w, const int *ncol, const float *const *x, float *const *y, int n,
                          int rows, int k, cudaStream_t st);
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows,
                    cudaStream_t st);
void stbl_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out, cudaStream_t st);
// n <= 8 positions: x is [n][k] (bf16: column stride xs), y is [n][rows]; each column bit for bit as
// the one-column call.
void stbl_gemv_fp8_n(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out, int n,
                     cudaStream_t st);
void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows,
                      int n, cudaStream_t st);
void stbl_gemv_f32_n(float *y, const float *w, const float *x, int rows, int k, int round_out, int n, cudaStream_t st);

void stbl_rms_norm(float *out, const float *x, const float *weight, int rows, int dim, float eps, cudaStream_t st);
void stbl_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, cudaStream_t st);
// n consecutive positions: x + j * xstride with cos_sin + j * rope.
void stbl_rope_n(float *x, size_t xstride, const float *cos_sin, int n, int heads, int width, int rope, int inverse,
                 cudaStream_t st);
// as stbl_rope_n with cos_sin = table + *pos0 * rope, *pos0 read on the device.
void stbl_rope_n_at(float *x, size_t xstride, const float *table, const int *pos0, int n, int heads, int width, int rope,
                    int inverse, cudaStream_t st);
void stbl_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                   const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, cudaStream_t st);
void stbl_hc_pre(float *out, const float *x, const float *pre, int hc, int dim, cudaStream_t st);
void stbl_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                  int dim, cudaStream_t st);
void stbl_hc_mixes_n(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                     const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st);
void stbl_hc_pre_n(float *out, const float *x, const float *pre, int hc, int dim, int n_pos, cudaStream_t st);
void stbl_hc_post_n(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                    int dim, int n_pos, cudaStream_t st);
void stbl_sparse_attn(float *out, const float *q, const float *kv1, int n1, const float *kv2, const int *idx,
                      int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st);
// n <= 8 consecutive positions pos0 .. pos0 + n - 1 (pos0 = *pos_dev when given), one launch for all: position j as
// stbl_attn_idx + stbl_sparse_attn give it once the window slots of positions 0..j are written (q, out [n][heads][d];
// picks + j * pstride; nwin = min(w, pos + 1), npick = ratio ? min(ktop, (pos + 1) / ratio) : 0), while the window cache
// win still holds the rows from before them: their own rows are read from kvs [n][d]. n_idx_max >= each nwin + npick.
void stbl_sparse_attn_n(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                        const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                        int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st);
// kvs row j into window slot (pos0 + j) % w, j < n <= w (pos0 = *pos_dev when given), the slot's old row first to
// undo + j * d (unless undo is null).
void stbl_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int n, int d,
                    cudaStream_t st);
void stbl_sqrt_softplus(float *s, int n, cudaStream_t st);
void stbl_swiglu(float *out, const float *g, const float *u, float weight, float limit, int n, cudaStream_t st);
// count <= kMxBatch consecutive n-long segments, segment j scaled by weights[j].
void stbl_swiglu_batch(float *out, const float *g, const float *u, const float *weights, int count, float limit, int n,
                       cudaStream_t st);
void stbl_axpy(float *y, const float *x, float a, int n, cudaStream_t st);
// FP8 copy (e4m3 [rows][k], e8m0 scale per 32 x 32 tile) of a BF16 matrix; rows, k multiples of 32.
void stbl_quant_fp8_tiles(void *q, void *scale, const void *w, int rows, int k, cudaStream_t st);
// y = W x for FP8 rows (e4m3, e8m0 per 32 x 32), bit for bit stbl_gemv_bf16_n on the exact BF16 copy.
void stbl_gemv_fp8w_n(float *y, const void *w, const void *scale, const float *x, size_t xs, int rows, int k,
                      int round_out, int group_rows, int n, cudaStream_t st);
// values of the FP8 copy (q, scale) that do not reproduce the BF16 matrix w exactly (load time only)
unsigned stbl_fp8_mismatch(const void *q, const void *scale, const void *w, int rows, int k, cudaStream_t st);
// out = bf16(in) (load time); returns how many values BF16 does not hold exactly
unsigned stbl_f32_to_bf16(void *out, const float *in, size_t n, cudaStream_t st);
// blocks MXFP4 blocks of 17 bytes at dst from the checkpoint's FP4 codes w (16 bytes per block) and E8M0 scales s (one
// per block); w and s may be pinned host memory. Returns the launch's cudaError_t.
int stbl_mxfp4_pack(void *dst, const void *w, const void *s, size_t blocks, cudaStream_t st);
// out[j] = bf16(sum of eo[j][0..K) in order, plus shared[j]), j < n; each [dim].
void stbl_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim, cudaStream_t st);
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st);
// table row of the token at *token (device), one copy.
void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st);
// *out = argmax of row + bias (lowest index among ties); pv, pi: 256-entry device scratch.
void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st);
void stbl_hc_mean(float *out, const float *h, int hc, int dim, cudaStream_t st);
void stbl_engram_rows(float *out, const void *rows, int n_rows, cudaStream_t st);
void stbl_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                      cudaStream_t st);
void stbl_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d,
                      cudaStream_t st);
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st);
// picks[0..min(n, k)) = offset + indices of the k largest s (lowest index among ties), ascending; s unread if n <= k.
void stbl_index_topk(int *picks, const float *s, int n, int k, int offset, cudaStream_t st);
// aidx = 0..nwin-1 followed by picks[0..npick).
void stbl_attn_idx(int *aidx, int nwin, const int *picks, int npick, cudaStream_t st);

#ifdef __cplusplus
}
#endif
