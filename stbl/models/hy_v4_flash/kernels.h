// Hy4-flash's own kernels (models/hy_v4_flash/kernels_*.cu, a compile unit each): what only this recipe uses. Activations
// are fp32 device buffers holding BF16 values where the reference has BF16 tensors; each kernel states the reference
// arithmetic it follows (Transformers PR #50903 @ c2ec850 modeling_hy_v4_flash.py, the default eager attention and grouped_mm
// experts; DFly: vLLM PR #68296 @ 8cbb80e as ported in ref/dfly_ref.py). Included by stbl/model.cu after kernels.h.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- norms and elementwise (kernels_misc.cu; the plain RMSNorm, scale, BF16 storage and the iHC pre mix: ops/bf16_small.cu)
// nn.RMSNorm (torch's fused rms_norm, eps None: FLT_EPSILON): out = bf16(x * rsqrt(mean(x^2) + eps) * w) in fp32, one rounding;
// w null: no weight; row r's weight at w + r * ws (ws 0: one weight for all rows).
void stbl_hy_rms_norm_fused(float *out, size_t os, const float *x, size_t xs, const float *w, size_t ws, int rows, int dim, float eps,
                       cudaStream_t st);
// out = bf16(a + b), n values (b_period > 0: b[i % b_period], a bias row); out = bf16(a * b) likewise.
void stbl_hy_add_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st);
void stbl_hy_mul_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st);
// Fused launches, each value bit for bit the sequence it replaces (1 = fused; 0 = STBL_KOLD=1 or a width past 3072: the
// sequence): stbl_hy_ihc_pre into t0 then stbl_hy_rms_norm of it into out; stbl_hy_rms_norm of x into out then
// stbl_hy_ihc_post of out (S_out may be S_in); stbl_hy_add_bf16 (period 0) into up then stbl_hy_rms_norm of up into out; two
// stbl_hy_rms_norm calls of n rows each.
int stbl_hy_ihc_pre_norm(float *out, float *t0, const float *S, const float *pre, const float *w, int hc, int dim, float eps, int n,
                         cudaStream_t st);
int stbl_hy_norm_post(float *out, float *S_out, const float *S_in, const float *x, const float *w, const float *post, int hc, int dim,
                      float eps, int n, cudaStream_t st);
int stbl_hy_add_norm(float *out, float *up, const float *a, const float *b, const float *w, int dim, float eps, int n, cudaStream_t st);
int stbl_hy_rms_norm2(float *out_a, size_t os_a, const float *x_a, size_t xs_a, const float *w_a, int dim_a, float *out_b, size_t os_b,
                      const float *x_b, size_t xs_b, const float *w_b, int dim_b, int n, float eps, cudaStream_t st);

// The layer-wise prefill's routed experts: q output rows src [q][width] (BF16 values) into eo + yi[q] * width as BF16 (yi on
// the device; the core's sum reads them: ExpertOp::sum_order).
void stbl_hy_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st);

// ---- iHC (kernels_ihc.cu): HYV4FlashHyperConnection / HYV4FlashHyperHead on n positions' streams S [n][hc][dim]
// mixes = (fn . flat) * rsqrt(mean(flat^2) + eps), fp32; nmix = 2 hc: pre = sigmoid(mix * scale[0] + base) + hc_eps (first hc),
// post = mag * sigmoid(mix * scale[1] + base) + hc_eps (last hc); nmix = hc (the head): pre only, with scale[0].
void stbl_hy_ihc_mixes(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                  int dim, float eps, float hc_eps, float mag, int n, cudaStream_t st);
// The same over (nmix + 1) x 8 one-warp blocks (each value bit for bit stbl_hy_ihc_mixes'); scr: stbl_hy_ihc_mix_scratch() floats
// of device memory, zero before the first call, for this stream alone (null, STBL_KOLD=1 or n > 8: stbl_hy_ihc_mixes).
int stbl_hy_ihc_mix_scratch(void);
void stbl_hy_ihc_mixes_s(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                         int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st);
// stbl_hy_ihc_post (S = bf16(post * sub + res), post the previous layer's ffn_hc coefficients) then stbl_hy_ihc_mixes_s on S
// (pre / post rewritten), in one launch; each value bit for bit the two calls'.
void stbl_hy_ihc_post_mixes(float *S, const float *res, const float *sub, float *pre, float *post, const float *fn, const float *scale,
                            const float *base, int nmix, int hc, int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st);
// S_out[c] = bf16(post[c] * x + S_in[c]) (fp32 product, then the sum; not fused), x [n][dim].
void stbl_hy_ihc_post(float *S_out, const float *S_in, const float *x, const float *post, int hc, int dim, int n, cudaStream_t st);

// ---- the indexed layers' keys and picks (kernels_index.cu; the absorbed MLA attention is ops/attn_mla.cu, kernels.h)
// An indexed layer's token keys of positions *dpos + j (device) as BF16 into tk [positions][dim] (stbl_hy_to_bf16 at the rows);
// and the indexer's top-k of each position j (stbl_index_topk on its score row j, offset 0, picks + j k): count (*dpos + j) /
// ratio from dense_max on, nothing below.
void stbl_hy_tk_write(uint16_t *tk, const float *x, const int *dpos, int n, int dim, cudaStream_t st);
void stbl_hy_index_topk_dev(int *picks, const float *s, size_t lds, const int *dpos, int dense_max, int ratio, int k, int n, cudaStream_t st);

// ---- Engram (kernels_engram.cu)
// emb [n][heads][hd] from the table rows raw (BF16 [n][heads][hd]): with fp8, _fp8_round_trip in BF16 op by op; then the
// per-head nn.RMSNorm (hnorm [heads][hd], eps FLT_EPSILON).
void stbl_hy_engram_embed(float *emb, const uint16_t *raw, const float *hnorm, int n, int heads, int hd, int fp8, cudaStream_t st);
// Per position j (mask[j] 0: skipped, a padding token) and stream c: gate = sigmoid(signed sqrt(bf16(sum(bf16(keyn[c][j] *
// qn[c][j])) * dim^-0.5))), S[j][c] = bf16(S + bf16(bf16(gate * main[j]) + bf16(scale[c] * main[j]))).
struct HyEngMask {
    int on[8];
};
void stbl_hy_engram_gate(float *S, const float *keyn, const float *qn, const float *main_, const float *scales, HyEngMask mask, int hc,
                    int dim, int n, cudaStream_t st);
// The Engram layer's norms in one launch, each job as its separate calls compute it: x (rows xs apart) plus bias (null: none;
// stbl_hy_add_bf16 with period dim, the sum also stored at xb), then stbl_hy_rms_norm_fused with weight w (null: none, eps
// FLT_EPSILON from the caller) into out, then times gamma (null: none; stbl_hy_mul_bf16). n rows each, dim <= 3072.
struct HyEngNormJob {
    const float *x, *bias, *w, *gamma;
    float *xb, *out;
    size_t xs;
};
struct HyEngNorms {
    int nj;
    HyEngNormJob j[9];
};
int stbl_hy_engram_norms(const HyEngNorms *jobs, int n, int dim, float eps, cudaStream_t st);

// The scout's MXFP4 copies (kernels_q4.cu): codes [rows][k / 2] (value 2i in the low nibble of byte i) and E8M0 scales
// [rows][k / 32] of the BF16 matrix w [rows][k], the engine's MXFP4 rounding (k_quant_mx4: scale 2^ceil(log2(amax / 6)), the
// nearest e2m1 value, ties to even). 0: not queued (k % 32).
int stbl_hy_quant_mx4(void *codes, void *s4, const void *w, int rows, int k, cudaStream_t st);
// stbl_hy_q_absorb on kv_b's MXFP4 copy: qa[j][h][c] the fma chain over d of q[j][h][d] times the decoded value; the rope part
// copied. 0: not queued (rank != 512, nope % 16 or > 256, n > 8).
int stbl_hy_q_absorb_q4(float *qa, const float *q, const void *codes, const void *s4, int n, int heads, int nope, int rope, int vdim,
                        int rank, cudaStream_t st);
// stbl_hy_attn_vup_gate on kv_b's MXFP4 copy: out = bf16(bf16(row . olat) * bf16(sigmoid(gate))), lane l the row's columns
// 16 l .. 16 l + 15 in order, then warp_sum. 0: not queued (rank != 512, vdim % 16, n > 8).
int stbl_hy_vup_gate_q4(float *out, const float *olat, const void *codes, const void *s4, const float *gate, int n, int heads, int nope,
                        int vdim, int rank, cudaStream_t st);

#ifdef __cplusplus
}
#endif
