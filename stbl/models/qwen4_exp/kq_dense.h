// Qwen3.8-Flash-Next's dense kernels (models/qwen4_exp/kernels_gdn.cu, kernels_qsa.cu, kernels_hc.cu, kernels_ple.cu,
// kernels_misc.cu; a compile unit each, linked last): what both weight kinds (QwKind) share. Activations are fp32 device buffers
// holding BF16 values; uint16_t * weights are the checkpoint's BF16 values as stored. `mode` is the value of the QwRound field
// named at each entry (models/qwen4_exp/qround.h): the host picks the kernel's template instance by it (no branch in a hot
// loop). Every entry only queues work on st (no host sync). Sizes: the model's, passed by the caller where the two models differ
// (dim: the hidden size, 2560 or 2048; vh: GDN value heads over 16 key heads of 128, 48 or 32; qh: QSA query heads over 2 KV heads
// of 256, 24 or 16; lowrank, inter: the Gated Residual's low rank and the shared expert's width), each entry running the kernel
// instance of that size (kq_dense_dev.cuh KQ_DIM / KQ_VH / KQ_QH: another size throws; the 4-bit checkpoint's forms take
// Qwen3.8-Flash-Next's only); 4 streams and the indexer's 4 heads of 128 in both. stbl_qw_shape_ok answers for the load. The
// shapes below are written at Qwen3.8-Flash-Next's sizes. Included by stbl/model.cu at file scope (core/parts.h STBL_PART_GLOBAL).
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// A QSA selection row's capacity, in tokens (the host's kQwSelCap, kernels_qsa.cu's kSelCap): what one query attends to at most,
// 512 groups of 4 and a partial tail of 3 (2,051), plus the positions the draft head's later steps append to its anchor's row
// (one a step: at most kMaxPos - 2 = 6 of them, a forward verifying at most kMaxPos - 1 drafts), rounded up to 8.
#define KQ_SEL_CAP ((512 * 4 + 3 + (8 - 2) + 7) / 8 * 8)

#ifdef __cplusplus
extern "C" {
#endif

// ---- GDN (kernels_gdn.cu): Gated DeltaNet, recurrent path for every position
// The causal short convolution (kernel 4) with SiLU on n positions pos0 ..: x [n][10240] (in_proj_qkv's output: q 2048 | k 2048 |
// v 6144), w [10240][4] (conv1d.weight [10240][1][4]); ring [R][10240]: the convolution inputs of position p in row p % R (zeros
// before position 0; the history is read before any row is written); write: the positions' inputs go into the ring. out [n][10240]
// = silu(conv), its rounding points by mode (QwRound::gdn_conv).
void stbl_qw_gdn_conv(float *out, float *ring, const float *x, const uint16_t *w, int n, int pos0, int R, int write, int vh, int mode,
                      cudaStream_t st);
// Per position the recurrence's inputs into rec [n][kQwRecPos] (stbl_qw_gdn_rec_row floats a position: k [16][128] L2-normed, then
// per value head [48][v 128, g, beta]; value head h reads key head h / 3): beta = sigmoid(b), g = -exp(A_log) softplus(a + dt_bias)
// (softplus the identity past 20 in mode 0); qn [n][16][128] = l2norm(q) / sqrt(128). qkv [n][10240] (the convolution's output),
// a / b [n][48] (in_proj_a / in_proj_b outputs), A_log / dt_bias [48]. mode: QwRound::gdn_conv. fma (mode 0): the l2norm's sum of
// squares 1 contracted into fma, 0 a multiply and an add (QwState::fma_gdn).
void stbl_qw_gdn_prep(float *rec, float *qn, const float *qkv, const float *a, const float *b, const uint16_t *A_log,
                      const uint16_t *dt_bias, int n, int vh, int mode, int fma, cudaStream_t st);
// stbl_qw_gdn_conv, then stbl_qw_gdn_prep on its outputs, in one launch (STBL_QW_FUSE), bit for bit the two: out, ring, x, w, pos0,
// R, write as stbl_qw_gdn_conv takes them; rec, qn, a, b, A_log, dt_bias as stbl_qw_gdn_prep. n <= R - 3 (no position's ring row
// is in another position's window). mode: QwRound::gdn_conv; fma as stbl_qw_gdn_prep takes it.
void stbl_qw_gdn_conv_prep(float *out, float *ring, const float *x, const uint16_t *w, int pos0, int R, int write, float *rec, float *qn,
                           const float *a, const float *b, const uint16_t *A_log, const uint16_t *dt_bias, int n, int vh, int mode, int fma,
                           cudaStream_t st, int lc = -1, int lp = 0);
// The recurrence of every value head (state S [48][128 v][128 k], fp32: b12x's layout and order), GLM's stbl_glm_kda_rec contract: first the `fold`
// positions of rec_old, then the n positions of rec_new with qn, each S *= exp(g); m = S^T k; delta = beta (v - m); S += k
// delta^T; o = S^T q (o [n][48][128], BF16 values). S is written back with the fold applied, and with commit also the n new
// positions (commit 0: they stay recorded in rec_new; the next call folds them). write 0: nothing written but o (the stall-time
// guess). n positions of one call give bit for bit what n calls of one position give. fma: the multiply-adds (m, the update, o)
// 1 contracted into fma, 0 separate (QwState::fma_gdn).
// A leaf: lc its column (the last), lpar the column it follows (-1: none); a forward only (commit 0).
void stbl_qw_gdn_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o, int n, int commit,
                     int write, int vh, int fma, cudaStream_t st, int lc = -1, int lpar = -1);
int stbl_qw_gdn_rec_row(int vh);  // floats of a position's record (kQwRecPos) at vh value heads
// The gated RMSNorm per head of 128 (eps 1e-6) times w, times sigmoid(z): out [n][6144]; o, z [n][6144]; w [128]. mode:
// QwRound::gdn_gate.
void stbl_qw_gdn_out(float *out, const float *o, const float *z, const uint16_t *w, int n, int vh, int mode, cudaStream_t st);

// ---- QSA (kernels_qsa.cu): the full-attention layers' sparse GQA and its indexer
// A leaf (core/leaf.h): lc its column (the last; -1: none), lp its position: that column runs at position lp on its path (the
// drafts' columns before lp, then itself); its own rows (ring, cache) sit where column lc's would, past the drafts'.
// qraw [n][24][512] (q_proj's output: per head q 256 | gate 256), kraw [n][2][256]: the (1 + w) RMSNorm of each q / k head (qn_w,
// kn_w [256]) and the partial RoPE of its first 64 dims at positions pos0 + j (cs: the cos / sin table the load builds) into
// q [n][24][256], gate [n][24][256], k [n][2][256]. mode: QwRound::rope (its norm as QwRound::rms of the same line; both
// Transformers forms the same).
void stbl_qw_qk_post(float *q, float *gate, float *k, const float *qraw, const float *kraw, const uint16_t *qn_w, const uint16_t *kn_w,
                     const float *cs, int pos0, int n, int qh, int mode, cudaStream_t st, int lc = -1, int lp = 0);
// The n positions' k (normed, rotated) and v [n][2][256] into the caches kc / vc [ctx][2][256] rows pos0 ..: FP8 E4M3 (scale
// 1.0) with kv_fp8, else BF16. mode: QwRound::kv_fp8.
void stbl_qw_kv_write(void *kc, void *vc, const float *k, const float *v, int pos0, int n, int kv_fp8, int mode, cudaStream_t st);
// The indexer's query and raw key from qkraw [n][640] (index_qk_proj's output: q [4][128] | k 128): iq [n][4][128] = RoPE((1 + w)
// RMSNorm(q)) (the first 64 dims rotated at pos0 + j); the raw keys into ik [ctx][128] rows pos0 .. as BF16 (mode:
// QwRound::idx_key, 0 in both forms; the vLLM build keeps them BF16 too).
void stbl_qw_idx_post(float *iq, void *ik, const float *qkraw, const uint16_t *qn_w, const float *cs, int pos0, int n, int mode,
                      cudaStream_t st, int lc = -1, int lp = 0);
// Pooled group keys g0 .. g0 + count - 1 (tokens 4 g .. 4 g + 3 of ik, every group whole): gk [count][128] (group g0 + i in
// row i) = RoPE at 4 g of (1 + w) RMSNorm (norm_w [128]) of the 4 raw keys' mean. mode: QwRound::idx_key (0).
void stbl_qw_idx_pool(float *gk, const void *ik, const uint16_t *norm_w, const float *cs, int g0, int count, int mode,
                      cudaStream_t st);
// Per query position pos0 + j the tokens it attends to into sel [j][kQwSelCap] and their count into nsel[j]: the top min(512,
// groups) whole groups by sum over 4 heads of relu(iq . gk) / sqrt(128), expanded, plus the partial tail; every visible token
// when at most 2051 are visible. ctx_cap: the rows sel holds per position. score [n][gcap]: scratch for the groups' scores
// (gcap >= (pos0 + n) / 4; not touched while at most 512 groups are visible, unless form orders them). form 0: the chosen groups
// in ascending order; bit 1: in b12x's column order (score descending, then the smaller group; every visible group scored),
// as the split form of stbl_qw_qsa_attn reads them; bit 2: the scores by BF16 MMAs (b12x _score_cute.py) instead of fp32 sums.
void stbl_qw_idx_select(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, int ctx_cap,
                        int form, cudaStream_t st, int lc = -1, int lp = 0);
// kernels_idx2.cu: STBL_QW_IDX2 (0 / 1, read once) and form 0 of the above with the key read once for all positions and the radix
// digits found by a warp, the same bits (a leaf's column lc at position lp as there); 0: not taken (n outside 1 .. 8), nothing queued.
int stbl_qw_idx2_on();
int stbl_qw_idx2(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, cudaStream_t st,
                 int lc = -1, int lp = 0);
// The sparse GQA (q heads 0 .. 11 on kv head 0, 12 .. 23 on kv head 1; scale 1/16) over each position's selected tokens, times
// sigmoid(gate): o [n][24 * 256]. kc / vc as stbl_qw_kv_write wrote them (kv_fp8: QwRound::kv_fp8). mode: the line's form
// (kQwFormVllm / kQwFormHf eager / kQwFormHfSdpa: Transformers' sdpa, BF16 caches, the selection ascending, each position as
// its own call; 3, 4: the sdpa form with the other two readings of its output's multiply-add, for kernel tests), passed as
// QwRound::rope (no field of its own). splits 0: one pass over the selection in its order; 1, 16, 32, 64 (the vLLM form on
// FP8 caches only): b12x's tiles of 32 columns, split that many ways and merged (1: its direct
// entry), by the caller's role, never by n; group: the query heads a block runs (1, or 12: those of one kv head, reading its
// K / V once; the same values either way); ws (splits > 1): n * splits * 24 * 257 floats of scratch.
void stbl_qw_qsa_attn(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel,
                      int pos0, int n, int qh, int kv_fp8, int mode, int splits, int group, float *ws, cudaStream_t st, int lc = -1, int lp = 0);
// kernels_qsa_par.cu: STBL_QW_QSA_PAR (0..3, read once; _default sets its value where unset, before the first read),
// STBL_QW_QSA_PAR_PF (read once) and the sdpa form with its key blocks over many thread blocks, the same bits
// as the sdpa form of stbl_qw_qsa_attn (epi = its mode - 2), in the form the switch names; _pf: form 1 with the chain's L2 prefetch
// distance in key blocks; _v: a given form (1..3) and that distance. qh: the query heads, as stbl_qw_qsa_attn takes them (24 or 16).
void stbl_qw_qsa_par_default(int on);
int stbl_qw_qsa_par_on();
int stbl_qw_qsa_par_pf();
void stbl_qw_qsa_sdpa_par(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                          int pos0, int n, int qh, int epi, cudaStream_t st, int lc = -1, int lp = 0);
void stbl_qw_qsa_sdpa_par_pf(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                             int pos0, int n, int qh, int epi, int pfb, cudaStream_t st);
void stbl_qw_qsa_sdpa_par_v(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel,
                            int pos0, int n, int qh, int epi, int form, int pfb, cudaStream_t st, int lc = -1, int lp = 0);
// The scratch and the P V buffer of the above freed (when no model is open: load.cu qw_pipes_idle); the bytes freed.
__attribute__((visibility("hidden"))) size_t stbl_qw_qsa_par_forget();
// kernels_gate1.cu: STBL_QW_GATE1 (0 / 1, read once; _default sets its value where unset, before the first read) and a one-row BF16
// matrix of n >= 2 columns with a warp per column, the bits of stbl_gemv_bf16_n(y, w, x, xs, 1, k, round_out, 0, n); 0: not taken
// (n outside 2 .. 8 or k % 8), nothing queued.
void stbl_qw_gate1_default(int on);
int stbl_qw_gate1_on();
int stbl_qw_gate1(float *y, const void *w, const float *x, size_t xs, int k, int round_out, int n, cudaStream_t st);

// ---- Gated Residual (kernels_hc.cu): 4 streams X [n][4][2560]
// N [n][4][2560] = the grouped (1 + w) RMSNorm of each stream (w [10240]). mode: QwRound::rms.
void stbl_qw_hc_norm(float *N, const float *X, const uint16_t *w, int n, int dim, int mode, cudaStream_t st);
// The low-rank gate's middle step: a [n][320] = silu(d / 4), d the down projection's output [n][320]. mode: QwRound::gr_mix.
void stbl_qw_hc_lowrank_act(float *a, const float *d, int n, int lowrank, int mode, cudaStream_t st);
// The sublayer input x [n][2560] = mean over streams of sigmoid(G) * N (G [n][10240]: the up projection's output) and the
// write-back coefficients inj [n][4] (injl [n][4]: the inject projection's output): the Transformers form 2 sigmoid(injl / 4),
// the vLLM form injl itself (its two write-back kernels form the coefficient each their own way); the final mixer passes
// inj = nullptr (no injl). mode: QwRound::gr_mix (with gr_wb / gr_wb_ple of the same table).
void stbl_qw_hc_mix(float *x, float *inj, const float *N, const float *G, const float *injl, int n, int dim, int mode, cudaStream_t st);
// The write-back Xo = X + o (x) inj (o [n][2560], inj [n][4]; Xo may be X). mode: QwRound::gr_wb_ple (Q line: the fma form) or
// gr_wb (B line).
void stbl_qw_hc_combine(float *Xo, const float *X, const float *o, const float *inj, int n, int dim, int mode, cudaStream_t st);
// vLLM's combine_and_mix: the write-back fused with the next module's grouped norm, Xo = X + o (x) inj and N = hc_norm(Xo) (w
// [10240]; Xo may be X); the norm reads the rounded Xo (as b12x's combine_norm does, so QwRound::gr_fuse_norm is 1). mode:
// QwRound::gr_wb. fma (mode kQwWbVllmNorm): X + scale * o and the sum of squares 1 contracted into fma, 0 a multiply and an add
// (QwState::fma_cnorm).
void stbl_qw_hc_combine_norm(float *Xo, float *N, const float *X, const float *o, const float *inj, const uint16_t *w, int n,
                             int dim, int mode, int fma, cudaStream_t st);

// ---- PLE (kernels_ple.cu): the n-gram layer's update of the streams X [n][4][2560] at positions pos0 ..
// key [n][10240] (key_proj), val [n][2560] (value_proj); knorm / qnorm / unorm [10240] (norm_key, norm_query, norm_conv); conv_w
// [10240][4] (dilation 3); ring [R][10240]: the normed values U of position p in row p % R (zeros before position 0); write: the
// positions' rows go into the ring (write 0 is not taken). X += V + silu(conv(U)); key is overwritten (scratch: it holds the gated
// values V after the call). mode: QwRound::ple.
void stbl_qw_ple(float *X, float *key, const float *val, const uint16_t *knorm, const uint16_t *qnorm, const uint16_t *unorm,
                 const uint16_t *conv_w, float *ring, int R, int pos0, int n, int write, int dim, int mode, cudaStream_t st, int lc = -1,
                 int lp = 0);
// (A leaf, lc / lp as the QSA entries take them: its convolution's own tap reads ring row (pos0 + lc) % R, where its U went.)
// B line: n positions' 16 rows of dim / 16 BF16 values (rows [n][16][dim / 16], device) into e [n][dim].
void stbl_qw_ngram_bf16(float *e, const uint16_t *rows, int n, int dim, cudaStream_t st);

// ---- misc (kernels_misc.cu)
// The embeddings of n <= 8 positions in one launch (STBL_QW_EMBED1), bit for bit n calls of the core's stbl_embed(h + j hc dim,
// table, rows[j], 2560, 4): position j's row rows[j] of table (BF16 [..][2560]) into each of its 4 streams h [n][4][2560]. rows: a
// host array.
void stbl_qw_embed(float *h, const void *table, const int *rows, int n, int dim, cudaStream_t st);
// out [rows][dim] = (1 + w) RMSNorm of x [rows][dim] (w [dim], eps 1e-6). mode: QwRound::rms.
void stbl_qw_rms1p(float *out, const float *x, const uint16_t *w, int rows, int dim, int mode, cudaStream_t st);
// The shared expert's SiLU(g) * u: mid [n][640] from g, u [n][640]. mode: QwRound::shared_act.
void stbl_qw_shared_act(float *mid, const float *g, const float *u, int n, int inter, int mode, cudaStream_t st);
// The shared expert's output times its gate: out [n][2560] = sigmoid(sg) * sh (sg [n]: shared_expert_gate's output, sh [n][2560]
// the shared expert's down output; out may be sh). mode: QwRound::shared_gate.
void stbl_qw_shared_gate(float *out, const float *sh, const float *sg, int n, int dim, int mode, cudaStream_t st);
// ExpertOp::sum / pf_sum (SumOrder::kRecipe) of both weight kinds: out [n][2560] = shared [n][2560] + the routed experts' outputs
// eo [n][K][2560] (fp32 BF16 values; or eo16, BF16, the prefill's: one of the two is null) times their routing weights w [n][K]
// (host) in the order mode gives (ids [n][K], host, the experts in rank order). mode: QwRound::moe_sum.
void stbl_qw_moe_sum(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *ids, int n,
                     int K, int dim, int mode, cudaStream_t st);
// ---- the n-gram table in device memory (kernels_engram.cu, a compile unit of its own)
// The hash's constants (ngram_hash.h QwNgramHash's, by value): layer_multipliers [ngram], the heads' prime sizes and offsets
// [(ngram - 1) heads], the token that starts a segment; ngram <= 4, (ngram - 1) heads <= 16.
typedef struct KqNgHash {
    int64_t mult[4], vsz[16], off[16];
    int64_t eos;
    int ngram, heads;
} KqNgHash;
#define KQ_NG_BEFORE INT64_MIN  // a window's token before the sequence's first position
// n positions' rows hashed and gathered on the GPU: win (host, n + ngram - 1 tokens) holds the ngram - 1 tokens before the first
// position (KQ_NG_BEFORE before the sequence), then the n positions' own; position j's (ngram - 1) heads rows r_i as
// QwNgramHash::rows computes them (the eos cut, int64 products wrapping, the remainder taking the divisor's sign), each row
// hdim BF16 values of table at r_i * hdim (the table's parts back to back in their order), into e [n][(ngram - 1) heads hdim]
// in head order (stbl_qw_ngram_bf16's layout from staged rows). rows (device, or null): the rows themselves [n][(ngram - 1) heads]
// (for tests). The window goes by value with each launch (64 positions a launch): no host buffer outlives the call.
void stbl_qw_ng_gather(float *e, int64_t *rows, const uint16_t *table, int hdim, const KqNgHash *h, const int64_t *win, int n,
                       cudaStream_t st);
// The table load's check (load.cu qw_ng_mem_read, STBL_QW_NG_CHECK): out[i] (device, n <= 65,535) = the sum over the 8-byte words w of
// bytes [off[i], off[i] + len[i]) of base (off, len: device arrays; multiples of 8) of word * (2 w + 1) mod 2^64, w counted from base.
void stbl_qw_ng_sum(unsigned long long *out, const void *base, const uint64_t *off, const uint64_t *len, int n, cudaStream_t st);

// 1 when the kernels have instances for this configuration's sizes (hidden dim, GDN key / value heads and head dim, QSA query /
// KV heads and head dim), else 0: the load's check (kernels_misc.cu).
int stbl_qw_shape_ok(int dim, int lk_heads, int lv_heads, int lhd, int heads, int kv_heads, int hd);

// ---- kernels_zwm.cu: cnt <= 4 F11 W blocks blk[i] (rows[i] x k, k % 512 == 0) of the same x in one launch, y[i] [n][rows[i]] each
// bit for bit stbl_gemv_f11(y[i], blk[i], rows[i], k, x, xs, round_out, n); xsm: the kernel with a stage's x in shared memory (the
// same bits). 0: not taken (n outside 1 .. 8, a shape or an alignment it does not take), nothing queued.
int stbl_qw_f11w_m(float *const *y, const void *const *blk, const int *rows, int cnt, int k, const float *x, size_t xs, int round_out, int n,
                   int xsm, cudaStream_t st);

#ifdef __cplusplus
}
#endif
