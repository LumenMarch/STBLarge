// Inkling 2 (models/inkling2/kernels_*.cu): the C entry points of its kernels. Activations are fp32 device buffers (BF16
// values where the official tensor is BF16); small fp32 weights (norm weights, clip scales, convolution taps) are fp32 copies
// of the checkpoint's values. Where the official order of a sum is the GPU library's, a parameter picks the order.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// RMSNorm over rows of dim: out = round?(w * (x * rsqrt(mean(x^2) + eps))), w null = no weight; mean = sum * fp32(1 / dim).
// lanes 0: the sum of squares in torch's order for a reduction of `rows` rows (ATen Reduce.cuh: its launch shape from rows and
// dim, loads of 4 from 128 values on, halving trees) -- call with the rows the official forward reduces at once. lanes -1: the
// same for rows whose values are strided in the official tensor (no vector loads: thread t takes t, t + W, ... into 4
// accumulators; e.g. a multi-position forward's values after the sliding layers' static convolution). lanes > 0: a
// block reduction `lanes` wide (a power of two), loads of 4 consecutive values (vec 1, dim a multiple of 4) or 4 loads `lanes`
// apart (vec 0), the warp's partials as a tree of adjacent pairs.
void stbl_ik_rms(float *out, const float *x, const float *w, int rows, int dim, float eps, int lanes, int vec, int round_bf16,
                 cudaStream_t st);
// L2 clip of rows of dim (row r uses scale row r % heads; scale null = none): h = x (* scale), f = min(thr / (|h| + 1e-6), 1),
// out = round?(h f); |h| = sqrt of the sum of h^2 in the order of stbl_ik_rms (lanes 0: torch's for `rows` rows; else vec 0),
// each step fma(h, h, acc) (fma 1) or acc + fp32(h h); thr / d as one division (recip 0) or fp32(1 / d) * thr (recip 1).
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
// ascending, 2: torch.topk(sorted=False)'s (those above the k-th key by id, then those equal to it by id); sum_mode 0: in that
// order, 1: tree of adjacent pairs (k a power of two), 2: torch's (value a adds a + B, a + 2B, ... below k, B the largest power of
// two <= k; then a halving tree over B).
void stbl_ik_route(int *idx, float *w, float *scores, const float *logits, const float *bias, int rows, int E, int k, float scale,
                   int order, int sum_mode, cudaStream_t st);
// out = tanh(x fp32(1 / cap)) cap.
void stbl_ik_softcap(float *out, const float *x, size_t n, float cap, cudaStream_t st);
// Relative position bias [heads][Sq][Sk]: dist = (qpos0 + q) - (kpos0 + k); 0 <= dist < extent: bf16(sum_d rs[q][h][d] proj[d][dist]),
// else 0. The sum: mode 0 fp32, d ascending, fma; 1 the tensor cores' BF16 MMA (m16n8k16, fp32 accumulation from 0, d in chunks
// of 16; d_rel a multiple of 16); 2 exact, one rounding to fp32.
void stbl_ik_relbias(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int d_rel, int extent, int qpos0,
                     int kpos0, int mode, cudaStream_t st);

// Attention (kernels_attn.cu) of Sq query positions from qpos0 over Sk keys from kpos0: q [Sq][heads][D]; key / value rows
// kc / vc [slot][kv_heads][D], slot (kpos0 + j) % ring (ring 0: j); bias [heads][Sq][Sk] (stbl_ik_relbias); sink [Sq][heads].
// s = bf16(bf16(bf16(q k) D^-0.5) + bias), masked keys (kpos > qpos, or qpos - kpos >= window when window > 0) bf16(s + the
// BF16 minimum); p = bf16(softmax over the Sk scores and the sink, torch's one-warp order) into p [heads][Sq][Sk];
// o [Sq][heads][D] = bf16(p v). The two matmuls' sums by arm: 0 fp32 fma in index order, 1 the tensor cores' BF16 MMA
// (m16n8k16, fp32 from 0, in chunks of 16 from index 0), 2 exact then one rounding; arm 3 (Sq 1 only, D 128): the official order for
// one query by the number of keys (kernels_attn.cu ik_attn1_class: the classes s3k / s3l read, past them as s3o2 read; a class not read takes arm 1 and counts
// in stbl_ik_attn1_fallback; p v's tensor-core class takes the first Sk % 32 keys first, as s3m read); qk_arm -1: p already holds the
// probabilities (only o is computed). The softmax row (Sk + 1 values) in torch 2.14's order: one warp a row up to 2048 values, a block of
// 1024 threads a row above (the register kernel to 9216, then the shared-memory or the plain one by n and the row's start).
void stbl_ik_attn(float *o, float *p, const float *q, const float *kc, const float *vc, const float *bias, const float *sink, int Sq, int Sk,
                  int heads, int kv_heads, int D, int qpos0, int kpos0, int ring, int window, int qk_arm, int pv_arm, cudaStream_t st);
// Rows of n fp32 values z [rows][n] (one contiguous, 16-byte aligned tensor) into out, softmax by the path stbl_ik_attn takes for a row
// of n values (torch's order for that n and the row's start); a probe of that order.
void stbl_ik_softmax_test(float *out, const float *z, int rows, int n, cudaStream_t st);
// One query's p v (p [heads][Sk], value rows vc [Sk][kv_heads][D], o [heads][D]) in the tree (W, tile, comb) of tree_dot.cuh (W < 0:
// tiles of -W keys by two accumulators in turn), then rounded to BF16; a probe of the official order at a key count.
void stbl_ik_pv_tree_test(float *o, const float *p, const float *vc, int Sk, int heads, int kv_heads, int D, int W, int tile, int comb,
                          cudaStream_t st);
// The same in a GEMV order (kernels_attn.cu ik_pv_gemv_probe: W partials over runs of V keys, fm the product's rounding, groups of G
// partials by xor halving, then the groups by `cross`); a probe of cuBLAS's gemvx order at long key counts.
void stbl_ik_pv_gemv_test(float *o, const float *p, const float *vc, int Sk, int heads, int kv_heads, int D, int W, int V, int fm, int G, int cross,
                          cudaStream_t st);
// The output gate: u = bf16(o sigmoid(g)), sigmoid = 1 / (1 + exp(-g)).
void stbl_ik_gate(float *u, const float *o, const float *g, size_t n, cudaStream_t st);
// One-query attention calls (arm 3) whose key count has no class read on the machine (arm 1 taken instead), since load.
long stbl_ik_attn1_fallback(void);
// Block attention residual on its normalized states S [T][m][H] (stbl_ik_rms without weight over the T m rows, fp32) and
// queries Q [nq][H]: out [nq][T][H] = softmax(fp32(Q S^T) fp32(H^-0.5)) S, fp32, the softmax as stbl_ik_attn's. Sums by arm:
// the logits 0 fma in order, 1 exact, 2 32 lanes strided then a halving tree; the output 0 fma in order, 1 exact, 2 multiply
// then add in order.
void stbl_ik_bar(float *out, const float *S, const float *Q, int T, int m, int nq, int H, int qk_arm, int pv_arm, cudaStream_t st);
// stbl_ik_bar with both sums in the order of summation trees (tree_dot.cuh): tree = {W, tile, comb} of the logits (over H),
// then of the output (over m).
void stbl_ik_bar_tree(float *out, const float *S, const float *Q, int T, int m, int nq, int H, const int *tree, cudaStream_t st);
// y [n][rows] = x [n][k] W^T (W BF16 when wbf16, else FP32), each output's sum in the order of the summation tree (W, tile, comb)
// (tree_dot.cuh); round_out: rounded to BF16 (kernels_proj.cu).
void stbl_ik_proj_tree(float *y, const void *w, int wbf16, const float *x, int rows, int k, int n, int W, int tile, int comb, int round_out,
                       cudaStream_t st);
// stbl_ik_proj_tree with BF16 weights and the tree (16, k, 1); k a multiple of 8, w 16-byte aligned.
void stbl_ik_proj16(float *y, const void *w, const float *x, int rows, int k, int n, int round_out, cudaStream_t st);
// The output head for n <= 8 positions, each as its own one-position F.linear: y [n][rows] = x [n][k] W^T, W BF16 [rows][k]
// (16-byte aligned), x BF16 values; each sum a chain of tensor-core m16n8k16 MMAs over k in chunks of 16, fp32 from 0, ascending
// (rev 1: descending); round_out: rounded to BF16; k a multiple of 16 (kernels_proj.cu).
void stbl_ik_head_mma(float *y, const void *w, const float *x, int rows, int k, int n, int round_out, int rev, cudaStream_t st);
// One m16n8k16 MMA (BF16 in, FP32 accumulator) on host arrays A [16][16], B [16][8] (BF16 bits), C [16][8] into D [16][8]; a probe of
// the hardware behind stbl_ik_head_mma.
void stbl_ik_mma1(float *d, const uint16_t *a, const uint16_t *b, const float *c, cudaStream_t st);
// stbl_ik_bar_tree with the trees of a one-position forward (T rows, each as its own position; kernels_layer.cu): the logits
// (16, 256, 0) for several queries, (32, H, 1) for one; the output (1, ceil(m / s), 0), s = 4 for several queries, 2 for one.
void stbl_ik_bar_pos(float *out, const float *S, const float *Q, int T, int m, int nq, int H, cudaStream_t st);
// stbl_ik_bar_pos with one query's logits by variant: 1 (32, H, 1) as above; 2 the official order (s3j's tree, s3k's pairs: segments
// of 256 summed pairwise in a bit-reversed order, each pair a0 b0 + a1 b1 of rounded products, the segments onto four groups); H a
// multiple of 256. stbl_ik_bar_tree takes that order as tree[0] = -1 (tree[1], tree[2] unused).
void stbl_ik_bar_pos_v(float *out, const float *S, const float *Q, int T, int m, int nq, int H, int variant, cudaStream_t st);

// The routed experts (kernels_moe.cu, kernels_mma.cu). NVFP4 rows: codes two e2m1 a byte (the lower index in the low nibble),
// an E4M3 scale byte per 16; MXFP8 rows: an E4M3 byte a value, a UE8M0 byte per 32.
// 4/6 activation quantization of n rows of k (fouroversix, RoundStyle.nearest, ScaleRule.mae; per row a = max |x|): codes
// [n][k / 2], scales [n][k / 16], amax [n]; bad (may be null) counts values the rule puts past 6 (no e2m1 code: written as 6).
void stbl_ik_q46(uint8_t *codes, uint8_t *scales, float *amax, int *bad, const float *x, int n, int k, cudaStream_t st);
// MXFP8 activations of n rows of k: codes [n][k], exponent bytes [n][k / 32].
void stbl_ik_mxq(uint8_t *codes, uint8_t *scales, const float *x, int n, int k, cudaStream_t st);
// Softcapped SwiGLU: gu [n][2 inter] in the checkpoint's row order (gate j, up j adjacent) -> h [n][inter]
// = bf16(cap(g, cap_gate) sigmoid(g) cap(u, cap_up)), cap(x, c) = tanh(x fp32(1 / c)) c, sigmoid = 1 / (1 + exp(-g)).
void stbl_ik_swiglu(float *h, const float *gu, int n, int inter, float cap_gate, float cap_up, cudaStream_t st);
// Weighted sum of the k expert rows: out[t] = bf16(sum_j fp32(rows[t][j] w[t][j])); order 0: torch's sum over a dimension that
// is not the innermost (4 accumulators: acc_a over slots a, a + 4, ...; then ((acc0 + acc1) + acc2) + acc3), 1: slot order,
// 2: halving tree (k a power of two).
void stbl_ik_combine(float *out, const float *rows, const float *w, int n, int k, int width, int order, cudaStream_t st);
// y [n][rows] (BF16 values) = the n activation rows times the weight rows [rows][k]: NVFP4 bf16(fp32(fp32(xa / 1536) alpha) acc),
// MXFP8 bf16(acc); acc = the fp32 sum of the exact products, its order by arm (kernels_mma.cu).
void stbl_ik_nvfp4_mm(float *y, const uint8_t *wq, const uint8_t *ws, float alpha, const uint8_t *xq, const uint8_t *xs, const float *xa,
                      int rows, int k, int n, int arm, cudaStream_t st);
// stbl_ik_nvfp4_mm with alpha read from device memory (an expert's own, beside its weights in a cache slot).
void stbl_ik_nvfp4_mm_p(float *y, const uint8_t *wq, const uint8_t *ws, const float *alpha, const uint8_t *xq, const uint8_t *xs, const float *xa,
                        int rows, int k, int n, int arm, cudaStream_t st);
void stbl_ik_mx8_mm(float *y, const uint8_t *wq, const uint8_t *ws, const uint8_t *xq, const uint8_t *xs, int rows, int k, int n, int arm,
                    cudaStream_t st);
// stbl_ik_mx8_mm with each output's sum in the order of the summation tree (W, tile, comb) (tree_dot.cuh).
void stbl_ik_mx8_mm_tree(float *y, const uint8_t *wq, const uint8_t *ws, const uint8_t *xq, const uint8_t *xs, int rows, int k, int n, int W,
                         int tile, int comb, cudaStream_t st);
// A checkpoint tensor's bytes through the engine's reader (mapped, read-only): the whole tensor (index < 0) or its index-th slice
// along the outermost dimension. dims (up to 8, outermost first) and ndim describe the whole tensor. 0, or -1 (the directory
// does not open), -2 (no such tensor), -3 (index out of range).
int stbl_ik_ckpt_slice(const char *dir, const char *name, long index, const void **data, unsigned long long *nbytes,
                       unsigned long long *dims, int *ndim);

// ---- A layer's steps (kernels_layer.cu): the official forward's order per layer, each position computed as a one-position
// forward would (its own key range, its own rows in every reduction), so n positions at once give a decode step's values.
// One layer's dense weights (device): BF16 matrices as stored [rows][k], the rest fp32.
typedef struct IkLayerW {
    int full, first;                 // full attention (else the sliding window); a block's first layer (its input becomes a block state)
    int heads, kvh, hd, dr, ext, nq; // nq: the attention input's queries (0: the layer's input itself, layer 0)
    const void *wq, *wk, *wv, *wr, *ws, *wg, *wo;  // q [heads hd], k / v [kvh hd], rel [heads dr], sink [heads], gate [heads hd], o [dim]
    const float *q_scale, *r_scale, *proj;         // [heads][hd], [heads][dr], [dr][ext]
    const float *in_norm[3];         // q, k, v inputs' norms (the sliding layers' one norm three times)
    const float *k_conv, *v_conv;    // sliding: static taps [kvh hd][K]
    const float *k_sw, *v_sw;        // full: static_w [K][kvh hd]
    const void *k_wp, *v_wp;         // full: weight_proj BF16 [kvh K][dim]
    const float *attn_sconv, *mlp_sconv;  // [dim][K]
    const float *attn_q, *mlp_q;     // [nq][dim], [1][dim]
    const float *mlp_norm;
    int f11;  // STBL_F11_RES: bit i set when matrix i (wq wk wv wr ws wg wo k_wp v_wp) is a resident F11 block (core/f11_format.h)
} IkLayerW;
enum { kIkF11Q = 1, kIkF11K = 2, kIkF11V = 4, kIkF11R = 8, kIkF11S = 16, kIkF11G = 32, kIkF11O = 64, kIkF11KP = 128, kIkF11VP = 256 };
// The model's sizes, constants and the order arms of the kernels (kernels_*.cu).
typedef struct IkDims {
    int dim, K, window, maxpos, mmax;  // conv taps, sliding window, positions a forward, block states + 2
    float eps, qk_thr, rel_thr, log_alpha;
    int log_floor;
    int qk, pv, bar_qk, bar_pv, sconv_fma, dconv_pair, relbias, l2_fma, l2_recip;
    int proj;     // 1: the k, v and relative-bias projections by stbl_ik_proj16; 0: all by the shared GEMV
    int bar_pos;  // 1..2: the block residual by stbl_ik_bar_pos_v (that variant); 0: by stbl_ik_bar with bar_qk / bar_pv
    int fuse;     // STBL_IK_FUSE: a step's copies in one launch (stbl_ik_mcopy)
} IkDims;
// A layer's state across positions: keys / values [row][kvh hd] (position p at row p % kv_ring, kv_ring 0: row p); the four
// convolutions' inputs (k, v, after attention, after the MLP) at row p % conv_rows.
typedef struct IkLayerS {
    float *kc, *vc;
    int kv_ring;
    float *conv[4];
    int conv_rows;
} IkLayerS;
// Scratch floats a forward's steps take (heads / kvh / hd / dr the widest layer's, sk_cap the most keys a query sees).
size_t stbl_ik_scratch_floats(const IkDims *d, int heads, int kvh, int hd, int dr, int sk_cap);
// "name=v,..." (names: qk, pv, bar_qk, bar_pv, sconv_fma, dconv_pair, relbias, l2_fma, l2_recip, exp, proj, bar_pos; v 0..2, exp 0..3,
// qk and pv 0..3, proj 0..1, bar_pos 0..2) into arms[12] in that order, the rest left as they are. Returns 0, or -1 for an unknown name or value (arms then partly set).
int stbl_ik_arms_parse(const char *s, int *arms);
// The layer's front half for positions pos .. pos + n - 1: from the stream h [n][dim] (BF16 values) and the block states
// blk [b][maxpos][dim] (b < nb; a first layer stores h as block nb) to the attention residual res [n][dim] (fp32) and the FFN
// input xn [n][dim] (BF16 values); writes the layer's keys, values and three convolutions' inputs.
void stbl_ik_front(const IkLayerW *w, const IkDims *d, const IkLayerS *s, float *scr, int sk_cap, const float *h, float *blk, int nb,
                   float *res, float *xn, int n, int pos, cudaStream_t st);
// The back half: the MoE output sub [n][dim] through the post-MLP convolution, h_out = bf16(res + it).
void stbl_ik_back(const IkLayerW *w, const IkDims *d, const IkLayerS *s, float *scr, const float *sub, const float *res, float *h_out, int n,
                  int pos, cudaStream_t st);
// The look-ahead lens: a guess of layer il + 1's router input from the stream res after layer il's attention, the block attention
// residual of the nb block states blk [nb][maxpos][dim] and res with the next layer's MLP query q, then its MLP norm gamma; fp32,
// one launch, not in the official order (only what to prefetch).
void stbl_ik_lens(float *out, const float *blk, int nb, const float *res, const float *q, const float *gamma, const IkDims *d, int n, cudaStream_t st);
// The lens with the known parts (STBL_LENS=2): the two short convolutions' terms on the positions before pos (rows already in their
// rings: ring_mlp the post-MLP one of layer il, ring_attn the post-attention one of layer il + 1, taps [dim][K], scaled as the
// convolution scales them) added to res, and a block's first layer as it reads its MLP input: the block states, then its input as
// a new state (res and the post-MLP term), then its restarted stream (the post-attention term). A block of 512 threads per position,
// a warp per state. pos: dpos's value when dpos (a graph replay's), else hpos. fp32, any order: only what to prefetch.
void stbl_ik_lens2(float *out, const float *blk, int nb, const float *res, const float *ring_mlp, const float *taps_mlp,
                   const float *ring_attn, const float *taps_attn, int rows, int first, const unsigned *dpos, int hpos, const float *q,
                   const float *gamma, const IkDims *d, int n, cudaStream_t st);
// The back half of a stall-time guess: as stbl_ik_back on the guessed sum, its convolution's ring not written.
void stbl_ik_back_guess(const IkLayerW *w, const IkDims *d, const IkLayerS *s, float *scr, const float *sub, const float *res, float *h_out,
                        int n, int pos, cudaStream_t st);
// The output head's input: the block attention residual of blk (nb states) and h with the output query oq, then the norm.
void stbl_ik_final(const float *oq, const float *norm, const IkDims *d, float *scr, const float *h, const float *blk, int nb, float *xn, int n,
                   cudaStream_t st);
// The embedding's norm: h [n][dim] = bf16(RMSNorm(x; w)) a row at a time.
void stbl_ik_embed_norm(float *h, const float *x, const float *w, const IkDims *d, int n, cudaStream_t st);
// The routed experts' rows: NVFP4 (fp4 1: codes k / 2 | scales k / 16 | the row's amax, fp32) or MXFP8 (codes k | scales k / 32).
size_t stbl_ik_xrow_bytes(int k, int fp4);
// n rows of k values (x_stride floats apart) quantized into rows dst_stride bytes apart (4/6 or MXFP8); scr (n k floats) is
// used when dst overlaps x (in place).
void stbl_ik_xquant(uint8_t *dst, size_t dst_stride, const float *x, size_t x_stride, int n, int k, int fp4, float *scr, cudaStream_t st);
// One column: y [rows] = an expert matrix (codes | scales [| alpha] as a cache slot holds them) times the quantized row x.
void stbl_ik_xmm(float *y, const uint8_t *w, int rows, int k, const uint8_t *x, int fp4, int arm, cudaStream_t st);
// STBL_IK_XFAST (kernels_xfast.cu): ExpertOp::gemv's call (n <= 16 matrices as cache slots hold them, matrix j with nc[j] <= 8
// quantized rows x[j * 8 + c] -> y[j * 8 + c]) in one launch, each output stbl_ik_xmm's at the experts' arm 3. xdec: MXFP8's decoded
// rows, n 8 k floats (one stream's). 1 = queued, 0 = declined (another shape or alignment, no block-scaled MMA): nothing queued.
int stbl_ik_xs(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int fp4, float *xdec,
               cudaStream_t st);
// n rows of k quantized in one launch (STBL_IK_XFAST), stbl_ik_xquant's bytes for each row: from src rows src_stride floats apart, or
// with swiglu from the stbl_ik_swiglu values of gu rows src [n][2k]; into dst rows stride bytes apart (in place allowed row for row).
void stbl_ik_rowq(uint8_t *dst, size_t stride, const float *src, size_t src_stride, int n, int k, int fp4, int swiglu, float cap_gate,
                  float cap_up, cudaStream_t st);

// The draft head's kernels (kernels_draft.cu; the DSpark block of mtp.safetensors, fp32, BF16 where the reference rounds):
// mix_rms: out [n][dim] = rms(sum_i alpha[i] f[j][i]; w) of n positions' nf features f [n][nf][dim] (round: to BF16);
// add_rms: per row s = res + x (res null: x), out = BF16(rms(s) w), res = BF16(s);
// head_norm_rope: x [n][heads][hd] in place, each head normed with w (rounded to BF16; w null: no norm), then neox RoPE at
// positions pos0 .., rounded to BF16; rows_bf16: fp32 rows [n][width] into BF16 rows of dst, position p0 + j at row (p0 + j) % ring
// (ring 0: p0 + j); attn: o [nq][heads][hd] = softmax over the context rows p0 .. p1 - 1 of the BF16 kc / vc [row][kvh][hd] (row
// p % ring) and the block's nb keys kb / vb (fp32; bidirectional); silu_mul: BF16(silu(g) u); markov_gate: from raw + raw2 [3r]
// (raw2 may be null; rounded to BF16 first) state = g s + (1 - g) tanh(c), latent = tanh(o), each op rounded to BF16; add3:
// out = a + b + c (c may be null).
void stbl_ik_draft_mix_rms(float *out, const float *f, const float *alpha, const float *w, int nf, int dim, int n, float eps, int round,
                           cudaStream_t st);
void stbl_ik_draft_add_rms(float *out, float *res, const float *x, const float *w, int n, int dim, float eps, cudaStream_t st);
void stbl_ik_draft_head_norm_rope(float *x, const float *w, int n, int heads, int hd, int pos0, double theta, float eps, cudaStream_t st);
void stbl_ik_draft_rows_bf16(uint16_t *dst, const float *src, int n, int width, int p0, int ring, cudaStream_t st);
void stbl_ik_draft_attn(float *o, const float *q, const uint16_t *kc, const uint16_t *vc, int p0, int p1, int ring, const float *kb,
                        const float *vb, int nb, int nq, int heads, int kvh, int hd, cudaStream_t st);
void stbl_ik_draft_silu_mul(float *out, const float *g, const float *u, size_t n, cudaStream_t st);
void stbl_ik_draft_markov_gate(float *state, float *latent, const float *raw, const float *raw2, int r, cudaStream_t st);
void stbl_ik_draft_add3(float *out, const float *a, const float *b, const float *c, size_t n, cudaStream_t st);
// acc [n][dim] = (first ? 0 : acc) + a[0] f [n][dim] (a on the device)
void stbl_ik_draft_acc(float *acc, const float *f, const float *a, int first, int n, int dim, cudaStream_t st);
// The layer-wise prefill (kernels_pf.cu): q pairs' rows src [q][width] (BF16 values) into eo's rows yi[q] as BF16.
void stbl_ik_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st);
// y [n][rows] = x [n][k] W^T of a BF16 matrix, rounded to BF16; w16: the decode path takes it by stbl_ik_proj16. Returns nonzero
// when it took the fast GEMM (the caller's).
typedef int (*IkProjFn)(void *ctx, float *y, const void *w, const float *x, int rows, int k, int n, int w16);
// The floats stbl_ik_front_cols's per-position arrays take for n positions (heads / kvh / hd / dr the widest layer's).
size_t stbl_ik_cols_floats(const IkDims *d, int heads, int kvh, int hd, int dr, int n);
// stbl_ik_front for n positions at once (any n): the projections through proj, every other step stbl_ik_front's; scr the decode
// scratch (scr_floats of it), cols the per-position arrays; block state b of position j at blk + b bs + j dim.
void stbl_ik_front_cols(const IkLayerW *w, const IkDims *d, const IkLayerS *s, float *scr, size_t scr_floats, int sk_cap, float *cols,
                        const float *h, float *blk, size_t bs, int nb, float *res, float *xn, int n, int pos, IkProjFn proj, void *ctx,
                        cudaStream_t st);

#ifdef __cplusplus
}
#endif
