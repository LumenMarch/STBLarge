// Qwen4Exp's vision tower (the checkpoint's model.visual.*): the C entries of kernels_vision.cu. The tower is loaded on its first
// use (a text-only run never reads or uploads it); its sizes come from config.json's vision_config and the tensor headers.
#pragma once
#include <stdint.h>

#include <cuda_runtime.h>

struct stbl_model;

// The tower's sizes (vision_config; head_dim = hidden / heads; side = sqrt(num_position_embeddings)).
struct QvCfg {
    int depth = 0, dim = 0, heads = 0, hd = 0, inter = 0, in_ch = 0, patch = 0, tpatch = 0, merge = 0, out = 0, npos = 0, side = 0;
    double theta = 0;
    int patch_k() const { return in_ch * tpatch * patch * patch; }
};

// One linear layer as stored: MXFP8 (w E4M3 [rows][k], s E8M0 [rows][k / 32]) or W4A16 NVFP4 decoded at the load into BF16
// code x block scale (exact; wd [rows][k]) with its fp32 global scale ws2; the bias BF16 [rows].
struct QvLinear {
    int rows = 0, k = 0;
    bool mx = false;
    const uint8_t *w = nullptr, *s = nullptr;
    const uint16_t *wd = nullptr;
    float ws2 = 1.f;
    const uint16_t *bias = nullptr;
};

struct QvBlock {
    const uint16_t *n1w, *n1b, *n2w, *n2b;
    QvLinear qkv, proj, fc1, fc2;
};

// Switches (read at the open). The defaults follow torch v2.14.0's source (scripts/vision/pytorch-src-v2.14.0/): the LayerNorm
// kernel 128 threads a row (thread_constants.h num_threads() = warp size x 4; layer_norm_kernel.cu 1094), each combine with the
// other side in the first role (compute_stats 230, 251 call cuWelfordCombine(wd, wdB) against its (dataB, dataA) signature, 173-176),
// nvcc's default contraction of a + b c into fused multiply-adds (no --fmad=false in torch's build: an inference); the tanh GELU
// fused the same way (ActivationGeluKernel.cu 26-30); the 4-term sum as Reduce.cuh's four accumulators; cos / sin by the device's
// cosf / sinf (UnaryGeometricCosKernel.cu 38). The other arms stay for the machine checks:
// STBL_QV_LN_FMA (0 none; 1 fused, the combine's mean fma(na, a.mean, nb b.mean); 2 fused, the mean fma(nb, b.mean, na a.mean)),
// STBL_QV_LN_THREADS (128 / 256 / 512), STBL_QV_LN_SWAP (0: the own side first), STBL_QV_GELU_FMA (0: unfused), STBL_QV_POS_SUM
// (1: two pairs), STBL_QV_ROPE_HOST (1: the host's double cos / sin), STBL_QV_ATTN_PBF (1: the unnormalized softmax weights rounded
// to BF16 before they multiply V, as the fused attention kernels do; 0: fp32), STBL_QV_ATTN (the attention kernel, 1 by default: 0 kernels_vision.cu's
// kv_attention; 1 to 4 kernels_vattn.cu's: 1 the same arithmetic by query blocks and key tiles, its output bit for bit 0's; 2 the BF16
// tensor-core form; 3 and 4 the same in FlashAttention-2's order and forms; 2 to 4 with STBL_QV_ATTN_PBF=0 the kernel of 1).
struct QvSwitch {
    int ln_fma = 1, ln_threads = 128, ln_swap = 1, gelu_fma = 1, pos_sum = 0, rope_host = 0, attn_pbf = 1, attn = 1;
};

struct QvTower {
    QvCfg c;
    const uint16_t *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr;  // patch_embed [dim][patch_k], bias [dim]; pos_embed [npos][dim]
    QvBlock *blk = nullptr;                                                // host array of depth
    const uint16_t *mnw = nullptr, *mnb = nullptr;                         // merger.norm
    QvLinear mfc1, mfc2;
    QvSwitch sw;
    void *owned = nullptr;  // vision_tower.cpp's allocations (freed by stbl_qv_close)
};

extern "C" {
// The host-side tables of one encode, as the official forms compute them (tests compare them with numpy):
// interpolation taps [n][4] and weights [n][4] of the learned position grid (vision_utils.py:191-297, bilinear, align_corners);
// rc [n][2] the patch's (row, col); the host arm of the axial RoPE's cos / sin [n][hd] fp32; grid [images][3] (t, h, w) in
// patches; n = sum t h w.
void stbl_qv_tables(const QvCfg *c, const int *grid, int images, int *taps, float *wts, int *rc, float *cosv, float *sinv);
// The device arm (the default): cos / sin [n][hd] from rc and inv_freq by cosf / sinf on the GPU.
void stbl_qv_rope_table(float *cosv, float *sinv, const int *rc, const float *inv, int n, int hd, cudaStream_t st);
// The fp32 inverse frequencies (1 / theta^(2 i / (hd / 2)), i < hd / 4) as torch builds them on the CPU.
void stbl_qv_inv_freq(const QvCfg *c, float *inv);

// The device steps (buffers hold BF16 values in fp32 unless named otherwise). st: the stream.
void stbl_qv_bf16_in(float *y, const uint16_t *x, size_t count, cudaStream_t st);
void stbl_qv_bf16_out(uint16_t *y, const float *x, size_t count, cudaStream_t st);
// y [n][rows] = epilogue of x [n][k] . W^T: kind 0 (the patch embedding's Conv3d) bf16(bf16(acc) + bias); kind 1 (a linear
// layer) bf16(acc * ws2 + bias) with acc the exact-product fp32 sum (MXFP8: the block scales inside, ws2 1); kind 2: kind 1, then
// bf16(that + res[n][rows]) (the block's residual). xq: the MXFP8 activation codes and scales (stbl_qv_xq_bytes).
void stbl_qv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, uint8_t *xq, cudaStream_t st);
void stbl_qv_patch(float *y, const uint16_t *w, const uint16_t *bias, const float *x, int n, int rows, int k, cudaStream_t st);
size_t stbl_qv_xq_bytes(int n, int k);
// h [n][dim] = bf16(h + bf16(sum of the 4 taps' pos rows times weights)).
void stbl_qv_pos_add(float *h, const uint16_t *pos, const int *taps, const float *wts, int n, int dim, int sum_mode, cudaStream_t st);
// y [n][dim] = LayerNorm(x) with weight / bias (eps 1e-6), torch's vectorized Welford form.
void stbl_qv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, int fma, int threads, int swap,
                       cudaStream_t st);
// x [n] in place: 0 the tanh GELU, 1 the erf GELU.
void stbl_qv_gelu(float *x, size_t count, int erf_form, int fma, cudaStream_t st);
// The axial RoPE on the q and k thirds of qkv [n][3 dim] in place (each head of hd).
void stbl_qv_rope(float *qkv, const float *cosv, const float *sinv, int n, int heads, int hd, cudaStream_t st);
// Non-causal attention within each image's segment (cu [segs + 1], positions): o [n][heads hd] from qkv [n][3][heads][hd].
void stbl_qv_attention(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, cudaStream_t st);
// The same by query blocks and key tiles (kernels_vattn.cu): mode 1 to 4 (QvSwitch attn).
void stbl_qv_attention_tiled(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, int mode,
                             cudaStream_t st);

// The tower as an object of its own (vision_tower.cpp; the engine's model is not touched): open reads config.json's
// vision_config and model.visual.* from the checkpoint directory (null with err when it has none or a tensor is off);
// encode: patches BF16 [n][patch_k] (the processor's pixel_values rounded to BF16, in merge order), grid [images][3]
// (t, h, w in patches); out BF16 [n / merge^2][out]; 0, or -1 with err. dump (optional, tests): the BF16 rows after the patch
// embedding, after the position grid, after each block and the merger, in that order ([n][dim] each, the merger [n / 4][out]).
QvTower *stbl_qv_open(const char *dir, char *err, int errlen);
void stbl_qv_close(QvTower *t);
int stbl_qv_encode(QvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen);

// ---- the images of the language model's sequence (vision_mm.cpp): their 3-D positions and features
// The engine's sequence (one per stbl_model) holds images at slots: image k at slots [slot_k, slot_k + t h w) on the merged grid
// (t frames, h x w), in slot order. Positions (get_rope_index, modeling_qwen4_exp.py 2183-2289): a text slot s before any image
// is at (s, s, s); image k starts at the text position its slot would have (base_k = slot_k + D_(k-1)), its token (f, r, c) at
// (base_k + f, base_k + r, base_k + c); after it every text slot s is at s + D_k, D_k = base_k + max(h, w) - (slot_k + t h w)
// (D_(-1) = 0). The serve registers an image before the forward that feeds its slots (with its features), and again after a
// state load (positions only).
struct QvMm;
// The model's set (created by the first add, in the registry until drop): the forwards look it up at their start; none ever
// registered: one atomic load, no lock.
QvMm *stbl_qv_mm_find(const void *m);
// m: the engine's model handle. dim, hc: the language model's hidden size and stream copies; rot, lh, lw: its rotary dims and 3 x
// mrope_section[1], 3 x mrope_section[2] (the model checks rot against its own at every forward). emb: the image's features BF16
// [t h w][dim] (host), or null (positions only: its slots are fed already). 0, or -1 with err (an image before the last one's end,
// a size that does not match the set's).
int stbl_qv_mm_add(const void *m, int dim, int hc, int rot, int lh, int lw, int slot, int t, int h, int w, const uint16_t *emb, char *err,
                   int errlen);
void stbl_qv_mm_cut(const void *m, int pos);   // drops the images at slots >= pos (a sequence cut back, a reset: pos 0)
void stbl_qv_mm_done(const void *m, int pos);  // frees the features of the images that end at or before pos (fed already)
void stbl_qv_mm_drop(const void *m);           // empties m's set and takes it out of the registry (before stbl_close; deleted at it)
void stbl_qv_mm_forget(const void *m);         // QwRecipe::close: m's set, dropped or not, deleted
int stbl_qv_mm_count(const void *m);           // the images of m's set
// Counters of m's set into out[8]: [0] rows tables built, [1] shifted tables returned, [2] image rows written, [3] values that
// differed when read back (STBL_QV_MM_CHECK=1 when the set was made: every image row written is read back and compared with the
// uploaded features, bit for bit), [4] rows read back; [5..7] 0. 0, or -1 when m has no set (all 0).
int stbl_qv_mm_stats(const void *m, long long *out);
// slot's position (t, h, w) into out; 0, or -1 when m has no set.
int stbl_qv_mm_pos(const void *m, int slot, int *out);
// For the forwards (the model's own calls): the RoPE table to read for rows lo .. hi - 1 of the sequence, indexed by slot as the
// text table cs [pos][rot] is: cs itself without images, cs shifted by D when all those rows are text after the last image, else
// a table of the rows' M-RoPE values (kernels_vision.cu kv_mrope_rows, rows lo .. hi - 1 only; one buffer per stream, valid until
// that stream's next call). Throws while the stream is being captured into a graph, and when cs is not the table of the model
// that first asked (the handle reused by another model without a drop).
const float *stbl_qv_mm_cs(QvMm *mm, const float *cs, int lo, int hi, int rot, cudaStream_t st);
// The image rows among slots slot0 .. slot0 + n - 1 of X [n][hc][dim]: their features in every copy. Throws when one of those
// rows belongs to an image without features (registered by position only, or freed after its prefill).
void stbl_qv_mm_embed(QvMm *mm, float *X, int slot0, int n, int dim, int hc, cudaStream_t st);
// kernels_vision.cu: dst [rows][rot] of positions pos3 [rows][3] from the text table; X rows from BF16 features.
void stbl_qv_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rot, int lh, int lw, cudaStream_t st);
void stbl_qv_embed_rows(float *X, const uint16_t *src, int n, int dim, int hc, cudaStream_t st);
}
