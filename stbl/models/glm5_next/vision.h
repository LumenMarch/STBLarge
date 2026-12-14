// GLM-5.3-Flash's vision tower (the checkpoint's model.visual.*, BF16 as stored; Transformers modeling_glm5_next.py
// Glm5NextVisionModel 1809-1887): the C entries of vision_kernels.cu and vision_tower.cpp. The tower is an object of its own,
// opened on its first use (a text-only run never reads or uploads it) and closed with everything it allocated given back.
// Reused from the Qwen tower (models/qwen4_exp/vision.h): the axial RoPE (its table on the device and its application),
// the non-causal attention by query blocks and key tiles, the erf GELU, the BF16 conversions.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include <cuda_runtime.h>

// vision_config's sizes (head_dim = hidden / heads; the merger works at out = out_hidden_size, its SwiGLU at proj_inter =
// projection_intermediate_size).
struct GvCfg {
    int depth = 0, dim = 0, heads = 0, hd = 0, inter = 0, in_ch = 0, patch = 0, tpatch = 0, merge = 0, out = 0, proj_inter = 0;
    float eps = 0.f, limit = 0.f;  // rms_norm_eps (the blocks' and the q / k RMSNorms, post_layernorm); swiglu_limit
    double theta = 0;              // rope_parameters.rope_theta (the config class's default when the file has none)
    int patch_k() const { return in_ch * tpatch * patch * patch; }
};

// A linear layer as stored: BF16 w [rows][k], bias BF16 [rows] or none.
struct GvLinear {
    int rows = 0, k = 0;
    const uint16_t *w = nullptr, *bias = nullptr;
    float limit = 0.f;  // a SwiGLU pair's (kind 3)
};

struct GvBlock {
    const uint16_t *n1, *n2, *qn, *kn;  // norm1, norm2 [dim]; attn.q_norm, attn.k_norm [hd]
    GvLinear qkv, proj, gu, down;       // gu: gate_proj and up_proj as one [2 inter][dim], their rows interleaved by 8 (a copy)
};

// Switches (read at the open; vision_tower.cpp gv_switches, which refuses a value outside its range):
//   STBL_GV_FAST_ATTN  0: the Qwen tower's kernels in STBL_GV_ATTN's mode; 1 .. 17 (10 the default): vision_kernels.cu's attention for
//                      head dim 64 (stbl_gv_attn_v's variants: 1 8 warps, 2 4 warps of 32 rows, 3 4 warps with cp.async, 4 8 warps
//                      with cp.async, 5 the same with K and V as two copy groups, 6 5 with the probabilities packed before its wait,
//                      7 6 with 2 blocks an SM asked of the compiler, 8 4 with the full tiles' softmax unmasked, 9 7 and 8, 10 8 with
//                      2 blocks an SM and two groups of 4 warps a phase apart (named barriers), 11 9 with the ldmatrix fragments a
//                      step ahead, 12 4 declared with __launch_bounds__'s first argument only; 13 128 keys a tile as the official
//                      FlashAttention-2's for head dim 64, not the bits of the others, 14 13 with 2 blocks an SM asked, 15 13 with a row sum's rescale rounded apart, 16 13's
//                      bits in the official kernel's layout: 4 warps of 32 rows, Q, K, V in shared memory, 2 blocks an SM, 17 10 with its named
//                      barriers in the .aligned forms bar.sync / bar.arrive, 10's otherwise); 1 .. 12, 17
//                      per query row the arithmetic of kernels_vattn.cu's mode 3, so its bits
//   STBL_GV_ATTN       the Qwen tower's mode when not fast, 1 to 4 (1 kv_attention's fp32 arithmetic by tiles; 3 the BF16
//                      tensor-core form in FlashAttention-2's order, the official sdpa's backend on this GPU:
//                      pytorch_flash::flash_fwd_kernel, recorded from the official run)
//   STBL_GV_GEMM       1 the tiled GEMM, 0 the one-warp form: the same sums in the same order, so the same bits
//   STBL_GV_GEMM_GROUP the tiled GEMM's raster, >= 1: g M tiles take the N tiles in turn (4 the default; 1 an M tile's N tiles in a row);
//                      0: by shape, each GEMM its own g from its sizes and the L2's (gv_group)
//   STBL_GV_GEMM_ASYNC 1: the GEMMs on BF16 inputs (STBL_GV_XBF 1, 2) take x's and W's tiles by cp.async; 0 (the default) registers
//   STBL_GV_XBF        the GEMMs' inputs after the norms, the attention and the SwiGLU: 0 fp32; 1 converted to BF16 by a pass of
//                      their own; 2 (the default) written as BF16 by the step that makes them (the tiled form only)
//   STBL_GV_UPLOAD     the patches' way to the device: 0 (the default) cudaMemcpyAsync from the caller's memory; 1 through a page-
//                      locked buffer of the tower's own (made at the first encode that needs it, given back at the close); 2 read
//                      by the conversion kernel from the caller's memory when the device can read pageable memory, else as 1
//   STBL_GV_PROFILE    1: each encode's phases timed with events (stbl_gv_last_profile)
// Every setting gives the same bits, but STBL_GV_FAST_ATTN 13 .. 16 (another legal order: judged against the official forms).
// The defaults (measured: each of these arms bit-equal to the previous default at every stage of 11
// images and faster on screen-1280x860 and big-4000x3000 — group 4 0.2003 / 2.6906 s, fast_attn 4 0.1921 / 2.2313 s, xbf 2
// 0.1909 / 2.6437 s against 0.2079 / 2.7241 s; the fastest of its switch's arms): group 4, fast_attn 4, xbf 2. Then fast_attn 9
// (measured: bit-equal at every stage of 11 images; 0.1627 / 2.0546 s against variant 4's 0.1740 /
// 2.4345 s, variant 4 at 152 registers a thread and 1 block an SM there, variant 9 at 128 and 2). Then fast_attn 10
// (measured: bit-equal at every stage of 11 images; the same minutes as variant 9, 0.1600 / 1.9370 s
// against 0.1626 / 2.0417 s).
struct GvSwitch {
    int attn = 3, gemm = 1, fast_attn = 10, profile = 0, xbf = 2, group = 4, gasync = 0, upload = 0;
};

struct GvTower {
    GvCfg c;
    GvLinear patch;                        // patch_embed.proj as [dim][patch_k] (the Conv3d's kernel flattened, its own order)
    GvBlock *blk = nullptr;                // host array of depth
    const uint16_t *post = nullptr;        // post_layernorm [dim]
    GvLinear down;                         // downsample as [out][merge^2 dim]: the Conv2d kernel [out][dim][kh][kw] copied to [out][kh][kw][dim]
    GvLinear mproj, mgu, mdown;            // the merger's (no biases; mgu its gate_proj and up_proj interleaved by 8 as gu)
    const uint16_t *mnw = nullptr, *mnb = nullptr;  // merger.post_projection_norm (LayerNorm, eps 1e-5)
    GvSwitch sw;
    cudaStream_t st = nullptr;
    void *owned = nullptr;  // vision_tower.cpp's allocations (stbl_gv_close gives them back)
    int l2 = 0, pageable = 0;  // the device's L2 bytes (STBL_GV_GEMM_GROUP 0) and whether it reads pageable memory (STBL_GV_UPLOAD 2)
};

extern "C" {
// ---- device steps (buffers hold BF16 values in fp32 unless named otherwise; st the stream)
// y [n][rows] = epilogue of x [n][k] . W^T, the fp32 sum over k in chunks of 16 in order (the BF16 MMA): kind 0 (a
// convolution: torch adds its bias after it) bf16(bf16(acc) + bias); kind 1 bf16(acc + bias), bf16(acc) without a bias; kind 2
// kind 1, then bf16(that + res[n][rows]) (a block's residual); kind 3 a SwiGLU pair: W [2 w][k] with gate and up rows interleaved by
// 8, y [n][w] = the clamped SwiGLU of kind 1's gate and up values (the tiled form in its epilogue; the one-warp form writes kind 1 into
// res [n][2 w] and then pairs them: the same values). k % 8 == 0, rows % 8 == 0 (kind 3: % 16).
void stbl_gv_linear(float *y, const GvLinear *l, const float *x, const float *res, int n, int kind, int tiled, cudaStream_t st);
// the tiled form (raster group >= 1) on x as BF16 bits xb [n][k]: kinds 1, 2, 3 into y; kind 3 into yb as BF16 bits when y is null;
// async 1: x's and W's tiles by cp.async (the same bits).
void stbl_gv_linear_b(float *y, uint16_t *yb, const GvLinear *l, const uint16_t *xb, const float *res, int n, int kind, int group, int async,
                      cudaStream_t st);
void stbl_gv_f2b(uint16_t *y, const float *x, size_t count, cudaStream_t st);  // BF16 values in fp32 -> their bits (count % 8 == 0)
void stbl_gv_rmsnorm_b(uint16_t *yb, const float *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st);  // stbl_gv_rmsnorm into BF16 bits
// Glm5NextRMSNorm (1569-1583) on rows of dim: v = mean of x^2 (fp32), y = bf16(w x bf16(x rsqrt(v + eps))).
void stbl_gv_rmsnorm(float *y, const float *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st);
// the same on the q and the k of qkv [n][3][heads][hd] in place, per head (q_norm, k_norm: weights [hd]).
void stbl_gv_qk_norm(float *qkv, const uint16_t *qw, const uint16_t *kw, int n, int heads, int hd, float eps, cudaStream_t st);
// The clamped SwiGLU (1536-1542, 1557-1565): y = bf16(bf16(silu(min(gate, limit))) x max(min(up, limit), -limit)), count values.
void stbl_gv_swiglu(float *y, const float *gate, const float *up, size_t count, float limit, cudaStream_t st);
// nn.LayerNorm(dim) with weight and bias, eps as given: torch's vectorized Welford form (the Qwen tower's kernel, eps a parameter).
void stbl_gv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st);
// The patches' (row, col) in the merge order (vision_utils.py get_vision_position_ids 81-127): rc [n][2], n = sum t h w.
void stbl_gv_rc(const int *grid, int images, int merge, int *rc);
// The fp32 inverse frequencies 1 / theta^(2 i / (hd / 2)), i < hd / 4 (compute_axial_rope_parameters on the CPU).
void stbl_gv_inv_freq(const GvCfg *c, float *inv);

// ---- the tower (vision_tower.cpp)
// open: config.json's vision_config and model.visual.* from the checkpoint directory (null with err when it has none or a tensor
// is off). close: every allocation of the open and of the encodes given back (device memory, the stream, the checkpoint's
// mappings and descriptors).
GvTower *stbl_gv_open(const char *dir, char *err, int errlen);
void stbl_gv_close(GvTower *t);
// encode: patches BF16 [n][patch_k] (the processor's pixel_values rounded to BF16, merge order), grid [images][3] (t, h, w in
// patches); out BF16 [n / merge^2][out]. dump (optional, tests): the BF16 rows after the patch embedding, after each block,
// after post_layernorm ([n][dim] each), the downsample and the merger ([n / merge^2][out] each), in that order. 0, or -1 with err.
int stbl_gv_encode(GvTower *t, const uint16_t *patches, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen);
// blocks i0 .. i1 - 1 alone on the BF16 rows x [n][dim] (a block's own input, e.g. the official model's): y BF16 [n][dim]
// (tests: each block against the official block on the same input). 0, or -1 with err.
int stbl_gv_blocks(GvTower *t, int i0, int i1, const uint16_t *x, const int *grid, int images, uint16_t *y, char *err, int errlen);
// the device memory an encode of n patches takes beyond the tower's weights (bytes): the workspace it grows to (the tower keeps one
// workspace, grown to the largest encode and given back by stbl_gv_close): what a caller reserves before it encodes.
size_t stbl_gv_encode_bytes(const GvTower *t, long n);
// The tower's own ledger, for every tower of the process: out[0] device bytes it holds (weights and workspaces), out[1] its live
// cudaMalloc blocks, out[2] its live streams, out[3] towers open. All 0 once every tower is closed.
void stbl_gv_live(long long *out);
// the last encode's phases with STBL_GV_PROFILE=1 (milliseconds): out[0] workspace and host tables, [1] patch embedding, [2] the
// attention of all blocks (packing included), [3] the rest of the blocks, [4] post_layernorm to the merger's end, [5] the whole
// encode on the device; -1 without the switch.
void stbl_gv_last_profile(const GvTower *t, double *out);
// vision_kernels.cu: the fast attention (head dim 64): q, k, v of qkv [n][3][heads][64] packed to BF16 into pack [3][heads][n][64],
// then o [n][heads 64] within each segment (cu [segs + 1]).
void stbl_gv_attn64(float *o, const float *qkv, uint16_t *pack, const int *cu, int segs, int n, int heads, cudaStream_t st);
// kernel check (tests): the fast attention against kernels_vattn.cu's mode 3 on random BF16 q, k, v (segments of lens[segs] rows,
// heads): out[0] values that differ, out[1] the fast kernel's microseconds, out[2] mode 3's. 0, or -1 with err.
int stbl_gv_attn_check(const int *lens, int segs, int heads, uint32_t seed, long long *out, char *err, int errlen);
// test entry: the fast attention's variant on the caller's pack [3][heads][n][64] (BF16 bits, one segment of n rows) into out
// [n][heads][64] (BF16 bits; the official sdpa's output to compare with). 0, or -1 with err.
int stbl_gv_attn_run(int variant, const uint16_t *pack, int n, int heads, uint16_t *out, char *err, int errlen);
// the bytes the open allocated on the device (the weights).
size_t stbl_gv_weight_bytes(const GvTower *t);
// What a tower of dir would take on the device, without opening it: out[0] the bytes of the checkpoint's model.visual.* tensors (the
// weights it uploads: the gate / up pairs and the downsample's reordering are copies of the same size), out[1] the workspace of one
// encode of patches positions (stbl_gv_encode_bytes' plan, the switches the environment gives a tower opened now). 0, or -1 with err.
int stbl_gv_need_bytes(const char *dir, long patches, long long *out, char *err, int errlen);
// vision_kernels.cu: the fast path's q / k RMSNorm, RoPE and packing in one pass (hd 64), and the attention on that pack.
void stbl_gv_qkrope_pack(uint16_t *pack, const float *qkv, const uint16_t *qw, const uint16_t *kw, const float *cosv, const float *sinv,
                         int n, int heads, int hd, float eps, cudaStream_t st);
void stbl_gv_attn64_packed(float *o, const uint16_t *pack, const int *cu, int segs, int n, int heads, cudaStream_t st);
// the attention on the pack by variant (1 stbl_gv_attn64_packed's 8 warps, 2 4 warps of 32 rows, 3 4 warps with cp.async, 4 8 warps with
// cp.async; the same bits): into o (fp32), or into o16 as BF16 bits when o16 is given.
void stbl_gv_attn_v(int variant, float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, cudaStream_t st);
// tests: the device's and the kernels' resources as JSON (registers, spills, shared memory, blocks an SM holds); 0, -1 when out is short
int stbl_gv_kernel_info(char *out, int len);
// kernel check (tests): y = stbl_gv_linear with the tiled GEMM and with the one-warp form on the same x (kind 0, 1, 2; 3 kind 1 without a
// bias; 4 / 5 the SwiGLU pair with / without biases, limit 0.5); out[0] the values that
// differ (bit for bit), out[1] the tiled form's microseconds, out[2] the one-warp form's. 0, or -1 with err.
int stbl_gv_gemm_check(int n, int rows, int k, int kind, uint32_t seed, long long *out, char *err, int errlen);
}
