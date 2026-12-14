// Inkling 2 Small's vision tower (the checkpoint's model.visual.*): Transformers' Inkling2VisionModel (modeling_inkling2.py
// 1029-1313, 1577-1647) as an object of its own (vision_tower.cpp), on the GLM tower's fast steps (its tiled BF16 GEMM, copied into
// kernels_vision.cu with this tower's epilogues; its head-dim-64 attention of the default variant on packed BF16 q / k / v,
// models/glm5_next/vision.h) and this model's own (kernels_vision.cu: the cells into patch rows, the class token and the interpolated
// position grid, the LayerNorm with the config's eps, the patch rows for the projector). Opened on
// the first image (a text-only run never reads it), closed with everything it allocated given back. No PyTorch.
#pragma once
#include <stdint.h>

#include <cuda_runtime.h>

struct IvTower;

extern "C" {
// ---- kernels_vision.cu (buffers hold BF16 values in fp32 unless named otherwise)
// cells BF16 [tokens][M P][M P][3] (the processor's pixel_values) -> x BF16 [tokens M M][3 P P]: Inkling2VisionEmbeddings' reshape
// (-1, M, P, M, P, 3).transpose(2, 3): patch row token M M + my M + mx, its values (py, px, channel).
void stbl_iv_cells(uint16_t *x, const uint16_t *cells, int tokens, int P, int M, cudaStream_t st);
// h [S][dim]: row s with src[s] < 0 the class token bf16(cls + cls_pos); else patch j = src[s]: bf16(pe[j] + bf16(sum over its 4 taps
// of pos[taps[j][t]] w[j][t], fp32, taps in order)).
void stbl_iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos, const uint16_t *cls,
                   const uint16_t *cls_pos, int S, int dim, cudaStream_t st);
// bf16(LayerNorm(x) w + b) of rows of dim, mean and variance in fp32 (two passes), eps: into y [n][dim] and / or yb (BF16 bits; null:
// not written).
void stbl_iv_layernorm(float *y, uint16_t *yb, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st);
// The GEMM (kernels_vision.cu iv_gemm: the GLM tower's tiled BF16 form, raster group 4) of xb [n][k] (BF16 bits) by w [rows][k] (BF16),
// each output v = bf16(acc + bias) (bf16(acc) when bias is null), then by kind: kIvF32 into y; kIvBits into yb as bits; kIvGelu
// g = bf16(erf GELU of v) into yb as bits (and y when given); kIvRes y (fp32, in place) = bf16(y + bf16(gamma v)); kIvQkv the columns
// [q | k | v] of heads x hd into yb as the attention's pack [3][heads][n][hd] (stbl_gv_attn_v's layout), q and k rotated by the axial
// RoPE: pair p of a head (values 2p, 2p + 1) at angle fp32(col inv[p]) for p < hd / 4, fp32(row inv[p - hd / 4]) after (pos [n][2]
// = (row, col)); x' = bf16(x cos + rot(x) sin), rot(x0, x1) = (-x1, x0), fp32 products and sum, cosf / sinf.
enum { kIvF32 = 0, kIvBits = 1, kIvGelu = 2, kIvRes = 3, kIvQkv = 4 };
void stbl_iv_linear(int kind, float *y, uint16_t *yb, const uint16_t *xb, const uint16_t *w, const uint16_t *bias, int rows, int k, int n,
                    const uint16_t *gamma, const int *pos, const float *inv, int heads, int hd, cudaStream_t st);
// The patch rows of h (rows whose src >= 0) into p [patches][dim] as BF16 bits in patch order (src[s] = the patch's index).
void stbl_iv_patch_rows(uint16_t *p, const float *h, const int *src, int S, int dim, cudaStream_t st);

// ---- vision_tower.cpp
// Opens the tower of the checkpoint directory dir (config.json's vision_config, model.visual.* uploaded; STBL_IV_* not read): null
// with err when it has none or a tensor is off.
IvTower *stbl_iv_open(const char *dir, char *err, int errlen);
// Frees every byte the tower holds (null: nothing).
void stbl_iv_close(IvTower *t);
// cells BF16 [tokens][M P][M P][3] of `images` images (grid [images][3] = (1, rows, cols) in image tokens) -> out BF16
// [tokens][text hidden]. dump (tests, optional): BF16 rows of every stage in this order -- patch [patches][dim], embed [S][dim],
// pre [S][dim], layer 0 .. depth - 1 [S][dim], merger1 [tokens][proj], out [tokens][text hidden] (S = patches + images).
// 0, or -1 with err.
int stbl_iv_encode(IvTower *t, const uint16_t *cells, const int *grid, int images, uint16_t *out, uint16_t *dump, char *err, int errlen);
// Bytes for dir's tower: out[0] its weights on the device, out[1] the device workspace of one encode of `tokens` image tokens in one
// image, out[2] that encode's host tables; out[3] the dump's BF16 values of that encode. 0, or -1 with err.
int stbl_iv_need_bytes(const char *dir, long tokens, long long *out, char *err, int errlen);
// The last encode's device workspace in bytes (what it allocated: tests check stbl_iv_need_bytes against it).
long long stbl_iv_last_ws(const IvTower *t);
}
