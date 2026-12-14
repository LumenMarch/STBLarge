// Inkling 2 Small's own steps of its vision tower (vision.h): those of Inkling2VisionModel that the GLM tower's fast steps do not have
// (models/glm5_next/vision_kernels.cu: the tiled BF16 GEMM on BF16 inputs and the head-dim-64 attention on its packed BF16 q / k / v
// are taken from there). Elementwise or a row a block each, in the official BF16 rounding points (an op's output BF16, its arithmetic
// fp32); the GEMMs' inputs written as BF16 bits. A compile unit.
#include "models/inkling2/vision.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

__device__ __forceinline__ float iv_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t iv_bits(float v) { return (uint16_t)(__float_as_uint(v) >> 16); }  // v a BF16 value already

__global__ void iv_cells(uint16_t *x, const uint16_t *cells, int tokens, int P, int M) {
    pdl_wait();
    const int K = 3 * P * P, side = M * P;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)tokens * M * M * K;
    if (i >= total) return;
    const int f = (int)(i % K);
    const size_t row = i / K;
    const int tok = (int)(row / (M * M)), q = (int)(row % (M * M)), my = q / M, mx = q % M;
    const int py = f / (3 * P), px = (f / 3) % P, ch = f % 3;
    x[i] = cells[(((size_t)tok * side + my * P + py) * side + mx * P + px) * 3 + ch];
}

__global__ void iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos,
                         const uint16_t *cls, const uint16_t *cls_pos, int S, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)S * dim) return;
    const int s = (int)(i / dim), d = (int)(i % dim), j = src[s];
    if (j < 0) {
        h[i] = bf16r(__fadd_rn(iv_bf(cls[d]), iv_bf(cls_pos[d])));
        return;
    }
    float acc = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) acc = __fadd_rn(acc, __fmul_rn(iv_bf(pos[(size_t)taps[4 * j + t] * dim + d]), wts[4 * j + t]));
    h[i] = bf16r(__fadd_rn(pe[(size_t)j * dim + d], bf16r(acc)));
}

// a block of 256 a row: the sum over the block (every thread gets it)
__device__ float iv_sum(float *red, float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16), v += __shfl_xor_sync(0xffffffffu, v, 8), v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2), v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < 8; w++) r += red[w];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(256) iv_layernorm(float *y, uint16_t *yb, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
    pdl_wait();
    __shared__ float red[8];
    const float *xr = x + (size_t)blockIdx.x * dim;
    float s = 0.f;
    for (int d = threadIdx.x; d < dim; d += 256) s += xr[d];
    const float mean = iv_sum(red, s) / (float)dim;
    float v = 0.f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float t = xr[d] - mean;
        v += t * t;
    }
    const float rstd = rsqrtf(iv_sum(red, v) / (float)dim + eps);
    const size_t o = (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float v = bf16r(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xr[d], mean), rstd), iv_bf(w[d])), iv_bf(b[d])));
        if (y) y[o + d] = v;
        if (yb) yb[o + d] = iv_bits(v);
    }
}

// qkv [S][3][heads][hd] fp32 -> pack [3][heads][S][hd] BF16 bits (the GLM attention's layout), q and k rotated on the way
__global__ void iv_rope_pack(uint16_t *pack, const float *qkv, const int *pos, const float *inv, int S, int heads, int hd) {
    pdl_wait();
    const int half = hd / 2, quarter = hd / 4;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)S * 3 * heads * half;
    if (i >= total) return;
    const int p = (int)(i % half);
    const size_t r = i / half;
    const int head = (int)(r % heads), part = (int)((r / heads) % 3), s = (int)(r / heads / 3);
    const float *v = qkv + (((size_t)s * 3 + part) * heads + head) * hd + 2 * p;
    float x0 = v[0], x1 = v[1];
    if (part < 2) {
        const float ang = p < quarter ? __fmul_rn((float)pos[2 * s + 1], inv[p]) : __fmul_rn((float)pos[2 * s], inv[p - quarter]);
        const float c = cosf(ang), sn = sinf(ang);
        const float y0 = bf16r(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, sn))), y1 = bf16r(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, sn)));
        x0 = y0, x1 = y1;
    }
    uint16_t *o = pack + (((size_t)part * heads + head) * S + s) * hd + 2 * p;
    o[0] = iv_bits(x0), o[1] = iv_bits(x1);
}

// the erf GELU (ACT2FN "gelu"): x = bf16(0.5 x (1 + erf(x / sqrt 2))) in place, and its BF16 bits into yb
__global__ void iv_gelu(float *x, uint16_t *yb, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float v = x[i], g = bf16r(__fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.f, erff(__fmul_rn(v, 0.70710678118654752f)))));
    x[i] = g, yb[i] = iv_bits(g);
}

__global__ void iv_scale_add(float *h, const float *y, const uint16_t *gamma, int n, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * dim) return;
    h[i] = bf16r(__fadd_rn(h[i], bf16r(__fmul_rn(iv_bf(gamma[i % dim]), y[i]))));
}

__global__ void iv_patch_rows(uint16_t *p, const float *h, const int *src, int S, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)S * dim) return;
    const int s = (int)(i / dim), j = src[s];
    if (j >= 0) p[(size_t)j * dim + i % dim] = iv_bits(h[i]);
}

}  // namespace

extern "C" {

void stbl_iv_cells(uint16_t *x, const uint16_t *cells, int tokens, int P, int M, cudaStream_t st) {
    launch(iv_cells, dim3((unsigned)GRID((size_t)tokens * M * M * 3 * P * P, 256)), 256, 0, st, x, cells, tokens, P, M);
}

void stbl_iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos, const uint16_t *cls,
                   const uint16_t *cls_pos, int S, int dim, cudaStream_t st) {
    launch(iv_embed, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, h, pe, src, taps, wts, pos, cls, cls_pos, S, dim);
}

void stbl_iv_layernorm(float *y, uint16_t *yb, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(iv_layernorm, dim3((unsigned)n), 256, 0, st, y, yb, x, w, b, dim, eps);
}

void stbl_iv_rope_pack(uint16_t *pack, const float *qkv, const int *pos, const float *inv, int S, int heads, int hd, cudaStream_t st) {
    if (hd % 4) throw std::runtime_error("stbl_iv_rope_pack: head dim " + std::to_string(hd));
    launch(iv_rope_pack, dim3((unsigned)GRID((size_t)S * 3 * heads * (hd / 2), 256)), 256, 0, st, pack, qkv, pos, inv, S, heads, hd);
}

void stbl_iv_gelu(float *x, uint16_t *yb, size_t n, cudaStream_t st) {
    launch(iv_gelu, dim3((unsigned)GRID(n, 256)), 256, 0, st, x, yb, n);
}

void stbl_iv_scale_add(float *h, const float *y, const uint16_t *gamma, int n, int dim, cudaStream_t st) {
    launch(iv_scale_add, dim3((unsigned)GRID((size_t)n * dim, 256)), 256, 0, st, h, y, gamma, n, dim);
}

void stbl_iv_patch_rows(uint16_t *p, const float *h, const int *src, int S, int dim, cudaStream_t st) {
    launch(iv_patch_rows, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, p, h, src, S, dim);
}

}  // extern "C"
