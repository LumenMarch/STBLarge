// Inkling 2 Small's own steps of its vision tower (vision.h): those of Inkling2VisionModel that Qwen4Exp's vision steps do not have
// (models/qwen4_exp/kernels_vision.cu: the GEMM, the GELU, the attention are taken from there). Elementwise each, in the official
// BF16 rounding points (an op's output BF16, its arithmetic fp32). A compile unit.
#include "models/inkling2/vision.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

__device__ __forceinline__ float iv_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__global__ void iv_cells(float *x, const uint16_t *cells, int tokens, int P, int M) {
    pdl_wait();
    const int K = 3 * P * P, side = M * P;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)tokens * M * M * K;
    if (i >= total) return;
    const int f = (int)(i % K);
    const size_t row = i / K;
    const int tok = (int)(row / (M * M)), q = (int)(row % (M * M)), my = q / M, mx = q % M;
    const int py = f / (3 * P), px = (f / 3) % P, ch = f % 3;
    x[i] = iv_bf(cells[(((size_t)tok * side + my * P + py) * side + mx * P + px) * 3 + ch]);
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

__global__ void __launch_bounds__(256) iv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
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
    float *yr = y + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += 256) yr[d] = bf16r(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xr[d], mean), rstd), iv_bf(w[d])), iv_bf(b[d])));
}

__global__ void iv_rope(float *qkv, const int *pos, const float *inv, int S, int heads, int hd) {
    pdl_wait();
    const int half = hd / 2, quarter = hd / 4;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)S * 2 * heads * half;
    if (i >= total) return;
    const int p = (int)(i % half);
    const size_t r = i / half;
    const int head = (int)(r % heads), part = (int)((r / heads) % 2), s = (int)(r / heads / 2);
    const float ang = p < quarter ? __fmul_rn((float)pos[2 * s + 1], inv[p]) : __fmul_rn((float)pos[2 * s], inv[p - quarter]);
    const float c = cosf(ang), sn = sinf(ang);
    float *v = qkv + (((size_t)s * 3 + part) * heads + head) * hd + 2 * p;
    const float x0 = v[0], x1 = v[1];
    v[0] = bf16r(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, sn)));
    v[1] = bf16r(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, sn)));
}

__global__ void iv_scale_add(float *h, const float *y, const uint16_t *gamma, int n, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * dim) return;
    h[i] = bf16r(__fadd_rn(h[i], bf16r(__fmul_rn(iv_bf(gamma[i % dim]), y[i]))));
}

__global__ void iv_patch_rows(float *p, const float *h, const int *src, int S, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)S * dim) return;
    const int s = (int)(i / dim), j = src[s];
    if (j >= 0) p[(size_t)j * dim + i % dim] = h[i];
}

}  // namespace

extern "C" {

void stbl_iv_cells(float *x, const uint16_t *cells, int tokens, int P, int M, cudaStream_t st) {
    launch(iv_cells, dim3((unsigned)GRID((size_t)tokens * M * M * 3 * P * P, 256)), 256, 0, st, x, cells, tokens, P, M);
}

void stbl_iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos, const uint16_t *cls,
                   const uint16_t *cls_pos, int S, int dim, cudaStream_t st) {
    launch(iv_embed, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, h, pe, src, taps, wts, pos, cls, cls_pos, S, dim);
}

void stbl_iv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(iv_layernorm, dim3((unsigned)n), 256, 0, st, y, x, w, b, dim, eps);
}

void stbl_iv_rope(float *qkv, const int *pos, const float *inv, int S, int heads, int hd, cudaStream_t st) {
    if (hd % 4) throw std::runtime_error("stbl_iv_rope: head dim " + std::to_string(hd));
    launch(iv_rope, dim3((unsigned)GRID((size_t)S * 2 * heads * (hd / 2), 256)), 256, 0, st, qkv, pos, inv, S, heads, hd);
}

void stbl_iv_scale_add(float *h, const float *y, const uint16_t *gamma, int n, int dim, cudaStream_t st) {
    launch(iv_scale_add, dim3((unsigned)GRID((size_t)n * dim, 256)), 256, 0, st, h, y, gamma, n, dim);
}

void stbl_iv_patch_rows(float *p, const float *h, const int *src, int S, int dim, cudaStream_t st) {
    launch(iv_patch_rows, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, p, h, src, S, dim);
}

}  // extern "C"
