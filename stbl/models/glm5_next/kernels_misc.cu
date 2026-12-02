// GLM-5.3-Flash: the indexer's LayerNorm keys and k-pool, the FP8 MLPs' SwiGLU with its activation quantization, the
// prefill's BF16 scatter (models/glm5_next/kernels.h; the routed sum is ops/moe_sum_w.cu's). A compile unit.
#include "ops/common.cuh"
#include "models/glm5_next/kernels.h"

namespace {

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ uint16_t to16(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float silu(float x) { return __fdiv_rn(x, __fadd_rn(1.f, expf(-x))); }

// One block of 128 threads per row (dim <= 128 * 4).
__global__ void k_layer_norm16(uint16_t *out, size_t os, const float *x, size_t xs, const float *w, const float *b, int dim, float eps) {
    pdl_wait();
    __shared__ float sh[4];
    const int r = blockIdx.x;
    const float *xr = x + (size_t)r * xs;
    auto bsum = [&](float v) {
        v = warp_sum(v);
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = v;
        __syncthreads();
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(sh[0], sh[1]), sh[2]), sh[3]);
        __syncthreads();
        return s;
    };
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += 128) s = __fadd_rn(s, xr[i]);
    const float mean = __fdiv_rn(bsum(s), (float)dim);
    float v = 0.f;
    for (int i = threadIdx.x; i < dim; i += 128) {
        const float d = __fsub_rn(xr[i], mean);
        v = __fadd_rn(v, __fmul_rn(d, d));
    }
    const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(bsum(v), (float)dim), eps));
    for (int i = threadIdx.x; i < dim; i += 128)
        out[(size_t)r * os + i] = to16(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xr[i], mean), rstd), w[i]), b[i]));
}

// Group g0 + blockIdx.x, channel threadIdx.x.
__global__ void k_pool4(float *out, const uint16_t *tk, const uint16_t *tg, const float *ape, int g0, int d, int R) {
    pdl_wait();
    const int g = g0 + blockIdx.x, c = threadIdx.x;
    float l[4], m = -INFINITY, s = 0.f;
    size_t row[4];
    for (int t = 0; t < 4; t++) row[t] = (size_t)(R ? (4 * g + t) % R : 4 * g + t) * d + c;
    for (int t = 0; t < 4; t++) l[t] = __fadd_rn(bf(tg[row[t]]), ape[t * d + c]), m = fmaxf(m, l[t]);
    for (int t = 0; t < 4; t++) l[t] = expf(__fsub_rn(l[t], m)), s = __fadd_rn(s, l[t]);
    float acc = 0.f;
    for (int t = 0; t < 4; t++) acc = __fadd_rn(acc, bf16r(__fmul_rn(bf16r(__fdiv_rn(l[t], s)), bf(tk[row[t]]))));
    out[(size_t)g * d + c] = bf16r(acc);
}

// Warp per 128-value block (blockIdx.x * 8 + warp) of row blockIdx.y.
__global__ void k_swiglu_q(float *mid, const float *g, const float *u, size_t ld, int inter, float lim, int div) {
    pdl_wait();
    const int c = blockIdx.y, kb = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (kb >= inter / 128) return;
    const size_t at = (size_t)c * ld + (size_t)kb * 128 + 4 * lane;
    const float4 gv = *(const float4 *)(g + at), uv = *(const float4 *)(u + at);
    auto act = [&](float a, float b) { return bf16r(__fmul_rn(bf16r(silu(fminf(a, lim))), fminf(fmaxf(b, -lim), lim))); };
    const float y0 = act(gv.x, uv.x), y1 = act(gv.y, uv.y), y2 = act(gv.z, uv.z), y3 = act(gv.w, uv.w);
    const float amax = warp_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    const float s = fp8_act_scale(amax, div);  // as ops/gemv_fp8_b128.cu
    auto q = [&](float a) { return fp8_act_code(a, s, div); };
    uint8_t *row = (uint8_t *)(mid + (size_t)c * ld);
    ((uint32_t *)(row + (size_t)kb * 128))[lane] = q(y0) | q(y1) << 8 | q(y2) << 16 | q(y3) << 24;
    if (lane == 0) ((float *)(row + inter))[kb] = s;
}

__global__ void k_scatter16(uint16_t *eo, const float *src, const int *yi, int width) {
    pdl_wait();
    const int q = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < width) eo[(size_t)yi[q] * width + i] = to16(src[(size_t)q * width + i]);
}

__global__ void k_add_bf16(float *out, const float *a, const float *b, int n) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = bf16r(__fadd_rn(a[i], b[i]));
}

}  // namespace

extern "C" {

void stbl_glm_layer_norm16(uint16_t *out16, size_t os, const float *x, size_t xs, const float *w, const float *b, int rows, int dim,
                           float eps, cudaStream_t st) {
    if (rows > 0) launch(k_layer_norm16, rows, 128, 0, st, out16, os, x, xs, w, b, dim, eps);
}

void stbl_glm_pool4(float *out, const uint16_t *tk, const uint16_t *tg, const float *ape, int g0, int count, int d, int R, cudaStream_t st) {
    if (count > 0) launch(k_pool4, count, d, 0, st, out, tk, tg, ape, g0, d, R);
}

void stbl_glm_swiglu_q(float *mid, const float *g, const float *u, size_t ld, int cnt, int inter, float limit, cudaStream_t st) {
    if (cnt > 0) launch(k_swiglu_q, dim3(GRID(inter / 128, 8), cnt), 256, 0, st, mid, g, u, ld, inter, limit, fp8_act_div());
}

void stbl_glm_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    if (q > 0) launch(k_scatter16, dim3(GRID(width, 256), q), 256, 0, st, eo, src, yi, width);
}

void stbl_glm_add_bf16(float *out, const float *a, const float *b, int n, cudaStream_t st) {
    if (n > 0) launch(k_add_bf16, GRID(n, 256), 256, 0, st, out, a, b, n);
}

}  // extern "C"
