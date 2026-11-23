// Hy4-flash: norms and elementwise ops with the reference's rounding (models/hy_v4_flash/kernels.h). A compile unit (S10).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

#include <algorithm>

namespace {

// A block's sum of v over its threads (blockDim.x a multiple of 32, at most 1024), the same in every thread.
__device__ __forceinline__ float block_sum(float v, float *part) {
    v = warp_sum(v);
    const int w = threadIdx.x / 32, nw = blockDim.x / 32;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t = __fadd_rn(t, part[i]);
    return t;
}

// nn.RMSNorm / F.rms_norm (torch 2.14 _fused_rms_norm; eps None = FLT_EPSILON, the caller passes it): x * rstd * weight in
// fp32, one rounding to the input's BF16.
__global__ void k_hy_rms_norm_fused(float *out, size_t os, const float *x, size_t xs, const float *w, size_t ws, int dim, float eps) {
    pdl_wait();
    __shared__ float part[32];
    const float *xr = x + blockIdx.x * xs;
    const float *wr = w ? w + blockIdx.x * ws : nullptr;
    float *o = out + blockIdx.x * os;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(xr[i], xr[i]));
    s = block_sum(s, part);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)dim), eps));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float y = __fmul_rn(xr[i], r);
        o[i] = bf16r(wr ? __fmul_rn(y, wr[i]) : y);
    }
}

// ---- fused launches (each value the same operations in the same order as the sequence of kernels it replaces)

// k_hy_rms_norm's arithmetic on the PER values thread t holds at i = t + 256 k (blockDim 256): the same sum chain, block_sum
// and roundings; o[k] = bf16(w[i] * bf16(v * r)) (the weights read before the reduction).
template <int PER>
__device__ __forceinline__ void hy_norm_regs(float (&o)[PER], const float (&v)[PER], const float *w, int dim, float eps, float *part) {
    float wt[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? w[threadIdx.x + 256 * k] : 0.f;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) s = __fadd_rn(s, __fmul_rn(v[k], v[k]));
    s = block_sum(s, part);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)dim), eps));
#pragma unroll
    for (int k = 0; k < PER; k++) o[k] = bf16r(__fmul_rn(wt[k], bf16r(__fmul_rn(v[k], r))));
}

// stbl_hy_ihc_pre (k_ihc_pre) then stbl_hy_rms_norm on its output: block = position; every stream value read before any store.
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_hy_ihc_pre_norm(float *out, float *t0, const float *S, const float *pre, const float *w, int dim,
                                                         float eps) {
    pdl_wait();
    __shared__ float part[32];
    const int j = blockIdx.x;
    const float *x = S + (size_t)j * HC * dim;
    float p[HC], xs[PER][HC], v[PER], o[PER];
#pragma unroll
    for (int c = 0; c < HC; c++) p[c] = pre[(size_t)j * HC + c];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
#pragma unroll
        for (int c = 0; c < HC; c++) xs[k][c] = i < dim ? x[(size_t)c * dim + i] : 0.f;
    }
#pragma unroll
    for (int k = 0; k < PER; k++) {
        float a = __fmul_rn(p[0], xs[k][0]);
#pragma unroll
        for (int c = 1; c < HC; c++) a = __fadd_rn(a, __fmul_rn(p[c], xs[k][c]));
        v[k] = threadIdx.x + 256 * k < dim ? bf16r(a) : 0.f;
    }
    hy_norm_regs<PER>(o, v, w, dim, eps, part);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) t0[(size_t)j * dim + i] = v[k], out[(size_t)j * dim + i] = o[k];
    }
}

// stbl_hy_rms_norm of x into out, then stbl_hy_ihc_post (k_ihc_post) of out into S_out: block = position; x and the streams
// S_in read before the reduction.
template <int PER, int HC>
__global__ void __launch_bounds__(256) k_hy_norm_post(float *out, float *S_out, const float *S_in, const float *x, const float *w,
                                                      const float *post, int dim, float eps) {
    pdl_wait();
    __shared__ float part[32];
    const int j = blockIdx.x;
    float v[PER], o[PER], sx[PER][HC], pc[HC];
#pragma unroll
    for (int c = 0; c < HC; c++) pc[c] = post[(size_t)j * HC + c];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        v[k] = i < dim ? x[(size_t)j * dim + i] : 0.f;
#pragma unroll
        for (int c = 0; c < HC; c++) sx[k][c] = i < dim ? S_in[((size_t)j * HC + c) * dim + i] : 0.f;
    }
    hy_norm_regs<PER>(o, v, w, dim, eps, part);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i >= dim) continue;
        out[(size_t)j * dim + i] = o[k];
#pragma unroll
        for (int c = 0; c < HC; c++) S_out[((size_t)j * HC + c) * dim + i] = bf16r(__fadd_rn(__fmul_rn(pc[c], o[k]), sx[k][c]));
    }
}

// stbl_hy_add_bf16 (period 0) into up, then stbl_hy_rms_norm of up into out: block = position.
template <int PER>
__global__ void __launch_bounds__(256) k_hy_add_norm(float *out, float *up, const float *a, const float *b, const float *w, int dim,
                                                     float eps) {
    pdl_wait();
    __shared__ float part[32];
    const int j = blockIdx.x;
    float v[PER], o[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const size_t i = (size_t)j * dim + threadIdx.x + 256 * k;
        v[k] = threadIdx.x + 256 * k < dim ? bf16r(__fadd_rn(a[i], b[i])) : 0.f;
    }
    hy_norm_regs<PER>(o, v, w, dim, eps, part);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const size_t i = (size_t)j * dim + threadIdx.x + 256 * k;
        if (threadIdx.x + 256 * k < dim) up[i] = v[k], out[i] = o[k];
    }
}

// Two stbl_hy_rms_norm calls of n rows each in one launch: blocks 0 .. n - 1 the first, n .. 2n - 1 the second.
struct HyNormJob {
    float *out;
    const float *x, *w;
    size_t os, xs;
    int dim;
};
__global__ void k_hy_rms_norm2(HyNormJob a, HyNormJob b, int n, float eps) {
    pdl_wait();
    __shared__ float part[32];
    const HyNormJob &J = blockIdx.x < n ? a : b;
    const int row = blockIdx.x < n ? blockIdx.x : blockIdx.x - n;
    const float *xr = J.x + row * J.xs;
    float *o = J.out + row * J.os;
    float s = 0.f;
    for (int i = threadIdx.x; i < J.dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(xr[i], xr[i]));
    s = block_sum(s, part);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)J.dim), eps));
    for (int i = threadIdx.x; i < J.dim; i += blockDim.x) o[i] = bf16r(__fmul_rn(J.w[i], bf16r(__fmul_rn(xr[i], r))));
}

__global__ void k_hy_add(float *out, const float *a, const float *b, int period, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16r(__fadd_rn(a[i], b[period > 0 ? i % period : i]));
}

__global__ void k_hy_mul(float *out, const float *a, const float *b, int period, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16r(__fmul_rn(a[i], b[period > 0 ? i % period : i]));
}

__global__ void k_hy_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int width) {
    pdl_wait();
    const int q = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) eo[(size_t)yi[q] * width + i] = (uint16_t)(__float_as_uint(src[(size_t)q * width + i]) >> 16);
}

}  // namespace

extern "C" {

void stbl_hy_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    if (q > 0) launch(k_hy_scatter_bf16, dim3(GRID(width, 256), q), 256, 0, st, eo, src, yi, width);
}

void stbl_hy_rms_norm_fused(float *out, size_t os, const float *x, size_t xs, const float *w, size_t ws, int rows, int dim, float eps,
                       cudaStream_t st) {
    if (rows > 0) launch(k_hy_rms_norm_fused, rows, 256, 0, st, out, os, x, xs, w, ws, dim, eps);
}
// The fused launches (STBL_KOLD=1 or a width past 256 PER: the separate calls).
constexpr int kNormPer = 12;  // dim <= 3072
int stbl_hy_ihc_pre_norm(float *out, float *t0, const float *S, const float *pre, const float *w, int hc, int dim, float eps, int n,
                         cudaStream_t st) {
    if (n < 1) return 1;
    if (kernels_old() || dim > 256 * kNormPer || hc != 4) {
        stbl_hy_ihc_pre(t0, S, pre, hc, dim, n, st);
        stbl_hy_rms_norm(out, dim, t0, dim, w, n, dim, eps, st);
        return 0;
    }
    launch(k_hy_ihc_pre_norm<kNormPer, 4>, n, 256, 0, st, out, t0, S, pre, w, dim, eps);
    return 1;
}
int stbl_hy_norm_post(float *out, float *S_out, const float *S_in, const float *x, const float *w, const float *post, int hc, int dim,
                      float eps, int n, cudaStream_t st) {
    if (n < 1) return 1;
    if (kernels_old() || dim > 256 * kNormPer || hc != 4) {
        stbl_hy_rms_norm(out, dim, x, dim, w, n, dim, eps, st);
        stbl_hy_ihc_post(S_out, S_in, out, post, hc, dim, n, st);
        return 0;
    }
    launch(k_hy_norm_post<kNormPer, 4>, n, 256, 0, st, out, S_out, S_in, x, w, post, dim, eps);
    return 1;
}
int stbl_hy_add_norm(float *out, float *up, const float *a, const float *b, const float *w, int dim, float eps, int n, cudaStream_t st) {
    if (n < 1) return 1;
    if (kernels_old() || dim > 256 * kNormPer) {
        stbl_hy_add_bf16(up, a, b, 0, n * dim, st);
        stbl_hy_rms_norm(out, dim, up, dim, w, n, dim, eps, st);
        return 0;
    }
    launch(k_hy_add_norm<kNormPer>, n, 256, 0, st, out, up, a, b, w, dim, eps);
    return 1;
}
int stbl_hy_rms_norm2(float *out_a, size_t os_a, const float *x_a, size_t xs_a, const float *w_a, int dim_a, float *out_b, size_t os_b,
                      const float *x_b, size_t xs_b, const float *w_b, int dim_b, int n, float eps, cudaStream_t st) {
    if (n < 1) return 1;
    if (kernels_old()) {
        stbl_hy_rms_norm(out_a, os_a, x_a, xs_a, w_a, n, dim_a, eps, st);
        stbl_hy_rms_norm(out_b, os_b, x_b, xs_b, w_b, n, dim_b, eps, st);
        return 0;
    }
    launch(k_hy_rms_norm2, 2 * n, 256, 0, st, HyNormJob{out_a, x_a, w_a, os_a, xs_a, dim_a}, HyNormJob{out_b, x_b, w_b, os_b, xs_b, dim_b},
           n, eps);
    return 1;
}

void stbl_hy_add_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_add, GRID(n, 256), 256, 0, st, out, a, b, b_period, n);
}
void stbl_hy_mul_bf16(float *out, const float *a, const float *b, int b_period, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_mul, GRID(n, 256), 256, 0, st, out, a, b, b_period, n);
}

}  // extern "C"
