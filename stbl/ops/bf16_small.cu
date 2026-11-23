// Small BF16-model operators first written for Hy4-flash (its kernels_misc.cu / kernels_ihc.cu, the stbl_hy_ names kept) and
// shared with GLM-5.3-Flash: the RMSNorm with the reference's two BF16 roundings, a scale, BF16 storage both ways and the
// hyper-connection's pre mix (iHC / mHC: the streams weighted and added in order). Each value as before the move. A compile
// unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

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

// HYV4FlashRMSNorm.forward (modeling_hy_v4_flash.py): hidden.to(fp32); variance = pow(2).mean(-1) (fp32 sum times the fp32
// factor 1 / dim: aten MeanOps); hidden * rsqrt(variance + eps); weight * hidden.to(input_dtype): two BF16 roundings.
__global__ void k_hy_rms_norm(float *out, size_t os, const float *x, size_t xs, const float *w, int dim, float eps) {
    pdl_wait();
    __shared__ float part[32];
    const float *xr = x + blockIdx.x * xs;
    float *o = out + blockIdx.x * os;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s = __fadd_rn(s, __fmul_rn(xr[i], xr[i]));
    s = block_sum(s, part);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)dim), eps));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = bf16r(__fmul_rn(w[i], bf16r(__fmul_rn(xr[i], r))));
}

__global__ void k_hy_scale(float *x, float a, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fmul_rn(x[i], a);
}

__global__ void k_hy_to_bf16(uint16_t *out, const float *x, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t)(__float_as_uint(x[i]) >> 16);  // x already holds a BF16 value
}

__global__ void k_hy_from_bf16(float *out, const uint16_t *x, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t)x[i] << 16);
}

// torch.sum(pre.unsqueeze(-1) * hidden_streams, dim=2) then .to(hidden_streams.dtype): fp32 products, the streams added in
// order, one BF16 rounding.
__global__ void k_ihc_pre(float *out, const float *S, const float *pre, int hc, int dim) {
    pdl_wait();
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float *x = S + (size_t)j * hc * dim + i, *p = pre + (size_t)j * hc;
    float v = __fmul_rn(p[0], x[0]);
    for (int c = 1; c < hc; c++) v = __fadd_rn(v, __fmul_rn(p[c], x[(size_t)c * dim]));
    out[(size_t)j * dim + i] = bf16r(v);
}

}  // namespace

extern "C" {

void stbl_hy_rms_norm(float *out, size_t os, const float *x, size_t xs, const float *w, int rows, int dim, float eps, cudaStream_t st) {
    if (rows > 0) launch(k_hy_rms_norm, rows, 256, 0, st, out, os, x, xs, w, dim, eps);
}
void stbl_hy_scale(float *x, float a, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_scale, GRID(n, 256), 256, 0, st, x, a, n);
}
void stbl_hy_to_bf16(uint16_t *out, const float *x, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_to_bf16, GRID(n, 256), 256, 0, st, out, x, n);
}
void stbl_hy_from_bf16(float *out, const uint16_t *x, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_from_bf16, GRID(n, 256), 256, 0, st, out, x, n);
}
void stbl_hy_ihc_pre(float *out, const float *S, const float *pre, int hc, int dim, int n, cudaStream_t st) {
    if (n > 0) launch(k_ihc_pre, dim3(GRID(dim, 256), n), 256, 0, st, out, S, pre, hc, dim);
}

}  // extern "C"
