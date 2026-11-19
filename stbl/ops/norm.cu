// split_engine.py: stbl/kernels.cu lines 992-1014, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// ---- elementwise / small ----------------------------------------------------------------------------

// RMSNorm over `dim` for `rows` rows: out = bf16(weight * x * rsqrt(mean(x^2) + eps)). One block per row.
__global__ void k_rms_norm(float *out, const float *x, const float *weight, int dim, float eps) {
    pdl_wait();
    const float *xr = x + (size_t)blockIdx.x * dim;
    float *outr = out + (size_t)blockIdx.x * dim;
    __shared__ float part[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) outr[i] = bf16r(weight[i] * (xr[i] * r));
}

}  // namespace

extern "C" {

void stbl_rms_norm(float *out, const float *x, const float *weight, int rows, int dim, float eps, cudaStream_t st) {
    launch(k_rms_norm, rows, 256, 0, st, out, x, weight, dim, eps);
}

}  // extern "C"
