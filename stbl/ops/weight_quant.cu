// split_engine.py: stbl/kernels.cu lines 1653-1683, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// FP8 copy of a BF16 matrix in the model's FP8 layout: e4m3 values [rows][k] and an e8m0 scale per 32 x 32
// tile [rows / 32][k / 32] (scale = 2^ceil(log2(amax / 448)), as the activation quantization). One block per tile.
__global__ void k_quant_fp8_tiles(uint8_t *q, uint8_t *scale, const __nv_bfloat16 *w, int k) {
    pdl_wait();
    const int tr = blockIdx.y, tc = blockIdx.x, nt = k / 32;
    __shared__ float part[8];
    float v[4], amax = 0.f;
    for (int t = 0; t < 4; t++) {
        const int e = threadIdx.x * 4 + t, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        v[t] = __bfloat162float(w[(size_t)r * k + c]);
        amax = fmaxf(amax, fabsf(v[t]));
    }
    amax = warp_max(amax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = amax;
    __syncthreads();
    amax = 0.f;
    for (int i = 0; i < 8; i++) amax = fmaxf(amax, part[i]);
    const float s = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    if (threadIdx.x == 0) scale[(size_t)tr * nt + tc] = (uint8_t)(__float_as_uint(s) >> 23);
    for (int t = 0; t < 4; t++) {
        const int e = threadIdx.x * 4 + t, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        q[(size_t)r * k + c] = __nv_fp8_e4m3(fminf(fmaxf(v[t] / s, -448.f), 448.f)).__x;
    }
}

__global__ void k_scale_bf16(float *x, float a, int n) {  // x = bf16(x * a)
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16r(x[i] * a);
}

}  // namespace

extern "C" {

void stbl_scale_bf16(float *x, float a, int n, cudaStream_t st) { launch(k_scale_bf16, GRID(n, 256), 256, 0, st, x, a, n); }
void stbl_quant_fp8_tiles(void *q, void *scale, const void *w, int rows, int k, cudaStream_t st) {
    launch(k_quant_fp8_tiles, dim3(k / 32, rows / 32), 256, 0, st, (uint8_t *)q, (uint8_t *)scale, (const __nv_bfloat16 *)w, k);
}

}  // extern "C"
