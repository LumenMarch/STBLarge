// split_engine.py: stbl/kernels.cu lines 67-108, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// ---- quantization -------------------------------------------------------------------------------

// act_quant(x, 32, ue8m0, inplace): per 32 values, scale = 2^ceil(log2(max(amax,1e-4)/448)),
// value -> e4m3(x/scale)*scale. One warp per block of 32.
__global__ void k_act_quant_fp8(float *x, const float *src, int n_blocks) {  // src may be x
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float v = src[b * 32 + lane];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    x[b * 32 + lane] = bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}

// fp4_act_quant(x, block, inplace): E8M0 scales (block 32, indexer) or E4M3 scales (block 16,
// compressed KV). Output rounded to bf16 like the in-place official kernel. One warp per 32 values.
__global__ void k_act_quant_fp4(float *x, int n, int block, int e4m3_scale) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    float v = i < n ? x[i] : 0.f;
    float a = fabsf(v);
    // max over each `block` lanes (16 or 32)
    for (int o = block / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    (void)lane;
    float s;
    if (e4m3_scale) {
        a = fmaxf(a, 6.f * exp2f(-9.f));
        s = e4m3_round(a / 6.f);
    } else {
        a = fmaxf(a, 6.f * exp2f(-126.f));
        s = pow2_ceil(a * (1.0f / 6.0f));
    }
    if (i < n) x[i] = bf16r(fp4_round(fminf(fmaxf(v / s, -6.f), 6.f)) * s);
}

__global__ void k_round_bf16(float *x, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16r(x[i]);
}

}  // namespace

extern "C" {

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, x, x, n / 32);
}
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, dst, src, n / 32);
}
void stbl_act_quant_fp4(float *x, int n, int block, int e4m3_scale, cudaStream_t st) {
    launch(k_act_quant_fp4, GRID(n, 256), 256, 0, st, x, n, block, e4m3_scale);
}
void stbl_round_bf16(float *x, int n, cudaStream_t st) { launch(k_round_bf16, GRID(n, 256), 256, 0, st, x, n); }

}  // extern "C"
