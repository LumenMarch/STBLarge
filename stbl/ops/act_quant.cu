// split_engine.py: stbl/kernels.cu lines 67-108, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/fp4_kv.cuh"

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

// Packs `rows` rows of `d` floats into native compact NVFP4 (block=16, E4M3 scales -> d/2 + d/16 B/row = 288 B for d=512).
// 0-ULP identical to k_act_quant_fp4(..., block=16, e4m3_scale=1). One block of 256 threads per row (d % 32 == 0).
__global__ void k_pack_nvfp4_rows(uint8_t *__restrict__ dst, const float *__restrict__ src, int d) {
    pdl_wait();
    const int row = blockIdx.x;
    const size_t row_bytes = (size_t)(d >> 1) + (size_t)(d >> 4);
    uint8_t *out = dst + (size_t)row * row_bytes;
    const float *in = src + (size_t)row * d;
    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = in[i];
        float a = fabsf(v);
        for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        a = fmaxf(a, 6.f * exp2f(-9.f));
        const __nv_fp8_e4m3 s8(a / 6.f);
        const float s = (float)s8;
        const uint8_t nib = fp4_encode_nibble(fminf(fmaxf(v / s, -6.f), 6.f));
        const uint8_t hi = (uint8_t)__shfl_xor_sync(0xffffffffu, (int)nib, 1);
        if ((lane & 1) == 0) out[i >> 1] = (uint8_t)(nib | (hi << 4));
        if ((lane & 15) == 0) out[(d >> 1) + (i >> 4)] = s8.__x;
    }
}

// Packs `rows` rows of `d` floats into native compact MXFP4 (block=32, UE8M0 scales -> d/2 + d/32 B/row = 68 B for d=128).
// 0-ULP identical to k_act_quant_fp4(..., block=32, e4m3_scale=0). One warp per 32-element block.
__global__ void k_pack_mxfp4_rows(uint8_t *__restrict__ dst, const float *__restrict__ src, int rows, int d) {
    pdl_wait();
    const int nblk = d >> 5;
    const int gb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gb >= rows * nblk) return;
    const int row = gb / nblk, blk = gb % nblk, lane = threadIdx.x & 31;
    const size_t row_bytes = (size_t)(d >> 1) + (size_t)nblk;
    uint8_t *out = dst + (size_t)row * row_bytes;
    const float v = src[(size_t)row * d + blk * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    a = fmaxf(a, 6.f * exp2f(-126.f));
    const float s = pow2_ceil(a * (1.0f / 6.0f));
    const uint8_t nib = fp4_encode_nibble(fminf(fmaxf(v / s, -6.f), 6.f));
    const uint8_t hi = (uint8_t)__shfl_xor_sync(0xffffffffu, (int)nib, 1);
    if ((lane & 1) == 0) out[blk * 16 + (lane >> 1)] = (uint8_t)(nib | (hi << 4));
    if (lane == 0) out[(d >> 1) + blk] = (uint8_t)((__float_as_uint(s) >> 23) & 0xffu);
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
void stbl_pack_nvfp4_rows(void *dst, const float *src, int rows, int d, cudaStream_t st) {
    if (rows <= 0) return;
    launch(k_pack_nvfp4_rows, rows, 256, 0, st, (uint8_t *)dst, src, d);
}
void stbl_pack_mxfp4_rows(void *dst, const float *src, int rows, int d, cudaStream_t st) {
    if (rows <= 0) return;
    launch(k_pack_mxfp4_rows, GRID(rows * (d / 32), 8), 256, 0, st, (uint8_t *)dst, src, rows, d);
}
void stbl_round_bf16(float *x, int n, cudaStream_t st) { launch(k_round_bf16, GRID(n, 256), 256, 0, st, x, n); }

}  // extern "C"
