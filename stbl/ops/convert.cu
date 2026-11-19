// split_engine.py: stbl/kernels.cu lines 921-956, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// out = bf16(in); counts the values that BF16 does not hold exactly.
// The checkpoint's routed-expert FP4 (16 bytes of codes, value 2i in the low nibble of byte i, value 2i + 1 in the
// high one, and an E8M0 scale per 32 values) as 17-byte MXFP4 blocks: the scale byte, then byte j = value j | value
// 16 + j << 4. One thread per output byte; w and s may be pinned host memory.
__global__ void k_mxfp4_pack(uint8_t *dst, const uint8_t *w, const uint8_t *s, size_t blocks) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 17) return;
    const size_t b = i / 17;
    const int j = (int)(i % 17) - 1;
    if (j < 0) {
        dst[i] = s[b];
        return;
    }
    const int sh = 4 * (j & 1);
    dst[i] = (uint8_t)(((w[b * 16 + j / 2] >> sh) & 15) | (((w[b * 16 + 8 + j / 2] >> sh) & 15) << 4));
}

__global__ void k_f32_to_bf16(__nv_bfloat16 *out, const float *in, size_t n, unsigned *bad) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(in[i]);
    if (__bfloat162float(out[i]) != in[i]) atomicAdd(bad, 1u);
}

// Counts the values whose FP8 copy (k_quant_fp8_tiles) does not give back the BF16 value exactly.
__global__ void k_fp8_mismatch(const uint8_t *q, const uint8_t *scale, const __nv_bfloat16 *w, int rows, int k,
                               unsigned *bad) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const int r = (int)(i / k), c = (int)(i % k);
    if (e4m3_value(q[i]) * e8m0(scale[(size_t)(r / 32) * (k / 32) + c / 32]) != __bfloat162float(w[i])) atomicAdd(bad, 1u);
}

}  // namespace

extern "C" {

unsigned stbl_f32_to_bf16(void *out, const float *in, size_t n, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_f32_to_bf16, (unsigned)((n + 255) / 256), 256, 0, st, (__nv_bfloat16 *)out, in, n, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
unsigned stbl_fp8_mismatch(const void *q, const void *scale, const void *w, int rows, int k, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_fp8_mismatch, (unsigned)(((size_t)rows * k + 255) / 256), 256, 0, st, (const uint8_t *)q, (const uint8_t *)scale,
                                                                             (const __nv_bfloat16 *)w, rows, k, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
int stbl_mxfp4_pack(void *dst, const void *w, const void *s, size_t blocks, cudaStream_t st) {
    launch(k_mxfp4_pack, (unsigned)GRID(blocks * 17, 256), 256, 0, st, (uint8_t *)dst, (const uint8_t *)w, (const uint8_t *)s,
                                                                 blocks);
    return (int)cudaGetLastError();
}

}  // extern "C"
