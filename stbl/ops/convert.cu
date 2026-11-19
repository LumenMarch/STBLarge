// split_engine.py: stbl/kernels.cu lines 921-956, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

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
