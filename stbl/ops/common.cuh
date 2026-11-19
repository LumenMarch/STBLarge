// split_engine.py: stbl/kernels.cu lines 13-66, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// STBL_PDL (Programmatic Dependent Launch): a kernel may be launched while the one before it on the stream is still
// running. Every kernel here calls pdl_wait() before it reads anything an earlier kernel wrote or writes anything:
// it returns once the previous kernel has completed and its writes are visible (a no-op for a plain launch), and then
// lets the next kernel launch. Before it a kernel only reads weights (the GEMVs load their first weight chunk), so
// the arithmetic and its order are those of a plain launch.
__device__ __forceinline__ void pdl_wait() {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
}

// L2 prefetch of the 128-byte line holding p (weights a kernel reads first, before pdl_wait()).
__device__ __forceinline__ void pdl_prefetch(const void *p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 2^ceil(log2(t)) for positive normal t, by exponent/mantissa bits (the official fast_log2_ceil).
__device__ __forceinline__ float pow2_ceil(float t) {
    const uint32_t b = __float_as_uint(t);
    const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffffu) != 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ float e8m0(uint8_t s) { return __uint_as_float((uint32_t)s << 23); }
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float e4m3_value(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float)v;
}

__device__ __forceinline__ float e4m3_round(float x) {  // RNE to e4m3, x already within +-448
    return (float)__nv_fp8_e4m3(x);
}

__constant__ float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float fp4_round(float v) {  // v within [-6, 6], ties to even on the e2m1 grid
    const float a = fabsf(v);
    const float step = a < 2.f ? .5f : (a < 4.f ? 1.f : 2.f);
    return copysignf(rintf(a / step) * step, v);
}
