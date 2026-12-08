// Qwen3.8-Flash-Next's 4-bit checkpoint: the activation quantizations of the checkpoint's quantization_config (modelopt) as the
// official reading computes them, codes times codes exactly with FP32 accumulation and the scales last (the reading of block-scaled
// tensor-core MMA). The formulas are modelopt @ f9d9a71de's, step for step, each operation one IEEE single-precision rounding:
//   NVFP4 (routed experts' inputs; static second-level scale is = the checkpoint's input_scale, 16 values a block;
//   triton/fp4_kernel_hopper.py L72-124):
//     bm = max |x| (NaN ignored unless all are), s = e4m3_rn(fmin(bm / (6 is'), 448)) with is' = is > 0 ? is : 1e-12, bq = decode(s) * is (E4M3
//     decoded by the standard, subnormals included); code = E2M1 of |x| / bq by the kernel's thresholds (ties to even, NaN and
//     past 5 -> 6), the sign that of x < 0 or NaN; bq == 0: every code 0 (the block is zeros). The MMA takes the codes and s; the
//     second-level scale is in the kernel's alpha = is * weight_scale_2.
//   MXFP8 (the dense projections' inputs; src/tensor_quant_mx.cu fused_amax_convert, no global amax): amax = max of min(|x|, FLT_MAX)
//     (NaN ignored); amax 0 or NaN: e = 0; else e = ceil(log2(amax / 448)) from the bits of the IEEE quotient (compute_scale_e8m0_NV
//     L105-137); code = e4m3_satfinite(|x| 2^-e) (NaN stays NaN), the sign that of x < 0; scale byte e + 127.
// Device functions only (each including unit gets its own copy in its anonymous namespace).
#pragma once
#include <stdint.h>

namespace {

// 2^e as fp32 exactly, e in [-149, 127]
__device__ __forceinline__ float ko_pow2(int e) {
    return e >= -126 ? __uint_as_float((uint32_t)(e + 127) << 23) : __uint_as_float(1u << (e + 149));
}
// an E4M3 byte's value by the standard (bias 7, subnormals m 2^-9; 0x7f / 0xff NaN)
__device__ __forceinline__ float ko_e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float v = (b & 0x7f) == 0x7f ? __uint_as_float(0x7fc00000u) : e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : (float)m * 0.001953125f;
    return (b & 0x80) ? -v : v;
}
// fp32 to E4M3, nearest with ties to even, saturating to +-448 (cvt.rn.satfinite.e4m3x2.f32; NaN -> 0x7f)
__device__ __forceinline__ uint32_t ko_cvt_e4m3(float a) {
    uint32_t r;
    asm("{\n\t.reg .b16 p;\n\t.reg .f32 z;\n\tmov.f32 z, 0f00000000;\n\tcvt.rn.satfinite.e4m3x2.f32 p, z, %1;\n\tcvt.u32.u16 %0, p;\n\t}"
        : "=r"(r)
        : "f"(a));
    return r & 0xffu;
}
// modelopt's E2M1 thresholds on a ratio r >= 0 (or NaN): the code index 0..7
__device__ __forceinline__ uint32_t ko_e2m1_idx(float r) {
    return r <= .25f ? 0u : r < .75f ? 1u : r <= 1.25f ? 2u : r < 1.75f ? 3u : r <= 2.5f ? 4u : r < 3.5f ? 5u : r <= 5.f ? 6u : 7u;
}

// NVFP4: 16 values (fp32 holding BF16 values) with input_scale is -> 8 code bytes (lo: values 0..7, hi: 8..15; the even value in
// the low nibble) and the E4M3 scale byte.
__device__ __forceinline__ void ko_nvfp4_quant16(const float *v, float is, uint32_t &lo, uint32_t &hi, uint32_t &scale) {
    float bm = fabsf(v[0]);  // from the first value, as Triton's tl.max: a block of NaN only has bm NaN (then s = 448)
#pragma unroll
    for (int i = 1; i < 16; i++) bm = fmaxf(bm, fabsf(v[i]));
    const float gsafe = is > 0.f ? is : 1e-12f;
    scale = ko_cvt_e4m3(fminf(__fdiv_rn(bm, __fmul_rn(6.f, gsafe)), 448.f));
    const float bq = __fmul_rn(ko_e4m3(scale), is);
    lo = hi = 0;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        const uint32_t c = (bq == 0.f ? 0u : ko_e2m1_idx(__fdiv_rn(fabsf(v[i]), bq))) | (v[i] >= 0.f ? 0u : 8u);
        (i < 8 ? lo : hi) |= c << (4 * (i & 7));
    }
}

// MXFP8: |x| clamped to FLT_MAX as modelopt's compute_max does ((xabs > clamp) ? clamp : xabs: NaN stays NaN, then fmaxf leaves it out)
__device__ __forceinline__ float ko_mx8_clamp(float x) {
    const float a = fabsf(x);
    return a > 3.4028234664e38f ? 3.4028234664e38f : a;
}
// MXFP8: the scale exponent of a block whose amax (of min(|x|, FLT_MAX), NaN ignored) is amax: e in [-127, 127]. From amax's bits
// where the quotient amax / 448 is normal (amax >= 448 * 2^-126 = 1.75 * 2^-118): amax = m 2^E, e = E - 8 for m <= 1.75, else E - 7;
// below, from the IEEE quotient's bits. The same e as the quotient's bits on every positive finite fp32 (checked exhaustively).
__device__ __forceinline__ int ko_mx8_exp(float amax) {
    if (!(amax > 0.f)) return 0;  // 0 or NaN (amax is at most FLT_MAX: never inf)
    const uint32_t a = __float_as_uint(amax);
    if (a >= 0x04e00000u) return (int)(a >> 23) - 135 + ((a & 0x7fffff) > 0x600000);
    const uint32_t b = __float_as_uint(__fdiv_rn(amax, 448.f)), ef = (b >> 23) & 0xff, sig = b & 0x7fffff;
    const bool up = sig > 0 && ef != 0xfe && !(ef == 0 && sig <= 0x400000);
    return (int)ef - (up ? 126 : 127);
}
// MXFP8: x's code with the block's exponent e
__device__ __forceinline__ uint32_t ko_mx8_code(float x, int e) {
    return ko_cvt_e4m3(__fmul_rn(fabsf(x), ko_pow2(-e))) | (x < 0.f ? 0x80u : 0u);
}

}  // namespace
