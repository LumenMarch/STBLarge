// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the activation quantization inside the routed experts, as the reference
// MoE kernel computes it (b12x 1.3.0 @ 9043b448, its dynamic MoE kernel with fast math on, the default B12X_FAST_MATH=1:
// moe/_shared/kernels/dynamic.py:3802-3819 calls quantize_block_fp4_fast, _lib/intrinsics.py:6121-6145). Every step is the
// same PTX instruction the reference emits, so the codes and the scale byte are the reference's byte for byte:
//   amax  = max.f32 over abs.f32 of the 16 values, from 0                     (dynamic.py:3802-3810)
//   s     = cvt.rn.satfinite.e4m3( min.f32( gs * (amax * rcp.approx.ftz(6)), 448 ) )      (intrinsics.py:6131-6135)
//   r     = rcp.approx.ftz( decode(s) ) * gs, decode(s) = ex2.approx(e - 7) * (1 + m / 8)  (intrinsics.py:4446-4475)
//           (the decode treats exponent 0 as a normal number: a subnormal E4M3 scale byte is written as it is while the
//           values are divided by the larger number it decodes to; that is the reference's behaviour, kept here)
//   codes = cvt.rn.satfinite.e2m1x2( x * r ), two values a byte, the even element in the low nibble (intrinsics.py:5744-5752)
// s = 0 (and gs = 0) leave the codes 0. The e2m1 conversion is a family-specific instruction (sm_120a / sm_121a, or the
// sm_12xf family); a plain sm_121 build rounds in software with the same ties-to-even grid and the sign kept on a zero
// (KQ_E2M1_HW says which one a build has). A header of device functions only.
#pragma once

#include <stdint.h>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define KQ_E2M1_HW 1
#else
#define KQ_E2M1_HW 0
#endif

namespace {

__device__ __forceinline__ float kq_rcp_approx_ftz(float a) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
__device__ __forceinline__ float kq_min(float a, float b) {
    float r;
    asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float kq_max(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float kq_abs(float a) {
    float r;
    asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
// One rounding a product, no fusion into a later add (the reference's products are separate multiplies).
__device__ __forceinline__ float kq_mul(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
// cvt_f32_to_e4m3 (intrinsics.py:4312-4331): the value in the low byte of an e4m3x2 pair whose high half is 0.
__device__ __forceinline__ uint32_t kq_cvt_e4m3(float a) {
    uint32_t r;
    asm("{\n\t.reg .b16 fp8_pair;\n\t.reg .f32 zero;\n\tmov.f32 zero, 0f00000000;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, %1;\n\tcvt.u32.u16 %0, fp8_pair;\n\t}"
        : "=r"(r)
        : "f"(a));
    return r;
}
// fp8_e4m3_to_f32_and_rcp (intrinsics.py:4446-4475), the reference's text: the reciprocal of the decoded scale, 0 for byte 0.
__device__ __forceinline__ float kq_e4m3_rcp(uint32_t s) {
    float r;
    asm("{\n\t.reg .pred p_zero;\n\t.reg .u32 exp_u, mant_u;\n\t.reg .s32 exp_s;\n\t.reg .f32 exp_f, mant_f, fp8_float, result;\n\t"
        "setp.eq.u32 p_zero, %1, 0;\n\tand.b32 mant_u, %1, 7;\n\tshr.b32 exp_u, %1, 3;\n\tand.b32 exp_u, exp_u, 15;\n\t"
        "sub.s32 exp_s, exp_u, 7;\n\tcvt.rn.f32.s32 exp_f, exp_s;\n\tex2.approx.f32 exp_f, exp_f;\n\t"
        "cvt.rn.f32.u32 mant_f, mant_u;\n\tfma.rn.f32 mant_f, mant_f, 0f3E000000, 0f3F800000;\n\t"
        "mul.f32 fp8_float, exp_f, mant_f;\n\trcp.approx.ftz.f32 result, fp8_float;\n\t"
        "selp.f32 %0, 0f00000000, result, p_zero;\n\t}"
        : "=f"(r)
        : "r"(s));
    return r;
}

#if !KQ_E2M1_HW
// cvt.rn.satfinite.e2m1 in software: the nearest of {0, .5, 1, 1.5, 2, 3, 4, 6}, ties to the even code, saturating at 6;
// the sign bit follows the input's sign, a zero result included.
__device__ __forceinline__ uint32_t kq_e2m1_sw(float q) {
    const float a = fabsf(q);
    const uint32_t c = a <= .25f ? 0u : a < .75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.f ? 6u : 7u;
    return c | (signbit(q) ? 8u : 0u);
}
#endif

// cvt_e2m1x8_f32 (intrinsics.py:5755-5785): eight values into a word, value 2i in the low nibble of byte i.
__device__ __forceinline__ uint32_t kq_e2m1x8(const float *q) {
#if KQ_E2M1_HW
    uint32_t r;
    asm("{\n\t.reg .b8 byte0, byte1, byte2, byte3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte0, %2, %1;\n\tcvt.rn.satfinite.e2m1x2.f32 byte1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 byte2, %6, %5;\n\tcvt.rn.satfinite.e2m1x2.f32 byte3, %8, %7;\n\t"
        "mov.b32 %0, {byte0, byte1, byte2, byte3};\n\t}"
        : "=r"(r)
        : "f"(q[0]), "f"(q[1]), "f"(q[2]), "f"(q[3]), "f"(q[4]), "f"(q[5]), "f"(q[6]), "f"(q[7]));
    return r;
#else
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) r |= kq_e2m1_sw(q[i]) << (4 * i);
    return r;
#endif
}

// quantize_block_fp4_fast: 16 fp32 values (BF16 values in the reference) with the global scale gs (1 / input_scale) into
// 8 bytes of codes (lo = values 0..7, hi = 8..15) and the E4M3 scale byte.
__device__ __forceinline__ void kq_nvfp4_quant16(const float *v, float gs, uint32_t &lo, uint32_t &hi, uint32_t &scale) {
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) amax = kq_max(amax, kq_abs(v[i]));
    lo = hi = scale = 0;
    if (gs == 0.f) return;
    const float sf = kq_min(kq_mul(gs, kq_mul(amax, kq_rcp_approx_ftz(6.f))), 448.f);
    scale = kq_cvt_e4m3(sf) & 0xffu;
    const float inv = kq_e4m3_rcp(scale);
    if (inv == 0.f) return;
    const float r = kq_mul(inv, gs);
    float q[16];
#pragma unroll
    for (int i = 0; i < 16; i++) q[i] = kq_mul(v[i], r);
    lo = kq_e2m1x8(q);
    hi = kq_e2m1x8(q + 8);
}

}  // namespace
