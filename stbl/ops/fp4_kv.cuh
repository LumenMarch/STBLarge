// Packed FP4 compressed KV (NVFP4: block=16, E4M3 scales -> 288 B/row for d=512) and
// Packed FP4 indexer keys (MXFP4: block=32, UE8M0 scales -> 68 B/row for d=128).
// 0-ULP bit-for-bit identical to stbl_act_quant_fp4() in ops/act_quant.cu.
#pragma once
#include "ops/common.cuh"

namespace {

constexpr size_t kCompKvFp4Floats = 72;   // 288 B = 256 B nibbles + 32 B E4M3 scales (d=512, block=16)
constexpr size_t kCompKvFp4Bytes = 288;
constexpr size_t kIdxKFp4Floats = 17;     // 68 B = 64 B nibbles + 4 B UE8M0 scales (d=128, block=32)
constexpr size_t kIdxKFp4Bytes = 68;

__device__ __forceinline__ uint8_t ld_u8_l2(const uint8_t *p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    if (pol) {
        uint32_t v;
        asm("ld.global.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
        return (uint8_t)v;
    }
#endif
    return *p;
}

__device__ __forceinline__ uint16_t ld_u16_l2(const uint16_t *p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    if (pol) {
        uint16_t v;
        asm("ld.global.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
        return v;
    }
#endif
    return *p;
}

__device__ __forceinline__ uint32_t ld_u32_l2(const uint32_t *p, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    if (pol) {
        uint32_t v;
        asm("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
        return v;
    }
#endif
    return *p;
}

// Encodes v (already clamped to [-6, 6]) to exact 4-bit E2M1 nibble matching fp4_round() + kFp4[].
__device__ __forceinline__ uint8_t fp4_encode_nibble(float v) {
    const float q = fp4_round(v);
    const uint32_t sign = (__float_as_uint(q) >> 28) & 8u;
    const float a = fabsf(q);
    const uint32_t mag = (a == 0.f) ? 0u : (a == 0.5f) ? 1u : (a == 1.f) ? 2u : (a == 1.5f) ? 3u
                       : (a == 2.f) ? 4u : (a == 3.f)  ? 5u : (a == 4.f) ? 6u : 7u;
    return (uint8_t)(sign | mag);
}

// Pointer tagging for mixed FP32 window rows + packed NVFP4 comp_kv rows (zero extra shared memory!):
// Both win_kv (2048 B stride) and comp_kv_fp4 (288 B stride) are >= 32 B aligned, so bit 0 is always 0.
__device__ __forceinline__ const float *kv_tag_fp4(const uint8_t *p) {
    return reinterpret_cast<const float *>(reinterpret_cast<uintptr_t>(p) | uintptr_t(1));
}
__device__ __forceinline__ bool kv_is_fp4(const float *p) {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t(1)) != 0;
}
__device__ __forceinline__ const uint8_t *kv_untag_fp4(const float *p) {
    return reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(1));
}

// Decode 1 element i of a packed NVFP4 comp_kv row (d elements: nibbles at [0..d/2), E4M3 scales at [d/2..)).
__device__ __forceinline__ float fp4_kv_load1(const uint8_t *row, int i, int d, uint64_t pol) {
    const uint8_t byte = ld_u8_l2(row + (i >> 1), pol);
    const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xfu);
    const float s = e4m3_value(ld_u8_l2(row + (d >> 1) + (i >> 4), pol));
    return bf16r(kFp4[nib] * s);
}

// Decode 2 consecutive elements (i, i+1; i even -> same byte & same 16-block) of packed NVFP4 comp_kv row.
__device__ __forceinline__ float2 fp4_kv_load2(const uint8_t *row, int i, int d, uint64_t pol) {
    const uint8_t byte = ld_u8_l2(row + (i >> 1), pol);
    const float s = e4m3_value(ld_u8_l2(row + (d >> 1) + (i >> 4), pol));
    return make_float2(bf16r(kFp4[byte & 0xfu] * s), bf16r(kFp4[byte >> 4] * s));
}

// Decode 4 consecutive elements (i % 4 == 0 -> same 16-block) of packed NVFP4 comp_kv row.
__device__ __forceinline__ float4 fp4_kv_load4(const uint8_t *row, int i, int d, uint64_t pol) {
    const uint16_t b2 = ld_u16_l2((const uint16_t *)(row + (i >> 1)), pol);
    const float s = e4m3_value(ld_u8_l2(row + (d >> 1) + (i >> 4), pol));
    return make_float4(bf16r(kFp4[b2 & 0xfu] * s), bf16r(kFp4[(b2 >> 4) & 0xfu] * s),
                       bf16r(kFp4[(b2 >> 8) & 0xfu] * s), bf16r(kFp4[(b2 >> 12) & 0xfu] * s));
}

// Decode 8 consecutive elements (c8 * 8 .. c8 * 8 + 7 -> same 16-block) directly to 4 x __nv_bfloat162.
__device__ __forceinline__ void fp4_kv_load8_bf16(const uint8_t *row, int c8, int d, __nv_bfloat162 dst[4], uint64_t pol) {
    const uint32_t b4 = ld_u32_l2((const uint32_t *)(row + c8 * 4), pol);
    const float s = e4m3_value(ld_u8_l2(row + (d >> 1) + (c8 >> 1), pol));
    dst[0] = __floats2bfloat162_rn(kFp4[b4 & 0xfu] * s, kFp4[(b4 >> 4) & 0xfu] * s);
    dst[1] = __floats2bfloat162_rn(kFp4[(b4 >> 8) & 0xfu] * s, kFp4[(b4 >> 12) & 0xfu] * s);
    dst[2] = __floats2bfloat162_rn(kFp4[(b4 >> 16) & 0xfu] * s, kFp4[(b4 >> 20) & 0xfu] * s);
    dst[3] = __floats2bfloat162_rn(kFp4[(b4 >> 24) & 0xfu] * s, kFp4[(b4 >> 28) & 0xfu] * s);
}

// Unified element/vector loaders handling optional pointer-tagged FP4 rows (zero cost when Kv2Fp4 == false).
template <bool Kv2Fp4>
__device__ __forceinline__ float kv_load1(const float *row, int i, int d, uint64_t pol) {
    if constexpr (Kv2Fp4) {
        if (kv_is_fp4(row)) return fp4_kv_load1(kv_untag_fp4(row), i, d, pol);
    }
    return ld_f32_l2(row + i, pol);
}

template <bool Kv2Fp4>
__device__ __forceinline__ float2 kv_load2(const float *row, int i, int d, uint64_t pol) {
    if constexpr (Kv2Fp4) {
        if (kv_is_fp4(row)) return fp4_kv_load2(kv_untag_fp4(row), i, d, pol);
    }
    return *(const float2 *)(row + i);
}

template <bool Kv2Fp4>
__device__ __forceinline__ float4 kv_load4(const float *row, int i, int d, uint64_t pol) {
    if constexpr (Kv2Fp4) {
        if (kv_is_fp4(row)) return fp4_kv_load4(kv_untag_fp4(row), i, d, pol);
    }
    return *(const float4 *)(row + i);
}

// Decode a full 128-dim packed MXFP4 indexer key row (68 B: 64 B nibbles + 4 B UE8M0 scales) into float kr[128].
__device__ __forceinline__ void fp4_idxk_load128(const uint8_t *row, float kr[128], uint64_t pol) {
    const uint32_t sc4 = ld_u32_l2((const uint32_t *)(row + 64), pol);
#pragma unroll
    for (int blk = 0; blk < 4; blk++) {
        const float s = e8m0((uint8_t)((sc4 >> (blk * 8)) & 0xffu));
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const uint32_t b4 = ld_u32_l2((const uint32_t *)(row + blk * 16 + w * 4), pol);
            const int base = blk * 32 + w * 8;
            kr[base + 0] = bf16r(kFp4[b4 & 0xfu] * s);
            kr[base + 1] = bf16r(kFp4[(b4 >> 4) & 0xfu] * s);
            kr[base + 2] = bf16r(kFp4[(b4 >> 8) & 0xfu] * s);
            kr[base + 3] = bf16r(kFp4[(b4 >> 12) & 0xfu] * s);
            kr[base + 4] = bf16r(kFp4[(b4 >> 16) & 0xfu] * s);
            kr[base + 5] = bf16r(kFp4[(b4 >> 20) & 0xfu] * s);
            kr[base + 6] = bf16r(kFp4[(b4 >> 24) & 0xfu] * s);
            kr[base + 7] = bf16r(kFp4[(b4 >> 28) & 0xfu] * s);
        }
    }
}

// Decode 4 consecutive elements (c % 4 == 0, c in 0..124) of a packed MXFP4 indexer key row into 2 x __nv_bfloat162.
__device__ __forceinline__ void fp4_idxk_load4_bf16(const uint8_t *row, int c, __nv_bfloat162 dst[2], uint64_t pol) {
    const uint16_t b2 = ld_u16_l2((const uint16_t *)(row + (c >> 1)), pol);
    const float s = e8m0(ld_u8_l2(row + 64 + (c >> 5), pol));
    dst[0] = __floats2bfloat162_rn(kFp4[b2 & 0xfu] * s, kFp4[(b2 >> 4) & 0xfu] * s);
    dst[1] = __floats2bfloat162_rn(kFp4[(b2 >> 8) & 0xfu] * s, kFp4[(b2 >> 12) & 0xfu] * s);
}

}  // namespace
