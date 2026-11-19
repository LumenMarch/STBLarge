// ops/topk.cuh: what other compile units use of ops/topk.cu (S10): the float sort key
// (models/deepseek_v41/kernels_prefill.cu).
#pragma once
#include "ops/common.cuh"

namespace {

// Unsigned key in the order of the float (-0 and +0 equal).
__device__ inline unsigned fkey(float f) {
    const unsigned u = f == 0.f ? 0u : __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

}  // namespace
