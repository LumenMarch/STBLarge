// ops/argmax.cuh: what other compile units use of ops/argmax.cu (S10): the argmax merges (ops/head_screen.cu,
// ops/draft_screen.cu).
#pragma once
#include "ops/common.cuh"

namespace {

// argmax over row + bias, the lowest index among equal maxima: each block reduces a strided share into
// (pv, pi)[block], then k_argmax_final reduces the blocks into *out.
__device__ inline void amax_merge(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
}

// As k_argmax_add / k_argmax_final, also keeping the second-largest value (the largest over the other entries, so
// equal to the top one when tied): pv2[block] and vals[0..1] = top, second.
__device__ inline void amax2_merge(float &v, int &i, float &v2, float b, int bi, float b2) {
    if (b > v || (b == v && bi < i)) v2 = fmaxf(v, b2), v = b, i = bi;
    else v2 = fmaxf(v2, b);
}

}  // namespace
