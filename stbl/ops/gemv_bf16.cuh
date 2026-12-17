// ops/gemv_bf16.cuh: what other compile units use of ops/gemv_bf16.cu (S10): the BF16 GEMV body (ops/gemv_n.cu's
// stbl_gemv_multi).
#pragma once
#include "ops/common.cuh"

namespace {

// group_rows > 0: row r reads x + (r / group_rows) * k (the block-diagonal wo_a einsum).
__device__ __forceinline__ void gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                                          int group_rows, int bx, int l2_on = 1) {
    pdl_wait();
    const int r = bx * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const uint64_t pol = l2_pol_mat(l2_on, (size_t)rows * k * 2);
    const uint16_t *wr = (const uint16_t *)(w + (size_t)r * k);
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) {
        __nv_bfloat16 b;
        const uint16_t u = ld_u16_l2(wr + i, pol);
        memcpy(&b, &u, 2);
        acc += x[i] * __bfloat162float(b);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}

}  // namespace
