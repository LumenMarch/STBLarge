// ops/gemv_n.cuh: what other compile units use of ops/gemv_n.cu (S10): the several-column FP8 GEMV body
// (models/deepseek_v41/kernels_fused.cu's hc ride).
#pragma once
#include "ops/common.cuh"

namespace {

// k_gemv_fp8_n in the grouping of k_gemv_mxfp4_cv<2, 1>: the warp's two half-warps take rows rb and rb + 1, lane i of a
// half block i of each 16-block chunk (its 32 bytes by two 16-byte loads), weights and inputs loaded a chunk ahead into
// registers. Both rows read the same staged inputs, and the block's 8 warps share each chunk over 16 rows; the block
// sums go through shared memory and lane h NC + c adds those of row rb + h, column c in block order. Products, trees and
// additions are those of k_gemv_fp8_n. Its shared memory comes from the kernel (CvSmem; STBL_HC_RIDE shares it).
template <int NC>
struct CvSmem {
    float ps[8][NC][33];
    __align__(16) float xs[NC * 16 * 36];
};
template <int NC>
__device__ __forceinline__ void gemv_fp8_cv(CvSmem<NC> &sm, float *y, const uint8_t *w, const uint8_t *scale, const float *x,
                                            int rows, int k, int round_out, int bx, int l2_on = 1) {
    constexpr int NB = 16, XQ = (NC * NB * 8 + 255) / 256;
    const uint64_t pol = l2_pol_mat(l2_on, (size_t)rows * k);
    auto &ps = sm.ps;
    auto &xs = sm.xs;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, h = lane / NB, li = lane % NB;
    const int rb = (bx * 8 + warp) * 2, nblk = k / 32, rr = min(rb + h, rows - 1);
    const uint8_t *wr = w + (size_t)rr * k + 32 * li, *sr = scale + (size_t)(rr / 32) * nblk + li;
    uint4 nx[2] = {};
    uint8_t ns = 0;
    auto load = [&](int kb0) {
        if (li < nblk - kb0) {
            const uint4 *q = (const uint4 *)(wr + (size_t)kb0 * 32);
            nx[0] = ld_u4_l2(q, pol), nx[1] = ld_u4_l2(q + 1, pol), ns = ld_u8_l2(sr + kb0, pol);
        }
    };
    float4 xn[XQ];
    auto xload = [&](int kb0) {
        const int nb = min(NB, nblk - kb0);
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) xn[t] = *(const float4 *)(x + (size_t)c * k + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
        }
    };
    float acc = 0.f;  // lane h NC + c < 2 NC: row rb + h, column c
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    xload(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += NB) {
        const int nb = min(NB, nblk - kb0);
        const uint32_t wv[8] = {nx[0].x, nx[0].y, nx[0].z, nx[0].w, nx[1].x, nx[1].y, nx[1].z, nx[1].w};
        const float s = e8m0(ns);
        if (kb0 + NB < nblk) load(kb0 + NB);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) *(float4 *)&xs[(c * NB + j / 8) * 36 + j % 8 * 4] = xn[t];
        }
        if (kb0 + NB < nblk) xload(kb0 + NB);
        __syncthreads();
        if (li < nb) {
            float wf[32];
#pragma unroll
            for (int q = 0; q < 8; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) wf[q * 4 + b] = e4m3_value((wv[q] >> (8 * b)) & 0xff);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xb = &xs[(c * NB + li) * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                ps[warp][c][lane] = p[0] * s;
            }
        }
        __syncwarp();
        if (lane < 2 * NC) {
            const float *q = &ps[warp][lane % NC][lane / NC * NB];
#pragma unroll 8
            for (int bb = 0; bb < nb; bb++) acc = __fadd_rn(acc, q[bb]);
        }
    }
    const int r = rb + lane / NC;
    if (lane < 2 * NC && r < rows) y[(size_t)(lane % NC) * rows + r] = round_out ? bf16r(acc) : acc;
}

}  // namespace
