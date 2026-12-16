// ops/head_mma.cuh: an output head's BF16 rows times BF16 columns as torch's BF16 F.linear takes one position (s3h: a chain of
// tensor-core MMAs along k, each adding 16 products to the running sum), for the units that compute it (models/inkling2/
// kernels_proj.cu's stbl_ik_head_mma, ops/head_bf16.cu's head of order 1). Include after ops/common.cuh.
#pragma once

namespace {

// One mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 onto c.
__device__ __forceinline__ void hm_mma(float *c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned hm_pk(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// A warp's 16 rows of the chain: rows row_of(0 .. 15) of w (k BF16 values each, k / 8 uint4; -1: a row of zeros) times x's
// columns 0 .. n - 1 (BF16 values in fp32, xs apart; columns n .. 7 zero) into the m16n8k16 accumulator fragment c, fp32
// from 0: one MMA per 16 values of k, k ascending (rev 1: descending). The rows are staged 64 values at a time through stage
// (16 rows kHmStride words apart: the fragment reads hit 32 banks), the next 64 loaded ahead into registers.
constexpr int kHmWarps = 4, kHmTile = 64, kHmStride = 36;

template <class RowOf>
__device__ __forceinline__ void hm_chain(float c[4], const uint4 *w, RowOf row_of, const float *x, size_t xs, int k, int n, int rev,
                                         uint32_t *stage) {
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int words = k / 8, tiles = (k + kHmTile - 1) / kHmTile;
    int rq[4];
#pragma unroll
    for (int i = 0; i < 4; i++) rq[i] = row_of((lane + 32 * i) / 8);
    uint4 next[4] = {};
    auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int cc = tile * 8 + (lane + 32 * i) % 8;
            const uint4 zero = {};
            next[i] = rq[i] >= 0 && cc < words ? __ldcs(w + (size_t)rq[i] * words + cc) : zero;
        }
    };
    c[0] = c[1] = c[2] = c[3] = 0.f;
    load(rev ? tiles - 1 : 0);
    for (int it = 0; it < tiles; it++) {
        const int tile = rev ? tiles - 1 - it : it;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int q = lane + 32 * i;
            *(uint4 *)(stage + (q / 8) * kHmStride + (q % 8) * 4) = next[i];
        }
        if (it + 1 < tiles) load(rev ? tile - 1 : tile + 1);
        __syncwarp();
        const int steps = (k - tile * kHmTile) / 16 < 4 ? (k - tile * kHmTile) / 16 : 4;
        for (int si = 0; si < steps; si++) {
            const int s = rev ? steps - 1 - si : si, k0 = tile * kHmTile + 16 * s;
            const float *xg = x + (size_t)g * xs + k0 + 2 * t;
            const unsigned b0 = g < n ? hm_pk(xg[0], xg[1]) : 0u, b1 = g < n ? hm_pk(xg[8], xg[9]) : 0u;
            hm_mma(c, stage[g * kHmStride + 8 * s + t], stage[(g + 8) * kHmStride + 8 * s + t], stage[g * kHmStride + 8 * s + 4 + t],
                   stage[(g + 8) * kHmStride + 8 * s + 4 + t], b0, b1);
        }
    }
}

}  // namespace
