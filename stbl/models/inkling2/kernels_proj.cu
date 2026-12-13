// Inkling 2: the dense projections (y [n][rows] = x [n][k] W^T) with each output summed in the order of a summation tree
// (W, tile, comb) (tree_dot.cuh): any tree, a thread an output; and the (16, k, 1) tree for BF16 rows with the staged 16-byte
// reads of the shared GEMV (whose order is (32, k, 1)). x holds the values the products take (exact in fp32 for BF16 x BF16 values, so fma
// and multiply-then-add agree). A compile unit; the entry points are declared in models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "models/inkling2/tree_dot.cuh"
#include "ops/common.cuh"
#include "ops/head_mma.cuh"

#include <stdexcept>
#include <string>

namespace {

__global__ void ik_proj_tree(float *y, const void *w, int wbf16, const float *x, int rows, int k, int n, int W, int tile, int comb,
                             int round_out) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * rows) return;
    const int c = (int)(i / rows), r = (int)(i % rows);
    const float *xc = x + (size_t)c * k;
    const float a = ik_tree_dot(
        [&](int j, float &xv, float &wv) {
            xv = xc[j];
            wv = wbf16 ? __uint_as_float((uint32_t)((const uint16_t *)w)[(size_t)r * k + j] << 16) : ((const float *)w)[(size_t)r * k + j];
        },
        k, W, tile, comb);
    y[i] = round_out ? bf16r(a) : a;
}

// The (16, k, 1) order for BF16 rows, half a warp a row (8 rows a block of 128): lane l adds w[j] x[j] for j = l, l + 16, ... by
// fma from 0; the 16 sums then by xor halving 8, 4, 2, 1 as lane 0 sees them. The row's 16-byte words go through shared memory
// 512 values at a time, the next 512 loaded ahead into registers. Up to kP16Cols columns a launch.
constexpr int kP16Cols = 8;

__global__ void __launch_bounds__(128) ik_proj16(float *y, const uint4 *w, const float *x, int rows, int k, int n, int round_out) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const int h = threadIdx.x / 16, l = threadIdx.x & 15, r = blockIdx.x * 8 + h, words = k / 8;
    const bool live = r < rows;  // every lane stays for the warp's syncs and shuffles
    uint4 *stage = (uint4 *)ik_sm + h * 64;
    const uint4 *src = w + (size_t)(live ? r : 0) * words;
    float acc[kP16Cols] = {};
    uint4 next[4] = {};
    auto load = [&](int w0) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (live && w0 + l + 16 * t < words) next[t] = __ldcs(src + w0 + l + 16 * t);
    };
    load(0);
    for (int w0 = 0; w0 < words; w0 += 64) {
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (w0 + l + 16 * t < words) stage[l + 16 * t] = next[t];
        if (w0 + 64 < words) load(w0 + 64);
        __syncwarp();
        const uint16_t *sb = (const uint16_t *)stage;
        const int base = w0 * 8, cnt = k - base < 512 ? k - base : 512;
#pragma unroll 8
        for (int i = l; i < cnt; i += 16) {
            const float wv = __uint_as_float((uint32_t)sb[i] << 16);
#pragma unroll
            for (int c = 0; c < kP16Cols; c++)
                if (c < n) acc[c] = __fmaf_rn(x[(size_t)c * k + base + i], wv, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < kP16Cols; c++) {
        if (c >= n) break;
        float a = acc[c];
        for (int off = 8; off > 0; off /= 2) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, off));
        if (live && l == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// The output head as torch's BF16 F.linear takes one position (ops/head_mma.cuh): a warp 16 rows, x's column j (BF16 values) in
// B's column j, columns past n zero.
__global__ void __launch_bounds__(128) ik_head_mma(float *y, const uint4 *w, const float *x, int rows, int k, int n, int round_out, int rev) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const int wp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int r0 = (blockIdx.x * kHmWarps + wp) * 16;
    if (r0 >= rows) return;  // the whole warp: it shares only its own stage
    float c[4];
    hm_chain(c, w, [&](int rr) { return r0 + rr < rows ? r0 + rr : -1; }, x, (size_t)k, k, n, rev, (uint32_t *)ik_sm + wp * 16 * kHmStride);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = r0 + g + 8 * (i >> 1), col = 2 * t + (i & 1);
        if (r < rows && col < n) y[(size_t)col * rows + r] = round_out ? bf16r(c[i]) : c[i];
    }
}

// A test of the hardware behind the head's chain: one warp, one m16n8k16 MMA (BF16 in, FP32 accumulator), the fragments as
// ops/head_mma.cuh lays them out: A [16][16] and B [16][8] (k x n) BF16 bits, C and D [16][8] fp32, all row-major.
__global__ void __launch_bounds__(32) ik_mma1(float *d, const uint16_t *a, const uint16_t *b, const float *cc) {
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    auto A = [&](int r, int k) { return (unsigned)a[r * 16 + k]; };
    auto B = [&](int k, int n) { return (unsigned)b[k * 8 + n]; };
    const unsigned a0 = A(g, 2 * t) | A(g, 2 * t + 1) << 16, a1 = A(g + 8, 2 * t) | A(g + 8, 2 * t + 1) << 16;
    const unsigned a2 = A(g, 2 * t + 8) | A(g, 2 * t + 9) << 16, a3 = A(g + 8, 2 * t + 8) | A(g + 8, 2 * t + 9) << 16;
    const unsigned b0 = B(2 * t, g) | B(2 * t + 1, g) << 16, b1 = B(2 * t + 8, g) | B(2 * t + 9, g) << 16;
    float c[4] = {cc[g * 8 + 2 * t], cc[g * 8 + 2 * t + 1], cc[(g + 8) * 8 + 2 * t], cc[(g + 8) * 8 + 2 * t + 1]};
    hm_mma(c, a0, a1, a2, a3, b0, b1);
    d[g * 8 + 2 * t] = c[0], d[g * 8 + 2 * t + 1] = c[1], d[(g + 8) * 8 + 2 * t] = c[2], d[(g + 8) * 8 + 2 * t + 1] = c[3];
}

}  // namespace

extern "C" {

// ik_mma1 on device copies of a, b, c (host pointers), d back to the host; for the probes only.
void stbl_ik_mma1(float *d, const uint16_t *a, const uint16_t *b, const float *c, cudaStream_t st) {
    uint16_t *da = nullptr, *db = nullptr;
    float *dc = nullptr, *dd = nullptr;
    if (cudaMalloc(&da, 512) || cudaMalloc(&db, 256) || cudaMalloc(&dc, 512) || cudaMalloc(&dd, 512)) {
        cudaFree(da), cudaFree(db), cudaFree(dc), cudaFree(dd);
        throw std::runtime_error("stbl_ik_mma1: cudaMalloc");
    }
    cudaMemcpy(da, a, 512, cudaMemcpyHostToDevice), cudaMemcpy(db, b, 256, cudaMemcpyHostToDevice), cudaMemcpy(dc, c, 512, cudaMemcpyHostToDevice);
    launch(ik_mma1, 1, 32, 0, st, dd, da, db, dc);
    const cudaError_t e = cudaMemcpy(d, dd, 512, cudaMemcpyDeviceToHost);
    cudaFree(da), cudaFree(db), cudaFree(dc), cudaFree(dd);
    if (e != cudaSuccess) throw std::runtime_error("stbl_ik_mma1: the kernel");
}

void stbl_ik_head_mma(float *y, const void *w, const float *x, int rows, int k, int n, int round_out, int rev, cudaStream_t st) {
    if (n <= 0) return;
    if (rows <= 0 || k <= 0 || k % 16 || n > 8 || ((uintptr_t)w & 15))
        throw std::runtime_error("stbl_ik_head_mma: " + std::to_string(rows) + " x " + std::to_string(k) + ", " + std::to_string(n) +
                                 " columns (k a multiple of 16, at most 8 columns, rows 16-byte aligned)");
    launch(ik_head_mma, (unsigned)GRID(rows, 16 * kHmWarps), 32 * kHmWarps, kHmWarps * 16 * kHmStride * 4, st, y, (const uint4 *)w, x, rows, k, n,
           round_out, rev);
}

void stbl_ik_proj_tree(float *y, const void *w, int wbf16, const float *x, int rows, int k, int n, int W, int tile, int comb, int round_out,
                       cudaStream_t st) {
    if (n <= 0) return;
    if (rows <= 0 || k <= 0 || W < 1 || W > 32 || tile < 1 || comb < 0 || comb > 1 || (comb == 1 && (W & (W - 1))))
        throw std::runtime_error("stbl_ik_proj_tree: " + std::to_string(rows) + " x " + std::to_string(k) + " tree " + std::to_string(W) + " / " +
                                 std::to_string(tile) + " / " + std::to_string(comb));
    launch(ik_proj_tree, (unsigned)GRID((size_t)n * rows, 256), 256, 0, st, y, w, wbf16, x, rows, k, n, W, tile, comb, round_out);
}

void stbl_ik_proj16(float *y, const void *w, const float *x, int rows, int k, int n, int round_out, cudaStream_t st) {
    if (n <= 0) return;
    if (rows <= 0 || k <= 0 || k % 8 || ((uintptr_t)w & 15))
        throw std::runtime_error("stbl_ik_proj16: " + std::to_string(rows) + " x " + std::to_string(k) + " (k a multiple of 8, rows 16-byte aligned)");
    for (int c0 = 0; c0 < n; c0 += kP16Cols)
        launch(ik_proj16, (unsigned)GRID(rows, 8), 128, 8 * 64 * sizeof(uint4), st, y + (size_t)c0 * rows, (const uint4 *)w, x + (size_t)c0 * k, rows, k,
               n - c0 < kP16Cols ? n - c0 : kP16Cols, round_out);
}

}  // extern "C"
