// Qwen4Exp (qwen3.8-flash-next) official BF16 checkpoint: the routed experts' BF16 products (kq_bf16.h stbl_qw_expert_bf16_gemv).
// gate_up [1280][2560] goes to the core's stbl_gemv_bf16_cols (ops/expert_bf16.cu); down [2560][640] (k % 512 == 128, which that
// kernel does not take) to this unit's kernel, the same arithmetic per column: thread j of a row's 8 keeps the FMA chains of
// lanes 4j .. 4j + 3 of the one-column kernel (ops/gemv_bf16.cu: lane l adds x[i] * w[i] for i = l, l + 32, ... in order) over
// all k / 32 blocks of 32 values, the tail's 4 blocks after the others, then the same shuffles (xor 16, 8, 4 across the 8
// threads, xor 2 and 1 inside the thread) and the same last additions as stbl_gemv_bf16_cols. A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_bf16.h"

namespace {

constexpr int kQbCols = 8;  // columns per matrix (a position's routed pairs of one expert: at most kMaxPos)

struct QbCols {
    const uint16_t *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kQbCols];
    float *y[kMxBatch][kQbCols];
};

// Matrix blockIdx.y, a warp 4 rows (row g = lane / 8, thread j = lane % 8), 128 threads. Thread j's 4 values of block t of its row
// are 8 bytes at w + row * k + 32 t + 4 j, read 4 blocks at a time, the next 4 ahead. Needs rows % 4 == 0, k % 128 == 0, w 8-byte
// and x 16-byte aligned.
__global__ void __launch_bounds__(128) kq_bf16_cols_tail(QbCols b, int rows, int k, int round_out) {
    const int e = blockIdx.y, ncol = b.n[e];
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int r = min(rb, rows - 4) + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const uint2 *wr = reinterpret_cast<const uint2 *>(b.w[e] + (size_t)r * k) + j;  // block t: wr[8 t]
    const int nq = k / 128;                                                         // groups of 4 blocks
    uint2 cur[4];
#pragma unroll
    for (int u = 0; u < 4; u++) cur[u] = __ldcs(wr + 8 * u);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    float acc[kQbCols][4] = {};
    for (int q = 0; q < nq; q++) {
        const uint2 wq[4] = {cur[0], cur[1], cur[2], cur[3]};
        if (q + 1 < nq) {
#pragma unroll
            for (int u = 0; u < 4; u++) cur[u] = __ldcs(wr + 8 * (4 * (q + 1) + u));
        }
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int t = 4 * q + u;
            float wf[4];
            wf[0] = __uint_as_float(wq[u].x << 16), wf[1] = __uint_as_float(wq[u].x & 0xffff0000u);
            wf[2] = __uint_as_float(wq[u].y << 16), wf[3] = __uint_as_float(wq[u].y & 0xffff0000u);
#pragma unroll
            for (int c = 0; c < kQbCols; c++) {
                if (c >= ncol) break;
                const float4 xv = *reinterpret_cast<const float4 *>(b.x[e][c] + (size_t)t * 32 + 4 * j);
                acc[c][0] = __fmaf_rn(xv.x, wf[0], acc[c][0]);
                acc[c][1] = __fmaf_rn(xv.y, wf[1], acc[c][1]);
                acc[c][2] = __fmaf_rn(xv.z, wf[2], acc[c][2]);
                acc[c][3] = __fmaf_rn(xv.w, wf[3], acc[c][3]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kQbCols; c++) {
        if (c >= ncol) break;  // ncol is the block's: every thread of a row leaves together
        float v[4];
#pragma unroll
        for (int m = 0; m < 4; m++) {
            v[m] = acc[c][m];
            v[m] = __fadd_rn(v[m], __shfl_xor_sync(0xffffffffu, v[m], 4));  // lane xor 16
            v[m] = __fadd_rn(v[m], __shfl_xor_sync(0xffffffffu, v[m], 2));  // xor 8
            v[m] = __fadd_rn(v[m], __shfl_xor_sync(0xffffffffu, v[m], 1));  // xor 4
        }
        const float a = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));  // xor 2, then xor 1
        if (j == 0 && rb < rows) b.y[e][c][r] = round_out ? bf16r(a) : a;
    }
}

}  // namespace

extern "C" {

int stbl_qw_expert_bf16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                             int round_out, cudaStream_t st) {
    if (k % 512 == 0) return stbl_gemv_bf16_cols(w, nc, x, y, n, rows, k, round_out, st);
    if (n < 1 || n > kMxBatch || rows < 4 || rows % 4 || k < 512 || k % 512 != 128) return 0;
    QbCols b = {};
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kQbCols || ((uintptr_t)w[j] & 7)) return 0;
        b.w[j] = (const uint16_t *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
    }
    launch(kq_bf16_cols_tail, dim3(GRID(rows, 16), n), 128, 0, st, b, rows, k, round_out);
    return 1;
}

}  // extern "C"
