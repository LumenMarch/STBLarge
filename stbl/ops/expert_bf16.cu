// The routed experts' BF16 products, several experts of one shape per launch, each with its own columns (positions routed
// to it): Hy4-flash's experts (BF16 gate_up [2 inter][xw] and down [xw][inter], read where they lie in a cache slot). A
// compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

constexpr int kBfCols = 8;  // columns per matrix (a position's routed pairs of one expert: at most kMaxPos)

// Matrix blockIdx.y: n[] columns, column c reads x[.][c] (k floats) and writes y[.][c] (rows floats).
struct Bf16Cols {
    const __nv_bfloat16 *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kBfCols];
    float *y[kMxBatch][kBfCols];
};

// k_gemv_wv<NC, __nv_bfloat16> (ops/gemv_n.cu) with each matrix's columns given by pointer and their count known only at run
// time: a warp takes 4 rows, thread j of a row's 8 does the sums of lanes 4j .. 4j + 3 of the one-column kernel (k_gemv_bf16:
// lane l adds x[i] * w[i] for i = l, l + 32, ... by FMA, then the warp's xor-butterfly), weights by 16-byte loads kWvT blocks
// ahead through shared memory, the butterfly by shuffles across the 8 threads (xor 16, 8, 4) and inside the thread (xor 2,
// 1). Every product and addition of a column is the one of stbl_gemv_bf16 on that column alone, whatever the other columns
// (test_hy4_ops.py checks it bit for bit). Needs rows % 4 == 0, k % 512 == 0, 16-byte aligned w and x.
constexpr int kBfT = 16;  // blocks of 32 values a warp loads at a time (gemv_n.cu kWvT)

__global__ void __launch_bounds__(256, 2) k_gemv_bf16_cols(Bf16Cols b, int rows, int k, int round_out) {
    constexpr int WT = 2, T = kBfT, P = T * WT + 4, NL = T * 32 * WT / 512;
    extern __shared__ __align__(16) uint32_t bc_sm[];
    const int e = blockIdx.y, ncol = b.n[e];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const uint8_t *w0 = (const uint8_t *)(b.w[e] + (size_t)rw * k);
    uint32_t *sw = bc_sm + threadIdx.x / 32 * 4 * 8 * P;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint4 nx[4][NL];
    auto load = [&](int t0) {
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++)
                nx[q][i] = __ldcs((const uint4 *)(w0 + ((size_t)q * k + t0 * 32) * WT) + lane + 32 * i);
    };
    float acc[kBfCols][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    for (int t0 = 0; t0 < k / 32; t0 += T) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++) {
                const int bk = (lane + 32 * i) / (2 * WT), j0 = 4 * (lane % (2 * WT)) / WT;
                uint32_t *d = sw + (q * 8 + j0) * P + bk * WT;
                *(uint2 *)d = make_uint2(nx[q][i].x, nx[q][i].y), *(uint2 *)(d + P) = make_uint2(nx[q][i].z, nx[q][i].w);
            }
        __syncwarp();
        if (t0 + T < k / 32) load(t0 + T);
#pragma unroll 2
        for (int u = 0; u < T; u += 2) {  // 16 bytes of the thread's column: 2 blocks
            const uint4 wq = *(const uint4 *)(col + u * WT);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int ee = 0; ee < 2; ee++) {
                float wf[4];
                wf[0] = __uint_as_float(wv[2 * ee] << 16), wf[1] = __uint_as_float(wv[2 * ee] & 0xffff0000u);
                wf[2] = __uint_as_float(wv[2 * ee + 1] << 16), wf[3] = __uint_as_float(wv[2 * ee + 1] & 0xffff0000u);
#pragma unroll
                for (int c = 0; c < kBfCols; c++) {
                    if (c >= ncol) break;
                    const float4 xv = *(const float4 *)(b.x[e][c] + 4 * j + (size_t)(t0 + u + ee) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kBfCols; c++) {
        if (c >= ncol) break;  // ncol is the block's: every thread of a row leaves together
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            v[q] = acc[c][q];
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 4);  // lane xor 16
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 2);  // xor 8
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) b.y[e][c][r] = round_out ? bf16r(a) : a;
    }
}

}  // namespace

extern "C" {

// n <= kMxBatch BF16 matrices w[j] (rows x k), matrix j with nc[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]; each column
// bit for bit stbl_gemv_bf16(y, w, x, rows, k, round_out, 0). Returns 0 (nothing queued) for shapes it does not cover.
int stbl_gemv_bf16_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                        int round_out, cudaStream_t st) {
    if (n < 1 || n > kMxBatch || rows % 4 || k % (32 * kBfT)) return 0;
    Bf16Cols b = {};
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kBfCols || ((uintptr_t)w[j] & 15)) return 0;
        b.w[j] = (const __nv_bfloat16 *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
    }
    const int threads = rows >= 4096 ? 256 : 64, smem = threads / 32 * 4 * 8 * (kBfT * 2 + 4) * 4;
    launch(k_gemv_bf16_cols, dim3(GRID(rows, threads / 8), n), threads, smem, st, b, rows, k, round_out);
    return 1;
}

}  // extern "C"
