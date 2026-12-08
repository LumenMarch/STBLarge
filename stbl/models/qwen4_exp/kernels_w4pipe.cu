// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the draft head's routed experts, W4A16, with the weight rows streamed into shared
// memory (STBL_QW_W4A16_PIPE, default off; kq_nvfp4.h stbl_qw_w4a16_pipe). The arithmetic and the order are kernels_w4a16.cu
// kq_w4a16_gemv's, the same outputs bit for bit: the same grid (8 warps a block, a warp 8 output rows on N, its columns on M), each code
// pair decoded to BF16 by the same instructions, the BF16 MMA chain over K in blocks of 16 from 0, times weight_scale_2. Only the
// reads differ: a warp copies its 8 rows' code bytes (64 a row a stage: 128 K) and scale bytes (8 a row a stage) of NS stages ahead
// with asynchronous copies (kq_stream.cuh) into its own ring and reads its fragments from shared memory. Before pdl_wait() only L2
// prefetches (a slot may have been filled by an earlier copy on the stream). A compile unit (sm_121a: the e2m1 conversion).
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_stream.cuh"
#include "models/qwen4_exp/nvfp4_quant.cuh"

#include <algorithm>

__device__ int kq_w4pipe_hw = KQ_E2M1_HW;

namespace {

constexpr int kWpCols = 8;
constexpr int kWpK = 128;                   // K a stage
constexpr int kWpRow = kWpK / 2 + 16;       // a row's code bytes a stage in shared memory (+16: the 8 rows' words on distinct banks)
constexpr int kWpStage = 8 * kWpRow + 8 * 8;  // codes [8][kWpRow], scale bytes [8][8]

struct WpCols {
    const uint8_t *slot[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kWpCols];
    float *y[kMxBatch][kWpCols];
    int roll;  // STBL_QW_L2_ROLL bit kQwRollW4: the stages a warp prefetches ahead into L2 (0: none)
};

// kernels_w4a16.cu kq_bf16x2, kq_fp4_pair, kq_mma_bf16: the same text
__device__ __forceinline__ uint32_t wp_bf16x2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }
__device__ __forceinline__ uint32_t wp_fp4_pair(uint32_t packed, uint32_t scale) {
    uint32_t r = 0;
#if KQ_E2M1_HW
    asm("{\n\t.reg .b8 q;\n\t.reg .b16 sf, h0, h1;\n\t.reg .b32 halves, values, factors, sf_pair;\n\t.reg .f32 f0, f1;\n\t"
        "cvt.u8.u32 q, %1;\n\tshl.b32 sf_pair, %2, 8;\n\tor.b32 sf_pair, %2, sf_pair;\n\tcvt.u16.u32 sf, sf_pair;\n\t"
        "cvt.rn.f16x2.e2m1x2 halves, q;\n\tmov.b32 {h0, h1}, halves;\n\t"
        "cvt.f32.f16 f0, h0;\n\tcvt.f32.f16 f1, h1;\n\tcvt.rn.bf16x2.f32 values, f1, f0;\n\t"
        "cvt.rn.f16x2.e4m3x2 halves, sf;\n\tmov.b32 {h0, h1}, halves;\n\t"
        "cvt.f32.f16 f0, h0;\n\tcvt.f32.f16 f1, h1;\n\tcvt.rn.bf16x2.f32 factors, f1, f0;\n\t"
        "mul.bf16x2 %0, values, factors;\n\t}"
        : "=r"(r)
        : "r"(packed), "r"(scale));
#endif
    return r;
}
__device__ __forceinline__ void wp_mma_bf16(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
}

template <bool kFc2, int NS>
__global__ void __launch_bounds__(256) kq_w4a16p(WpCols b) {
    constexpr int K = kFc2 ? 640 : 2560, ROWS = kFc2 ? 2560 : 1280, KB = K / 2, SB = K / 16, NST = K / kWpK;
    extern __shared__ __align__(16) uint8_t wp_sm[];
    const int e = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    const uint8_t *slot = b.slot[e];
    const uint8_t *wc = slot + (kFc2 ? kQwSlotFc2 : kQwSlotGate) + (size_t)n0 * KB, *ws = slot + (kFc2 ? kQwSlotDownS : kQwSlotGateS) + (size_t)n0 * SB;
    if (n0 < ROWS && lane < 16) pdl_prefetch(lane < 8 ? wc + (size_t)lane * KB : ws + (size_t)(lane - 8) * SB);
    pdl_wait();
    if (n0 >= ROWS) return;
    uint8_t *sm = wp_sm + warp * NS * kWpStage;
    auto issue = [&](int s) {
        uint8_t *st = sm + s % NS * kWpStage;
        ks_rows(st, kWpRow, wc + s * (kWpK / 2), KB, 8, kWpK / 2, lane);
        if (lane < 8) ks_cp8(st + 8 * kWpRow + lane * 8, ws + (size_t)lane * SB + s * (kWpK / 16));
    };
    auto ahead = [&](int s) {  // b.roll > 0: stage s's bytes into L2 (each stage from NS - 1 on, b.roll stages before its copy)
        if (s < NST) ks_pf_rows(wc + s * (kWpK / 2), KB, 8, kWpK / 2, lane), ks_pf_rows(ws + s * (kWpK / 16), SB, 8, kWpK / 16, lane);
    };
#pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < NST) issue(s);
        ks_commit();
    }
    for (int s = NS - 1; s < NS - 1 + b.roll; s++) ahead(s);
    const int nc = b.n[e];
    const float alpha = ((const float *)(slot + kQwSlotScalars))[kFc2 ? 3 : 1];
    const bool live = g < nc;
    const float *x = b.x[e][live ? g : 0];
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < NST; s++) {
        if (s + NS - 1 < NST) issue(s + NS - 1);
        if (b.roll) ahead(s + NS - 1 + b.roll);
        ks_commit();
        ks_wait<NS - 1>();
        __syncwarp();
        const uint8_t *wr = sm + s % NS * kWpStage + g * kWpRow, *sr = sm + s % NS * kWpStage + 8 * kWpRow + g * 8;
#pragma unroll
        for (int kk = 0; kk < kWpK / 16; kk++) {  // kq_w4a16_gemv's k0 = s kWpK + 16 kk: wrow[k0 / 2 + t] = wr[8 kk + t], srow[k0 / 16] = sr[kk]
            const int k0 = s * kWpK + kk * 16;
            const uint32_t a0 = live ? wp_bf16x2(x[k0 + 2 * t], x[k0 + 2 * t + 1]) : 0u;
            const uint32_t a2 = live ? wp_bf16x2(x[k0 + 8 + 2 * t], x[k0 + 9 + 2 * t]) : 0u;
            const uint32_t sc = sr[kk];
            wp_mma_bf16(c, a0, a2, wp_fp4_pair(wr[kk * 8 + t], sc), wp_fp4_pair(wr[kk * 8 + 4 + t], sc));
        }
        __syncwarp();  // the stage is read by every lane before a later issue refills it
    }
    if (!live) return;
    float *y = b.y[e][g] + n0 + 2 * t;
    y[0] = kFc2 ? bf16r(__fmul_rn(alpha, c[0])) : __fmul_rn(alpha, c[0]);
    y[1] = kFc2 ? bf16r(__fmul_rn(alpha, c[1])) : __fmul_rn(alpha, c[1]);
}

int w4pipe_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_w4pipe_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

template <bool kFc2, int NS>
void wp_launch(dim3 grid, WpCols &b, cudaStream_t st) {
    static const long res = [] {  // CTAs resident at once (SMs x occupancy)
        int occ = 0, dev = 0, sms = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kq_w4a16p<kFc2, NS>, 256, 8 * NS * kWpStage) != cudaSuccess ||
            cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return (void)cudaGetLastError(), 1L;
        return (long)occ * sms;
    }();
    b.roll = kq_l2_roll & kQwRollW4 ? ks_roll_d(8 * (kWpK / 2 + kWpK / 16), 8 * std::min((long)grid.x * grid.y, res)) : 0;
    launch(kq_w4a16p<kFc2, NS>, grid, 256, 8 * NS * kWpStage, st, b);
}

}  // namespace

extern "C" int stbl_qw_w4a16_pipe(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int ns,
                                  cudaStream_t st) {
    const bool fc2 = rows == 2560 && k == 640;
    if ((!fc2 && !(rows == 1280 && k == 2560)) || nm < 1 || nm > kMxBatch || w4pipe_hw() != 1) return 0;
    WpCols b;
    for (int j = 0; j < nm; j++) {
        b.slot[j] = (const uint8_t *)w[j] - (fc2 ? kQwSlotFc2 : 0);
        if (((uintptr_t)b.slot[j] & 15) || nc[j] < 1 || nc[j] > kWpCols) return 0;
        b.n[j] = nc[j];
        for (int c = 0; c < kWpCols; c++) b.x[j][c] = c < nc[j] ? x[j * kWpCols + c] : nullptr, b.y[j][c] = c < nc[j] ? y[j * kWpCols + c] : nullptr;
    }
    const dim3 grid(GRID(rows, 64), nm);
    ns = ns >= 2 && ns <= 4 ? ns : 4;
    if (fc2) ns == 2 ? wp_launch<true, 2>(grid, b, st) : ns == 3 ? wp_launch<true, 3>(grid, b, st) : wp_launch<true, 4>(grid, b, st);
    else ns == 2 ? wp_launch<false, 2>(grid, b, st) : ns == 3 ? wp_launch<false, 3>(grid, b, st) : wp_launch<false, 4>(grid, b, st);
    return 1;
}
