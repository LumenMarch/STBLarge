// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the draft head's routed experts, W4A16 (kq_nvfp4.h stbl_qw_w4a16_gemv). The draft
// head only proposes tokens (the main model checks every one), so these need the reference's values to a relative error, not bit
// for bit. The input stays BF16; each code pair decoded to BF16 as b12x's nvfp4_pair_to_bf16x2_sm120 does (intrinsics.py:2944-2970:
// cvt.rn.bf16x2.e2m1x2, the E4M3 scale byte twice through cvt.rn.bf16x2.e4m3x2, mul.bf16x2: every product exact in BF16); BF16
// mma.sync m16n8k16, fp32 accumulation over the whole K in order, times weight_scale_2 (the slot's companion scalars {0, FC1's,
// 0, FC2's}: experts_nvfp4.cu); FC1 fp32 unrounded (gate, then up), FC2 bf16(ws2 * acc). Same shape and slot layout as
// stbl_qw_nvfp4_gemv. The e2m1 to f16x2 conversion needs sm_120a / sm_121a (or the sm_12xf family): a build without it
// refuses at the entry. A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/nvfp4_quant.cuh"

__device__ int kq_w4a16_hw = KQ_E2M1_HW;

namespace {

constexpr int kQwCols = 8;

struct QwWCols {
    const uint8_t *slot[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kQwCols];
    float *y[kMxBatch][kQwCols];
};

__device__ __forceinline__ uint32_t kq_bf16x2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// nvfp4_pair_to_bf16x2_sm120's PTX: the low byte of packed two E2M1 (the lower k in the low nibble), times the scale byte.
// cvt.rn.bf16x2.{e2m1x2, e4m3x2} are PTX ISA 9.2 (CUDA 13.2); for CUDA 13.0's ptxas each pair goes -> f16x2 -> f32 -> bf16x2, each
// step exact (E2M1 and E4M3 values have at most 4 significant bits and lie in 2^-9 .. 448: f16 normals or 0, and BF16s), so the same bits.
__device__ __forceinline__ uint32_t kq_fp4_pair(uint32_t packed, uint32_t scale) {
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

__device__ __forceinline__ void kq_mma_bf16(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %5}, {%7, %8}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(b0), "r"(b1));
}

// Matrix blockIdx.y; 8 warps a block, a warp 8 output rows (N 8 of the MMA), its columns on M (rows 8 .. 15 empty), the whole K.
// kPre: before pdl_wait() each lane prefetches the first line of its weight row and of its block scales (weights only).
template <bool kFc2, bool kPre = false>
__global__ void __launch_bounds__(256) kq_w4a16_gemv(QwWCols b) {
    constexpr int K = kFc2 ? 640 : 2560, ROWS = kFc2 ? 2560 : 1280, KB = K / 2, SB = K / 16;
    if constexpr (kPre) {
        const int r0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 8 + ((threadIdx.x & 31) >> 2);
        const uint8_t *s0 = b.slot[blockIdx.y];
        if (r0 < ROWS) {
            pdl_prefetch(s0 + (kFc2 ? kQwSlotFc2 : kQwSlotGate) + (size_t)r0 * KB);
            pdl_prefetch(s0 + (kFc2 ? kQwSlotDownS : kQwSlotGateS) + (size_t)r0 * SB);
        }
    }
    pdl_wait();
    const int e = blockIdx.y, nc = b.n[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    if (n0 >= ROWS) return;
    const uint8_t *slot = b.slot[e];
    const float alpha = ((const float *)(slot + kQwSlotScalars))[kFc2 ? 3 : 1];
    const uint8_t *wc = slot + (kFc2 ? kQwSlotFc2 : kQwSlotGate), *ws = slot + (kFc2 ? kQwSlotDownS : kQwSlotGateS);
    const uint8_t *wrow = wc + (size_t)(n0 + g) * KB, *srow = ws + (size_t)(n0 + g) * SB;
    const bool live = g < nc;
    const float *x = b.x[e][live ? g : 0];
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < K; k0 += 16) {
        const uint32_t a0 = live ? kq_bf16x2(x[k0 + 2 * t], x[k0 + 2 * t + 1]) : 0u;
        const uint32_t a2 = live ? kq_bf16x2(x[k0 + 8 + 2 * t], x[k0 + 9 + 2 * t]) : 0u;
        const uint32_t sc = srow[k0 / 16];
        kq_mma_bf16(c, a0, a2, kq_fp4_pair(wrow[k0 / 2 + t], sc), kq_fp4_pair(wrow[k0 / 2 + 4 + t], sc));
    }
    if (!live) return;
    float *y = b.y[e][g] + n0 + 2 * t;
    y[0] = kFc2 ? bf16r(__fmul_rn(alpha, c[0])) : __fmul_rn(alpha, c[0]);
    y[1] = kFc2 ? bf16r(__fmul_rn(alpha, c[1])) : __fmul_rn(alpha, c[1]);
}

int w4a16_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_w4a16_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

}  // namespace

extern "C" void stbl_qw_w4a16_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows,
                                     int k, int flags, cudaStream_t st) {
    const bool fc2 = rows == 2560 && k == 640;
    if (!fc2 && !(rows == 1280 && k == 2560))
        throw std::runtime_error("stbl_qw_w4a16_gemv: shape " + std::to_string(rows) + " x " + std::to_string(k) + " is not FC1 / FC2");
    if (nm < 0 || nm > kMxBatch) throw std::runtime_error("stbl_qw_w4a16_gemv: more matrices than kMxBatch");
    if (w4a16_hw() != 1) throw std::runtime_error("stbl_qw_w4a16_gemv: built without the FP4 conversions (needs -arch=sm_120a / sm_121a)");
    QwWCols b;
    for (int j = 0; j < nm; j++) {
        b.slot[j] = (const uint8_t *)w[j] - (fc2 ? kQwSlotFc2 : 0);
        b.n[j] = nc[j];
        for (int c = 0; c < kQwCols; c++) b.x[j][c] = c < nc[j] ? x[j * kQwCols + c] : nullptr, b.y[j][c] = c < nc[j] ? y[j * kQwCols + c] : nullptr;
    }
    if (flags & ~kQwXPre) throw std::runtime_error("stbl_qw_w4a16_gemv_x: flags " + std::to_string(flags));
    const dim3 grid(GRID(rows, 64), nm);
    const bool pre = flags & kQwXPre;
    if (fc2)
        pre ? launch(kq_w4a16_gemv<true, true>, grid, 256, 0, st, b) : launch(kq_w4a16_gemv<true>, grid, 256, 0, st, b);
    else
        pre ? launch(kq_w4a16_gemv<false, true>, grid, 256, 0, st, b) : launch(kq_w4a16_gemv<false>, grid, 256, 0, st, b);
}

extern "C" void stbl_qw_w4a16_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                                   cudaStream_t st) {
    stbl_qw_w4a16_gemv_x(w, nc, x, y, nm, rows, k, 0, st);
}
