// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the routed experts' kernels (kq_nvfp4.h), in the arithmetic of the reference
// MoE kernel (b12x 1.3.0 @ 9043b448, moe/_shared/kernels/dynamic.py, its tile-16 W4A4 form: 16-row M tiles, two MMA warps):
//   input   each column quantized per 16 values by the expert's global scale (nvfp4_quant.cuh: quantize_block_fp4_fast)
//   MMA     mma.sync m16n8k64 kind::mxf4nvf4 block_scale scale_vec::4X, e2m1 x e2m1 with ue4m3 block scales, fp32 accumulation;
//           A = the quantized activations (positions on M), B = the weights (output features on N), as dynamic.py:1386-1418 /
//           4593-4720; the accumulator starts at 0 and takes the K blocks of 64 in order (dynamic.py:6733-6735, 6852-6929)
//   FC1     rows 1280 (gate, then up), k 2560: y = alpha1 * acc, fp32 unrounded (dynamic.py:6177-6179)
//   FC2     rows 2560, k 640, by slices of 128 intermediate columns as the reference's tasks are (dynamic.py:13-21, 7585-8205):
//           c_s = bf16(alpha2 * acc_s), acc_s over the slice's 2 K blocks; y = the c_s added in slice order, each add in fp32
//           rounded to BF16, from 0 (the deterministic merge's read / add / write, dynamic.py:8336-8408, with a weight of 1)
//   SwiGLU  mid = bf16(g * rcp.approx(1 + exp_fast(-g)) * u) (dynamic.py:1730-1760; to check on the machine: qwen-nv-k1)
// Fragment layouts of the MMA (CUTLASS cute/atom/mma_traits_sm120.hpp, SM120_16x8x64_TN_VS; byte / thread selectors 0 as in
// cute/arch/mma_sm120.hpp): lane = 4 g + t; A regs a0 (row g, k 8t..8t+7), a1 (row g + 8), a2 (row g, k 32 + 8t..), a3 (row g + 8,
// k 32 + 8t..), eight e2m1 a register, the lowest k in the low nibble; B b0 (column g, k 8t..8t+7), b1 (k 32 + 8t..); C c0, c1
// (row g, columns 2t, 2t + 1), c2, c3 (row g + 8); the A scales: lane holds row g + 8 (lane & 1), byte j = K block of 16 j; the B
// scales: lane holds column g, byte j likewise. The block-scaled MMA and the e2m1 conversion need sm_120a / sm_121a (or the
// sm_12xf family): a build without them refuses at the entry (kq_nvfp4_e2m1_hw). A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/nvfp4_quant.cuh"

// Which e2m1 conversion this build's kernels carry (1: the PTX instruction, 0: the software rounding); the device pass sets it.
__device__ int kq_nvfp4_e2m1_hw = KQ_E2M1_HW;

namespace {

constexpr int kQwCols = 8;

struct QwXCols {
    const uint8_t *slot[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kQwCols];
    float *y[kMxBatch][kQwCols];
};

__device__ __forceinline__ void kq_mma_fp4(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if KQ_E2M1_HW
    const uint32_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

__device__ __forceinline__ float kq_swiglu(float gv, float uv);

// Matrix blockIdx.y with its n[] columns; 8 warps a block, a warp an 8-row tile of the output (N 8 of the MMA), the whole K.
// The block quantizes its matrix's columns into shared memory first (each block of a matrix the same, the reference's values).
// kPre: before pdl_wait() each lane prefetches the first line of its weight row and of its block scales (weights only: the
// arithmetic and its order unchanged). kSw (FC2 only): column r of x is the pair's FC1 output row (gate, then up: 2 K floats) and
// the block takes the SwiGLU of each value as stbl_qw_nvfp4_act2 does (kq_swiglu, the same function) before quantizing it.
template <bool kFc2, bool kPre = false, bool kSw = false>
__global__ void __launch_bounds__(256) kq_nvfp4_gemv(QwXCols b) {
    constexpr int K = kFc2 ? 640 : 2560, ROWS = kFc2 ? 2560 : 1280, KB = K / 2, SB = K / 16;
    static_assert(kFc2 || !kSw, "the SwiGLU goes in front of FC2 only");
    __shared__ __align__(16) uint8_t sa[kQwCols][KB];
    __shared__ __align__(16) uint8_t ss[kQwCols][SB];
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
    const uint8_t *slot = b.slot[e];
    const float *sc = (const float *)(slot + kQwSlotScalars);  // {a1_gs, alpha1, a2_gs, alpha2}
    const float gs = kFc2 ? sc[2] : sc[0], alpha = kFc2 ? sc[3] : sc[1];
    for (int i = threadIdx.x; i < kQwCols * SB; i += blockDim.x) {
        const int r = i / SB, blk = i % SB;
        uint32_t lo = 0, hi = 0, s = 0;
        if (r < nc) {
            float v[16];
            const float4 *xv = (const float4 *)(b.x[e][r] + blk * 16);
            if constexpr (kSw) {
                const float4 *uv = (const float4 *)(b.x[e][r] + K + blk * 16);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 t = xv[q], u = uv[q];
                    v[q * 4] = kq_swiglu(t.x, u.x), v[q * 4 + 1] = kq_swiglu(t.y, u.y), v[q * 4 + 2] = kq_swiglu(t.z, u.z),
                              v[q * 4 + 3] = kq_swiglu(t.w, u.w);
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 t = xv[q];
                    v[q * 4] = t.x, v[q * 4 + 1] = t.y, v[q * 4 + 2] = t.z, v[q * 4 + 3] = t.w;
                }
            }
            kq_nvfp4_quant16(v, gs, lo, hi, s);
        }
        *(uint2 *)&sa[r][blk * 8] = make_uint2(lo, hi);
        ss[r][blk] = (uint8_t)s;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    if (n0 >= ROWS) return;
    const uint8_t *wc = slot + (kFc2 ? kQwSlotFc2 : kQwSlotGate), *ws = slot + (kFc2 ? kQwSlotDownS : kQwSlotGateS);
    const uint8_t *wrow = wc + (size_t)(n0 + g) * KB, *srow = ws + (size_t)(n0 + g) * SB;
    const bool sfa_row = (lane & 1) == 0;  // rows g + 8 (lane & 1) hold the A scales; rows 8 .. 15 are empty
    float out[2] = {0.f, 0.f};
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int kb = 0; kb < K / 64; kb++) {
        const uint32_t a0 = *(const uint32_t *)&sa[g][kb * 32 + t * 4], a2 = *(const uint32_t *)&sa[g][kb * 32 + 16 + t * 4];
        const uint32_t b0 = __ldg((const unsigned int *)(wrow + kb * 32 + t * 4)), b1 = __ldg((const unsigned int *)(wrow + kb * 32 + 16 + t * 4));
        const uint32_t sfa = sfa_row ? *(const uint32_t *)&ss[g][kb * 4] : 0u, sfb = __ldg((const unsigned int *)(srow + kb * 4));
        kq_mma_fp4(c, a0, a2, b0, b1, sfa, sfb);
        if (kFc2 && (kb & 1)) {  // the end of a slice (2 K blocks = 128 intermediate columns)
#pragma unroll
            for (int j = 0; j < 2; j++) out[j] = bf16r(__fadd_rn(out[j], bf16r(__fmul_rn(alpha, c[j]))));
            c[0] = c[1] = c[2] = c[3] = 0.f;
        }
    }
    if (g >= nc) return;
    float *y = b.y[e][g] + n0 + 2 * t;
    if (kFc2) {
        y[0] = out[0], y[1] = out[1];
    } else {
        y[0] = __fmul_rn(alpha, c[0]), y[1] = __fmul_rn(alpha, c[1]);
    }
}

// fastmath exp as the reference's cute.math.exp(x, fastmath=True) is taken to lower (ex2.approx.ftz of x * log2(e)); to check.
__device__ __forceinline__ float kq_exp_fast(float x) {
    float r;
    asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t, %1, 0f3FB8AA3B;\n\tex2.approx.ftz.f32 %0, t;\n\t}" : "=f"(r) : "f"(x));
    return r;
}

// The SwiGLU of one value: bf16(g * rcp.approx(1 + exp_fast(-g)) * u) (stbl_qw_nvfp4_act2, and FC2's front with kSw).
__device__ __forceinline__ float kq_swiglu(float gv, float uv) {
    const float s = kq_rcp_approx_ftz(__fadd_rn(1.f, kq_exp_fast(-gv)));
    return bf16r(__fmul_rn(__fmul_rn(gv, s), uv));
}

__global__ void kq_nvfp4_act2(float *mid, const float *gu, int cnt, int inter) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt * inter) return;
    const int c = i / inter, j = i % inter;
    const float gv = gu[(size_t)c * 2 * inter + j], uv = gu[(size_t)c * 2 * inter + inter + j];
    mid[i] = kq_swiglu(gv, uv);
}

// Row r of src (BF16 values in fp32: the upper half is the BF16) into row yi[r] of eo.
__global__ void kq_nvfp4_scatter(uint16_t *eo, const float *src, const int *yi, int q, int width) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= q * width) return;
    const int r = i / width, c = i % width;
    eo[(size_t)yi[r] * width + c] = (uint16_t)(__float_as_uint(src[i]) >> 16);
}

// One thread a block of 16 values: x [nblk][16] -> codes [nblk][8], scales [nblk].
__global__ void kq_nvfp4_quant_test(uint8_t *codes, uint8_t *scales, const float *x, float gs, int nblk) {
    pdl_wait();
    const int b = blockIdx.x * 256 + threadIdx.x;
    if (b >= nblk) return;
    float v[16];
    const float4 *xv = (const float4 *)(x + (size_t)b * 16);
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float4 t = xv[q];
        v[q * 4] = t.x, v[q * 4 + 1] = t.y, v[q * 4 + 2] = t.z, v[q * 4 + 3] = t.w;
    }
    uint32_t lo, hi, s;
    kq_nvfp4_quant16(v, gs, lo, hi, s);
    ((uint2 *)codes)[b] = make_uint2(lo, hi);
    scales[b] = (uint8_t)s;
}

int e2m1_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_nvfp4_e2m1_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

}  // namespace

extern "C" {

void stbl_qw_nvfp4_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                        cudaStream_t st) {
    stbl_qw_nvfp4_gemv_x(w, nc, x, y, nm, rows, k, 0, st);
}

void stbl_qw_nvfp4_gemv_x(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k,
                          int flags, cudaStream_t st) {
    const bool fc2 = rows == 2560 && k == 640;
    if (!fc2 && !(rows == 1280 && k == 2560))
        throw std::runtime_error("stbl_qw_nvfp4_gemv: shape " + std::to_string(rows) + " x " + std::to_string(k) + " is not FC1 / FC2");
    if (nm < 0 || nm > kMxBatch) throw std::runtime_error("stbl_qw_nvfp4_gemv: more matrices than kMxBatch");
    if (e2m1_hw() != 1)
        throw std::runtime_error("stbl_qw_nvfp4_gemv: built without the block-scaled FP4 MMA (needs -arch=sm_120a / sm_121a)");
    QwXCols b;
    for (int j = 0; j < nm; j++) {
        b.slot[j] = (const uint8_t *)w[j] - (fc2 ? kQwSlotFc2 : 0);
        b.n[j] = nc[j];
        for (int c = 0; c < kQwCols; c++) b.x[j][c] = c < nc[j] ? x[j * kQwCols + c] : nullptr, b.y[j][c] = c < nc[j] ? y[j * kQwCols + c] : nullptr;
    }
    if ((flags & kQwXSwiglu) && !fc2) throw std::runtime_error("stbl_qw_nvfp4_gemv_x: the SwiGLU goes in front of FC2 only");
    const dim3 grid(GRID(rows, 64), nm);
    switch ((fc2 ? 4 : 0) | (flags & (kQwXPre | kQwXSwiglu))) {
    case 0: return launch(kq_nvfp4_gemv<false>, grid, 256, 0, st, b);
    case kQwXPre: return launch(kq_nvfp4_gemv<false, true>, grid, 256, 0, st, b);
    case 4: return launch(kq_nvfp4_gemv<true>, grid, 256, 0, st, b);
    case 4 | kQwXPre: return launch(kq_nvfp4_gemv<true, true>, grid, 256, 0, st, b);
    case 4 | kQwXSwiglu: return launch(kq_nvfp4_gemv<true, false, true>, grid, 256, 0, st, b);
    default: return launch(kq_nvfp4_gemv<true, true, true>, grid, 256, 0, st, b);
    }
}

void stbl_qw_nvfp4_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st) {
    launch(kq_nvfp4_act2, dim3(GRID(cnt * inter, 256)), 256, 0, st, mid, gu, cnt, inter);
}

void stbl_qw_nvfp4_scatter(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    if (q > 0) launch(kq_nvfp4_scatter, dim3(GRID(q * width, 256)), 256, 0, st, eo, src, yi, q, width);
}

// Unit tests only: returns 1 when the build converts to e2m1 with the PTX instruction, 2 in software, -1 on an error
// (synchronous: a test entry).
int stbl_qw_nvfp4_quant_test(uint8_t *codes, uint8_t *scales, const float *x, float gs, int nblk, cudaStream_t st) {
    launch(kq_nvfp4_quant_test, dim3(GRID(nblk, 256)), 256, 0, st, codes, scales, x, gs, nblk);
    const int hw = e2m1_hw();
    return hw < 0 ? -1 : hw ? 1 : 2;
}

}  // extern "C"
