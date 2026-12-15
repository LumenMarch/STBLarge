// STBL_PF_SM121: hand-written Blackwell sm_121a native block-scaled Tensor Core kernels for DeepSeek-V4.1 layer-wise prefill.
//
// Two paths, both accumulating in FP32 directly across K=32 blocks via hardware UE8M0 block-scaled MMA (kind::mxf8f6f4):
//   1. Routed MXFP4 MoE experts (gate, up, down): E2M1 weights (1x32 UE8M0) x E4M3 activations (1x32 UE8M0) using
//      mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0.
//      In mxf8f6f4, each E2M1 element occupies bits [5:2] of its 8-bit lane; 4 packed nibbles unpack in one prmt+and+shl.
//   2. Dense FP8 linears and grouped wo_a8: in-place E4M3 weights (32x32 UE8M0) x E4M3 activations (1x32 UE8M0) using
//      mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0.
//      Zero weight widening, zero cuBLAS workspace, ~8.6 MiB activation scratch (vs 3.75 GiB for STBL_PF_FAST=2).
//
// Environment knob STBL_PF_SM121 (default 0: off):
//   1 = routed MXFP4 MoE + dense FP8 linears (recommended)
//   2 = routed MXFP4 MoE only
//   3 = dense FP8 linears only
#include "kernels.h"
#include "ops/common.cuh"
#include "core/close_ledger.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define STBL_SM121_MX_HW 1
#else
#define STBL_SM121_MX_HW 0
#endif

namespace {

// Exact layout of PfMat in ops/prefill_tree.cu and core/prefill.cu (PfMatH).
struct Sm121Mat {
    const uint8_t *w, *s;
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};

struct Sm121MoeArgs {
    const Sm121Mat *mats;
    int rows, k, ldx, ldy;
    const float *xbase;
    const uint8_t *xcodes, *xscales;
};

struct Sm121State {
    // Borrowed prefill buffers (for routed MXFP4 MoE: in_codes/scales and mid_codes/scales)
    uint8_t *in_c = nullptr, *in_s = nullptr;
    uint8_t *mid_c = nullptr, *mid_s = nullptr;
    int N = 0, pairs = 0, dim = 0, inter = 0;
    const float *in_xbase = nullptr;  // p.xq base for sh_w1/sh_w3 reuse

    // Tiny lazy scratch for dense FP8 activation quantization (max ~8.6 MiB for sn=256, ldx=32768)
    uint8_t *xc = nullptr, *xs = nullptr;
    size_t xc_cap = 0;
    bool idle_reg = false;

    // Cache of last !xq_ready quantization targeting p.xqs (for wq_a -> wkv reuse)
    const float *xqs_ptr = nullptr;
    int xqs_n = 0, xqs_k = 0;

    // Per-pass counters
    long moe_gu = 0, moe_gu_fb = 0, moe_dn = 0, moe_dn_fb = 0, dense_ok = 0, dense_grp = 0, attn_ok = 0;
    int pass = 0;
};

static Sm121State g_s121;

static void sm121_idle() {
    if (g_s121.xc) {
        (cudaFree)(g_s121.xc);
        g_s121.xc = nullptr;
    }
    if (g_s121.xs) {
        (cudaFree)(g_s121.xs);
        g_s121.xs = nullptr;
    }
    g_s121.xc_cap = 0;
    g_s121.xqs_ptr = nullptr;
    g_s121.in_xbase = nullptr;
    g_s121.idle_reg = false;
}

static size_t align256(size_t n) { return (n + 255) & ~(size_t)255; }

static void sm121_ensure_xc(size_t elems, cudaStream_t st) {
    if (elems <= g_s121.xc_cap) return;
    cudaStreamSynchronize(st);
    if (g_s121.xc) (cudaFree)(g_s121.xc);
    if (g_s121.xs) (cudaFree)(g_s121.xs);
    const size_t cap = std::max<size_t>(elems, (size_t)256 * 32768);
    if ((cudaMalloc)(&g_s121.xc, cap) != cudaSuccess || (cudaMalloc)(&g_s121.xs, cap / 32) != cudaSuccess)
        throw std::runtime_error("STBL_PF_SM121: cudaMalloc for activation scratch failed");
    g_s121.xc_cap = cap;
    if (!g_s121.idle_reg) {
        stbl_ledger_on_idle(sm121_idle);
        g_s121.idle_reg = true;
    }
}

__device__ __forceinline__ void mma_e2_e4(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if STBL_SM121_MX_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

__device__ __forceinline__ void mma_e4_e4(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if STBL_SM121_MX_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

__device__ __forceinline__ void sm121_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void sm121_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void sm121_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// Quantize 32-element FP32 blocks to E4M3 codes + UE8M0 power-of-2 scales (exact match to DeepSeek-V4.1 k_act_quant_fp8).
// Optionally also writes bf16-rounded dequantized FP32 values to dst_f32 (when non-null).
__global__ void k_sm121_quant(uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
                              float *__restrict__ dst_f32, const float *__restrict__ src, size_t nblk) {
    const size_t b = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= nblk) return;
    const int lane = threadIdx.x & 31;
    const size_t idx = b * 32 + lane;
    const float v = src[idx];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const uint32_t sb = (__float_as_uint(s) >> 23) & 0xffu;
    const float inv = (sb > 0 && sb < 254u) ? __uint_as_float((254u - sb) << 23) : (1.0f / s);
    const float scaled = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q8(scaled);
    codes[idx] = q8.__x;
    if (dst_f32) dst_f32[idx] = bf16r((float)q8 * s);
    if (lane == 0) scales[b] = (uint8_t)sb;
}

// Fused SwiGLU * routing weight + MXFP8 quantization (eliminates 35 GB round-trip through p.mid when max_cols > 8).
__global__ void k_sm121_swiglu_quant(uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
                                     float *__restrict__ dst_f32, const float *__restrict__ g,
                                     const float *__restrict__ u, const float *__restrict__ weights,
                                     float limit, int inter, int rows) {
    const int nblk_row = inter >> 5;
    const size_t total_blk = (size_t)rows * nblk_row;
    const size_t b = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= total_blk) return;
    const int lane = threadIdx.x & 31;
    const int row = (int)(b / (size_t)nblk_row);
    const size_t idx = b * 32 + lane;
    float gv = g[idx], uv = u[idx];
    if (limit > 0.0f) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
    }
    const float v = bf16r(gv / (1.0f + expf(-gv)) * uv * weights[row]);
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const uint32_t sb = (__float_as_uint(s) >> 23) & 0xffu;
    const float inv = (sb > 0 && sb < 254u) ? __uint_as_float((254u - sb) << 23) : (1.0f / s);
    const float scaled = fminf(fmaxf(v * inv, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q8(scaled);
    codes[idx] = q8.__x;
    if (dst_f32) dst_f32[idx] = bf16r((float)q8 * s);
    if (lane == 0) scales[b] = (uint8_t)sb;
}

// Fallback helper: materialize FP32 p.xqs from cached E4M3 codes + UE8M0 scales if a subsequent xq_ready=true caller falls back.
__global__ void k_sm121_dequant(float *__restrict__ dst_f32, const uint8_t *__restrict__ codes,
                                const uint8_t *__restrict__ scales, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_fp8_e4m3 q;
    q.__x = codes[i];
    const float s = ldexpf(1.0f, (int)scales[i >> 5] - 127);
    dst_f32[i] = bf16r((float)q * s);
}

// Routed MXFP4 MoE GEMM: Y[col][row] = W_e2m1[row][k] * X_e4m3[row_idx(col)][k]^T
// BM=128, BN in {128, 64, 32}, BK=64 (KB=2 K-blocks of 32), 8 warps (4x2), 3-stage cp.async pipeline.
// Bank-conflict-free 16B XOR swizzle on X (64B/row) and W (32B/row).
template <int OBF, int BN, int STAGES>
__global__ void __launch_bounds__(256, 2) k_sm121_moe(Sm121MoeArgs a) {
    constexpr int BM = 128, KB = 2, NT = BN / 16;
    constexpr int OFF_X = BM * 32;
    constexpr int OFF_WS = OFF_X + BN * 64;
    constexpr int OFF_XS = OFF_WS + BM * 2;
    constexpr int STAGE_B = (OFF_XS + BN * 2 + 15) & ~15;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    const int r0 = blockIdx.x * BM, c0 = blockIdx.y * BN, z = blockIdx.z;
    const Sm121Mat &M = a.mats[z];
    if (c0 >= M.n) return;

    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int s_row[BN];
    const size_t xoff = (size_t)(M.x - a.xbase) / (size_t)a.ldx;
    if (tid < BN) {
        const int col = min(c0 + tid, M.n - 1);
        s_row[tid] = M.xi ? M.xi[col] : (int)(xoff + col);
    }
    __syncthreads();

    const int nblk = a.k / 32, nst = nblk / KB;
    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[mt][nt][q] = 0.0f;

    auto load = [&](int st, int buf) {
        const int kb0 = st * KB;
        uint8_t *base = sm + buf * STAGE_B;
        // W: 128 rows x 32B = 256 x 16B (1 per thread)
        {
            const int r = tid >> 1, c = tid & 1;
            const int sw = c ^ ((r >> 1) & 1);
            sm121_cp16(base + r * 32 + sw * 16, M.w + ((size_t)(r0 + r) * nblk + kb0) * 16 + c * 16);
        }
        // X: BN rows x 64B = BN * 4 x 16B
        for (int i = tid; i < BN * 4; i += 256) {
            const int r = i >> 2, c = i & 3;
            const int sw = c ^ (r & 3) ^ ((r >> 2) & 1);
            sm121_cp16(base + OFF_X + r * 64 + sw * 16,
                       a.xcodes + (size_t)s_row[r] * a.k + (size_t)kb0 * 32 + c * 16);
        }
        // Scales: 128 x 2B for W, BN x 2B for X
        if (tid < BM)
            *(uint16_t *)(base + OFF_WS + tid * 2) = *(const uint16_t *)(M.s + (size_t)(r0 + tid) * nblk + kb0);
        else if (tid < BM + BN)
            *(uint16_t *)(base + OFF_XS + (tid - BM) * 2) =
                *(const uint16_t *)(a.xscales + (size_t)s_row[tid - BM] * nblk + kb0);
        sm121_cp_commit();
    };

    for (int st = 0; st < STAGES - 1 && st < nst; st++) load(st, st);

    const uint32_t sel = (t & 1) ? 0x7362u : 0x5140u;
    for (int st = 0; st < nst; st++) {
        if (st + STAGES - 1 < nst) {
            load(st + STAGES - 1, (st + STAGES - 1) % STAGES);
            sm121_cp_wait<STAGES - 1>();
        } else {
            sm121_cp_wait<0>();
        }
        __syncthreads();
        const uint8_t *base = sm + (st % STAGES) * STAGE_B;
#pragma unroll
        for (int kbl = 0; kbl < KB; kbl++) {
            uint32_t A[2][4], sfa[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra0 = wm * 32 + mt * 16 + g, ra1 = ra0 + 8;
                const int sw0 = kbl ^ ((ra0 >> 1) & 1), sw1 = kbl ^ ((ra1 >> 1) & 1);
                const uint8_t *w0 = base + ra0 * 32 + sw0 * 16;
                const uint8_t *w1 = base + ra1 * 32 + sw1 * 16;
                const uint32_t p0 = *(const uint32_t *)(w0 + (t >> 1) * 4);
                const uint32_t p1 = *(const uint32_t *)(w1 + (t >> 1) * 4);
                const uint32_t p2 = *(const uint32_t *)(w0 + 8 + (t >> 1) * 4);
                const uint32_t p3 = *(const uint32_t *)(w1 + 8 + (t >> 1) * 4);
                A[mt][0] = (__byte_perm(p0, p0 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][1] = (__byte_perm(p1, p1 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][2] = (__byte_perm(p2, p2 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][3] = (__byte_perm(p3, p3 >> 4, sel) & 0x0f0f0f0fu) << 2;
                sfa[mt] = base[OFF_WS + (ra0 + 8 * (t & 1)) * 2 + kbl];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int cb = wn * (BN / 2) + nt * 8 + g;
                const int mask = (cb & 3) ^ ((cb >> 2) & 1);
                const uint8_t *xr = base + OFF_X + cb * 64;
                const uint32_t b0 = *(const uint32_t *)(xr + ((kbl * 2) ^ mask) * 16 + t * 4);
                const uint32_t b1 = *(const uint32_t *)(xr + ((kbl * 2 + 1) ^ mask) * 16 + t * 4);
                const uint32_t sfb = base[OFF_XS + cb * 2 + kbl];
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
                    mma_e2_e4(acc[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1, sfa[mt], sfb);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = c0 + wn * (BN / 2) + nt * 8 + 2 * t + (i & 1);
                if (col >= M.n) continue;
                const int row = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8;
                const size_t at = (size_t)(M.yi ? M.yi[col] : col) * a.ldy + row;
                if constexpr (OBF)
                    ((__nv_bfloat16 *)M.y)[at] = __float2bfloat16_rn(acc[mt][nt][i]);
                else
                    ((float *)M.y)[at] = bf16r(acc[mt][nt][i]);
            }
}

// Dense & Grouped FP8 x FP8 GEMM (32x32 UE8M0 weight scale x 1x32 UE8M0 act scale):
// Handles both G=1 (dense linears: wq_a, wkv, wq_b, idx_wq_b, wo_b, sh_w1/2/3) and G=8 (grouped wo_a8) via blockIdx.z!
// Two configs:
//   BM=64, BN=64, STAGES=3, 128 threads (2x2 warps, 32x32/warp -> 2x4 MMAs, 25 KB smem -> 4 CTAs/SM) for sn<=256
//   BM=128, BN=128, STAGES=2, 256 threads (4x2 warps, 32x64/warp -> 2x8 MMAs, 33 KB smem -> 2 CTAs/SM) for larger n
template <int BM, int BN, int STAGES, int NTH>
__global__ void __launch_bounds__(NTH, 2)
k_sm121_fp8(float *__restrict__ Y, const uint8_t *__restrict__ W, const uint8_t *__restrict__ Ws32,
            const uint8_t *__restrict__ X, const uint8_t *__restrict__ Xs,
            int group_rows, int k, int ldx, int ldy, int n, int round_out) {
    constexpr int KB = 2;
    constexpr int WM_CNT = BM / 32;
    constexpr int NT = BN / 16;
    constexpr int OFF_X = BM * 64;
    constexpr int OFF_WS = OFF_X + BN * 64;
    constexpr int OFF_XS = OFF_WS + 16;
    constexpr int STAGE_B = (OFF_XS + BN * 2 + 15) & ~15;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & (WM_CNT - 1), wn = warp / WM_CNT;
    const int r0 = blockIdx.x * BM, c0 = blockIdx.y * BN, grp = blockIdx.z;
    if (c0 >= n) return;

    const int nblk = k / 32, ldx_blk = ldx / 32, nst = nblk / KB;
    const uint8_t *Wg = W + (size_t)grp * group_rows * k;
    const uint8_t *Wsg = Ws32 + (size_t)(grp * (group_rows / 32)) * nblk;
    const uint8_t *Xg = X + (size_t)grp * k;
    const uint8_t *Xsg = Xs + (size_t)grp * nblk;
    float *Yg = Y + (size_t)grp * group_rows;

    extern __shared__ __align__(16) uint8_t sm[];
    float acc[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[mt][nt][q] = 0.0f;

    auto load = [&](int st, int buf) {
        const int kb0 = st * KB;
        uint8_t *base = sm + buf * STAGE_B;
        // W: BM x 64B = BM * 4 x 16B
        for (int i = tid; i < BM * 4; i += NTH) {
            const int r = i >> 2, c = i & 3;
            const int sw = c ^ (r & 3) ^ ((r >> 2) & 1);
            sm121_cp16(base + r * 64 + sw * 16, Wg + (size_t)(r0 + r) * k + (size_t)kb0 * 32 + c * 16);
        }
        // X: BN x 64B = BN * 4 x 16B
        for (int i = tid; i < BN * 4; i += NTH) {
            const int r = i >> 2, c = i & 3;
            const int sw = c ^ (r & 3) ^ ((r >> 2) & 1);
            const int col = min(c0 + r, n - 1);
            sm121_cp16(base + OFF_X + r * 64 + sw * 16, Xg + (size_t)col * ldx + (size_t)kb0 * 32 + c * 16);
        }
        if (tid < WM_CNT)
            *(uint16_t *)(base + OFF_WS + tid * 2) = *(const uint16_t *)(Wsg + (size_t)(r0 / 32 + tid) * nblk + kb0);
        if (tid < BN) {
            const int col = min(c0 + tid, n - 1);
            *(uint16_t *)(base + OFF_XS + tid * 2) = *(const uint16_t *)(Xsg + (size_t)col * ldx_blk + kb0);
        }
        sm121_cp_commit();
    };

    for (int st = 0; st < STAGES - 1 && st < nst; st++) load(st, st);

    for (int st = 0; st < nst; st++) {
        if (st + STAGES - 1 < nst) {
            load(st + STAGES - 1, (st + STAGES - 1) % STAGES);
            sm121_cp_wait<STAGES - 1>();
        } else {
            sm121_cp_wait<0>();
        }
        __syncthreads();
        const uint8_t *base = sm + (st % STAGES) * STAGE_B;
#pragma unroll
        for (int kbl = 0; kbl < KB; kbl++) {
            uint32_t A[2][4];
            const uint32_t sfa = base[OFF_WS + wm * 2 + kbl];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra0 = wm * 32 + mt * 16 + g, ra1 = ra0 + 8;
                const int m0 = (ra0 & 3) ^ ((ra0 >> 2) & 1), m1 = (ra1 & 3) ^ ((ra1 >> 2) & 1);
                const uint8_t *w0 = base + ra0 * 64, *w1 = base + ra1 * 64;
                A[mt][0] = *(const uint32_t *)(w0 + ((kbl * 2) ^ m0) * 16 + t * 4);
                A[mt][1] = *(const uint32_t *)(w1 + ((kbl * 2) ^ m1) * 16 + t * 4);
                A[mt][2] = *(const uint32_t *)(w0 + ((kbl * 2 + 1) ^ m0) * 16 + t * 4);
                A[mt][3] = *(const uint32_t *)(w1 + ((kbl * 2 + 1) ^ m1) * 16 + t * 4);
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int cb = wn * (BN / 2) + nt * 8 + g;
                const int mask = (cb & 3) ^ ((cb >> 2) & 1);
                const uint8_t *xr = base + OFF_X + cb * 64;
                const uint32_t b0 = *(const uint32_t *)(xr + ((kbl * 2) ^ mask) * 16 + t * 4);
                const uint32_t b1 = *(const uint32_t *)(xr + ((kbl * 2 + 1) ^ mask) * 16 + t * 4);
                const uint32_t sfb = base[OFF_XS + cb * 2 + kbl];
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
                    mma_e4_e4(acc[mt][nt], A[mt][0], A[mt][1], A[mt][2], A[mt][3], b0, b1, sfa, sfb);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int col = c0 + wn * (BN / 2) + nt * 8 + 2 * t + (i & 1);
                if (col >= n) continue;
                const int row = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8;
                const float v = acc[mt][nt][i];
                Yg[(size_t)col * ldy + row] = round_out ? bf16r(v) : v;
            }
}

template <int OBF>
static bool launch_moe(const void *mats, int nmats, int max_cols, int rows, int k,
                       const float *xbase, const uint8_t *xcodes, const uint8_t *xscales, cudaStream_t st) {
    if (max_cols <= 8 || rows % 128 != 0 || k % 64 != 0) return false;
    Sm121MoeArgs a{(const Sm121Mat *)mats, rows, k, k, rows, xbase, xcodes, xscales};
    if (max_cols > 64) {
        constexpr int BN = 128, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST><<<grid, 256, sm, st>>>(a);
    } else if (max_cols > 32) {
        constexpr int BN = 64, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST><<<grid, 256, sm, st>>>(a);
    } else {
        constexpr int BN = 32, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST><<<grid, 256, sm, st>>>(a);
    }
    return true;
}

static void launch_fp8(float *y, const uint8_t *w, const uint8_t *s, const uint8_t *xc, const uint8_t *xs,
                       int group_rows, int G, int k, int ldx, int ldy, int n, int round_out, cudaStream_t st) {
    if (n >= 96 && group_rows >= 1024 && group_rows % 128 == 0 && (group_rows / 128) * ((n + 127) / 128) * G >= 36) {
        constexpr int BM = 128, BN = 128, ST = 2;
        constexpr int sm = ST * (((BM * 64 + BN * 64 + 16 + BN * 2) + 15) & ~15);
        dim3 grid(group_rows / BM, (n + BN - 1) / BN, G);
        k_sm121_fp8<BM, BN, ST, 256><<<grid, 256, sm, st>>>(y, w, s, xc, xs, group_rows, k, ldx, ldy, n, round_out);
    } else if (n >= 96) {
        constexpr int BM = 64, BN = 128, ST = 3;
        constexpr int sm = ST * (((BM * 64 + BN * 64 + 16 + BN * 2) + 15) & ~15);
        dim3 grid(group_rows / BM, (n + BN - 1) / BN, G);
        k_sm121_fp8<BM, BN, ST, 128><<<grid, 128, sm, st>>>(y, w, s, xc, xs, group_rows, k, ldx, ldy, n, round_out);
    } else {
        constexpr int BM = 64, BN = 64, ST = 3;
        constexpr int sm = ST * (((BM * 64 + BN * 64 + 16 + BN * 2) + 15) & ~15);
        dim3 grid(group_rows / BM, (n + BN - 1) / BN, G);
        k_sm121_fp8<BM, BN, ST, 128><<<grid, 128, sm, st>>>(y, w, s, xc, xs, group_rows, k, ldx, ldy, n, round_out);
    }
}

static void quant_launch(uint8_t *codes, uint8_t *scales, float *dst_f32, const float *src, size_t elems, cudaStream_t st) {
    const size_t nblk = elems / 32;
    const unsigned grid = (unsigned)((nblk + 7) / 8);  // 8 warps = 256 threads per block
    k_sm121_quant<<<grid, 256, 0, st>>>(codes, scales, dst_f32, src, nblk);
}

// ---- Step 3: Native BF16 Tensor Core Fused Flash-MQA Sparse Attention (H=64, D=512, K=V) ----
// Single-pass online softmax with per-head attention sinks:
//   - Q [64 x 512] stays 100% in registers across all 16 warps (32 u32 regs/thread -> 0 smem for Q, 0 spills!)
//   - BT=32 keys/tile in sKV [32 x 512] BF16 (bank-conflict-free 16B XOR swizzle)
//   - QxK^T via mma.m16n8k16.f32.bf16.bf16.f32 + ldmatrix.x4 (two 16-key halves -> 0 register spills!)
//   - All 512 threads parallelize online softmax (8 threads/head x 4 keys/thread)
//   - PxV via mma.m16n8k16.f32.bf16.bf16.f32 + ldmatrix.x4.trans directly from row-major sKV!
//   - Zero global score buffer writes; every KV row read once instead of 12x.

__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ int attn_sw_c(int row, int chunk) { return chunk ^ (row & 7); }

struct Sm121AttnPf {
    const float *win, *kv2, *kvs;
    const int *picks;
    int w, first, z0, ktop, ratio, pstride, d, win_floor;
    int pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)(z0 + z) * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;
        if (p < win_floor) return nullptr;
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
};

__global__ void __launch_bounds__(512, 1)
k_sm121_sparse_attn(float *__restrict__ Out, const float *__restrict__ Q, Sm121AttnPf rows,
                    const float *__restrict__ Sink, float scale) {
    constexpr int H_CTA = 64, D = 512, WD = 4, D_PER_W = 128, BT = 32, NTH = 512;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wh = warp >> 2, wd = warp & 3;
    const int h0_w = wh * 16, d0_w = wd * D_PER_W;
    const int z = blockIdx.x;
    rows.at(z);
    const int n_idx = rows.count();

    extern __shared__ __align__(16) uint8_t sm[];
    __nv_bfloat16 *sKV = (__nv_bfloat16 *)sm;                             // 32 KB: [32][512]
    float *sS = (float *)(sKV + (size_t)BT * D);                          // 32 KB: [64][4][32]
    __nv_bfloat16 *sP = (__nv_bfloat16 *)(sS + (size_t)H_CTA * WD * BT);  // 4 KB:  [64][32]
    __shared__ float s_m[H_CTA], s_l[H_CTA], s_alpha[H_CTA];
    __shared__ const float *s_ptr[BT];

    const float *qz = Q + (size_t)z * (H_CTA * D);
    uint32_t Qr[8][4];
    auto pack2 = [](const float *p) -> uint32_t {
        const float2 v = *(const float2 *)p;
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.x, v.y);
        return *reinterpret_cast<const uint32_t *>(&b);
    };
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
        const int col0 = d0_w + ks * 16 + 2 * t;
        Qr[ks][0] = pack2(qz + (size_t)(h0_w + g) * D + col0);
        Qr[ks][1] = pack2(qz + (size_t)(h0_w + g + 8) * D + col0);
        Qr[ks][2] = pack2(qz + (size_t)(h0_w + g) * D + col0 + 8);
        Qr[ks][3] = pack2(qz + (size_t)(h0_w + g + 8) * D + col0 + 8);
    }
    if (tid < H_CTA) {
        s_m[tid] = -1e30f;
        s_l[tid] = 0.0f;
    }

    float O[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++) O[nt][q] = 0.0f;

    for (int t0 = 0; t0 < n_idx; t0 += BT) {
        if (tid < BT) {
            const int ti = t0 + tid;
            s_ptr[tid] = (ti < n_idx) ? rows.row(ti) : nullptr;
        }
        __syncthreads();

        for (int i = tid; i < BT * (D / 8); i += NTH) {
            const int r = i >> 6, c = i & 63;
            const float *base = s_ptr[r];
            __nv_bfloat162 *dst = (__nv_bfloat162 *)(sKV + r * D + attn_sw_c(r, c) * 8);
            if (base) {
                const float4 a = *(const float4 *)(base + c * 8);
                const float4 b = *(const float4 *)(base + c * 8 + 4);
                dst[0] = __floats2bfloat162_rn(a.x, a.y);
                dst[1] = __floats2bfloat162_rn(a.z, a.w);
                dst[2] = __floats2bfloat162_rn(b.x, b.y);
                dst[3] = __floats2bfloat162_rn(b.z, b.w);
            } else {
                const __nv_bfloat162 z2 = __floats2bfloat162_rn(0.0f, 0.0f);
                dst[0] = z2; dst[1] = z2; dst[2] = z2; dst[3] = z2;
            }
        }
        __syncthreads();

#pragma unroll
        for (int kp = 0; kp < 2; kp++) {
            float Sacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                const int c0 = (d0_w + ks * 16) >> 3;
                const int kr = kp * 16 + (lane & 15);
                const int kc = c0 + ((lane >> 4) & 1);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sKV + kr * D + attn_sw_c(kr, kc) * 8);
                mma_bf16(Sacc[0], Qr[ks][0], Qr[ks][1], Qr[ks][2], Qr[ks][3], b0, b2);
                mma_bf16(Sacc[1], Qr[ks][0], Qr[ks][1], Qr[ks][2], Qr[ks][3], b1, b3);
            }
            const int cb0 = kp * 16 + 2 * t;
            sS[((size_t)(h0_w + g) * WD + wd) * BT + cb0] = Sacc[0][0];
            sS[((size_t)(h0_w + g) * WD + wd) * BT + cb0 + 1] = Sacc[0][1];
            sS[((size_t)(h0_w + g + 8) * WD + wd) * BT + cb0] = Sacc[0][2];
            sS[((size_t)(h0_w + g + 8) * WD + wd) * BT + cb0 + 1] = Sacc[0][3];
            sS[((size_t)(h0_w + g) * WD + wd) * BT + cb0 + 8] = Sacc[1][0];
            sS[((size_t)(h0_w + g) * WD + wd) * BT + cb0 + 9] = Sacc[1][1];
            sS[((size_t)(h0_w + g + 8) * WD + wd) * BT + cb0 + 8] = Sacc[1][2];
            sS[((size_t)(h0_w + g + 8) * WD + wd) * BT + cb0 + 9] = Sacc[1][3];
        }
        __syncthreads();

        {
            const int h = tid >> 3, sub = tid & 7;
            float sc_loc[4];
            float mx = -1e30f;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int k = sub + u * 8;
                if (s_ptr[k]) {
                    const float p0 = sS[((size_t)h * 4 + 0) * BT + k];
                    const float p1 = sS[((size_t)h * 4 + 1) * BT + k];
                    const float p2 = sS[((size_t)h * 4 + 2) * BT + k];
                    const float p3 = sS[((size_t)h * 4 + 3) * BT + k];
                    const float sv = ((p0 + p1) + (p2 + p3)) * scale;
                    sc_loc[u] = sv;
                    mx = fmaxf(mx, sv);
                } else {
                    sc_loc[u] = -INFINITY;
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, mx);
            const float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
            float ls = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const int k = sub + u * 8;
                const float e = s_ptr[k] ? expf(sc_loc[u] - m_new) : 0.0f;
                ls += e;
                sP[(size_t)h * BT + k] = __float2bfloat16_rn(e);
            }
            ls += __shfl_xor_sync(0xffffffffu, ls, 4);
            ls += __shfl_xor_sync(0xffffffffu, ls, 2);
            ls += __shfl_xor_sync(0xffffffffu, ls, 1);
            if (sub == 0) {
                s_m[h] = m_new;
                s_l[h] = s_l[h] * alpha + ls;
                s_alpha[h] = alpha;
            }
        }
        __syncthreads();

        const float a_hi0 = s_alpha[h0_w + g], a_hi1 = s_alpha[h0_w + g + 8];
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            O[nt][0] *= a_hi0; O[nt][1] *= a_hi0;
            O[nt][2] *= a_hi1; O[nt][3] *= a_hi1;
        }
#pragma unroll
        for (int kp = 0; kp < 2; kp++) {
            const uint32_t a0 = *(const uint32_t *)(sP + (size_t)(h0_w + g) * BT + kp * 16 + 2 * t);
            const uint32_t a1 = *(const uint32_t *)(sP + (size_t)(h0_w + g + 8) * BT + kp * 16 + 2 * t);
            const uint32_t a2 = *(const uint32_t *)(sP + (size_t)(h0_w + g) * BT + kp * 16 + 8 + 2 * t);
            const uint32_t a3 = *(const uint32_t *)(sP + (size_t)(h0_w + g + 8) * BT + kp * 16 + 8 + 2 * t);
#pragma unroll
            for (int dp = 0; dp < 8; dp++) {
                const int vr = kp * 16 + (lane & 15);
                const int vc = ((d0_w + dp * 16) >> 3) + ((lane >> 4) & 1);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3, sKV + vr * D + attn_sw_c(vr, vc) * 8);
                mma_bf16(O[dp * 2 + 0], a0, a1, a2, a3, b0, b1);
                mma_bf16(O[dp * 2 + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    if (tid < H_CTA) {
        const float denom = s_l[tid] + expf(Sink[tid] - s_m[tid]);
        s_l[tid] = (s_m[tid] > -1e29f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();

    const float inv0 = s_l[h0_w + g], inv1 = s_l[h0_w + g + 8];
    float *oz = Out + (size_t)z * (H_CTA * D);
#pragma unroll
    for (int nt = 0; nt < 16; nt++) {
        const int d_col = d0_w + nt * 8 + 2 * t;
        *(float2 *)(oz + (size_t)(h0_w + g) * D + d_col) = make_float2(bf16r(O[nt][0] * inv0), bf16r(O[nt][1] * inv0));
        *(float2 *)(oz + (size_t)(h0_w + g + 8) * D + d_col) = make_float2(bf16r(O[nt][2] * inv1), bf16r(O[nt][3] * inv1));
    }
}

__global__ void k_sm121_hw_probe(int *out) { *out = STBL_SM121_MX_HW; }

static bool sm121_hw_ok() {
    static int ok = -1;
    if (ok >= 0) return ok != 0;
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 12) {
        ok = 0;
        return false;
    }
    int *d = nullptr, h = 0;
    if ((cudaMalloc)(&d, sizeof(int)) != cudaSuccess) {
        ok = 0;
        return false;
    }
    k_sm121_hw_probe<<<1, 1>>>(d);
    const cudaError_t e1 = cudaDeviceSynchronize();
    const cudaError_t e2 = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost);
    (cudaFree)(d);
    ok = (e1 == cudaSuccess && e2 == cudaSuccess && h == 1) ? 1 : 0;
    return ok != 0;
}

}  // namespace

int stbl_pf_sm121_mode(void) {
    static int mode = -1;
    if (mode >= 0) return mode;
    const char *e = getenv("STBL_PF_SM121");
    const int req = (e && *e) ? atoi(e) : 0;
    if (req <= 0) {
        mode = 0;
        return 0;
    }
    if (!sm121_hw_ok()) {
        fprintf(stderr, "stbl: STBL_PF_SM121=%d ignored (requires Blackwell sm_120a/sm_121a GPU)\n", req);
        mode = 0;
        return 0;
    }
    mode = req;
    const char *ae = getenv("STBL_PF_SM121_ATTN");
    const bool attn_on = (ae && *ae) ? (atoi(ae) > 0) : (mode == 1 || mode == 4);
    fprintf(stderr, "stbl: STBL_PF_SM121=%d active (native sm_121a TC: moe=%s, dense_fp8=%s, sparse_attn=%s)\n",
            mode, (mode == 1 || mode == 2) ? "on" : "off",
            (mode == 1 || mode == 3) ? "on" : "off",
            attn_on ? "on" : "off");
    return mode;
}

int stbl_pf_sm121_moe(void) {
    const int m = stbl_pf_sm121_mode();
    return m == 1 || m == 2;
}

int stbl_pf_sm121_dense(void) {
    const int m = stbl_pf_sm121_mode();
    return m == 1 || m == 3;
}

int stbl_pf_sm121_attn(void) {
    static int on = -1;
    if (on >= 0) return on;
    const int m = stbl_pf_sm121_mode();
    if (m <= 0) {
        on = 0;
        return 0;
    }
    const char *ae = getenv("STBL_PF_SM121_ATTN");
    on = (ae && *ae) ? (atoi(ae) > 0 ? 1 : 0) : ((m == 1 || m == 4) ? 1 : 0);
    return on;
}

size_t stbl_pf_sm121_bytes(int N, int pairs, int dim, int inter) {
    return align256((size_t)N * dim) + align256((size_t)N * (dim / 32)) +
           align256((size_t)pairs * inter) + align256((size_t)pairs * (inter / 32));
}

void stbl_pf_sm121_bufs(void *base, int N, int pairs, int dim, int inter, const float *xq_base) {
    uint8_t *p = (uint8_t *)base;
    g_s121.in_c = p;      p += align256((size_t)N * dim);
    g_s121.in_s = p;      p += align256((size_t)N * (dim / 32));
    g_s121.mid_c = p;     p += align256((size_t)pairs * inter);
    g_s121.mid_s = p;
    g_s121.N = N;
    g_s121.pairs = pairs;
    g_s121.dim = dim;
    g_s121.inter = inter;
    g_s121.in_xbase = xq_base;
    g_s121.xqs_ptr = nullptr;
    g_s121.moe_gu = g_s121.moe_gu_fb = g_s121.moe_dn = g_s121.moe_dn_fb = 0;
    g_s121.dense_ok = g_s121.dense_grp = 0;
}

void stbl_pf_sm121_in(float *xq, const float *xn, int j0, int sn, int dim, cudaStream_t st) {
    quant_launch(g_s121.in_c + (size_t)j0 * dim, g_s121.in_s + (size_t)j0 * (dim / 32), xq, xn, (size_t)sn * dim, st);
}

void stbl_pf_sm121_gu(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *xq,
                      cudaStream_t st) {
    if (launch_moe<0>(mats, nmats, max_cols, rows, k, xq, g_s121.in_c, g_s121.in_s, st)) {
        g_s121.moe_gu++;
        return;
    }
    g_s121.moe_gu_fb++;
    stbl_pf_tree(mats, nmats, max_cols, 2, tr, rows, k, k, rows, 1, 0, st);
}

void stbl_pf_sm121_mid(float *mid, int count, int max_cols, cudaStream_t st) {
    // Only write quantized FP32 back into mid if down will fall back to stbl_pf_tree (max_cols <= 8)
    float *dst_f32 = (max_cols <= 8) ? mid : nullptr;
    quant_launch(g_s121.mid_c, g_s121.mid_s, dst_f32, mid, (size_t)count, st);
}

void stbl_pf_sm121_swiglu_mid(float *mid, const float *g, const float *u, const float *weights,
                              float limit, int inter, int rows, int max_cols, cudaStream_t st) {
    float *dst_f32 = (max_cols <= 8) ? mid : nullptr;
    const size_t nblk = (size_t)rows * (size_t)(inter / 32);
    const unsigned grid = (unsigned)((nblk + 7) / 8);
    k_sm121_swiglu_quant<<<grid, 256, 0, st>>>(g_s121.mid_c, g_s121.mid_s, dst_f32, g, u, weights, limit, inter, rows);
}

void stbl_pf_sm121_dn(const void *mats, int nmats, int max_cols, int rows, int k, int tr, const float *mid,
                      cudaStream_t st) {
    if (launch_moe<1>(mats, nmats, max_cols, rows, k, mid, g_s121.mid_c, g_s121.mid_s, st)) {
        g_s121.moe_dn++;
        return;
    }
    g_s121.moe_dn_fb++;
    stbl_pf_tree(mats, nmats, max_cols, 2, tr, rows, k, k, rows, 1, 1, st);
}

int stbl_pf_sm121_fp8_linear(float *y, const void *w, const void *s, const float *x, float *p_xqs,
                             int rows, int k, int n, int round_out, int xq_ready, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || n < 16 || rows % 64 != 0 || k % 64 != 0) {
        // If caller expected p_xqs to already be populated by our previous !xq_ready call, materialize it now.
        if (xq_ready && x == g_s121.xqs_ptr && g_s121.xqs_ptr && n == g_s121.xqs_n && k == g_s121.xqs_k) {
            const size_t tot = (size_t)n * k;
            k_sm121_dequant<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(p_xqs, g_s121.xc, g_s121.xs, tot);
            g_s121.xqs_ptr = nullptr;
        }
        return 0;
    }
    const uint8_t *xc = nullptr, *xs = nullptr;
    if (xq_ready && x == g_s121.xqs_ptr && g_s121.xqs_ptr && n == g_s121.xqs_n && k == g_s121.xqs_k) {
        xc = g_s121.xc;
        xs = g_s121.xs;
    } else if (xq_ready && g_s121.in_c && g_s121.in_xbase && k == g_s121.dim &&
               x >= g_s121.in_xbase && x < g_s121.in_xbase + (size_t)g_s121.N * g_s121.dim) {
        const size_t row0 = (size_t)(x - g_s121.in_xbase) / (size_t)k;
        xc = g_s121.in_c + row0 * k;
        xs = g_s121.in_s + row0 * (k / 32);
    } else {
        sm121_ensure_xc((size_t)n * k, st);
        quant_launch(g_s121.xc, g_s121.xs, nullptr, x, (size_t)n * k, st);
        xc = g_s121.xc;
        xs = g_s121.xs;
        if (!xq_ready && p_xqs) {
            g_s121.xqs_ptr = p_xqs;
            g_s121.xqs_n = n;
            g_s121.xqs_k = k;
        } else {
            g_s121.xqs_ptr = nullptr;
        }
    }
    launch_fp8(y, (const uint8_t *)w, (const uint8_t *)s, xc, xs, rows, 1, k, k, rows, n, round_out, st);
    g_s121.dense_ok++;
    return 1;
}

int stbl_pf_sm121_fp8_grouped(float *y, const void *w, const void *s, const float *x,
                              int ldx, int ldy, int rows, int k, int n, int round_out, int group_rows, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || n < 16 || group_rows <= 0 || rows % group_rows != 0 ||
        group_rows % 64 != 0 || k % 64 != 0 || ldx % 64 != 0)
        return 0;
    const int G = rows / group_rows;
    if (ldx != G * k || ldy != rows) return 0;
    sm121_ensure_xc((size_t)n * ldx, st);
    quant_launch(g_s121.xc, g_s121.xs, nullptr, x, (size_t)n * ldx, st);
    g_s121.xqs_ptr = nullptr;
    launch_fp8(y, (const uint8_t *)w, (const uint8_t *)s, g_s121.xc, g_s121.xs, group_rows, G, k, ldx, ldy, n, round_out, st);
    g_s121.dense_grp++;
    return 1;
}

int stbl_pf_sm121_sparse_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                              const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq,
                              const float *sink, int heads, int d, float scale, int win_floor, cudaStream_t st) {
    if (!stbl_pf_sm121_attn() || heads != 64 || d != 512 || nq <= 0) return 0;
    constexpr size_t kSm = (size_t)32 * 512 * 2 + (size_t)64 * 4 * 32 * 4 + (size_t)64 * 32 * 2;  // 69,632 B
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_sm121_sparse_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSm) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = true;
    }
    const Sm121AttnPf rows{win, kv2, kvs, picks, w, first, z0, ktop, ratio, pstride, d, win_floor, 0, 0, 0, nullptr};
    const size_t qd = (size_t)heads * d;
    k_sm121_sparse_attn<<<(unsigned)nq, 512, kSm, st>>>(out + (size_t)z0 * qd, q + (size_t)z0 * qd, rows, sink, scale);
    g_s121.attn_ok++;
    return 1;
}

void stbl_pf_sm121_end(void) {
    const char *e = getenv("STBL_PF_TIMING");
    if (e && atoi(e) > 0) {
        g_s121.pass++;
        fprintf(stderr, "stbl: sm121 pass %d: moe_gu=%ld (fb=%ld) moe_dn=%ld (fb=%ld) dense_fp8=%ld grp_fp8=%ld attn=%ld\n",
                g_s121.pass, g_s121.moe_gu, g_s121.moe_gu_fb, g_s121.moe_dn, g_s121.moe_dn_fb,
                g_s121.dense_ok, g_s121.dense_grp, g_s121.attn_ok);
    }
    // Keep borrowed PfAlloc pointers (in_c/in_s/mid_c/mid_s/in_xbase) alive across multi-pass prefill
    // (pf_alloc runs once per stbl_prefill, pf_end runs once per pass); only reset per-pass state.
    g_s121.xqs_ptr = nullptr;
    g_s121.moe_gu = g_s121.moe_gu_fb = g_s121.moe_dn = g_s121.moe_dn_fb = 0;
    g_s121.dense_ok = g_s121.dense_grp = g_s121.attn_ok = 0;
}
