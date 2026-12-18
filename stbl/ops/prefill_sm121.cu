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
#include "ops/fp4_kv.cuh"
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

struct Sm121Tile {
    uint16_t mat;
    uint16_t c0;
};

struct Sm121GuMat {
    const uint8_t *wg, *sg;
    const uint8_t *wu, *su;
    const int *xi;
    int q0;
    int n;
};

struct Sm121GuArgs {
    const Sm121GuMat *mats;
    const Sm121Tile *tiles;
    int rows, k;
    const uint8_t *xcodes, *xscales;
    const float *weights;
    float limit;
    uint8_t *mid_c, *mid_s;
    int l2_on;
};

struct Sm121MoeArgs {
    const Sm121Mat *mats;
    const Sm121Tile *tiles;
    int rows, k, ldx, ldy;
    const float *xbase;
    const uint8_t *xcodes, *xscales;
    int l2_on;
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
    // Circular upload staging buffer for fused MoE descriptors/tiles (4 MiB, lazily allocated, freed on idle)
    uint8_t *meta_d = nullptr, *meta_h = nullptr;
    size_t meta_cap = 0, meta_off = 0;
    bool idle_reg = false;

    // Cache of last !xq_ready quantization targeting p.xqs (for wq_a -> wkv reuse)
    const float *xqs_ptr = nullptr;
    int xqs_n = 0, xqs_k = 0;

    // Packed MXFP4 indexer query scratch [gn * 32 * 68 B] for k_sm121_index_score_mxf4 (0-ULP)
    uint8_t *iq_fp4 = nullptr;
    size_t iq_cap = 0;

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
    if (g_s121.meta_d) {
        (cudaFree)(g_s121.meta_d);
        g_s121.meta_d = nullptr;
    }
    if (g_s121.meta_h) {
        (cudaFreeHost)(g_s121.meta_h);
        g_s121.meta_h = nullptr;
    }
    if (g_s121.iq_fp4) {
        (cudaFree)(g_s121.iq_fp4);
        g_s121.iq_fp4 = nullptr;
    }
    g_s121.iq_cap = 0;
    g_s121.xc_cap = 0;
    g_s121.meta_cap = 0;
    g_s121.meta_off = 0;
    g_s121.xqs_ptr = nullptr;
    g_s121.in_xbase = nullptr;
    g_s121.idle_reg = false;
}

static uint8_t *sm121_stage_meta(const void *src, size_t bytes, cudaStream_t st) {
    constexpr size_t kCap = 4 * 1024 * 1024;
    if (!g_s121.meta_d) {
        if (!g_s121.idle_reg) {
            stbl_ledger_on_idle(sm121_idle);
            g_s121.idle_reg = true;
        }
        if ((cudaMalloc)(&g_s121.meta_d, kCap) != cudaSuccess || (cudaMallocHost)(&g_s121.meta_h, kCap) != cudaSuccess)
            throw std::runtime_error("sm121_stage_meta: alloc failed");
        g_s121.meta_cap = kCap;
        g_s121.meta_off = 0;
    }
    const size_t need = (bytes + 63) & ~size_t(63);
    if (g_s121.meta_off + need > g_s121.meta_cap) {
        cudaStreamSynchronize(st);
        g_s121.meta_off = 0;
    }
    uint8_t *hd = g_s121.meta_h + g_s121.meta_off;
    uint8_t *dd = g_s121.meta_d + g_s121.meta_off;
    g_s121.meta_off += need;
    memcpy(hd, src, bytes);
    cudaMemcpyAsync(dd, hd, bytes, cudaMemcpyHostToDevice, st);
    return dd;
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

__device__ __forceinline__ void mma_mxf4_k64(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if STBL_SM121_MX_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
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
    const float wt = weights ? weights[row] : 1.0f;
    const float v = bf16r(gv / (1.0f + expf(-gv)) * uv * wt);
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

// Routed MXFP4 MoE GEMM (with optional flat tile worklist to eliminate empty/oversized CTAs on heterogeneous batches):
// Y[col][row] = W_e2m1[row][k] * X_e4m3[row_idx(col)][k]^T
// BM=128, BN in {128, 64, 32, 16}, BK=KB*32 (KB=2 or KB=4 for 64B coalesced weight loads!), cp.async pipeline.
template <int OBF, int BN, int STAGES, int NTH = 256, int KB = 2>
__global__ void __launch_bounds__(NTH, 2) k_sm121_moe(Sm121MoeArgs a) {
    constexpr int BM = 128;
    constexpr int NW_N = (NTH == 256) ? 2 : 1;
    constexpr int NT = BN / (8 * NW_N);
    constexpr int WN_COLS = BN / NW_N;
    constexpr int W_STRIDE = KB * 16;   // 32B (KB=2) or 64B (KB=4)
    constexpr int X_STRIDE = KB * 32;   // 64B (KB=2) or 128B (KB=4)
    constexpr int W_C16 = KB;           // 16B chunks per W row
    constexpr int X_C16 = KB * 2;       // 16B chunks per X row
    constexpr int OFF_X = BM * W_STRIDE;
    constexpr int OFF_WS = OFF_X + BN * X_STRIDE;
    constexpr int OFF_XS = OFF_WS + BM * KB;
    constexpr int STAGE_B = (OFF_XS + BN * KB + 15) & ~15;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = (NW_N == 2) ? (warp >> 2) : 0;
    const int r0 = blockIdx.x * BM;
    int c0, z;
    if (a.tiles) {
        const Sm121Tile tl = a.tiles[blockIdx.y];
        z = (int)tl.mat;
        c0 = (int)tl.c0;
    } else {
        c0 = blockIdx.y * BN;
        z = blockIdx.z;
    }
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

    const uint64_t pol_ef = l2_pol_ef(a.l2_on);
    auto load = [&](int st, int buf) {
        const int kb0 = st * KB;
        uint8_t *base = sm + buf * STAGE_B;
        // W: 128 rows x W_STRIDE = (128 * W_C16) x 16B
        for (int i = tid; i < BM * W_C16; i += NTH) {
            const int r = i / W_C16, c = i & (W_C16 - 1);
            const int sw = (KB == 2) ? (c ^ ((r >> 1) & 1)) : (c ^ (r & 3) ^ ((r >> 2) & 1));
            cp16_l2_ef(base + r * W_STRIDE + sw * 16, M.w + ((size_t)(r0 + r) * nblk + kb0) * 16 + c * 16, pol_ef);
        }
        // X: BN rows x X_STRIDE = (BN * X_C16) x 16B
        for (int i = tid; i < BN * X_C16; i += NTH) {
            const int r = i / X_C16, c = i & (X_C16 - 1);
            const int sw = (KB == 2) ? (c ^ (r & 3) ^ ((r >> 2) & 1)) : (c ^ ((r & 3) << 1) ^ ((r >> 2) & 1));
            sm121_cp16(base + OFF_X + r * X_STRIDE + sw * 16,
                       a.xcodes + (size_t)s_row[r] * a.k + (size_t)kb0 * 32 + c * 16);
        }
        // Scales: BM x KB bytes for W, BN x KB bytes for X
        if (tid < BM) {
            if constexpr (KB == 2)
                *(uint16_t *)(base + OFF_WS + tid * 2) = *(const uint16_t *)(M.s + (size_t)(r0 + tid) * nblk + kb0);
            else
                *(uint32_t *)(base + OFF_WS + tid * 4) = *(const uint32_t *)(M.s + (size_t)(r0 + tid) * nblk + kb0);
        }
        if (tid < BN) {
            if constexpr (KB == 2)
                *(uint16_t *)(base + OFF_XS + tid * 2) = *(const uint16_t *)(a.xscales + (size_t)s_row[tid] * nblk + kb0);
            else
                *(uint32_t *)(base + OFF_XS + tid * 4) = *(const uint32_t *)(a.xscales + (size_t)s_row[tid] * nblk + kb0);
        }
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
                const int sw0 = (KB == 2) ? (kbl ^ ((ra0 >> 1) & 1)) : (kbl ^ (ra0 & 3) ^ ((ra0 >> 2) & 1));
                const int sw1 = (KB == 2) ? (kbl ^ ((ra1 >> 1) & 1)) : (kbl ^ (ra1 & 3) ^ ((ra1 >> 2) & 1));
                const uint8_t *w0 = base + ra0 * W_STRIDE + sw0 * 16;
                const uint8_t *w1 = base + ra1 * W_STRIDE + sw1 * 16;
                const uint32_t p0 = *(const uint32_t *)(w0 + (t >> 1) * 4);
                const uint32_t p1 = *(const uint32_t *)(w1 + (t >> 1) * 4);
                const uint32_t p2 = *(const uint32_t *)(w0 + 8 + (t >> 1) * 4);
                const uint32_t p3 = *(const uint32_t *)(w1 + 8 + (t >> 1) * 4);
                A[mt][0] = (__byte_perm(p0, p0 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][1] = (__byte_perm(p1, p1 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][2] = (__byte_perm(p2, p2 >> 4, sel) & 0x0f0f0f0fu) << 2;
                A[mt][3] = (__byte_perm(p3, p3 >> 4, sel) & 0x0f0f0f0fu) << 2;
                sfa[mt] = base[OFF_WS + (ra0 + 8 * (t & 1)) * KB + kbl];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int cb = wn * WN_COLS + nt * 8 + g;
                const int mask = (KB == 2) ? ((cb & 3) ^ ((cb >> 2) & 1)) : (((cb & 3) << 1) ^ ((cb >> 2) & 1));
                const uint8_t *xr = base + OFF_X + cb * X_STRIDE;
                const uint32_t b0 = *(const uint32_t *)(xr + ((kbl * 2) ^ mask) * 16 + t * 4);
                const uint32_t b1 = *(const uint32_t *)(xr + ((kbl * 2 + 1) ^ mask) * 16 + t * 4);
                const uint32_t sfb = base[OFF_XS + cb * KB + kbl];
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
                const int col = c0 + wn * WN_COLS + nt * 8 + 2 * t + (i & 1);
                if (col >= M.n) continue;
                const int row = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8;
                const size_t at = (size_t)(M.yi ? M.yi[col] : col) * a.ldy + row;
                if constexpr (OBF)
                    ((__nv_bfloat16 *)M.y)[at] = __float2bfloat16_rn(acc[mt][nt][i]);
                else
                    ((float *)M.y)[at] = bf16r(acc[mt][nt][i]);
            }
}

// Fused Gate + Up MXFP4 MoE GEMM + SwiGLU * routing weight + MXFP8 quantization straight into mid_c/mid_s!
// Supports KB=2 (BK=64) and KB=4 (BK=128, 64B coalesced weight loads, half syncs!) and parallel W_g/W_u thread split.
template <int BM, int BN, int STAGES, int NTH, int NW_M, int KB = 2>
__global__ void __launch_bounds__(NTH, 2) k_sm121_moe_gu_swiglu(Sm121GuArgs a) {
    constexpr int NW_N = (NTH / 32) / NW_M;
    constexpr int NT = BN / (8 * NW_N);
    constexpr int WN_COLS = BN / NW_N;
    constexpr int W_STRIDE = KB * 16;   // 32B (KB=2) or 64B (KB=4)
    constexpr int X_STRIDE = KB * 32;   // 64B (KB=2) or 128B (KB=4)
    constexpr int W_C16 = KB;
    constexpr int X_C16 = KB * 2;
    constexpr int W_CHUNKS = BM * W_C16;
    constexpr int OFF_WU  = BM * W_STRIDE;
    constexpr int OFF_X   = OFF_WU + BM * W_STRIDE;
    constexpr int OFF_WSG = OFF_X + BN * X_STRIDE;
    constexpr int OFF_WSU = OFF_WSG + BM * KB;
    constexpr int OFF_XS  = OFF_WSU + BM * KB;
    constexpr int STAGE_B = (OFF_XS + BN * KB + 15) & ~15;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & (NW_M - 1), wn = warp / NW_M;
    const int r0 = blockIdx.x * BM;
    const Sm121Tile tl = a.tiles[blockIdx.y];
    const Sm121GuMat &M = a.mats[tl.mat];
    const int c0 = (int)tl.c0;
    if (c0 >= M.n) return;

    extern __shared__ __align__(16) uint8_t sm[];
    __shared__ int s_row[BN];
    if (tid < BN) {
        const int col = min(c0 + tid, M.n - 1);
        s_row[tid] = M.xi[col];
    }
    __syncthreads();

    const int nblk = a.k / 32, nst = nblk / KB;
    float acc_g[2][NT][4];
    float acc_u[2][NT][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                acc_g[mt][nt][q] = 0.0f;
                acc_u[mt][nt][q] = 0.0f;
            }

    const uint64_t pol_ef = l2_pol_ef(a.l2_on);
    auto load = [&](int st, int buf) {
        const int kb0 = st * KB;
        uint8_t *base = sm + buf * STAGE_B;
        // W_gate + W_up across ALL NTH threads in parallel (no half-block idle!)
        for (int i = tid; i < 2 * W_CHUNKS; i += NTH) {
            const bool is_u = (i >= W_CHUNKS);
            const int ii = is_u ? (i - W_CHUNKS) : i;
            const int r = ii / W_C16, c = ii & (W_C16 - 1);
            const int sw = (KB == 2) ? (c ^ ((r >> 1) & 1)) : (c ^ (r & 3) ^ ((r >> 2) & 1));
            const size_t woff = ((size_t)(r0 + r) * nblk + kb0) * 16 + c * 16;
            cp16_l2_ef(base + (is_u ? OFF_WU : 0) + r * W_STRIDE + sw * 16, (is_u ? M.wu : M.wg) + woff, pol_ef);
        }
        // X: BN x X_STRIDE = (BN * X_C16) x 16B (loaded ONCE for both gate & up!)
        for (int i = tid; i < BN * X_C16; i += NTH) {
            const int r = i / X_C16, c = i & (X_C16 - 1);
            const int sw = (KB == 2) ? (c ^ (r & 3) ^ ((r >> 2) & 1)) : (c ^ ((r & 3) << 1) ^ ((r >> 2) & 1));
            sm121_cp16(base + OFF_X + r * X_STRIDE + sw * 16,
                       a.xcodes + (size_t)s_row[r] * a.k + (size_t)kb0 * 32 + c * 16);
        }
        if (tid < BM) {
            const size_t soff = (size_t)(r0 + tid) * nblk + kb0;
            if constexpr (KB == 2) {
                *(uint16_t *)(base + OFF_WSG + tid * 2) = *(const uint16_t *)(M.sg + soff);
                *(uint16_t *)(base + OFF_WSU + tid * 2) = *(const uint16_t *)(M.su + soff);
            } else {
                *(uint32_t *)(base + OFF_WSG + tid * 4) = *(const uint32_t *)(M.sg + soff);
                *(uint32_t *)(base + OFF_WSU + tid * 4) = *(const uint32_t *)(M.su + soff);
            }
        }
        if (tid < BN) {
            if constexpr (KB == 2)
                *(uint16_t *)(base + OFF_XS + tid * 2) = *(const uint16_t *)(a.xscales + (size_t)s_row[tid] * nblk + kb0);
            else
                *(uint32_t *)(base + OFF_XS + tid * 4) = *(const uint32_t *)(a.xscales + (size_t)s_row[tid] * nblk + kb0);
        }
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
            uint32_t Ag[2][4], Au[2][4], sfag[2], sfau[2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra0 = wm * 32 + mt * 16 + g, ra1 = ra0 + 8;
                const int sw0 = (KB == 2) ? (kbl ^ ((ra0 >> 1) & 1)) : (kbl ^ (ra0 & 3) ^ ((ra0 >> 2) & 1));
                const int sw1 = (KB == 2) ? (kbl ^ ((ra1 >> 1) & 1)) : (kbl ^ (ra1 & 3) ^ ((ra1 >> 2) & 1));
                const int off0 = ra0 * W_STRIDE + sw0 * 16, off1 = ra1 * W_STRIDE + sw1 * 16;
                const uint8_t *wg0 = base + off0, *wg1 = base + off1;
                const uint32_t pg0 = *(const uint32_t *)(wg0 + (t >> 1) * 4);
                const uint32_t pg1 = *(const uint32_t *)(wg1 + (t >> 1) * 4);
                const uint32_t pg2 = *(const uint32_t *)(wg0 + 8 + (t >> 1) * 4);
                const uint32_t pg3 = *(const uint32_t *)(wg1 + 8 + (t >> 1) * 4);
                Ag[mt][0] = (__byte_perm(pg0, pg0 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Ag[mt][1] = (__byte_perm(pg1, pg1 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Ag[mt][2] = (__byte_perm(pg2, pg2 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Ag[mt][3] = (__byte_perm(pg3, pg3 >> 4, sel) & 0x0f0f0f0fu) << 2;
                sfag[mt] = base[OFF_WSG + (ra0 + 8 * (t & 1)) * KB + kbl];

                const uint8_t *wu0 = base + OFF_WU + off0, *wu1 = base + OFF_WU + off1;
                const uint32_t pu0 = *(const uint32_t *)(wu0 + (t >> 1) * 4);
                const uint32_t pu1 = *(const uint32_t *)(wu1 + (t >> 1) * 4);
                const uint32_t pu2 = *(const uint32_t *)(wu0 + 8 + (t >> 1) * 4);
                const uint32_t pu3 = *(const uint32_t *)(wu1 + 8 + (t >> 1) * 4);
                Au[mt][0] = (__byte_perm(pu0, pu0 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Au[mt][1] = (__byte_perm(pu1, pu1 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Au[mt][2] = (__byte_perm(pu2, pu2 >> 4, sel) & 0x0f0f0f0fu) << 2;
                Au[mt][3] = (__byte_perm(pu3, pu3 >> 4, sel) & 0x0f0f0f0fu) << 2;
                sfau[mt] = base[OFF_WSU + (ra0 + 8 * (t & 1)) * KB + kbl];
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int cb = wn * WN_COLS + nt * 8 + g;
                const int mask = (KB == 2) ? ((cb & 3) ^ ((cb >> 2) & 1)) : (((cb & 3) << 1) ^ ((cb >> 2) & 1));
                const uint8_t *xr = base + OFF_X + cb * X_STRIDE;
                const uint32_t b0 = *(const uint32_t *)(xr + ((kbl * 2) ^ mask) * 16 + t * 4);
                const uint32_t b1 = *(const uint32_t *)(xr + ((kbl * 2 + 1) ^ mask) * 16 + t * 4);
                const uint32_t sfb = base[OFF_XS + cb * KB + kbl];
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    mma_e2_e4(acc_g[mt][nt], Ag[mt][0], Ag[mt][1], Ag[mt][2], Ag[mt][3], b0, b1, sfag[mt], sfb);
                    mma_e2_e4(acc_u[mt][nt], Au[mt][0], Au[mt][1], Au[mt][2], Au[mt][3], b0, b1, sfau[mt], sfb);
                }
            }
        }
        __syncthreads();
    }

    // Fused SwiGLU * routing weight + 32-element MXFP8 quantization (exact match to k_sm121_swiglu_quant).
    // Reuse sm[BN][BM] to stage quantized codes for 100% coalesced 16B stores into mid_c.
    auto swiglu_one = [&](float gv, float uv, float wt) -> float {
        gv = bf16r(gv);
        uv = bf16r(uv);
        if (a.limit > 0.0f) {
            uv = fminf(fmaxf(uv, -a.limit), a.limit);
            gv = fminf(gv, a.limit);
        }
        return bf16r(gv / (1.0f + expf(-gv)) * uv * wt);
    };

    const int nblk_out = a.rows >> 5;
    const int blk_out = (r0 >> 5) + wm;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
#pragma unroll
        for (int ci = 0; ci < 2; ci++) {
            const int cl = wn * WN_COLS + nt * 8 + 2 * t + ci;
            const int col = c0 + cl;
            const bool valid = (col < M.n);
            const float wt = valid ? a.weights[M.q0 + col] : 0.0f;
            const float v0 = swiglu_one(acc_g[0][nt][ci],     acc_u[0][nt][ci],     wt);
            const float v1 = swiglu_one(acc_g[0][nt][2 + ci], acc_u[0][nt][2 + ci], wt);
            const float v2 = swiglu_one(acc_g[1][nt][ci],     acc_u[1][nt][ci],     wt);
            const float v3 = swiglu_one(acc_g[1][nt][2 + ci], acc_u[1][nt][2 + ci], wt);
            float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
            am = fmaxf(am, 1e-4f);
            const float s = pow2_ceil(am * (1.0f / 448.0f));
            const uint32_t sb = (__float_as_uint(s) >> 23) & 0xffu;
            const float inv = (sb > 0 && sb < 254u) ? __uint_as_float((254u - sb) << 23) : (1.0f / s);
            uint8_t *dst = sm + cl * BM + wm * 32;
            dst[g]      = __nv_fp8_e4m3(fminf(fmaxf(v0 * inv, -448.0f), 448.0f)).__x;
            dst[g + 8]  = __nv_fp8_e4m3(fminf(fmaxf(v1 * inv, -448.0f), 448.0f)).__x;
            dst[g + 16] = __nv_fp8_e4m3(fminf(fmaxf(v2 * inv, -448.0f), 448.0f)).__x;
            dst[g + 24] = __nv_fp8_e4m3(fminf(fmaxf(v3 * inv, -448.0f), 448.0f)).__x;
            if (g == 0 && valid) a.mid_s[(size_t)(M.q0 + col) * nblk_out + blk_out] = (uint8_t)sb;
        }
    }
    __syncthreads();

    constexpr int ROW_V16 = BM / 16;
    for (int i = tid; i < BN * ROW_V16; i += NTH) {
        const int cl = i / ROW_V16, c16 = (i % ROW_V16) * 16;
        if (c0 + cl < M.n)
            *(uint4 *)(a.mid_c + (size_t)(M.q0 + c0 + cl) * a.rows + r0 + c16) = *(const uint4 *)(sm + cl * BM + c16);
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
    Sm121MoeArgs a{(const Sm121Mat *)mats, nullptr, rows, k, k, rows, xbase, xcodes, xscales, l2_policy_on()};
    if (max_cols > 64) {
        constexpr int BN = 128, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST, 256><<<grid, 256, sm, st>>>(a);
    } else if (max_cols > 32) {
        constexpr int BN = 64, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST, 256><<<grid, 256, sm, st>>>(a);
    } else {
        constexpr int BN = 32, ST = 3;
        constexpr int sm = ST * (((128 * 32 + BN * 64 + 128 * 2 + BN * 2) + 15) & ~15);
        dim3 grid(rows / 128, (max_cols + BN - 1) / BN, nmats);
        k_sm121_moe<OBF, BN, ST, 256><<<grid, 256, sm, st>>>(a);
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

template <bool Kv2Fp4 = false>
struct Sm121AttnPf {
    const float *win;
    const void *kv2;
    const float *kvs;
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
        if (r < 0) return nullptr;
        if (r < w) return slot(r);
        if constexpr (Kv2Fp4)
            return kv_tag_fp4((const uint8_t *)kv2 + (size_t)(r - w) * ((size_t)(d >> 1) + (size_t)(d >> 4)));
        else
            return (const float *)kv2 + (size_t)(r - w) * d;
    }
};

template <bool Kv2Fp4 = false>
__global__ void __launch_bounds__(512, 1)
k_sm121_sparse_attn(float *__restrict__ Out, const float *__restrict__ Q, Sm121AttnPf<Kv2Fp4> rows,
                    const float *__restrict__ Sink, float scale, int l2_on) {
    constexpr int H_CTA = 64, D = 512, WD = 4, D_PER_W = 128, BT = 32, NTH = 512;
    const uint64_t pol = l2_pol_el(l2_on);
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
                if constexpr (Kv2Fp4) {
                    if (kv_is_fp4(base)) {
                        fp4_kv_load8_bf16(kv_untag_fp4(base), c, D, dst, pol);
                    } else {
                        const float4 a = *(const float4 *)(base + c * 8);
                        const float4 b = *(const float4 *)(base + c * 8 + 4);
                        dst[0] = __floats2bfloat162_rn(a.x, a.y);
                        dst[1] = __floats2bfloat162_rn(a.z, a.w);
                        dst[2] = __floats2bfloat162_rn(b.x, b.y);
                        dst[3] = __floats2bfloat162_rn(b.z, b.w);
                    }
                } else {
                    const float4 a = *(const float4 *)(base + c * 8);
                    const float4 b = *(const float4 *)(base + c * 8 + 4);
                    dst[0] = __floats2bfloat162_rn(a.x, a.y);
                    dst[1] = __floats2bfloat162_rn(a.z, a.w);
                    dst[2] = __floats2bfloat162_rn(b.x, b.y);
                    dst[3] = __floats2bfloat162_rn(b.z, b.w);
                }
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

// Pack Engram raw rows [n, erows, 264] (each row: 256 E4M3 codes + 8 UE8M0 scales) straight into contiguous
// MXFP8 buffers (xc [n, erows*256], xs [n, erows*8]), skipping FP32 dequant + requant.
// One thread handles one 32-element block (32 bytes codes + 1 byte scale). Matches e8m0(0) == 0.0f by zeroing codes when sc == 0.
__global__ void k_sm121_engram_pack(uint8_t *__restrict__ xc, uint8_t *__restrict__ xs,
                                    const uint8_t *__restrict__ raw, int erows, int n) {
    const size_t b_per_pos = (size_t)erows * 8;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n * b_per_pos) return;
    const size_t pos = idx / b_per_pos;
    const size_t b = idx - pos * b_per_pos;
    const size_t r = b >> 3;
    const size_t sb = b & 7;
    const uint8_t *src_row = raw + (pos * (size_t)erows + r) * 264;
    const uint8_t sc = src_row[256 + sb];
    xs[idx] = sc;
    uint4 *dst4 = (uint4 *)(xc + idx * 32);
    if (sc == 0) {
        dst4[0] = make_uint4(0, 0, 0, 0);
        dst4[1] = make_uint4(0, 0, 0, 0);
    } else {
        // src_row is 8-byte aligned (264 = 33 * 8), so use uint2 (8-byte aligned) loads -> uint4 stores.
        const uint2 *src2 = (const uint2 *)(src_row + sb * 32);
        const uint2 a0 = src2[0], a1 = src2[1], a2 = src2[2], a3 = src2[3];
        dst4[0] = make_uint4(a0.x, a0.y, a1.x, a1.y);
        dst4[1] = make_uint4(a2.x, a2.y, a3.x, a3.y);
    }
}

// 2-term TF32 split (10 + 10 = 20-bit mantissa, <1e-6 relative error, effectively FP32 precision!)
__device__ __forceinline__ void f32_to_tf32_pair(float v, uint32_t &hi, uint32_t &lo) {
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi) : "f"(v));
    const float rem = v - __uint_as_float(hi);
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo) : "f"(rem));
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float &d0, float &d1, float &d2, float &d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Fused bf16->f32 + hc_pre (hc=4) + rms_norm reading hb directly in BF16. One block per position.
// Exact bit-for-bit match to k_hc_pre + k_rms_norm; eliminates d.h and d.t0 round-trips.
template <int MAX_IT>
__global__ void __launch_bounds__(256)
k_sm121_hc_pre_norm_bf16(float *__restrict__ out, float *__restrict__ pre_out,
                         const __nv_bfloat16 *__restrict__ hb, const float *__restrict__ pre,
                         const float *__restrict__ weight, int dim, float eps) {
    const int pos = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float p0 = pre[(size_t)pos * 4 + 0], p1 = pre[(size_t)pos * 4 + 1];
    const float p2 = pre[(size_t)pos * 4 + 2], p3 = pre[(size_t)pos * 4 + 3];
    const __nv_bfloat16 *h0 = hb + ((size_t)pos * 4 + 0) * dim;
    const __nv_bfloat16 *h1 = hb + ((size_t)pos * 4 + 1) * dim;
    const __nv_bfloat16 *h2 = hb + ((size_t)pos * 4 + 2) * dim;
    const __nv_bfloat16 *h3 = hb + ((size_t)pos * 4 + 3) * dim;
    float *outr = out + (size_t)pos * dim;
    float *prer = pre_out ? (pre_out + (size_t)pos * dim) : nullptr;
    float v[MAX_IT * 4];
    float ss = 0.f;
#pragma unroll
    for (int it = 0; it < MAX_IT; it++) {
        const int c = (it * 256 + tid) * 4;
        if (c < dim) {
            const uint2 u0 = *(const uint2 *)(h0 + c);
            const uint2 u1 = *(const uint2 *)(h1 + c);
            const uint2 u2 = *(const uint2 *)(h2 + c);
            const uint2 u3 = *(const uint2 *)(h3 + c);
            const float2 a0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u0.x);
            const float2 a1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u0.y);
            const float2 b0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u1.x);
            const float2 b1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u1.y);
            const float2 c0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u2.x);
            const float2 c1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u2.y);
            const float2 d0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u3.x);
            const float2 d1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u3.y);
            const float r0 = bf16r(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(p0, a0.x), __fmul_rn(p1, b0.x)), __fmul_rn(p2, c0.x)), __fmul_rn(p3, d0.x)));
            const float r1 = bf16r(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(p0, a0.y), __fmul_rn(p1, b0.y)), __fmul_rn(p2, c0.y)), __fmul_rn(p3, d0.y)));
            const float r2 = bf16r(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(p0, a1.x), __fmul_rn(p1, b1.x)), __fmul_rn(p2, c1.x)), __fmul_rn(p3, d1.x)));
            const float r3 = bf16r(__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(p0, a1.y), __fmul_rn(p1, b1.y)), __fmul_rn(p2, c1.y)), __fmul_rn(p3, d1.y)));
            v[it * 4 + 0] = r0; v[it * 4 + 1] = r1; v[it * 4 + 2] = r2; v[it * 4 + 3] = r3;
            ss += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
            if (prer) *(float4 *)(prer + c) = make_float4(r0, r1, r2, r3);
        }
    }
    __shared__ float part[8];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float t = tid < 8 ? part[tid] : 0.f;
        t = warp_sum(t);
        if (tid == 0) part[0] = rsqrtf(t / (float)dim + eps);
    }
    __syncthreads();
    const float r = part[0];
#pragma unroll
    for (int it = 0; it < MAX_IT; it++) {
        const int c = (it * 256 + tid) * 4;
        if (c < dim) {
            const float4 w = *(const float4 *)(weight + c);
            *(float4 *)(outr + c) = make_float4(
                bf16r(w.x * (v[it * 4 + 0] * r)),
                bf16r(w.y * (v[it * 4 + 1] * r)),
                bf16r(w.z * (v[it * 4 + 2] * r)),
                bf16r(w.w * (v[it * 4 + 3] * r)));
        }
    }
}

// In-place hc_post (hc=4) directly on BF16 hb: hb[p, j, c] = bf16(post[j] * x[p, c] + sum_a comb[a, j] * hb[p, a, c]).
// Bit-for-bit identical to k_hc_post + f32_to_bf16; eliminates d.res write/read and f32_to_bf16 pass.
__global__ void __launch_bounds__(256)
k_sm121_hc_post_bf16(__nv_bfloat16 *__restrict__ hb, const float *__restrict__ x,
                     const float *__restrict__ post, const float *__restrict__ comb, int dim) {
    const size_t pos = blockIdx.y;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= dim) return;
    __shared__ float s_post[4], s_comb[16];
    if (threadIdx.x < 4) s_post[threadIdx.x] = post[pos * 4 + threadIdx.x];
    if (threadIdx.x < 16) s_comb[threadIdx.x] = comb[pos * 16 + threadIdx.x];
    __syncthreads();
    const float4 xv = *(const float4 *)(x + pos * (size_t)dim + c);
    __nv_bfloat16 *hp = hb + pos * 4 * (size_t)dim + c;
    float h0[4], h1[4], h2[4], h3[4];
#pragma unroll
    for (int a = 0; a < 4; a++) {
        const uint2 u = *(const uint2 *)(hp + (size_t)a * dim);
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
        h0[a] = f0.x; h1[a] = f0.y; h2[a] = f1.x; h3[a] = f1.y;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float pj = s_post[j];
        const float c0 = s_comb[0 * 4 + j], c1 = s_comb[1 * 4 + j], c2 = s_comb[2 * 4 + j], c3 = s_comb[3 * 4 + j];
        const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h0[0]), __fmul_rn(c1, h0[1])), __fmul_rn(c2, h0[2])), __fmul_rn(c3, h0[3]));
        const float s1 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h1[0]), __fmul_rn(c1, h1[1])), __fmul_rn(c2, h1[2])), __fmul_rn(c3, h1[3]));
        const float s2 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h2[0]), __fmul_rn(c1, h2[1])), __fmul_rn(c2, h2[2])), __fmul_rn(c3, h2[3]));
        const float s3 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h3[0]), __fmul_rn(c1, h3[1])), __fmul_rn(c2, h3[2])), __fmul_rn(c3, h3[3]));
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(pj, xv.x), s0), __fadd_rn(__fmul_rn(pj, xv.y), s1));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(pj, xv.z), s2), __fadd_rn(__fmul_rn(pj, xv.w), s3));
        *(uint2 *)(hp + (size_t)j * dim) = make_uint2(*(const uint32_t *)&o0, *(const uint32_t *)&o1);
    }
}

// Fused k_pf_moe_sum + bf16_to_f32 + k_hc_post + f32_to_bf16 IN PLACE on BF16 hb (hc=4).
// Eliminates p.sub_out, d.res, and d.h round-trips (260 MB -> 80 MB per sub-chunk, bit-exact).
__global__ void __launch_bounds__(256)
k_sm121_moe_sum_hc_post_bf16(__nv_bfloat16 *__restrict__ hb, const __nv_bfloat16 *__restrict__ eo,
                             const float *__restrict__ shared, const float *__restrict__ post,
                             const float *__restrict__ comb, int dim, int K) {
    const size_t pos = blockIdx.y;
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= dim) return;
    __shared__ float s_post[4], s_comb[16];
    if (threadIdx.x < 4) s_post[threadIdx.x] = post[pos * 4 + threadIdx.x];
    if (threadIdx.x < 16) s_comb[threadIdx.x] = comb[pos * 16 + threadIdx.x];
    __syncthreads();
    const __nv_bfloat16 *ep = eo + pos * (size_t)K * dim + c;
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    for (int r = 0; r < K; r++) {
        const uint2 u = *(const uint2 *)(ep + (size_t)r * dim);
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
        v0 += f0.x; v1 += f0.y; v2 += f1.x; v3 += f1.y;
    }
    const float4 sh = *(const float4 *)(shared + pos * (size_t)dim + c);
    const float x0 = bf16r(v0 + sh.x), x1 = bf16r(v1 + sh.y), x2 = bf16r(v2 + sh.z), x3 = bf16r(v3 + sh.w);
    __nv_bfloat16 *hp = hb + pos * 4 * (size_t)dim + c;
    float h0[4], h1[4], h2[4], h3[4];
#pragma unroll
    for (int a = 0; a < 4; a++) {
        const uint2 u = *(const uint2 *)(hp + (size_t)a * dim);
        const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x);
        const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
        h0[a] = f0.x; h1[a] = f0.y; h2[a] = f1.x; h3[a] = f1.y;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float pj = s_post[j];
        const float c0 = s_comb[0 * 4 + j], c1 = s_comb[1 * 4 + j], c2 = s_comb[2 * 4 + j], c3 = s_comb[3 * 4 + j];
        const float s0 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h0[0]), __fmul_rn(c1, h0[1])), __fmul_rn(c2, h0[2])), __fmul_rn(c3, h0[3]));
        const float s1 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h1[0]), __fmul_rn(c1, h1[1])), __fmul_rn(c2, h1[2])), __fmul_rn(c3, h1[3]));
        const float s2 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h2[0]), __fmul_rn(c1, h2[1])), __fmul_rn(c2, h2[2])), __fmul_rn(c3, h2[3]));
        const float s3 = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(c0, h3[0]), __fmul_rn(c1, h3[1])), __fmul_rn(c2, h3[2])), __fmul_rn(c3, h3[3]));
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(pj, x0), s0), __fadd_rn(__fmul_rn(pj, x1), s1));
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(pj, x2), s2), __fadd_rn(__fmul_rn(pj, x3), s3));
        *(uint2 *)(hp + (size_t)j * dim) = make_uint2(*(const uint32_t *)&o0, *(const uint32_t *)&o1);
    }
}

// Single-pass split-K hc_mixes (hc=4, mix=24, K=hc*dim divisible by 32*8=256):
// Part 1: BM=64, BN=24, BK=32, split_K=8 (128 threads = 4 warps, 16 M-rows per warp).
// Shares fn [24, 32] across all 64 M-rows (4x less fn traffic) and across all 8 M-tiles at the same k_split in L2!
// Accumulates dot products [0..23] and sum(x^2) [24] into zeroed part [n_pos][65] via atomicAdd.
__global__ void __launch_bounds__(128)
k_sm121_hc_mixes_part_bf16(float *__restrict__ part, const __nv_bfloat16 *__restrict__ hb,
                           const float *__restrict__ fn, int K, int n_pos) {
    constexpr int MIX = 24, BM = 64, BK = 32, SK = 8;
    const int m0 = (int)blockIdx.x * BM;
    const int sk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp * 16;

    const int k_per = (K / SK);
    const int k_beg = sk * k_per;
    const int k_end = (sk == SK - 1) ? K : (k_beg + k_per);

    __shared__ uint32_t sA[BM][BK + 4];
    __shared__ uint32_t sB_hi[MIX][BK + 4];
    __shared__ uint32_t sB_lo[MIX][BK + 4];

    float acc[3][4] = {};
    float acc_lo[3][4] = {};
    float sq0 = 0.f, sq1 = 0.f;
    const int ar0 = tid >> 2, ac = (tid & 3) * 8;
    const int ar1 = ar0 + 32;
    const bool v0 = (m0 + ar0 < n_pos), v1 = (m0 + ar1 < n_pos);

    for (int k0 = k_beg; k0 < k_end; k0 += BK) {
        // Load A: 64 x 32 bf16 (7-bit mantissa -> ALREADY exact in 10-bit TF32 with zero truncation!)
        if (v0) {
            const uint4 u = *(const uint4 *)(hb + (size_t)(m0 + ar0) * K + k0 + ac);
            const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x);
            const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
            const float2 f2 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.z);
            const float2 f3 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.w);
            sq0 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                 + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            uint32_t *dst = &sA[ar0][ac];
            dst[0] = __float_as_uint(f0.x); dst[1] = __float_as_uint(f0.y);
            dst[2] = __float_as_uint(f1.x); dst[3] = __float_as_uint(f1.y);
            dst[4] = __float_as_uint(f2.x); dst[5] = __float_as_uint(f2.y);
            dst[6] = __float_as_uint(f3.x); dst[7] = __float_as_uint(f3.y);
        } else {
            uint32_t *dst = &sA[ar0][ac];
#pragma unroll
            for (int i = 0; i < 8; i++) dst[i] = 0u;
        }
        if (v1) {
            const uint4 u = *(const uint4 *)(hb + (size_t)(m0 + ar1) * K + k0 + ac);
            const float2 f0 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.x);
            const float2 f1 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.y);
            const float2 f2 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.z);
            const float2 f3 = __bfloat1622float2(*(const __nv_bfloat162 *)&u.w);
            sq1 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y
                 + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y * f3.y;
            uint32_t *dst = &sA[ar1][ac];
            dst[0] = __float_as_uint(f0.x); dst[1] = __float_as_uint(f0.y);
            dst[2] = __float_as_uint(f1.x); dst[3] = __float_as_uint(f1.y);
            dst[4] = __float_as_uint(f2.x); dst[5] = __float_as_uint(f2.y);
            dst[6] = __float_as_uint(f3.x); dst[7] = __float_as_uint(f3.y);
        } else {
            uint32_t *dst = &sA[ar1][ac];
#pragma unroll
            for (int i = 0; i < 8; i++) dst[i] = 0u;
        }
        // Load B: 24 x 32 f32 -> split into hi + lo TF32 pair (20-bit mantissa, zero truncation!)
        for (int idx = tid; idx < MIX * (BK / 4); idx += 128) {
            const int br = idx >> 3, bc = (idx & 7) * 4;
            const float4 v = *(const float4 *)(fn + (size_t)br * K + k0 + bc);
            f32_to_tf32_pair(v.x, sB_hi[br][bc + 0], sB_lo[br][bc + 0]);
            f32_to_tf32_pair(v.y, sB_hi[br][bc + 1], sB_lo[br][bc + 1]);
            f32_to_tf32_pair(v.z, sB_hi[br][bc + 2], sB_lo[br][bc + 2]);
            f32_to_tf32_pair(v.w, sB_hi[br][bc + 3], sB_lo[br][bc + 3]);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 8) {
            const uint32_t a0 = sA[wm + g][ks + t];
            const uint32_t a1 = sA[wm + g + 8][ks + t];
            const uint32_t a2 = sA[wm + g][ks + t + 4];
            const uint32_t a3 = sA[wm + g + 8][ks + t + 4];
#pragma unroll
            for (int nt = 0; nt < 3; nt++) {
                const uint32_t bh0 = sB_hi[nt * 8 + g][ks + t];
                const uint32_t bh1 = sB_hi[nt * 8 + g][ks + t + 4];
                mma_tf32_m16n8k8(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, bh0, bh1);
                const uint32_t bl0 = sB_lo[nt * 8 + g][ks + t];
                const uint32_t bl1 = sB_lo[nt * 8 + g][ks + t + 4];
                mma_tf32_m16n8k8(acc_lo[nt][0], acc_lo[nt][1], acc_lo[nt][2], acc_lo[nt][3], a0, a1, a2, a3, bl0, bl1);
            }
        }
        __syncthreads();
    }

    // Reduce sq0 / sq1 across the 4 threads sharing each row and store deterministically to part[(row * SK + sk) * 25 + MIX]
    sq0 += __shfl_xor_sync(0xffffffffu, sq0, 2);
    sq0 += __shfl_xor_sync(0xffffffffu, sq0, 1);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 2);
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, 1);
    if ((tid & 3) == 0) {
        if (v0) part[((size_t)(m0 + ar0) * SK + sk) * 25 + MIX] = sq0;
        if (v1) part[((size_t)(m0 + ar1) * SK + sk) * 25 + MIX] = sq1;
    }

    const int r0 = m0 + wm + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int nt = 0; nt < 3; nt++) {
        const int c0 = nt * 8 + 2 * t;
        if (r0 < n_pos) {
            part[((size_t)r0 * SK + sk) * 25 + c0]     = acc[nt][0] + acc_lo[nt][0];
            part[((size_t)r0 * SK + sk) * 25 + c0 + 1] = acc[nt][1] + acc_lo[nt][1];
        }
        if (r1 < n_pos) {
            part[((size_t)r1 * SK + sk) * 25 + c0]     = acc[nt][2] + acc_lo[nt][2];
            part[((size_t)r1 * SK + sk) * 25 + c0 + 1] = acc[nt][3] + acc_lo[nt][3];
        }
    }
}

// Part 2: Warp-per-position deterministic split-K reduction + Sinkhorn from part [n_pos][8][25] -> pre, post, comb.
__global__ void __launch_bounds__(256)
k_sm121_hc_sinkhorn(float *__restrict__ pre, float *__restrict__ post, float *__restrict__ comb,
                    const float *__restrict__ part, const float *__restrict__ scale, const float *__restrict__ base,
                    int dim, int iters, float norm_eps, float hc_eps, int n_pos) {
    constexpr int HC = 4, MIX = 24, SK = 8;
    const int K = HC * dim;
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int p = (int)blockIdx.x * 8 + warp;
    if (p >= n_pos) return;
    const float *pr = part + (size_t)p * (SK * 25);
    float val = 0.f;
    if (lane <= MIX) {
#pragma unroll
        for (int sk = 0; sk < SK; sk++) val += pr[sk * 25 + lane];
    }
    const float sq_sum = __shfl_sync(0xffffffffu, val, MIX);
    const float v_pre  = __shfl_sync(0xffffffffu, val, lane & 3);
    const float v_post = __shfl_sync(0xffffffffu, val, HC + (lane & 3));
    const float v_comb = __shfl_sync(0xffffffffu, val, 2 * HC + (lane & 15));
    const float sq = rsqrtf(sq_sum / (float)K + norm_eps);
    const int j = lane >> 2, k = lane & 3;
    if (lane < HC) {
        pre[(size_t)p * HC + lane] = 1.f / (1.f + expf(-__fadd_rn(__fmul_rn(v_pre * sq, scale[0]), base[lane]))) + hc_eps;
        post[(size_t)p * HC + lane] = 2.f / (1.f + expf(-__fadd_rn(__fmul_rn(v_post * sq, scale[1]), base[lane + HC])));
    }
    const bool on = lane < HC * HC;
    float c = on ? __fadd_rn(__fmul_rn(v_comb * sq, scale[2]), base[2 * HC + lane]) : 0.f;
    float mx = -INFINITY;
#pragma unroll
    for (int q = 0; q < HC; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, j * HC + q));
    c = expf(c - mx);
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < HC; q++) sum += __shfl_sync(0xffffffffu, c, j * HC + q);
    c = c / sum + hc_eps;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.f;
#pragma unroll
            for (int q = 0; q < HC; q++) sum += __shfl_sync(0xffffffffu, c, j * HC + q);
            c /= sum + hc_eps;
        }
        sum = 0.f;
#pragma unroll
        for (int q = 0; q < HC; q++) sum += __shfl_sync(0xffffffffu, c, q * HC + k);
        c /= sum + hc_eps;
    }
    if (on) comb[(size_t)p * HC * HC + lane] = c;
}

// High-occupancy 2-stage cp.async BF16 Tensor Core GEMM for routers (BM=32, BN=64, BK=64, 128 threads = 4 warps).
// 1x4 warp tiling (16 accumulators/thread, ~48 regs -> 4 blocks/SM!). Supports optional dual-router (w1/y1 on blockIdx.z=1)
// so current + next layer routers share x in L2 cache in a single kernel launch.
__global__ void __launch_bounds__(128)
k_sm121_bf16_gemm(float *__restrict__ y0, const __nv_bfloat16 *__restrict__ w0,
                  float *__restrict__ y1, const __nv_bfloat16 *__restrict__ w1,
                  const float *__restrict__ x, int N, int K, int M) {
    constexpr int BM = 32, BN = 64, BK = 64, SB = 72;
    const bool sec = (blockIdx.z != 0);
    const __nv_bfloat16 *w = sec ? w1 : w0;
    float *y = sec ? y1 : y0;
    const int n0 = (int)blockIdx.x * BN;
    const int m0 = (int)blockIdx.y * BM;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wn = warp * 16;
    const int g = lane >> 2, t = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sA[BM][SB];
    __shared__ __align__(16) __nv_bfloat16 sB[2][BN][SB];

    float acc[2][2][4] = {};

    // Prologue: async prefetch stage 0 of B (64 x 64 bf16 = 512 uint4 -> 4 per thread)
    auto cp_b = [&](int stg, int k0) {
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int idx = tid + it * 128;
            const int r = idx >> 3, c = (idx & 7) * 8;
            sm121_cp16(&sB[stg][r][c], w + (size_t)(n0 + r) * K + k0 + c);
        }
        sm121_cp_commit();
    };

    cp_b(0, 0);
    const int n_steps = K / BK;

    for (int step = 0; step < n_steps; step++) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int k0 = step * BK;
        if (step + 1 < n_steps) cp_b(nxt, k0 + BK);

        // Load A: 32 x 64 floats = 512 float4s -> 4 float4s per thread (128 threads)
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int idx = tid + it * 128;
            const int r = idx >> 4, c = (idx & 15) * 4;
            __nv_bfloat162 *dst2 = (__nv_bfloat162 *)&sA[r][c];
            if (m0 + r < M) {
                const float4 v = *(const float4 *)(x + (size_t)(m0 + r) * K + k0 + c);
                dst2[0] = __floats2bfloat162_rn(v.x, v.y);
                dst2[1] = __floats2bfloat162_rn(v.z, v.w);
            } else {
                const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
                dst2[0] = z; dst2[1] = z;
            }
        }
        if (step + 1 < n_steps) sm121_cp_wait<1>();
        else sm121_cp_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t a[2][4], b[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                const int rm = mi * 16;
                a[mi][0] = *(const uint32_t *)&sA[rm + g][ks + 2 * t];
                a[mi][1] = *(const uint32_t *)&sA[rm + g + 8][ks + 2 * t];
                a[mi][2] = *(const uint32_t *)&sA[rm + g][ks + 2 * t + 8];
                a[mi][3] = *(const uint32_t *)&sA[rm + g + 8][ks + 2 * t + 8];
            }
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int rn = wn + ni * 8;
                b[ni][0] = *(const uint32_t *)&sB[cur][rn + g][ks + 2 * t];
                b[ni][1] = *(const uint32_t *)&sB[cur][rn + g][ks + 2 * t + 8];
            }
#pragma unroll
            for (int mi = 0; mi < 2; mi++) {
#pragma unroll
                for (int ni = 0; ni < 2; ni++) {
                    mma_bf16(acc[mi][ni], a[mi][0], a[mi][1], a[mi][2], a[mi][3], b[ni][0], b[ni][1]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; mi++) {
        const int r0 = m0 + mi * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 2; ni++) {
            const int c0 = n0 + wn + ni * 8 + 2 * t;
            if (r0 < M) {
                y[(size_t)r0 * N + c0]     = acc[mi][ni][0];
                y[(size_t)r0 * N + c0 + 1] = acc[mi][ni][1];
            }
            if (r1 < M) {
                y[(size_t)r1 * N + c0]     = acc[mi][ni][2];
                y[(size_t)r1 * N + c0 + 1] = acc[mi][ni][3];
            }
        }
    }
}

// SM121 BF16 Tensor Core DSA Indexer Scoring:
// score[y, t] = bf16r( sum_{h=0..31} bf16r( max(bf16r(dot(q[y, h], k[t])), 0) * w[y, h] ) )
// Processes BQ queries (up to 64) against a 64-key tile per CTA so K [nk, 128] is loaded ONCE per 64 queries (64x less K traffic!)
// while Q [64, 32, 128] (1 MB) stays 100% L2-resident. 8 warps (2x4: 16 heads x 16 keys per warp), 8 acc regs/thread, 0 bank conflicts!
template <bool Fp4 = false>
__global__ void __launch_bounds__(256, 3)
k_sm121_index_score(float *__restrict__ score, size_t lds, const float *__restrict__ q, const void *__restrict__ k,
                    const float *__restrict__ w, const int *__restrict__ n, int gn, int bq, int l2_on) {
    constexpr int H = 32, D = 128, BK = 64, STR = 136;  // 136 bf16 = 272B = 68 banks -> 68%32=4 -> bijection on 32 banks!
    const uint64_t pol = l2_pol_el(l2_on);
    const int t0 = (int)blockIdx.x * BK;
    const int q0 = (int)blockIdx.y * bq;
    const int q1 = min(gn, q0 + bq);

    // Quick skip if NO query in [q0, q1) reaches key t0
    int max_nk = 0;
    for (int y = q0; y < q1; y++) max_nk = max(max_nk, n[y]);
    if (t0 >= max_nk) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wh = warp & 1, wk = warp >> 1;  // wh in 0..1 (16 heads), wk in 0..3 (16 keys)

    __shared__ __align__(16) __nv_bfloat16 sK[BK][STR];
    __shared__ __align__(16) __nv_bfloat16 sQ[H][STR];
    __shared__ float sW[H];
    __shared__ float sPart[BK];

    // Load K_tile [64, 128] ONCE for all queries in [q0, q1): 64*128 elems -> 8 x 4-elem loads per thread (Fp4: 7.53x less bytes!)
#pragma unroll
    for (int it = 0; it < 8; it++) {
        const int idx = tid + it * 256;
        const int r = idx >> 5, c = (idx & 31) * 4;
        __nv_bfloat162 *dst2 = (__nv_bfloat162 *)&sK[r][c];
        if (t0 + r < max_nk) {
            if constexpr (Fp4) {
                fp4_idxk_load4_bf16((const uint8_t *)k + (size_t)(t0 + r) * kIdxKFp4Bytes, c, dst2, pol);
            } else {
                const float4 v = *(const float4 *)((const float *)k + (size_t)(t0 + r) * D + c);
                dst2[0] = __floats2bfloat162_rn(v.x, v.y);
                dst2[1] = __floats2bfloat162_rn(v.z, v.w);
            }
        } else {
            const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
            dst2[0] = z; dst2[1] = z;
        }
    }

    for (int y = q0; y < q1; y++) {
        const int ny = n[y];
        if (t0 >= ny) continue;
        // Load Q[y] [32, 128] = 1024 float4s -> 4 per thread, plus w[y][0..31]
        const float *qy = q + (size_t)y * (H * D);
#pragma unroll
        for (int it = 0; it < 4; it++) {
            const int idx = tid + it * 256;
            const int r = idx >> 5, c = (idx & 31) * 4;
            const float4 v = *(const float4 *)(qy + (size_t)r * D + c);
            __nv_bfloat162 *dst2 = (__nv_bfloat162 *)&sQ[r][c];
            dst2[0] = __floats2bfloat162_rn(v.x, v.y);
            dst2[1] = __floats2bfloat162_rn(v.z, v.w);
        }
        if (tid < H) sW[tid] = w[(size_t)y * H + tid];
        __syncthreads();

        float acc[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < D; ks += 16) {
            const int rh = wh * 16;
            const uint32_t a0 = *(const uint32_t *)&sQ[rh + g][ks + 2 * t];
            const uint32_t a1 = *(const uint32_t *)&sQ[rh + g + 8][ks + 2 * t];
            const uint32_t a2 = *(const uint32_t *)&sQ[rh + g][ks + 2 * t + 8];
            const uint32_t a3 = *(const uint32_t *)&sQ[rh + g + 8][ks + 2 * t + 8];
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int rk = wk * 16 + ni * 8;
                const uint32_t b0 = *(const uint32_t *)&sK[rk + g][ks + 2 * t];
                const uint32_t b1 = *(const uint32_t *)&sK[rk + g][ks + 2 * t + 8];
                mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        // Exact ReLU * w[h] + reduction over all 32 heads (wh=0: heads 0..15, wh=1: heads 16..31)
        const float w0 = sW[wh * 16 + g];
        const float w1 = sW[wh * 16 + g + 8];
        float sum4[4];
#pragma unroll
        for (int ni = 0; ni < 2; ni++) {
#pragma unroll
            for (int ci = 0; ci < 2; ci++) {
                float v = bf16r(fmaxf(bf16r(acc[ni][ci]), 0.f) * w0)
                        + bf16r(fmaxf(bf16r(acc[ni][2 + ci]), 0.f) * w1);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                sum4[ni * 2 + ci] = v;
            }
        }
        if (wh == 0 && g == 0) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++)
#pragma unroll
                for (int ci = 0; ci < 2; ci++)
                    sPart[wk * 16 + ni * 8 + 2 * t + ci] = sum4[ni * 2 + ci];
        }
        __syncthreads();
        if (wh == 1 && g == 0) {
            float *sy = score + (size_t)y * lds;
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
#pragma unroll
                for (int ci = 0; ci < 2; ci++) {
                    const int kl = wk * 16 + ni * 8 + 2 * t + ci;
                    if (t0 + kl < ny) sy[t0 + kl] = bf16r(sPart[kl] + sum4[ni * 2 + ci]);
                }
            }
        }
        __syncthreads();
    }
}

// Native SM121 Blackwell MXFP4xMXFP4 Tensor Core DSA indexer (mma.m16n8k64.kind::mxf4.scale_vec::2X).
// 0-ULP bit-for-bit identical to k_sm121_index_score<true>: BK=128 keys/CTA (8 warps = 2 head halves x 4 key strips
// of 32 keys), zero FP4->BF16 key unpacking, 7.5x smaller Q traffic, 12.4 KiB smem -> max SM occupancy!
__global__ void __launch_bounds__(256)
k_sm121_index_score_mxf4(float *__restrict__ score, size_t lds, const uint8_t *__restrict__ pq,
                         const uint8_t *__restrict__ pk, const float *__restrict__ w,
                         const int *__restrict__ n_arr, int gn, int bq, int l2_pol) {
    constexpr int BK = 128;
    constexpr int STRIDE = 72;  // 68 B packed MXFP4 padded to 72 B (18 words -> bank-conflict-free)
    const int t0 = (int)blockIdx.x * BK;
    const int q0 = (int)blockIdx.y * bq;
    const int q1 = min(q0 + bq, gn);
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wh = warp & 1, wk = warp >> 1;  // wh in {0,1} (16 heads each), wk in {0..3} (32 keys each)

    int nmax = 0;
    for (int y = q0; y < q1; y++) {
        const int ny = n_arr[y];
        if (ny > nmax) nmax = ny;
    }
    if (t0 >= nmax) return;
    const int valid_k = min(BK, nmax - t0);

    __shared__ __align__(16) uint8_t sK[BK * STRIDE];     // 9,216 B
    __shared__ __align__(16) uint8_t sQ[32 * STRIDE];     // 2,304 B
    __shared__ float sW[32];                              //   128 B
    __shared__ float sPart[BK];                           //   512 B

    const uint64_t pol_k = l2_pol_el(l2_pol);
    // Load BK packed MXFP4 keys (17 uint32 words = 68 B each) directly into sK — zero dequant!
    for (int i = tid; i < BK * 17; i += 256) {
        const int r = i / 17, c = i - r * 17;
        uint32_t v = 0u;
        if (r < valid_k) {
            const uint32_t *src = (const uint32_t *)(pk + (size_t)(t0 + r) * 68) + c;
            v = ld_u32_l2(src, pol_k);
        }
        *(uint32_t *)(sK + r * STRIDE + c * 4) = v;
    }
    __syncthreads();

    for (int y = q0; y < q1; y++) {
        const int ny = n_arr[y];
        if (t0 >= ny) continue;
        // Load 32 packed MXFP4 query heads (32 * 17 = 544 words -> ~2.1 loads/thread) + 32 weights
        const uint8_t *qy = pq + (size_t)y * 32 * 68;
        for (int i = tid; i < 32 * 17; i += 256) {
            const int h = i / 17, c = i - h * 17;
            *(uint32_t *)(sQ + h * STRIDE + c * 4) = *(const uint32_t *)(qy + (size_t)h * 68 + c * 4);
        }
        if (tid < 32) sW[tid] = w[(size_t)y * 32 + tid];
        __syncthreads();

        // Preload A fragments for heads (wh*16+g, wh*16+g+8) across both ks=0,1 ONCE -> reused across 4 key tiles!
        const uint8_t *ar0 = sQ + (wh * 16 + g) * STRIDE;
        const uint8_t *ar1 = sQ + (wh * 16 + g + 8) * STRIDE;
        const uint8_t *ar_sf = (t & 1) ? ar1 : ar0;
        uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            a0[ks]  = *(const uint32_t *)(ar0 + ks * 32 + t * 4);
            a1[ks]  = *(const uint32_t *)(ar1 + ks * 32 + t * 4);
            a2[ks]  = *(const uint32_t *)(ar0 + ks * 32 + 16 + t * 4);
            a3[ks]  = *(const uint32_t *)(ar1 + ks * 32 + 16 + t * 4);
            sfa[ks] = (uint32_t)ar_sf[64 + ks * 2] | ((uint32_t)ar_sf[64 + ks * 2 + 1] << 8);
        }
        const float w0 = sW[wh * 16 + g];
        const float w1 = sW[wh * 16 + g + 8];

        float sum8[8];
#pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            const uint8_t *br = sK + (wk * 32 + ni * 8 + g) * STRIDE;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const uint32_t b0 = *(const uint32_t *)(br + ks * 32 + t * 4);
                const uint32_t b1 = *(const uint32_t *)(br + ks * 32 + 16 + t * 4);
                const uint32_t sfb = (uint32_t)br[64 + ks * 2] | ((uint32_t)br[64 + ks * 2 + 1] << 8);
                mma_mxf4_k64(acc, a0[ks], a1[ks], a2[ks], a3[ks], b0, b1, sfa[ks], sfb);
            }
#pragma unroll
            for (int ci = 0; ci < 2; ci++) {
                float v = bf16r(fmaxf(bf16r(acc[ci]), 0.f) * w0)
                        + bf16r(fmaxf(bf16r(acc[2 + ci]), 0.f) * w1);
                v += __shfl_xor_sync(0xffffffffu, v, 4);
                v += __shfl_xor_sync(0xffffffffu, v, 8);
                v += __shfl_xor_sync(0xffffffffu, v, 16);
                sum8[ni * 2 + ci] = v;
            }
        }
        if (wh == 0 && g == 0) {
#pragma unroll
            for (int ni = 0; ni < 4; ni++)
#pragma unroll
                for (int ci = 0; ci < 2; ci++)
                    sPart[wk * 32 + ni * 8 + 2 * t + ci] = sum8[ni * 2 + ci];
        }
        __syncthreads();
        if (wh == 1 && g == 0) {
            float *sy = score + (size_t)y * lds;
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
#pragma unroll
                for (int ci = 0; ci < 2; ci++) {
                    const int kl = wk * 32 + ni * 8 + 2 * t + ci;
                    if (t0 + kl < ny) sy[t0 + kl] = bf16r(sPart[kl] + sum8[ni * 2 + ci]);
                }
            }
        }
        __syncthreads();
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

// Fused routed MoE batch: whole-expert bucketed Gate+Up+SwiGLU+MXFP8-quant (BM=64, BN=128/64/32/16 -> 1x weight reads!)
// followed by whole-expert bucketed Down (BM=128, BN=128/64/32/16). Single H2D metadata upload per batch, 0 wasted CTAs!
static int pf_sm121_moe_batch_impl(int ne, const uint8_t *const *slot,
                                   size_t w0_at, size_t s0_at, size_t w1_at, size_t s1_at, size_t w2_at, size_t s2_at,
                                   const uint8_t *const *s0_ptr, const uint8_t *const *s1_ptr, const uint8_t *const *s2_ptr,
                                   const int *q0, const int *cnt, const int *xi, const int *yi, const float *wts,
                                   void *eo, const float *mid_base, float limit, int dim, int inter, cudaStream_t st) {
    if (!stbl_pf_sm121_moe() || ne <= 0 || ne > 512 || inter % 128 != 0 || dim % 128 != 0 || inter % 64 != 0 || dim % 64 != 0)
        return 0;

    Sm121GuMat gu_h[512];
    Sm121Mat dn_h[512];
    Sm121Tile t128[2048], t64[1024], t32[1024], t16[1024];
    int n128 = 0, n64 = 0, n32 = 0, n16 = 0;

    // Whole-expert bucketing: each expert keeps its MINIMUM weight-read count ceil(n / 128) (never split a 75-tok
    // expert into 64+16 which would double weight bandwidth!). Same tiles work for BOTH GU and DN!
    for (int g = 0; g < ne; g++) {
        const uint8_t *w = slot[g];
        const int n = cnt[g], q = q0[g];
        gu_h[g] = {w + w0_at, s0_ptr ? s0_ptr[g] : w + s0_at, w + w1_at, s1_ptr ? s1_ptr[g] : w + s1_at, xi + q, q, n};
        dn_h[g] = {w + w2_at, s2_ptr ? s2_ptr[g] : w + s2_at, mid_base + (size_t)q * inter, nullptr, eo, yi + q, n};
        if (n <= 0) continue;
        if (n > 64) {
            for (int c = 0; c < n; c += 128) {
                if (n128 >= 2048) return 0;
                t128[n128++] = {(uint16_t)g, (uint16_t)c};
            }
        } else if (n > 32) {
            if (n64 >= 1024) return 0;
            t64[n64++] = {(uint16_t)g, 0};
        } else if (n > 16) {
            if (n32 >= 1024) return 0;
            t32[n32++] = {(uint16_t)g, 0};
        } else {
            if (n16 >= 1024) return 0;
            t16[n16++] = {(uint16_t)g, 0};
        }
    }

    // Pack gu_h, dn_h, and all 4 tile lists into ONE contiguous staged H2D transfer!
    const size_t sz_gu = (size_t)ne * sizeof(Sm121GuMat);
    const size_t off_dn = (sz_gu + 15) & ~size_t(15);
    const size_t sz_dn = (size_t)ne * sizeof(Sm121Mat);
    const size_t off_t128 = (off_dn + sz_dn + 15) & ~size_t(15);
    const size_t off_t64  = off_t128 + (size_t)n128 * sizeof(Sm121Tile);
    const size_t off_t32  = off_t64  + (size_t)n64  * sizeof(Sm121Tile);
    const size_t off_t16  = off_t32  + (size_t)n32  * sizeof(Sm121Tile);
    const size_t tot_b    = off_t16  + (size_t)n16  * sizeof(Sm121Tile);

    uint8_t pack[512 * (sizeof(Sm121GuMat) + sizeof(Sm121Mat)) + 5120 * sizeof(Sm121Tile) + 64];
    memcpy(pack, gu_h, sz_gu);
    memcpy(pack + off_dn, dn_h, sz_dn);
    if (n128) memcpy(pack + off_t128, t128, (size_t)n128 * sizeof(Sm121Tile));
    if (n64)  memcpy(pack + off_t64,  t64,  (size_t)n64  * sizeof(Sm121Tile));
    if (n32)  memcpy(pack + off_t32,  t32,  (size_t)n32  * sizeof(Sm121Tile));
    if (n16)  memcpy(pack + off_t16,  t16,  (size_t)n16  * sizeof(Sm121Tile));
    uint8_t *base_d = sm121_stage_meta(pack, tot_b, st);

    const Sm121GuMat *gu_d = (const Sm121GuMat *)base_d;
    const Sm121Mat   *dn_d = (const Sm121Mat *)(base_d + off_dn);
    const Sm121Tile  *d128 = (const Sm121Tile *)(base_d + off_t128);
    const Sm121Tile  *d64  = (const Sm121Tile *)(base_d + off_t64);
    const Sm121Tile  *d32  = (const Sm121Tile *)(base_d + off_t32);
    const Sm121Tile  *d16  = (const Sm121Tile *)(base_d + off_t16);

    Sm121GuArgs ga{gu_d, nullptr, inter, dim, g_s121.in_c, g_s121.in_s, wts, limit, g_s121.mid_c, g_s121.mid_s, l2_policy_on()};
    const bool k4 = (dim % 128 == 0 && inter % 128 == 0);
    if (n128 > 0) {
        if (k4) {
            constexpr int BM = 64, BN = 128, ST = 2, KB = 4;
            constexpr int sm = ST * (((BM * KB * 16 * 2 + BN * KB * 32 + BM * KB * 2 + BN * KB) + 15) & ~15);
            static bool set = (cudaFuncSetAttribute(k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 2, KB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm), true);
            (void)set;
            ga.tiles = d128;
            k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 2, KB><<<dim3((unsigned)(inter / BM), (unsigned)n128), 256, sm, st>>>(ga);
        } else {
            constexpr int BM = 64, BN = 128, ST = 3, KB = 2;
            constexpr int sm = ST * (((BM * KB * 16 * 2 + BN * KB * 32 + BM * KB * 2 + BN * KB) + 15) & ~15);
            ga.tiles = d128;
            k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 2, KB><<<dim3((unsigned)(inter / BM), (unsigned)n128), 256, sm, st>>>(ga);
        }
    }
    if (n64 > 0) {
        constexpr int BM = 128, BN = 64, ST = 2, KB = 4;
        constexpr int sm = ST * (((BM * KB * 16 * 2 + BN * KB * 32 + BM * KB * 2 + BN * KB) + 15) & ~15);
        static bool set = (cudaFuncSetAttribute(k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 4, KB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm), true);
        (void)set;
        ga.tiles = d64;
        k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 4, KB><<<dim3((unsigned)(inter / BM), (unsigned)n64), 256, sm, st>>>(ga);
    }
    if (n32 > 0) {
        constexpr int BM = 128, BN = 32, ST = 2, KB = 4;
        constexpr int sm = ST * (((BM * KB * 16 * 2 + BN * KB * 32 + BM * KB * 2 + BN * KB) + 15) & ~15);
        ga.tiles = d32;
        k_sm121_moe_gu_swiglu<BM, BN, ST, 256, 4, KB><<<dim3((unsigned)(inter / BM), (unsigned)n32), 256, sm, st>>>(ga);
    }
    if (n16 > 0) {
        constexpr int BM = 64, BN = 16, ST = 3, KB = 4;
        constexpr int sm = ST * (((BM * KB * 16 * 2 + BN * KB * 32 + BM * KB * 2 + BN * KB) + 15) & ~15);
        ga.tiles = d16;
        k_sm121_moe_gu_swiglu<BM, BN, ST, 128, 2, KB><<<dim3((unsigned)(inter / BM), (unsigned)n16), 128, sm, st>>>(ga);
    }
    g_s121.moe_gu++;

    Sm121MoeArgs da{dn_d, nullptr, dim, inter, inter, dim, mid_base, g_s121.mid_c, g_s121.mid_s, l2_policy_on()};
    if (n128 > 0) {
        if (k4) {
            constexpr int BN = 128, ST = 2, KB = 4;
            constexpr int sm = ST * (((128 * KB * 16 + BN * KB * 32 + 128 * KB + BN * KB) + 15) & ~15);
            static bool set = (cudaFuncSetAttribute(k_sm121_moe<1, BN, ST, 256, KB>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm), true);
            (void)set;
            da.tiles = d128;
            k_sm121_moe<1, BN, ST, 256, KB><<<dim3((unsigned)(dim / 128), (unsigned)n128), 256, sm, st>>>(da);
        } else {
            constexpr int BN = 128, ST = 3, KB = 2;
            constexpr int sm = ST * (((128 * KB * 16 + BN * KB * 32 + 128 * KB + BN * KB) + 15) & ~15);
            da.tiles = d128;
            k_sm121_moe<1, BN, ST, 256, KB><<<dim3((unsigned)(dim / 128), (unsigned)n128), 256, sm, st>>>(da);
        }
    }
    if (n64 > 0) {
        constexpr int BN = 64, ST = 2, KB = 4;
        constexpr int sm = ST * (((128 * KB * 16 + BN * KB * 32 + 128 * KB + BN * KB) + 15) & ~15);
        da.tiles = d64;
        k_sm121_moe<1, BN, ST, 256, KB><<<dim3((unsigned)(dim / 128), (unsigned)n64), 256, sm, st>>>(da);
    }
    if (n32 > 0) {
        constexpr int BN = 32, ST = 2, KB = 4;
        constexpr int sm = ST * (((128 * KB * 16 + BN * KB * 32 + 128 * KB + BN * KB) + 15) & ~15);
        da.tiles = d32;
        k_sm121_moe<1, BN, ST, 256, KB><<<dim3((unsigned)(dim / 128), (unsigned)n32), 256, sm, st>>>(da);
    }
    if (n16 > 0) {
        constexpr int BN = 16, ST = 3, KB = 4;
        constexpr int sm = ST * (((128 * KB * 16 + BN * KB * 32 + 128 * KB + BN * KB) + 15) & ~15);
        da.tiles = d16;
        k_sm121_moe<1, BN, ST, 128, KB><<<dim3((unsigned)(dim / 128), (unsigned)n16), 128, sm, st>>>(da);
    }
    g_s121.moe_dn++;
    return 1;
}

int stbl_pf_sm121_moe_batch(int ne, const uint8_t *const *slot,
                            size_t w0_at, size_t s0_at, size_t w1_at, size_t s1_at, size_t w2_at, size_t s2_at,
                            const int *q0, const int *cnt, const int *xi, const int *yi, const float *wts,
                            void *eo, const float *mid_base, float limit, int dim, int inter, cudaStream_t st) {
    return pf_sm121_moe_batch_impl(ne, slot, w0_at, s0_at, w1_at, s1_at, w2_at, s2_at,
                                   nullptr, nullptr, nullptr, q0, cnt, xi, yi, wts, eo, mid_base, limit, dim, inter, st);
}

int stbl_pf_sm121_moe_batch_s(int ne, const uint8_t *const *slot,
                              size_t w0_at, size_t w1_at, size_t w2_at,
                              const uint8_t *const *s0, const uint8_t *const *s1, const uint8_t *const *s2,
                              const int *q0, const int *cnt, const int *xi, const int *yi, const float *wts,
                              void *eo, const float *mid_base, float limit, int dim, int inter, cudaStream_t st) {
    return pf_sm121_moe_batch_impl(ne, slot, w0_at, 0, w1_at, 0, w2_at, 0,
                                   s0, s1, s2, q0, cnt, xi, yi, wts, eo, mid_base, limit, dim, inter, st);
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

int stbl_pf_sm121_engram_fp8(float *y, const void *w, const void *s, const void *eng_raw,
                             int rows, int erows, int n, int round_out, cudaStream_t st) {
    const int k = erows * 256;
    if (!stbl_pf_sm121_dense() || n < 16 || erows <= 0 || rows % 64 != 0 || k % 64 != 0) return 0;
    sm121_ensure_xc((size_t)n * k, st);
    const size_t nblk = (size_t)n * (size_t)erows * 8;
    k_sm121_engram_pack<<<(unsigned)((nblk + 255) / 256), 256, 0, st>>>(
        g_s121.xc, g_s121.xs, (const uint8_t *)eng_raw, erows, n);
    g_s121.xqs_ptr = nullptr;
    launch_fp8(y, (const uint8_t *)w, (const uint8_t *)s, g_s121.xc, g_s121.xs, rows, 1, k, k, rows, n, round_out, st);
    g_s121.dense_ok++;
    return 1;
}

int stbl_pf_sm121_swiglu_fp8(float *y, const void *w, const void *s, const float *g, const float *u,
                             float limit, int rows, int k, int n, int round_out, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || n < 16 || rows % 64 != 0 || k % 64 != 0) return 0;
    sm121_ensure_xc((size_t)n * k, st);
    const size_t nblk = ((size_t)n * (size_t)k) >> 5;
    k_sm121_swiglu_quant<<<(unsigned)((nblk + 7) / 8), 256, 0, st>>>(
        g_s121.xc, g_s121.xs, nullptr, g, u, nullptr, limit, k, n);
    g_s121.xqs_ptr = nullptr;
    launch_fp8(y, (const uint8_t *)w, (const uint8_t *)s, g_s121.xc, g_s121.xs, rows, 1, k, k, rows, n, round_out, st);
    g_s121.dense_ok++;
    return 1;
}

int stbl_pf_sm121_hc_pre_norm_bf16(float *out, float *pre_out, const void *hb, const float *pre,
                                   const float *weight, int hc, int dim, float eps, int n_pos, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || hc != 4 || dim <= 0 || dim > 8192 || (dim & 3) != 0) return 0;
    if (dim <= 5120)
        k_sm121_hc_pre_norm_bf16<5><<<(unsigned)n_pos, 256, 0, st>>>(
            out, pre_out, (const __nv_bfloat16 *)hb, pre, weight, dim, eps);
    else
        k_sm121_hc_pre_norm_bf16<8><<<(unsigned)n_pos, 256, 0, st>>>(
            out, pre_out, (const __nv_bfloat16 *)hb, pre, weight, dim, eps);
    return 1;
}

int stbl_pf_sm121_hc_post_bf16(void *hb, const float *x, const float *post, const float *comb,
                               int hc, int dim, int n_pos, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || hc != 4 || dim <= 0 || (dim & 3) != 0) return 0;
    const unsigned gx = (unsigned)((dim / 4 + 255) / 256);
    k_sm121_hc_post_bf16<<<dim3(gx, (unsigned)n_pos), 256, 0, st>>>(
        (__nv_bfloat16 *)hb, x, post, comb, dim);
    return 1;
}

int stbl_pf_sm121_moe_sum_hc_post_bf16(void *hb, const void *eo, const float *shared, const float *post,
                                       const float *comb, int hc, int dim, int K, int n_pos, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || hc != 4 || dim <= 0 || (dim & 3) != 0) return 0;
    const unsigned gx = (unsigned)((dim / 4 + 255) / 256);
    k_sm121_moe_sum_hc_post_bf16<<<dim3(gx, (unsigned)n_pos), 256, 0, st>>>(
        (__nv_bfloat16 *)hb, (const __nv_bfloat16 *)eo, shared, post, comb, dim, K);
    return 1;
}

int stbl_pf_sm121_hc_mixes_bf16(float *pre, float *post, float *comb, const void *hb, const float *fn,
                                const float *scale, const float *base, int hc, int dim, int iters,
                                float norm_eps, float hc_eps, int n_pos, float *part, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || hc != 4 || (hc * dim) % 256 != 0 || n_pos <= 0 || !part) return 0;
    dim3 grid((unsigned)((n_pos + 63) / 64), 8);
    k_sm121_hc_mixes_part_bf16<<<grid, 128, 0, st>>>(part, (const __nv_bfloat16 *)hb, fn, hc * dim, n_pos);
    k_sm121_hc_sinkhorn<<<(unsigned)((n_pos + 7) / 8), 256, 0, st>>>(
        pre, post, comb, part, scale, base, dim, iters, norm_eps, hc_eps, n_pos);
    return 1;
}

int stbl_pf_sm121_bf16_gemm(float *y, const void *w_bf16, const float *x_f32, int rows, int k, int n, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || n < 16 || rows % 64 != 0 || k % 64 != 0) return 0;
    dim3 grid((unsigned)(rows / 64), (unsigned)((n + 31) / 32), 1);
    k_sm121_bf16_gemm<<<grid, 128, 0, st>>>(y, (const __nv_bfloat16 *)w_bf16, nullptr, nullptr, x_f32, rows, k, n);
    return 1;
}

int stbl_pf_sm121_bf16_gemm2(float *y0, const void *w0_bf16, float *y1, const void *w1_bf16,
                             const float *x_f32, int rows, int k, int n, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || n < 16 || rows % 64 != 0 || k % 64 != 0) return 0;
    dim3 grid((unsigned)(rows / 64), (unsigned)((n + 31) / 32), 2);
    k_sm121_bf16_gemm<<<grid, 128, 0, st>>>(
        y0, (const __nv_bfloat16 *)w0_bf16, y1, (const __nv_bfloat16 *)w1_bf16, x_f32, rows, k, n);
    return 1;
}

int stbl_pf_sm121_index_score(float *score, size_t lds, const float *q, const float *k, const float *w,
                              const int *n, int maxn, int heads, int gn, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || heads != 32 || gn <= 0 || maxn <= 0) return 0;
    const int nkb = (maxn + 63) / 64;
    // Choose BQ so grid saturates all SMs while maximizing K reuse across queries (up to 64x less K traffic!)
    const int bq = (nkb >= 64) ? 64 : (nkb >= 32 ? 32 : 16);
    dim3 grid((unsigned)nkb, (unsigned)((gn + bq - 1) / bq));
    k_sm121_index_score<false><<<grid, 256, 0, st>>>(score, lds, q, k, w, n, gn, bq, l2_policy_on());
    return 1;
}

static bool idx_mxf4_on() {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("STBL_IDX_MXF4");
        v = (!e || !e[0]) ? 1 : (atoi(e) != 0 ? 1 : 0);
    }
    return v != 0 && sm121_hw_ok();
}

int stbl_pf_sm121_index_score_fp4(float *score, size_t lds, const float *q, const void *k_fp4, const float *w,
                                  const int *n, int maxn, int heads, int gn, cudaStream_t st) {
    if (!stbl_pf_sm121_dense() || heads != 32 || gn <= 0 || maxn <= 0) return 0;
    if (idx_mxf4_on()) {
        const size_t q_bytes = (size_t)gn * 32 * 68;
        if (q_bytes > g_s121.iq_cap) {
            if (g_s121.iq_fp4) (cudaFree)(g_s121.iq_fp4), g_s121.iq_fp4 = nullptr;
            const size_t min_cap = (size_t)256 * 32 * 68;
            const size_t cap = q_bytes > min_cap ? q_bytes : min_cap;
            if ((cudaMalloc)(&g_s121.iq_fp4, cap) != cudaSuccess) {
                g_s121.iq_cap = 0;
                goto bf16_fallback;
            }
            g_s121.iq_cap = cap;
            if (!g_s121.idle_reg) {
                stbl_ledger_on_idle(sm121_idle);
                g_s121.idle_reg = true;
            }
        }
        stbl_pack_mxfp4_rows(g_s121.iq_fp4, q, gn * 32, 128, st);
        const int nkb = (maxn + 127) / 128;
        const int bq = (nkb >= 64) ? 64 : (nkb >= 32 ? 32 : 16);
        dim3 grid((unsigned)nkb, (unsigned)((gn + bq - 1) / bq));
        k_sm121_index_score_mxf4<<<grid, 256, 0, st>>>(score, lds, g_s121.iq_fp4, (const uint8_t *)k_fp4, w, n, gn, bq, l2_policy_on());
        return 1;
    }
bf16_fallback:;
    const int nkb = (maxn + 63) / 64;
    const int bq = (nkb >= 64) ? 64 : (nkb >= 32 ? 32 : 16);
    dim3 grid((unsigned)nkb, (unsigned)((gn + bq - 1) / bq));
    k_sm121_index_score<true><<<grid, 256, 0, st>>>(score, lds, q, k_fp4, w, n, gn, bq, l2_policy_on());
    return 1;
}

int stbl_pf_sm121_sparse_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                              const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq,
                              const float *sink, int heads, int d, float scale, int win_floor, cudaStream_t st) {
    if (!stbl_pf_sm121_attn() || heads != 64 || d != 512 || nq <= 0) return 0;
    constexpr size_t kSm = (size_t)32 * 512 * 2 + (size_t)64 * 4 * 32 * 4 + (size_t)64 * 32 * 2;  // 69,632 B
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_sm121_sparse_attn<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSm) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = true;
    }
    const Sm121AttnPf<false> rows{win, kv2, kvs, picks, w, first, z0, ktop, ratio, pstride, d, win_floor, 0, 0, 0, nullptr};
    const size_t qd = (size_t)heads * d;
    k_sm121_sparse_attn<false><<<(unsigned)nq, 512, kSm, st>>>(out + (size_t)z0 * qd, q + (size_t)z0 * qd, rows, sink, scale, l2_policy_on());
    g_s121.attn_ok++;
    return 1;
}

int stbl_pf_sm121_sparse_attn_fp4(float *out, const float *q, const float *win, int w, const void *kv2_fp4, const float *kvs,
                                  const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq,
                                  const float *sink, int heads, int d, float scale, int win_floor, cudaStream_t st) {
    if (!stbl_pf_sm121_attn() || heads != 64 || d != 512 || nq <= 0) return 0;
    constexpr size_t kSm = (size_t)32 * 512 * 2 + (size_t)64 * 4 * 32 * 4 + (size_t)64 * 32 * 2;  // 69,632 B
    static bool granted = false;
    if (!granted) {
        if (cudaFuncSetAttribute(k_sm121_sparse_attn<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSm) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        granted = true;
    }
    const Sm121AttnPf<true> rows{win, kv2_fp4, kvs, picks, w, first, z0, ktop, ratio, pstride, d, win_floor, 0, 0, 0, nullptr};
    const size_t qd = (size_t)heads * d;
    k_sm121_sparse_attn<true><<<(unsigned)nq, 512, kSm, st>>>(out + (size_t)z0 * qd, q + (size_t)z0 * qd, rows, sink, scale, l2_policy_on());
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
