// GLM-5.3-Flash's vision tower kernels (vision.h): the official forward's own steps (Transformers 671aa77 modeling_glm5_next.py
// 1525-1887), each rounding to BF16 where the official op's output does; where the official order is not fixed by its source
// (the GEMMs' sums: cuBLAS / cuDNN pick them; the reductions' trees) the kernels keep one order and the checks compare within the
// official forms' own differences (measured on the official implementation).
//   linear        the BF16 MMA (mma.sync m16n8k16, fp32 accumulate) over k in chunks of 16 in order from +0, the last chunk padded
//                 with zeros when k % 16 == 8; bias added in fp32, BF16 once (cuBLAS' fused bias epilogue); a convolution's bias
//                 after its own rounding (torch adds it as an op of its own)
//   RMSNorm       x fp32; v = (sum of x^2) / dim: each lane its values in order, then the warp's xor tree; rsqrtf(v + eps) (torch's
//                 rsqrt on the GPU); bf16(x r); bf16(w x that) (BF16 x BF16, the product in fp32 rounded once)
//   SwiGLU        min(gate, limit), clamp(up, -limit, limit) (exact on BF16 values); silu = x / (1 + expf(-x)) (torch's SiLU kernel,
//                 opmath fp32), bf16; the product of two BF16 values, bf16
//   attention     (stbl_gv_attn64, head dim 64) per query row the arithmetic of models/qwen4_exp/kernels_vattn.cu kva_mma in mode 3
//                 (FlashAttention-2's order and forms: key tiles of 64 from the segment's last to its first, the same MMA chains, the
//                 same lane sums and shuffles, the same exp2f and roundings: that code's text with kC = 4, kForm = 1): its output bit for
//                 bit, which stbl_gv_attn_check measures. What differs is the data's way in: a block is 128 queries (8 warps of 16 rows:
//                 each warp's rows the same 16 as in mode 3, whose blocks are 64), so a key tile is read once for 128 queries; q, k, v
//                 come from a packed BF16 copy [3][heads][n][64] (kg_pack_qkv, or kg_qkrope_pack with the q / k norms and the RoPE: the
//                 BF16 values of the fp32 rows, exact) by 16-byte loads, the next tile read into registers while this one is computed
//                 and stored into a second shared tile (one barrier a tile); K and V kept [key][dim], their MMA fragments by ldmatrix
//                 (V's transposed): the same operands as mode 3's
//   linear        (tiled) its fragments by ldmatrix (the same operands); kind 3 a SwiGLU pair in the epilogue (gate and up rows
//                 interleaved by 8 at load: a thread holds both of a column)
//   LayerNorm     torch's vectorized Welford form (models/qwen4_exp/kernels_vision.cu kv_layernorm with the arms the Qwen tower's
//                 checks chose for torch 2.14: fused multiply-adds as nvcc contracts them, 128 threads a row, the other side first
//                 in each combine), eps a parameter
// A compile unit of its own, linked after every other unit (stbl/Makefile GLM_VISION_LAST); nothing here runs for a text request.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <chrono>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ops/common.cuh"
#include "models/glm5_next/vision.h"
#include "models/qwen4_exp/vision.h"

namespace {

__device__ __forceinline__ float kg_bfw(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
// two BF16 values (exact in fp32) into a bf16x2 register, the lower k first
__device__ __forceinline__ uint32_t kg_pack(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

__device__ __forceinline__ void kg_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct KgG {
    float *y;
    const float *x, *res;
    const uint16_t *w, *bias;
    int rows, k, n;
    float limit;  // kind 3: the SwiGLU's
    int group;    // the tiled form's raster: 1 the N tiles of an M tile one after another; g > 1 g M tiles over every N tile in turn
    const uint16_t *xb;  // the tiled form with a BF16 input (stbl_gv_linear_b): x [n][k] as BF16 bits in place of x
    uint16_t *yb;        // kind 3 into BF16 bits (stbl_gv_linear_b with a BF16 output) in place of y
};

// cp.async (sm_80+, PTX ISA 7.0; the form stbl/pf_fp8gemm.cu q8_cp16 uses): 16 bytes global -> shared without registers; src-size 0
// writes 16 zero bytes (rows past the end, as the register path's zero chunks). kg_cp_wait<N>: until at most N groups are pending.
__device__ __forceinline__ void kg_cp16(void *smem, const void *gmem, bool in) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(gmem), "r"(in ? 16 : 0));
}
__device__ __forceinline__ void kg_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void kg_cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void kg_cp_wait0() { kg_cp_wait<0>(); }
// named barriers (sync waits until n threads arrived at barrier id, arrive arrives without waiting; ids 1 .. 15, 0 is __syncthreads'),
// with the memory ordering of a barrier for the threads taking part. The two groups of 4 warps run different barrier instructions on
// the same id, so the forms without .aligned (barrier.sync / barrier.arrive): bar.sync / bar.arrive are barrier.*.aligned, which asks
// every thread of the CTA to run the same instruction. kAligned (variant 17): the .aligned forms, as variant 10 had them.
template <bool kAligned = false>
__device__ __forceinline__ void kg_bar_sync(int id, int n) {
    if (kAligned) asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
    else asm volatile("barrier.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
template <bool kAligned = false>
__device__ __forceinline__ void kg_bar_arrive(int id, int n) {
    if (kAligned) asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
    else asm volatile("barrier.arrive %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// the clamped SwiGLU of one gate and one up value (BF16 values): Glm5NextVisionMLP / PatchMerger 1536-1542, 1557-1565
__device__ __forceinline__ float kg_swiglu1(float gate, float up, float limit) {
    const float g = fminf(gate, limit), u = fmaxf(fminf(up, limit), -limit);
    return bf16r(__fmul_rn(bf16r(__fdiv_rn(g, __fadd_rn(1.f, expf(-g)))), u));
}

// ldmatrix (m8n8, b16, from shared memory): x4 four 8 x 8 matrices, each lane giving one row's address (lane l: matrix l / 8, its row
// l % 8); a lane (g, t) = (lane / 4, lane % 4) gets of matrix j the pair at row g, columns 2 t, 2 t + 1 in register j: for the MMA's A tile
// (rows 0-7 / 8-15 x columns 0-7 / 8-15 in the order 0, 1, 2, 3 = (r 0-7, c 0-7), (r 8-15, c 0-7), (r 0-7, c 8-15), (r 8-15, c 8-15))
// exactly the a0 .. a3 the MMA reads; for B two n-tiles of 8 rows x (k 0-7, k 8-15)
__device__ __forceinline__ void kg_ldm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
// the same, each matrix transposed: lane (g, t) gets of matrix j the pair (rows 2t, 2t + 1; column g), row 2t in the low half
__device__ __forceinline__ void kg_ldm4t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

// kind 0 bf16(bf16(acc) + bias); 1 bf16(acc + bias) (bf16(acc) without a bias); 2 that, then bf16(that + res)
template <int kKind>
__device__ __forceinline__ float kg_epi(const KgG &g, float acc, int m, int r) {
    if (kKind == 0) return bf16r(__fadd_rn(bf16r(acc), kg_bfw(g.bias[r])));
    const float t = g.bias ? bf16r(__fadd_rn(acc, kg_bfw(g.bias[r]))) : bf16r(acc);
    return kKind == 1 ? t : bf16r(__fadd_rn(t, g.res[(size_t)m * g.rows + r]));
}

// ---------------------------------------------------------------------------------------------------- the one-warp form
// The Qwen tower's kv_gemm (BF16 branch) with the zero-padded last chunk: a block 64 output rows on x, 16 positions on y; a warp
// 8 rows x 16 positions; the MMA chain over k in chunks of 16 in order. Kept as the tiled form's reference (STBL_GV_GEMM=0).
template <int kKind>
__global__ void __launch_bounds__(256) kg_gemm_warp(KgG g) {
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8, m0 = blockIdx.y * 16;
    if (n0 >= g.rows) return;
    const bool l0 = m0 + gr < g.n, l1 = m0 + gr + 8 < g.n;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    const float *x_lo = g.x + (size_t)(l0 ? m0 + gr : 0) * g.k, *x_hi = g.x + (size_t)(l1 ? m0 + gr + 8 : 0) * g.k;
    const uint16_t *wrow = g.w + (size_t)(n0 + gr) * g.k;
    for (int k0 = 0; k0 < g.k; k0 += 16) {
        const int ka = k0 + 2 * t, kb = k0 + 8 + 2 * t;
        const bool hb = kb < g.k;  // k % 8 == 0: a pair is wholly inside or past the end
        const uint32_t a0 = l0 ? kg_pack(x_lo[ka], x_lo[ka + 1]) : 0u, a1 = l1 ? kg_pack(x_hi[ka], x_hi[ka + 1]) : 0u;
        const uint32_t a2 = l0 && hb ? kg_pack(x_lo[kb], x_lo[kb + 1]) : 0u, a3 = l1 && hb ? kg_pack(x_hi[kb], x_hi[kb + 1]) : 0u;
        const uint32_t b0 = *(const uint32_t *)(wrow + ka), b1 = hb ? *(const uint32_t *)(wrow + kb) : 0u;
        kg_mma(c, a0, a1, a2, a3, b0, b1);
    }
    const int r = n0 + 2 * t;
    if (l0) {
        float *o = g.y + (size_t)(m0 + gr) * g.rows + r;
        o[0] = kg_epi<kKind>(g, c[0], m0 + gr, r), o[1] = kg_epi<kKind>(g, c[1], m0 + gr, r + 1);
    }
    if (l1) {
        float *o = g.y + (size_t)(m0 + gr + 8) * g.rows + r;
        o[0] = kg_epi<kKind>(g, c[2], m0 + gr + 8, r), o[1] = kg_epi<kKind>(g, c[3], m0 + gr + 8, r + 1);
    }
}

// ---------------------------------------------------------------------------------------------------- the tiled form
// A block: 128 positions (M) x 128 output rows (N), 8 warps as 4 (M) x 2 (N), a warp 32 positions x 64 rows = 2 x 8 MMA tiles;
// k in steps of 32 through shared memory (two buffers: the next step's tiles are read from global memory into registers while
// this step's MMAs run), each step two chunks of 16 in order, so every output's chain is the one-warp form's: the same operands
// into the same accumulator in the same order, the same bits. Shared rows of 32 + 8 BF16 (20 words): a fragment's 8 rows x 4
// words fall in 32 different banks. x [n][k] fp32 (BF16 values: packing them is exact), w [rows][k] BF16; k % 8 == 0.
constexpr int kTM = 128, kTN = 128, kTK = 32, kTS = kTK + 8;

// The tile of block L (in launch order, x fastest): g.group M tiles take the N tiles in turn (the grouped raster: the W tile an N
// column needs is read by the group's M tiles while it is in L2); group 1: M tile L / nN, N tile L % nN (an M tile's N tiles in a row).
__device__ __forceinline__ void kg_tile(const KgG &g, int &m0, int &n0) {
    const int nN = gridDim.x, nM = gridDim.y, L = blockIdx.y * nN + blockIdx.x, G = g.group > 1 ? g.group : 1;
    const int first = L / (G * nN) * G, gs = min(nM - first, G), r = L % (G * nN);
    m0 = (first + r % gs) * kTM, n0 = (r / gs) * kTN;
}

// kAsync (with kXb: both operands BF16 in memory): x's and W's tiles by cp.async straight into the other shared tile (no prefetch
// registers; the same layout, rows past the end zero-filled), two stages, BK 32. The same operands, so the same bits.
template <int kKind, bool kXb = false, bool kYb = false, bool kAsync = false>
__global__ void __launch_bounds__(256) kg_gemm_tiled(KgG g) {
    pdl_wait();
    __shared__ __align__(16) uint16_t As[2][kTM][kTS];
    __shared__ __align__(16) uint16_t Bs[2][kTN][kTS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    int m0, n0;
    kg_tile(g, m0, n0);
    float c[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 ra[4];  // A: 128 rows x 32 k fp32 = 1024 float4, 4 a thread (unused with kXb: dropped by the compiler)
    uint4 rab[2];  // A as BF16 (kXb): 512 chunks of 8, 2 a thread
    uint4 rb[2];   // B: 128 rows x 32 k BF16 = 512 chunks of 8, 2 a thread
    auto fetch = [&](int k0) {
        if (kXb) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, m = m0 + row, kk = k0 + kc;
                rab[i] = (m < g.n && kk < g.k) ? *(const uint4 *)(g.xb + (size_t)m * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4, m = m0 + row, kk = k0 + kc;
                ra[i] = (m < g.n && kk < g.k) ? *(const float4 *)(g.x + (size_t)m * g.k + kk) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, r = n0 + row, kk = k0 + kc;
            rb[i] = (r < g.rows && kk < g.k) ? *(const uint4 *)(g.w + (size_t)r * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int buf) {
        if (kXb) {
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
                *(uint4 *)&As[buf][row][kc] = rab[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4;
                uint32_t *d = (uint32_t *)&As[buf][row][kc];
                d[0] = kg_pack(ra[i].x, ra[i].y), d[1] = kg_pack(ra[i].z, ra[i].w);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
            uint32_t *d = (uint32_t *)&Bs[buf][row][kc];
            d[0] = rb[i].x, d[1] = rb[i].y, d[2] = rb[i].z, d[3] = rb[i].w;
        }
    };
    auto issue = [&](int k0, int buf) {  // kAsync: 2 chunks of 8 a thread for x and for W
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, m = m0 + row, r = n0 + row, kk = k0 + kc;
            const bool ia = m < g.n && kk < g.k, ib = r < g.rows && kk < g.k;
            kg_cp16(&As[buf][row][kc], g.xb + (ia ? (size_t)m * g.k + kk : 0), ia);
            kg_cp16(&Bs[buf][row][kc], g.w + (ib ? (size_t)r * g.k + kk : 0), ib);
        }
        kg_cp_commit();
    };
    const int steps = (g.k + kTK - 1) / kTK;
    if (kAsync) {
        issue(0, 0);
        kg_cp_wait0();
    } else {
        fetch(0);
        stash(0);
    }
    __syncthreads();
    for (int s = 0; s < steps; s++) {
        const int cur = s & 1;
        if (s + 1 < steps) {
            if (kAsync) issue((s + 1) * kTK, cur ^ 1);  // (the other tile was last read before the previous step's barrier)
            else fetch((s + 1) * kTK);
        }
#pragma unroll
        for (int kk = 0; kk < kTK; kk += 16) {
            if (s * kTK + kk >= g.k) break;  // past the end (k % 32 == 8, 16 or 24): a chunk of zeros is not run (the one-warp form stops too)
            uint32_t a[2][4], b[8][2];
            const int mi = lane >> 3, mr = lane & 7;  // this lane's matrix and row in ldmatrix's addressing
#pragma unroll
            for (int i = 0; i < 2; i++)  // A: (r 0-7 | 8-15) x (k 0-7 | 8-15) as a0 .. a3
                kg_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], &As[cur][wm * 32 + i * 16 + (mi & 1) * 8 + mr][kk + (mi >> 1) * 8]);
#pragma unroll
            for (int j = 0; j < 8; j += 2)  // B: n-tiles j, j + 1 x (k 0-7 | 8-15) as b[j][0], b[j][1], b[j + 1][0], b[j + 1][1]
                kg_ldm4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1], &Bs[cur][wn * 64 + (j + (mi >> 1)) * 8 + mr][kk + (mi & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) kg_mma(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
        }
        if (s + 1 < steps) {
            if (kAsync) kg_cp_wait0();
            else stash(cur ^ 1);
        }
        __syncthreads();
    }
    if (kKind == 3) {  // SwiGLU pairs: rows interleaved by 8 (gate rows 8q .. 8q + 7, then up's), n-tiles j (gate) and j + 1 (up) one pair
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int ma = m0 + wm * 32 + i * 16 + gr, mb = ma + 8, wout = g.rows / 2;
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int r = n0 + wn * 64 + j * 8 + 2 * t, oc = (n0 + wn * 64 + j * 8) / 2 + 2 * t;
                if (r >= g.rows) continue;
                const float bg0 = g.bias ? kg_bfw(g.bias[r]) : 0.f, bg1 = g.bias ? kg_bfw(g.bias[r + 1]) : 0.f;
                const float bu0 = g.bias ? kg_bfw(g.bias[r + 8]) : 0.f, bu1 = g.bias ? kg_bfw(g.bias[r + 9]) : 0.f;
                auto v = [&](float acc, float b) { return g.bias ? bf16r(__fadd_rn(acc, b)) : bf16r(acc); };
                if (ma < g.n) {
                    const float o0 = kg_swiglu1(v(c[i][j][0], bg0), v(c[i][j + 1][0], bu0), g.limit);
                    const float o1 = kg_swiglu1(v(c[i][j][1], bg1), v(c[i][j + 1][1], bu1), g.limit);
                    if (kYb) *(uint32_t *)(g.yb + (size_t)ma * wout + oc) = kg_pack(o0, o1);
                    else g.y[(size_t)ma * wout + oc] = o0, g.y[(size_t)ma * wout + oc + 1] = o1;
                }
                if (mb < g.n) {
                    const float o0 = kg_swiglu1(v(c[i][j][2], bg0), v(c[i][j + 1][2], bu0), g.limit);
                    const float o1 = kg_swiglu1(v(c[i][j][3], bg1), v(c[i][j + 1][3], bu1), g.limit);
                    if (kYb) *(uint32_t *)(g.yb + (size_t)mb * wout + oc) = kg_pack(o0, o1);
                    else g.y[(size_t)mb * wout + oc] = o0, g.y[(size_t)mb * wout + oc + 1] = o1;
                }
            }
        }
    } else {  // kinds 0 .. 2 (as an else: kind 3's instances have no unreachable loop)
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int ma = m0 + wm * 32 + i * 16 + gr, mb = ma + 8;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int r = n0 + wn * 64 + j * 8 + 2 * t;
                if (r >= g.rows) continue;
                if (ma < g.n) {
                    float *o = g.y + (size_t)ma * g.rows + r;
                    o[0] = kg_epi<kKind>(g, c[i][j][0], ma, r), o[1] = kg_epi<kKind>(g, c[i][j][1], ma, r + 1);
                }
                if (mb < g.n) {
                    float *o = g.y + (size_t)mb * g.rows + r;
                    o[0] = kg_epi<kKind>(g, c[i][j][2], mb, r), o[1] = kg_epi<kKind>(g, c[i][j][3], mb, r + 1);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------- attention, head dim 64

constexpr int kAW = 8, kAQ = 16 * kAW, kAK = 64, kAD = 64, kAKs = kAD + 8;

// q, k, v of qkv [n][3][heads][64] (fp32, BF16 values) -> pack [3][heads][n][64] BF16: a thread 8 values
__global__ void kg_pack_qkv(uint16_t *pack, const float *qkv, int n, int heads) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, per = (size_t)3 * heads * (kAD / 8);
    if (i >= (size_t)n * per) return;
    const int r = (int)(i / per), rest = (int)(i % per), part = rest / (heads * (kAD / 8)), h = rest / (kAD / 8) % heads, c = rest % (kAD / 8);
    const float *x = qkv + (size_t)r * 3 * heads * kAD + (size_t)part * heads * kAD + (size_t)h * kAD + 8 * c;
    const float4 a = *(const float4 *)x, b = *(const float4 *)(x + 4);
    uint4 v;
    v.x = kg_pack(a.x, a.y), v.y = kg_pack(a.z, a.w), v.z = kg_pack(b.x, b.y), v.w = kg_pack(b.z, b.w);
    *(uint4 *)(pack + (((size_t)part * heads + h) * n + r) * kAD + 8 * c) = v;
}

// this block's segment [j0, j1) and first query q0, the segments' blocks of per queries counted in segment order (kva_seg's)
__device__ __forceinline__ bool kg_seg(const int *cu, int segs, int per, int &j0, int &j1, int &q0) {
    int b = blockIdx.x;
    for (int s = 0; s < segs; s++) {
        const int a = cu[s], e = cu[s + 1], nb = (e - a + per - 1) / per;
        if (b < nb) {
            j0 = a, j1 = e, q0 = a + b * per;
            return true;
        }
        b -= nb;
    }
    return false;
}

__global__ void __launch_bounds__(32 * kAW) kg_attn64(float *o, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    pdl_wait();
    int j0, j1, q0;
    if (!kg_seg(cu, segs, kAQ, j0, j1, q0)) return;
    constexpr int kC = kAD / 16;
    __shared__ __align__(16) uint16_t ks[2][kAK * kAKs];  // K [key][dim], two tiles (this one, the next)
    __shared__ __align__(16) uint16_t vs[2][kAK * kAKs];  // V [key][dim] (its MMA fragments by ldmatrix.trans)
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kAD, *K = pack + ((size_t)heads + h) * n * kAD, *Vv = pack + ((size_t)2 * heads + h) * n * kAD;
    const int r0 = q0 + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < j1, l1 = r1 < j1;
    const uint16_t *x0 = Q + (size_t)(l0 ? r0 : j0) * kAD, *x1 = Q + (size_t)(l1 ? r1 : j0) * kAD;
    uint32_t qa[kC][4];
#pragma unroll
    for (int c = 0; c < kC; c++) {
        const int ka = 16 * c + 2 * t, kb = ka + 8;
        qa[c][0] = l0 ? *(const uint32_t *)(x0 + ka) : 0u, qa[c][1] = l1 ? *(const uint32_t *)(x1 + ka) : 0u;
        qa[c][2] = l0 ? *(const uint32_t *)(x0 + kb) : 0u, qa[c][3] = l1 ? *(const uint32_t *)(x1 + kb) : 0u;
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (j1 - j0 + kAK - 1) / kAK;
    uint4 rk[2], rv[2];  // a tile: 64 keys x 8 chunks of 8 dims = 512 chunks, 2 a thread for K and 2 for V
    auto fetch = [&](int it) {
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 32 * kAW, j = idx >> 3, d0 = (idx & 7) * 8;
            const bool in = j < nk;
            rk[i] = in ? *(const uint4 *)(K + (size_t)(t0 + j) * kAD + d0) : make_uint4(0u, 0u, 0u, 0u);
            rv[i] = in ? *(const uint4 *)(Vv + (size_t)(t0 + j) * kAD + d0) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 32 * kAW, j = idx >> 3, d0 = (idx & 7) * 8;
            *(uint4 *)&ks[b][j * kAKs + d0] = rk[i];
            *(uint4 *)&vs[b][j * kAKs + d0] = rv[i];
        }
    };
    const int mi = lane >> 3, mr = lane & 7;  // this lane's matrix and row in ldmatrix's addressing
    fetch(0);
    stash(0);
    __syncthreads();
    for (int it = 0; it < tiles; it++) {
        const int cur = it & 1;
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0);
        if (it + 1 < tiles) fetch(it + 1);
        float s[kAK / 8][4];
#pragma unroll
        for (int nt = 0; nt < kAK / 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            uint32_t kb[kC][2];  // keys 8 nt + g, dims 16 c + 2t (b0) and + 8 (b1): matrices (c, b0), (c, b1), (c + 1, b0), (c + 1, b1)
#pragma unroll
            for (int c = 0; c < kC; c += 2) kg_ldm4(kb[c][0], kb[c][1], kb[c + 1][0], kb[c + 1][1], &ks[cur][(8 * nt + mr) * kAKs + 16 * c + 8 * mi]);
#pragma unroll
            for (int c = 0; c < kC; c++) kg_mma(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], kb[c][0], kb[c][1]);
        }
        float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < kAK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                s[nt][e] = in ? s[nt][e] : -INFINITY;
                if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        float mn[2], cf[2], ms[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            mn[r] = fmaxf(m[r], mt[r]);
            cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn[r]), sl2)) : 0.f;
            ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
            m[r] = mn[r];
        }
#pragma unroll
        for (int nt = 0; nt < kAK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                const int r = e >> 1;
                const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[nt][e], sl2), ms[r])) : 0.f;
                s[nt][e] = p;
                if (nt == 0 && (e & 1) == 0)  // the lane's first value of the row: the tile's l starts here
                    l[r] = !it ? p : __fmaf_rn(l[r], cf[r], p);
                else
                    l[r] = __fadd_rn(l[r], p);
            }
        if (it) {
#pragma unroll
            for (int u = 0; u < 2 * kC; u++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[u][e] = __fmul_rn(acc[u][e], cf[e >> 1]);
        }
#pragma unroll
        for (int kc = 0; kc < kAK / 16; kc++) {
            const uint32_t a0 = kg_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), a1 = kg_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            const uint32_t a2 = kg_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), a3 = kg_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
#pragma unroll
            for (int u = 0; u < 2 * kC; u += 2) {  // keys 16 kc + 2t (b0) / + 8 (b1), dims 8 u + g and 8 (u + 1) + g, transposed
                uint32_t vb[4];
                kg_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kAKs + 8 * (u + (mi >> 1))]);
                kg_mma(acc[u], a0, a1, a2, a3, vb[0], vb[1]);
                kg_mma(acc[u + 1], a0, a1, a2, a3, vb[2], vb[3]);
            }
        }
        if (it + 1 < tiles) stash(cur ^ 1);  // (the other tile was last read before the previous iteration's barrier)
        __syncthreads();
    }
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 2));
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 1));
        inv[r] = l[r] == 0.f || l[r] != l[r] ? 1.f : __fdiv_rn(1.f, l[r]);
    }
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) {
        const int d = 8 * u + 2 * t;
        if (l0) {
            float *y = o + (size_t)r0 * heads * kAD + (size_t)h * kAD + d;
            y[0] = bf16r(__fmul_rn(acc[u][0], inv[0])), y[1] = bf16r(__fmul_rn(acc[u][1], inv[0]));
        }
        if (l1) {
            float *y = o + (size_t)r1 * heads * kAD + (size_t)h * kAD + d;
            y[0] = bf16r(__fmul_rn(acc[u][2], inv[1])), y[1] = bf16r(__fmul_rn(acc[u][3], inv[1]));
        }
    }
}

// kg_attn64's attention with kW warps for the same 128 queries a block: kW 8, a warp its 16 rows (kg_attn64's layout); kW 4, a warp
// 32 rows as two halves of 16 (rows q0 + 32 w + 16 hh + g, + 8), the K and V fragments of a tile loaded once for both halves.
// Every row's arithmetic is kg_attn64's text (the same tiles in the same order, the same MMA chains, lane sums, exp2f, roundings),
// so the output is its bit for bit (stbl_gv_attn_check). kAsync: the next tile by cp.async straight into the other shared tile
// (no prefetch registers); else read into registers while this one is computed, as kg_attn64. kOb: the output as BF16 bits
// (o16 [n][heads][64]) in place of o (the next GEMM's BF16 input).
// kSplit (with kAsync): the next tile's K and V as two cp.async groups; this tile's PV waits for its V only, the tile's end for the next
// K only, so the next V's copy runs under the next S and softmax (one barrier more a tile). The same operands, so the same bits.
// kOpt (bits): 1 the probabilities packed to BF16 pairs right after the softmax (before kSplit's wait: 16 registers live across it,
// not 32); 2 the full tiles' softmax without the key mask (a tile of 64 keys: every key in, the same values); 4 at least 2 blocks an SM
// asked of the compiler (__launch_bounds__'s second argument); 16 (kW 8, kAsync, not kSplit) two groups of 4 warps a tile apart in
// phase: group 1 starts a tile's S once group 0 has done its S (named barrier 4), each group copies half of the next tile (keys 32 g ..
// 32 g + 31) and tells the other when it is in (barriers 1, 2), group 0 writes the tile after group 1 has read it (barrier 3), no
// __syncthreads in the loop (barrier.sync / barrier.arrive); 32 the next ldmatrix fragments of S and of PV loaded before this step's
// MMAs (two sets); 64 with 16: the named barriers' .aligned forms (bar.sync / bar.arrive). None changes an
// operand or an operation, so the same bits. kg_attn1: the same kernel declared with __launch_bounds__'s first argument only.
template <int kW, bool kAsync, bool kOb, bool kSplit, int kOpt>
__device__ __forceinline__ void kg_attn_d(float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    pdl_wait();
    constexpr bool kPP = (kOpt & 16) != 0, kPf = (kOpt & 32) != 0, kAl = (kOpt & 64) != 0;
    static_assert(!kPP || (kW == 8 && kAsync && !kSplit), "the two groups' form: 8 warps, cp.async, K and V together");
    constexpr int H = kAQ / (16 * kW), kCh = kAK * (kAD / 8) / (32 * kW), kC = kAD / 16;
    int j0, j1, q0;
    if (!kg_seg(cu, segs, kAQ, j0, j1, q0)) return;
    __shared__ __align__(16) uint16_t ks[2][kAK * kAKs];
    __shared__ __align__(16) uint16_t vs[2][kAK * kAKs];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kAD, *K = pack + ((size_t)heads + h) * n * kAD, *Vv = pack + ((size_t)2 * heads + h) * n * kAD;
    int r0[H], r1[H];
    bool l0[H], l1[H];
    uint32_t qa[H][kC][4];
#pragma unroll
    for (int hh = 0; hh < H; hh++) {
        r0[hh] = q0 + 16 * (H * warp + hh) + gr, r1[hh] = r0[hh] + 8;
        l0[hh] = r0[hh] < j1, l1[hh] = r1[hh] < j1;
        const uint16_t *x0 = Q + (size_t)(l0[hh] ? r0[hh] : j0) * kAD, *x1 = Q + (size_t)(l1[hh] ? r1[hh] : j0) * kAD;
#pragma unroll
        for (int c = 0; c < kC; c++) {
            const int ka = 16 * c + 2 * t, kb = ka + 8;
            qa[hh][c][0] = l0[hh] ? *(const uint32_t *)(x0 + ka) : 0u, qa[hh][c][1] = l1[hh] ? *(const uint32_t *)(x1 + ka) : 0u;
            qa[hh][c][2] = l0[hh] ? *(const uint32_t *)(x0 + kb) : 0u, qa[hh][c][3] = l1[hh] ? *(const uint32_t *)(x1 + kb) : 0u;
        }
    }
    float acc[H][2 * kC][4];
#pragma unroll
    for (int hh = 0; hh < H; hh++)
#pragma unroll
        for (int u = 0; u < 2 * kC; u++) acc[hh][u][0] = acc[hh][u][1] = acc[hh][u][2] = acc[hh][u][3] = 0.f;
    float m[H][2], l[H][2];
#pragma unroll
    for (int hh = 0; hh < H; hh++) m[hh][0] = m[hh][1] = -INFINITY, l[hh][0] = l[hh][1] = 0.f;
    const int tiles = (j1 - j0 + kAK - 1) / kAK;
    uint4 rk[kAsync ? 1 : kCh], rv[kAsync ? 1 : kCh];
    auto fetch = [&](int it) {  // registers (the non-async form)
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0);
#pragma unroll
        for (int i = 0; i < kCh; i++) {
            const int idx = tid + i * 32 * kW, j = idx >> 3, d0 = (idx & 7) * 8;
            const bool in = j < nk;
            rk[kAsync ? 0 : i] = in ? *(const uint4 *)(K + (size_t)(t0 + j) * kAD + d0) : make_uint4(0u, 0u, 0u, 0u);
            rv[kAsync ? 0 : i] = in ? *(const uint4 *)(Vv + (size_t)(t0 + j) * kAD + d0) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int b) {
#pragma unroll
        for (int i = 0; i < kCh; i++) {
            const int idx = tid + i * 32 * kW, j = idx >> 3, d0 = (idx & 7) * 8;
            *(uint4 *)&ks[b][j * kAKs + d0] = rk[kAsync ? 0 : i];
            *(uint4 *)&vs[b][j * kAKs + d0] = rv[kAsync ? 0 : i];
        }
    };
    auto issue = [&](int it, int b) {  // cp.async (the async form); kSplit: K's group, then V's
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0);
#pragma unroll
        for (int i = 0; i < kCh; i++) {
            const int idx = tid + i * 32 * kW, j = idx >> 3, d0 = (idx & 7) * 8;
            const bool in = j < nk;
            const size_t row = (size_t)(t0 + (in ? j : 0)) * kAD + d0;
            kg_cp16(&ks[b][j * kAKs + d0], K + row, in);
            if (!kSplit) kg_cp16(&vs[b][j * kAKs + d0], Vv + row, in);
        }
        kg_cp_commit();
        if (kSplit) {
#pragma unroll
            for (int i = 0; i < kCh; i++) {
                const int idx = tid + i * 32 * kW, j = idx >> 3, d0 = (idx & 7) * 8;
                const bool in = j < nk;
                kg_cp16(&vs[b][j * kAKs + d0], Vv + (size_t)(t0 + (in ? j : 0)) * kAD + d0, in);
            }
            kg_cp_commit();
        }
    };
    const int grp = warp >> 2;  // kPP: the warp's group
    auto issue_half = [&](int it, int b) {  // kPP: keys 32 grp .. 32 grp + 31 of tile it by the group's 128 threads, one cp.async group
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0), lt = tid & 127;
#pragma unroll
        for (int i = 0; i < (kAK / 2) * (kAD / 8) / 128; i++) {
            const int idx = lt + i * 128, j = grp * (kAK / 2) + (idx >> 3), d0 = (idx & 7) * 8;
            const bool in = j < nk;
            const size_t row = (size_t)(t0 + (in ? j : 0)) * kAD + d0;
            kg_cp16(&ks[b][j * kAKs + d0], K + row, in);
            kg_cp16(&vs[b][j * kAKs + d0], Vv + row, in);
        }
        kg_cp_commit();
    };
    const int mi = lane >> 3, mr = lane & 7;
    if (kAsync) {
        issue(0, 0);
        kg_cp_wait0();
    } else {
        fetch(0);
        stash(0);
    }
    __syncthreads();
    for (int it = 0; it < tiles; it++) {
        const int cur = it & 1;
        const int t0 = j0 + kAK * (tiles - 1 - it), nk = min(kAK, j1 - t0);
        const bool nxt = it + 1 < tiles;
        if (kPP) {
            if (grp == 0) {
                if (it) kg_bar_sync<kAl>(1, 256);  // group 1's half of this tile is in
            } else {
                if (nxt) issue_half(it + 1, cur ^ 1);  // (group 0 read that tile before barrier 2 at the end of the last iteration)
                kg_bar_sync<kAl>(4, 256);  // group 0 has done this tile's S
            }
        } else if (nxt) {
            if (kAsync) issue(it + 1, cur ^ 1);  // (the other tile was last read before the previous iteration's barrier)
            else fetch(it + 1);
        }
        float s[H][kAK / 8][4];
        if (kPf) {  // the next fragments loaded before this step's MMAs
            uint32_t kb[2][kC][2];
#pragma unroll
            for (int c = 0; c < kC; c += 2) kg_ldm4(kb[0][c][0], kb[0][c][1], kb[0][c + 1][0], kb[0][c + 1][1], &ks[cur][mr * kAKs + 16 * c + 8 * mi]);
#pragma unroll
            for (int nt = 0; nt < kAK / 8; nt++) {
                if (nt + 1 < kAK / 8) {
#pragma unroll
                    for (int c = 0; c < kC; c += 2)
                        kg_ldm4(kb[(nt + 1) & 1][c][0], kb[(nt + 1) & 1][c][1], kb[(nt + 1) & 1][c + 1][0], kb[(nt + 1) & 1][c + 1][1],
                                &ks[cur][(8 * (nt + 1) + mr) * kAKs + 16 * c + 8 * mi]);
                }
#pragma unroll
                for (int hh = 0; hh < H; hh++) {
                    s[hh][nt][0] = s[hh][nt][1] = s[hh][nt][2] = s[hh][nt][3] = 0.f;
#pragma unroll
                    for (int c = 0; c < kC; c++)
                        kg_mma(s[hh][nt], qa[hh][c][0], qa[hh][c][1], qa[hh][c][2], qa[hh][c][3], kb[nt & 1][c][0], kb[nt & 1][c][1]);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < kAK / 8; nt++) {
                uint32_t kb[kC][2];
#pragma unroll
                for (int c = 0; c < kC; c += 2) kg_ldm4(kb[c][0], kb[c][1], kb[c + 1][0], kb[c + 1][1], &ks[cur][(8 * nt + mr) * kAKs + 16 * c + 8 * mi]);
#pragma unroll
                for (int hh = 0; hh < H; hh++) {
                    s[hh][nt][0] = s[hh][nt][1] = s[hh][nt][2] = s[hh][nt][3] = 0.f;
#pragma unroll
                    for (int c = 0; c < kC; c++) kg_mma(s[hh][nt], qa[hh][c][0], qa[hh][c][1], qa[hh][c][2], qa[hh][c][3], kb[c][0], kb[c][1]);
                }
            }
        }
        if (kPP) {
            if (grp == 0) {
                kg_bar_arrive<kAl>(4, 256);  // this tile's S done: group 1 may start its own
                if (nxt) {
                    if (it) kg_bar_sync<kAl>(3, 256);  // group 1 has read the tile that buffer held (tile it - 1)
                    issue_half(it + 1, cur ^ 1);
                }
            } else if (nxt) {
                kg_cp_wait0();
                kg_bar_arrive<kAl>(1, 256);  // our half of the next tile is in
            }
        }
        float cf[H][2];
        if (kOpt & 2) {  // the full tiles' softmax: the mask folded away (F a compile-time true)
            auto softmax = [&](auto full) {
                constexpr bool F = decltype(full)::value;
        #pragma unroll
                for (int hh = 0; hh < H; hh++) {
                    float mt[2] = {-INFINITY, -INFINITY};
        #pragma unroll
                    for (int nt = 0; nt < kAK / 8; nt++)
        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const bool in = F || 8 * nt + 2 * t + (e & 1) < nk;
                            s[hh][nt][e] = in ? s[hh][nt][e] : -INFINITY;
                            if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[hh][nt][e]);
                        }
                    float mn[2], ms[2];
        #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
                        mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
                        mn[r] = fmaxf(m[hh][r], mt[r]);
                        cf[hh][r] = it ? exp2f(__fmul_rn(__fsub_rn(m[hh][r], mn[r]), sl2)) : 0.f;
                        ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
                        m[hh][r] = mn[r];
                    }
        #pragma unroll
                    for (int nt = 0; nt < kAK / 8; nt++)
        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            const bool in = F || 8 * nt + 2 * t + (e & 1) < nk;
                            const int r = e >> 1;
                            const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[hh][nt][e], sl2), ms[r])) : 0.f;
                            s[hh][nt][e] = p;
                            if (nt == 0 && (e & 1) == 0)
                                l[hh][r] = !it ? p : __fmaf_rn(l[hh][r], cf[hh][r], p);
                            else
                                l[hh][r] = __fadd_rn(l[hh][r], p);
                        }
                    if (it) {
        #pragma unroll
                        for (int u = 0; u < 2 * kC; u++)
        #pragma unroll
                            for (int e = 0; e < 4; e++) acc[hh][u][e] = __fmul_rn(acc[hh][u][e], cf[hh][e >> 1]);
                    }
                }
            };
            if (nk == kAK) softmax(std::true_type{});
            else softmax(std::false_type{});
        } else {
    #pragma unroll
            for (int hh = 0; hh < H; hh++) {
                float mt[2] = {-INFINITY, -INFINITY};
    #pragma unroll
                for (int nt = 0; nt < kAK / 8; nt++)
    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                        s[hh][nt][e] = in ? s[hh][nt][e] : -INFINITY;
                        if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[hh][nt][e]);
                    }
                float mn[2], ms[2];
    #pragma unroll
                for (int r = 0; r < 2; r++) {
                    mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
                    mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
                    mn[r] = fmaxf(m[hh][r], mt[r]);
                    cf[hh][r] = it ? exp2f(__fmul_rn(__fsub_rn(m[hh][r], mn[r]), sl2)) : 0.f;
                    ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
                    m[hh][r] = mn[r];
                }
    #pragma unroll
                for (int nt = 0; nt < kAK / 8; nt++)
    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                        const int r = e >> 1;
                        const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[hh][nt][e], sl2), ms[r])) : 0.f;
                        s[hh][nt][e] = p;
                        if (nt == 0 && (e & 1) == 0)
                            l[hh][r] = !it ? p : __fmaf_rn(l[hh][r], cf[hh][r], p);
                        else
                            l[hh][r] = __fadd_rn(l[hh][r], p);
                    }
                if (it) {
    #pragma unroll
                    for (int u = 0; u < 2 * kC; u++)
    #pragma unroll
                        for (int e = 0; e < 4; e++) acc[hh][u][e] = __fmul_rn(acc[hh][u][e], cf[hh][e >> 1]);
                }
            }
        }
        uint32_t pk[H][kAK / 16][4];  // kOpt 1: the PV's A fragments, packed before the wait
        if (kOpt & 1) {
#pragma unroll
            for (int kc = 0; kc < kAK / 16; kc++)
#pragma unroll
                for (int hh = 0; hh < H; hh++) {
                    pk[hh][kc][0] = kg_pack(bf16r(s[hh][2 * kc][0]), bf16r(s[hh][2 * kc][1]));
                    pk[hh][kc][1] = kg_pack(bf16r(s[hh][2 * kc][2]), bf16r(s[hh][2 * kc][3]));
                    pk[hh][kc][2] = kg_pack(bf16r(s[hh][2 * kc + 1][0]), bf16r(s[hh][2 * kc + 1][1]));
                    pk[hh][kc][3] = kg_pack(bf16r(s[hh][2 * kc + 1][2]), bf16r(s[hh][2 * kc + 1][3]));
                }
        }
        if (kSplit) {  // this tile's V (pending behind it: the next K and V when issued)
            if (it + 1 < tiles) kg_cp_wait<2>();
            else kg_cp_wait<0>();
            __syncthreads();
        }
        uint32_t vp[2][4];  // kPf: the V fragments, the next one loaded before this step's MMAs
        constexpr int kSteps = (kAK / 16) * kC;  // (kc, u / 2)
        auto ldv = [&](int q, uint32_t *vb) {
            const int kc = q / kC, u = 2 * (q % kC);
            kg_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kAKs + 8 * (u + (mi >> 1))]);
        };
        if (kPf) ldv(0, vp[0]);
#pragma unroll
        for (int kc = 0; kc < kAK / 16; kc++) {
            uint32_t a[H][4];
#pragma unroll
            for (int hh = 0; hh < H; hh++) {
                if (kOpt & 1) {
                    a[hh][0] = pk[hh][kc][0], a[hh][1] = pk[hh][kc][1], a[hh][2] = pk[hh][kc][2], a[hh][3] = pk[hh][kc][3];
                } else {
                    a[hh][0] = kg_pack(bf16r(s[hh][2 * kc][0]), bf16r(s[hh][2 * kc][1])), a[hh][1] = kg_pack(bf16r(s[hh][2 * kc][2]), bf16r(s[hh][2 * kc][3]));
                    a[hh][2] = kg_pack(bf16r(s[hh][2 * kc + 1][0]), bf16r(s[hh][2 * kc + 1][1])), a[hh][3] = kg_pack(bf16r(s[hh][2 * kc + 1][2]), bf16r(s[hh][2 * kc + 1][3]));
                }
            }
#pragma unroll
            for (int u = 0; u < 2 * kC; u += 2) {
                uint32_t vb[4];
                const int q = kc * kC + u / 2;
                if (kPf) {
                    if (q + 1 < kSteps) ldv(q + 1, vp[(q + 1) & 1]);
                    vb[0] = vp[q & 1][0], vb[1] = vp[q & 1][1], vb[2] = vp[q & 1][2], vb[3] = vp[q & 1][3];
                } else {
                    kg_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[cur][(16 * kc + (mi & 1) * 8 + mr) * kAKs + 8 * (u + (mi >> 1))]);
                }
#pragma unroll
                for (int hh = 0; hh < H; hh++) {
                    kg_mma(acc[hh][u], a[hh][0], a[hh][1], a[hh][2], a[hh][3], vb[0], vb[1]);
                    kg_mma(acc[hh][u + 1], a[hh][0], a[hh][1], a[hh][2], a[hh][3], vb[2], vb[3]);
                }
            }
        }
        if (kPP) {
            if (grp == 0) {
                if (nxt) {
                    kg_cp_wait0();
                    kg_bar_arrive<kAl>(2, 256);  // our half of the next tile is in, and this tile's reading done
                }
            } else {
                if (nxt) kg_bar_sync<kAl>(2, 256);  // group 0's half of the next tile is in (before barrier 3: a barrier's arrivals one round apart)
                if (it + 2 < tiles) kg_bar_arrive<kAl>(3, 256);  // this tile read: group 0 may write tile it + 2 into it
            }
            continue;
        }
        if (it + 1 < tiles) {
            if (kSplit) kg_cp_wait<1>();  // the next K (its V still in flight)
            else if (kAsync) kg_cp_wait0();
            else stash(cur ^ 1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < H; hh++) {
        float inv[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            l[hh][r] = __fadd_rn(l[hh][r], __shfl_xor_sync(0xffffffffu, l[hh][r], 2));
            l[hh][r] = __fadd_rn(l[hh][r], __shfl_xor_sync(0xffffffffu, l[hh][r], 1));
            inv[r] = l[hh][r] == 0.f || l[hh][r] != l[hh][r] ? 1.f : __fdiv_rn(1.f, l[hh][r]);
        }
#pragma unroll
        for (int u = 0; u < 2 * kC; u++) {
            const int d = 8 * u + 2 * t;
            const float y00 = bf16r(__fmul_rn(acc[hh][u][0], inv[0])), y01 = bf16r(__fmul_rn(acc[hh][u][1], inv[0]));
            const float y10 = bf16r(__fmul_rn(acc[hh][u][2], inv[1])), y11 = bf16r(__fmul_rn(acc[hh][u][3], inv[1]));
            const size_t a0 = (size_t)r0[hh] * heads * kAD + (size_t)h * kAD + d, a1 = (size_t)r1[hh] * heads * kAD + (size_t)h * kAD + d;
            if (kOb) {
                if (l0[hh]) *(uint32_t *)(o16 + a0) = kg_pack(y00, y01);
                if (l1[hh]) *(uint32_t *)(o16 + a1) = kg_pack(y10, y11);
            } else {
                if (l0[hh]) o[a0] = y00, o[a0 + 1] = y01;
                if (l1[hh]) o[a1] = y10, o[a1 + 1] = y11;
            }
        }
    }
}
template <int kW, bool kAsync, bool kOb, bool kSplit = false, int kOpt = 0>
__global__ void __launch_bounds__(32 * kW, (kOpt & 4) ? 2 : 1) kg_attn(float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    kg_attn_d<kW, kAsync, kOb, kSplit, kOpt>(o, o16, pack, cu, segs, n, heads, sl2);
}
template <int kW, bool kAsync, bool kOb, bool kSplit = false, int kOpt = 0>
__global__ void __launch_bounds__(32 * kW) kg_attn1(float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    kg_attn_d<kW, kAsync, kOb, kSplit, kOpt>(o, o16, pack, cu, segs, n, heads, sl2);
}

// kg_attn128: kg_attn's rows (kW 8, 16 rows a warp, 128 queries a block) with 128 keys a tile, FlashAttention-2's key block for
// head dim 64 on this GPU (the official sdpa's flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4>>): each row's max, the
// rescale of its sums and of acc once per 128 keys, the tiles from the segment's last backward, the first one masked, every row's
// arithmetic otherwise kg_attn's text. K and V one buffer each by cp.async, in FlashAttention-2's order: the next K copied under this
// tile's softmax and PV, the next V under the next tile's S. Not kg_attn's bits (the rescale points differ): judged against the
// official forms. kMinB: __launch_bounds__'s blocks an SM. kSep: a row sum's rescale rounded on its own before the tile's first p is
// added (l * cf, then + p) in place of one fused step (the two ways the official kernel's row_sum *= scale; row_sum += p may compile).
template <bool kOb, int kMinB, bool kSep = false>
__global__ void __launch_bounds__(256, kMinB) kg_attn128(float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    pdl_wait();
    constexpr int kT = 128, kC = kAD / 16, kCh = kT * (kAD / 8) / 256;
    int j0, j1, q0;
    if (!kg_seg(cu, segs, kAQ, j0, j1, q0)) return;
    __shared__ __align__(16) uint16_t ks[kT * kAKs];
    __shared__ __align__(16) uint16_t vs[kT * kAKs];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kAD, *K = pack + ((size_t)heads + h) * n * kAD, *Vv = pack + ((size_t)2 * heads + h) * n * kAD;
    const int r0 = q0 + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < j1, l1 = r1 < j1;
    uint32_t qa[kC][4];
    {
        const uint16_t *x0 = Q + (size_t)(l0 ? r0 : j0) * kAD, *x1 = Q + (size_t)(l1 ? r1 : j0) * kAD;
#pragma unroll
        for (int c = 0; c < kC; c++) {
            const int ka = 16 * c + 2 * t, kb = ka + 8;
            qa[c][0] = l0 ? *(const uint32_t *)(x0 + ka) : 0u, qa[c][1] = l1 ? *(const uint32_t *)(x1 + ka) : 0u;
            qa[c][2] = l0 ? *(const uint32_t *)(x0 + kb) : 0u, qa[c][3] = l1 ? *(const uint32_t *)(x1 + kb) : 0u;
        }
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (j1 - j0 + kT - 1) / kT;
    auto cp = [&](uint16_t *dst, const uint16_t *src, int it) {  // one tile of K or V, one cp.async group
        const int t0 = j0 + kT * (tiles - 1 - it), nk = min(kT, j1 - t0);
#pragma unroll
        for (int i = 0; i < kCh; i++) {
            const int idx = tid + i * 256, j = idx >> 3, d0 = (idx & 7) * 8;
            const bool in = j < nk;
            kg_cp16(&dst[j * kAKs + d0], src + (size_t)(t0 + (in ? j : 0)) * kAD + d0, in);
        }
        kg_cp_commit();
    };
    const int mi = lane >> 3, mr = lane & 7;
    cp(ks, K, 0);
    cp(vs, Vv, 0);
    kg_cp_wait<1>();  // tile 0's K
    __syncthreads();
    for (int it = 0; it < tiles; it++) {
        const int t0 = j0 + kT * (tiles - 1 - it), nk = min(kT, j1 - t0);
        const bool nxt = it + 1 < tiles;
        float s[kT / 8][4];
#pragma unroll
        for (int nt = 0; nt < kT / 8; nt++) {
            uint32_t kb[kC][2];
#pragma unroll
            for (int c = 0; c < kC; c += 2) kg_ldm4(kb[c][0], kb[c][1], kb[c + 1][0], kb[c + 1][1], &ks[(8 * nt + mr) * kAKs + 16 * c + 8 * mi]);
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
            for (int c = 0; c < kC; c++) kg_mma(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], kb[c][0], kb[c][1]);
        }
        __syncthreads();  // this tile's K read by every warp
        if (nxt) cp(ks, K, it + 1);
        float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < kT / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                s[nt][e] = in ? s[nt][e] : -INFINITY;
                if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        float mn[2], ms[2], cf[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            mn[r] = fmaxf(m[r], mt[r]);
            cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn[r]), sl2)) : 0.f;
            ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
            m[r] = mn[r];
        }
#pragma unroll
        for (int nt = 0; nt < kT / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                const int r = e >> 1;
                const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[nt][e], sl2), ms[r])) : 0.f;
                s[nt][e] = p;
                if (nt == 0 && (e & 1) == 0)
                    l[r] = !it ? p : kSep ? __fadd_rn(__fmul_rn(l[r], cf[r]), p) : __fmaf_rn(l[r], cf[r], p);
                else
                    l[r] = __fadd_rn(l[r], p);
            }
        if (it) {
#pragma unroll
            for (int u = 0; u < 2 * kC; u++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[u][e] = __fmul_rn(acc[u][e], cf[e >> 1]);
        }
        uint32_t pk[kT / 16][4];
#pragma unroll
        for (int kc = 0; kc < kT / 16; kc++) {
            pk[kc][0] = kg_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), pk[kc][1] = kg_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            pk[kc][2] = kg_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), pk[kc][3] = kg_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
        }
        if (nxt) kg_cp_wait<1>();  // this tile's V (the next K behind it)
        else kg_cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < kT / 16; kc++)
#pragma unroll
            for (int u = 0; u < 2 * kC; u += 2) {
                uint32_t vb[4];
                kg_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[(16 * kc + (mi & 1) * 8 + mr) * kAKs + 8 * (u + (mi >> 1))]);
                kg_mma(acc[u], pk[kc][0], pk[kc][1], pk[kc][2], pk[kc][3], vb[0], vb[1]);
                kg_mma(acc[u + 1], pk[kc][0], pk[kc][1], pk[kc][2], pk[kc][3], vb[2], vb[3]);
            }
        if (nxt) {
            kg_cp_wait<0>();  // the next K
            __syncthreads();  // this tile's V read by every warp, the next K in
            cp(vs, Vv, it + 1);
        }
    }
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 2));
        l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 1));
        inv[r] = l[r] == 0.f || l[r] != l[r] ? 1.f : __fdiv_rn(1.f, l[r]);
    }
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) {
        const int d = 8 * u + 2 * t;
        const float y00 = bf16r(__fmul_rn(acc[u][0], inv[0])), y01 = bf16r(__fmul_rn(acc[u][1], inv[0]));
        const float y10 = bf16r(__fmul_rn(acc[u][2], inv[1])), y11 = bf16r(__fmul_rn(acc[u][3], inv[1]));
        const size_t a0 = (size_t)r0 * heads * kAD + (size_t)h * kAD + d, a1 = (size_t)r1 * heads * kAD + (size_t)h * kAD + d;
        if (kOb) {
            if (l0) *(uint32_t *)(o16 + a0) = kg_pack(y00, y01);
            if (l1) *(uint32_t *)(o16 + a1) = kg_pack(y10, y11);
        } else {
            if (l0) o[a0] = y00, o[a0 + 1] = y01;
            if (l1) o[a1] = y10, o[a1 + 1] = y11;
        }
    }
}

// kg_attn128w: kg_attn128's rows (128 keys a tile, the official FlashAttention-2's arithmetic: its bits) in the official kernel's layout,
// flash_fwd_kernel<Flash_fwd_kernel_traits<64, 128, 128, 4>>: 4 warps, a warp 32 rows as two halves of 16 (rows q0 + 32 w + 16 hh +
// g, + 8), so each K / V fragment read from shared memory feeds both halves' MMAs; Q, K and V in shared memory, 128 B rows with their
// 16-byte chunks XOR-swizzled by the row (chunk c of row r at c ^ (r & 7): ldmatrix without bank conflicts and no padding, 48 KiB a
// block, 2 blocks an SM); S by k-step pairs over the 16 key n-tiles (Q's fragments of a pair loaded once a tile, K's once a pair and
// n-tile), the same MMA chains in the same k order; a full tile's softmax with the mask folded away (variant 8's, the same values).
__device__ __forceinline__ int kg_sw(int row, int chunk) { return row * kAD + ((chunk ^ (row & 7)) << 3); }
template <bool kOb>
__global__ void __launch_bounds__(128, 2) kg_attn128w(float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads, float sl2) {
    pdl_wait();
    constexpr int kT = 128, kC = kAD / 16, kCh = kT * (kAD / 8) / 128;
    int j0, j1, q0;
    if (!kg_seg(cu, segs, kAQ, j0, j1, q0)) return;
    __shared__ __align__(128) uint16_t qs[kAQ * kAD];
    __shared__ __align__(128) uint16_t ks[kT * kAD];
    __shared__ __align__(128) uint16_t vs[kT * kAD];
    const int h = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const uint16_t *Q = pack + (size_t)h * n * kAD, *K = pack + ((size_t)heads + h) * n * kAD, *Vv = pack + ((size_t)2 * heads + h) * n * kAD;
    int r0[2], r1[2];
    bool l0[2], l1[2];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) r0[hh] = q0 + 32 * warp + 16 * hh + gr, r1[hh] = r0[hh] + 8, l0[hh] = r0[hh] < j1, l1[hh] = r1[hh] < j1;
    float acc[2][2 * kC][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++)
#pragma unroll
        for (int u = 0; u < 2 * kC; u++) acc[hh][u][0] = acc[hh][u][1] = acc[hh][u][2] = acc[hh][u][3] = 0.f;
    float m[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}}, l[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    const int tiles = (j1 - j0 + kT - 1) / kT;
    auto cp = [&](uint16_t *dst, const uint16_t *src, int r0_, int nr) {  // nr rows from src row r0_ (rows past nr: zeros), one group
#pragma unroll
        for (int i = 0; i < kCh; i++) {
            const int idx = tid + i * 128, j = idx >> 3, c = idx & 7;
            const bool in = j < nr;
            kg_cp16(&dst[kg_sw(j, c)], src + (size_t)(r0_ + (in ? j : 0)) * kAD + 8 * c, in);
        }
        kg_cp_commit();
    };
    auto tile0 = [&](int it) { return j0 + kT * (tiles - 1 - it); };
    const int mi = lane >> 3, mr = lane & 7;
    cp(qs, Q, q0, min(kAQ, j1 - q0));
    cp(ks, K, tile0(0), min(kT, j1 - tile0(0)));
    cp(vs, Vv, tile0(0), min(kT, j1 - tile0(0)));
    kg_cp_wait<1>();  // Q and tile 0's K
    __syncthreads();
    for (int it = 0; it < tiles; it++) {
        const int nk = min(kT, j1 - tile0(it));
        const bool nxt = it + 1 < tiles;
        float s[2][kT / 8][4];
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int nt = 0; nt < kT / 8; nt++) s[hh][nt][0] = s[hh][nt][1] = s[hh][nt][2] = s[hh][nt][3] = 0.f;
#pragma unroll
        for (int c = 0; c < kC; c += 2) {  // k-steps c, c + 1
            uint32_t qa[2][2][4];
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const int row = 32 * warp + 16 * hh + (lane & 7) + 8 * ((lane >> 3) & 1);
                    kg_ldm4(qa[hh][cc][0], qa[hh][cc][1], qa[hh][cc][2], qa[hh][cc][3], &qs[kg_sw(row, 2 * (c + cc) + (lane >> 4))]);
                }
#pragma unroll
            for (int nt = 0; nt < kT / 8; nt++) {
                uint32_t kb[2][2];
                kg_ldm4(kb[0][0], kb[0][1], kb[1][0], kb[1][1], &ks[kg_sw(8 * nt + mr, 2 * c + mi)]);
#pragma unroll
                for (int cc = 0; cc < 2; cc++)
#pragma unroll
                    for (int hh = 0; hh < 2; hh++)
                        kg_mma(s[hh][nt], qa[hh][cc][0], qa[hh][cc][1], qa[hh][cc][2], qa[hh][cc][3], kb[cc][0], kb[cc][1]);
            }
        }
        __syncthreads();  // this tile's K read by every warp
        if (nxt) cp(ks, K, tile0(it + 1), min(kT, j1 - tile0(it + 1)));
        uint32_t pk[2][kT / 16][4];
        auto softmax = [&](auto full) {  // full: a tile of 128 keys, the mask folded away (the same values)
            constexpr bool F = decltype(full)::value;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int nt = 0; nt < kT / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = F || 8 * nt + 2 * t + (e & 1) < nk;
                    s[hh][nt][e] = in ? s[hh][nt][e] : -INFINITY;
                    if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[hh][nt][e]);
                }
            float mn[2], ms[2], cf[2];
#pragma unroll
            for (int r = 0; r < 2; r++) {
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
                mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
                mn[r] = fmaxf(m[hh][r], mt[r]);
                cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[hh][r], mn[r]), sl2)) : 0.f;
                ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
                m[hh][r] = mn[r];
            }
#pragma unroll
            for (int nt = 0; nt < kT / 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const bool in = F || 8 * nt + 2 * t + (e & 1) < nk;
                    const int r = e >> 1;
                    const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[hh][nt][e], sl2), ms[r])) : 0.f;
                    s[hh][nt][e] = p;
                    if (nt == 0 && (e & 1) == 0)
                        l[hh][r] = !it ? p : __fmaf_rn(l[hh][r], cf[r], p);
                    else
                        l[hh][r] = __fadd_rn(l[hh][r], p);
                }
            if (it) {
#pragma unroll
                for (int u = 0; u < 2 * kC; u++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[hh][u][e] = __fmul_rn(acc[hh][u][e], cf[e >> 1]);
            }
#pragma unroll
            for (int kc = 0; kc < kT / 16; kc++) {
                pk[hh][kc][0] = kg_pack(bf16r(s[hh][2 * kc][0]), bf16r(s[hh][2 * kc][1]));
                pk[hh][kc][1] = kg_pack(bf16r(s[hh][2 * kc][2]), bf16r(s[hh][2 * kc][3]));
                pk[hh][kc][2] = kg_pack(bf16r(s[hh][2 * kc + 1][0]), bf16r(s[hh][2 * kc + 1][1]));
                pk[hh][kc][3] = kg_pack(bf16r(s[hh][2 * kc + 1][2]), bf16r(s[hh][2 * kc + 1][3]));
            }
        }
        };
        if (nk == kT) softmax(std::true_type{});
        else softmax(std::false_type{});
        if (nxt) kg_cp_wait<1>();  // this tile's V (the next K behind it)
        else kg_cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int kc = 0; kc < kT / 16; kc++)
#pragma unroll
            for (int u = 0; u < 2 * kC; u += 2) {
                uint32_t vb[4];
                kg_ldm4t(vb[0], vb[1], vb[2], vb[3], &vs[kg_sw(16 * kc + (mi & 1) * 8 + mr, u + (mi >> 1))]);
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    kg_mma(acc[hh][u], pk[hh][kc][0], pk[hh][kc][1], pk[hh][kc][2], pk[hh][kc][3], vb[0], vb[1]);
                    kg_mma(acc[hh][u + 1], pk[hh][kc][0], pk[hh][kc][1], pk[hh][kc][2], pk[hh][kc][3], vb[2], vb[3]);
                }
            }
        if (nxt) {
            kg_cp_wait<0>();  // the next K
            __syncthreads();  // this tile's V read by every warp, the next K in
            cp(vs, Vv, tile0(it + 1), min(kT, j1 - tile0(it + 1)));
        }
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        float inv[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            l[hh][r] = __fadd_rn(l[hh][r], __shfl_xor_sync(0xffffffffu, l[hh][r], 2));
            l[hh][r] = __fadd_rn(l[hh][r], __shfl_xor_sync(0xffffffffu, l[hh][r], 1));
            inv[r] = l[hh][r] == 0.f || l[hh][r] != l[hh][r] ? 1.f : __fdiv_rn(1.f, l[hh][r]);
        }
#pragma unroll
        for (int u = 0; u < 2 * kC; u++) {
            const int d = 8 * u + 2 * t;
            const float y00 = bf16r(__fmul_rn(acc[hh][u][0], inv[0])), y01 = bf16r(__fmul_rn(acc[hh][u][1], inv[0]));
            const float y10 = bf16r(__fmul_rn(acc[hh][u][2], inv[1])), y11 = bf16r(__fmul_rn(acc[hh][u][3], inv[1]));
            const size_t a0 = (size_t)r0[hh] * heads * kAD + (size_t)h * kAD + d, a1 = (size_t)r1[hh] * heads * kAD + (size_t)h * kAD + d;
            if (kOb) {
                if (l0[hh]) *(uint32_t *)(o16 + a0) = kg_pack(y00, y01);
                if (l1[hh]) *(uint32_t *)(o16 + a1) = kg_pack(y10, y11);
            } else {
                if (l0[hh]) o[a0] = y00, o[a0 + 1] = y01;
                if (l1[hh]) o[a1] = y10, o[a1 + 1] = y11;
            }
        }
    }
}

__device__ __forceinline__ float kg_xor_sum(float v);

// the SwiGLU pairs' reference (the one-warp path of kind 3): gu [n][2 w] with rows interleaved by 8 as the weights are -> y [n][w]
__global__ void kg_swiglu_pairs(float *y, const float *gu, int n, int w, float limit) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * w) return;
    const size_t m = i / w;
    const int c = (int)(i % w), q = c / 8, e = c % 8;
    y[i] = kg_swiglu1(gu[m * 2 * w + 16 * q + e], gu[m * 2 * w + 16 * q + 8 + e], limit);
}

// The fast path's q / k RMSNorm, axial RoPE and packing in one pass: a warp a (row, head) of hd 64, lane l the values l and l + 32
// (the pair the RoPE rotates). q and k: kg_qk_norm's arithmetic, then kernels_vision.cu kv_rope's (each product fp32, their sum,
// bf16); v as it is; all three into pack [3][heads][n][64] as BF16. The same values kg_qk_norm, stbl_qv_rope and kg_pack_qkv give
// one after another (the slow path), in one read of qkv.
__global__ void kg_qkrope_pack(uint16_t *pack, const float *qkv, const uint16_t *qw, const uint16_t *kw, const float *cosv, const float *sinv,
                               int n, int heads, float eps) {
    pdl_wait();
    const int v = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= n * heads) return;
    const int row = v / heads, h = v % heads;
    const float *cr = cosv + (size_t)row * kAD, *sr = sinv + (size_t)row * kAD;
#pragma unroll
    for (int part = 0; part < 3; part++) {
        const float *x = qkv + (size_t)row * 3 * heads * kAD + (size_t)part * heads * kAD + (size_t)h * kAD;
        float lo = x[lane], hi = x[lane + 32];
        if (part < 2) {
            const uint16_t *w = part ? kw : qw;
            float s = __fadd_rn(__fadd_rn(0.f, __fmul_rn(lo, lo)), __fmul_rn(hi, hi));
            s = kg_xor_sum(s);
            const float r = rsqrtf(__fadd_rn(__fmul_rn(s, __frcp_rn((float)kAD)), eps));
            lo = bf16r(__fmul_rn(kg_bfw(w[lane]), bf16r(__fmul_rn(lo, r))));
            hi = bf16r(__fmul_rn(kg_bfw(w[lane + 32]), bf16r(__fmul_rn(hi, r))));
            const float nl = bf16r(__fadd_rn(__fmul_rn(lo, cr[lane]), __fmul_rn(-hi, sr[lane])));
            const float nh = bf16r(__fadd_rn(__fmul_rn(hi, cr[lane + 32]), __fmul_rn(lo, sr[lane + 32])));
            lo = nl, hi = nh;
        }
        uint16_t *o = pack + (((size_t)part * heads + h) * n + row) * kAD;
        o[lane] = (uint16_t)(__float_as_uint(lo) >> 16), o[lane + 32] = (uint16_t)(__float_as_uint(hi) >> 16);
    }
}

// ---------------------------------------------------------------------------------------------------- norms, SwiGLU

__device__ __forceinline__ float kg_xor_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// a warp a row of dim (dim % 128 == 0): lane l its values at 4 l + 128 j .. + 3 in order; kOb: y as BF16 bits (yb) in place of y
template <bool kOb = false>
__global__ void kg_rmsnorm(float *y, const float *x, const uint16_t *w, int n, int dim, float eps, uint16_t *yb = nullptr) {
    pdl_wait();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= n) return;
    const float *xr = x + (size_t)row * dim;
    float s = 0.f;
    for (int c = 4 * lane; c < dim; c += 128)
#pragma unroll
        for (int e = 0; e < 4; e++) s = __fadd_rn(s, __fmul_rn(xr[c + e], xr[c + e]));
    s = kg_xor_sum(s);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, __frcp_rn((float)dim)), eps));
    for (int c = 4 * lane; c < dim; c += 128)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float v = bf16r(__fmul_rn(kg_bfw(w[c + e]), bf16r(__fmul_rn(xr[c + e], r))));
            if (kOb) yb[(size_t)row * dim + c + e] = (uint16_t)(__float_as_uint(v) >> 16);
            else y[(size_t)row * dim + c + e] = v;
        }
}

// a warp a (row, q or k, head) of hd (hd % 32 == 0): lane l its values l, l + 32, ...
__global__ void kg_qk_norm(float *qkv, const uint16_t *qw, const uint16_t *kw, int n, int heads, int hd, float eps) {
    pdl_wait();
    const int v = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (v >= n * 2 * heads) return;
    const int row = v / (2 * heads), part = v / heads % 2, h = v % heads;
    float *x = qkv + (size_t)row * 3 * heads * hd + (size_t)part * heads * hd + (size_t)h * hd;
    const uint16_t *w = part ? kw : qw;
    float s = 0.f;
    for (int d = lane; d < hd; d += 32) s = __fadd_rn(s, __fmul_rn(x[d], x[d]));
    s = kg_xor_sum(s);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, __frcp_rn((float)hd)), eps));
    for (int d = lane; d < hd; d += 32) x[d] = bf16r(__fmul_rn(kg_bfw(w[d]), bf16r(__fmul_rn(x[d], r))));
}

__global__ void kg_swiglu(float *y, const float *gate, const float *up, size_t count, float limit) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float g = fminf(gate[i], limit), u = fmaxf(fminf(up[i], limit), -limit);
    const float s = bf16r(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))));
    y[i] = bf16r(__fmul_rn(s, u));
}

// torch's WelfordDataLN steps (models/qwen4_exp/kernels_vision.cu kv_w_add / kv_w_comb with kFma 1)
struct KgW {
    float mean, m2, count;
};
__device__ __forceinline__ KgW kg_w_add(float v, KgW a) {
    const float delta = __fsub_rn(v, a.mean), nc = __fadd_rn(a.count, 1.f), inv = __fdiv_rn(1.f, nc);
    const float nm = __fmaf_rn(delta, inv, a.mean);
    const float dd = __fsub_rn(v, nm);
    return {nm, __fmaf_rn(delta, dd, a.m2), nc};
}
__device__ __forceinline__ KgW kg_w_comb(KgW a, KgW b) {
    const float delta = __fsub_rn(b.mean, a.mean), cnt = __fadd_rn(a.count, b.count);
    if (cnt == 0.f) return {0.f, 0.f, 0.f};
    const float coef = __fdiv_rn(1.f, cnt), na = __fmul_rn(a.count, coef), nb = __fmul_rn(b.count, coef);
    const float mean = __fmaf_rn(na, a.mean, __fmul_rn(nb, b.mean));
    const float s = __fadd_rn(a.m2, b.m2);
    return {mean, __fmaf_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb, s), cnt};
}

// one row a block of 128 threads; thread t the vectors of 4 at t, t + 128, ...; the warp combines by shfl_down 16 .. 1, the warps
// by halving in shared memory; each combine with the other side first (cuWelfordCombine(wd, other) with the (dataB, dataA)
// signature); var = m2 / dim; rstd = rsqrtf(var + eps); y = fma(gamma, rstd (x - mean), beta), bf16
__global__ void __launch_bounds__(128) kg_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
    pdl_wait();
    constexpr int kThreads = 128, nwarp = kThreads / 32;
    __shared__ float buf[3 * nwarp];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const int t = threadIdx.x, lane = t & 31, wy = t >> 5, nvec = dim / 4;
    KgW wd = {0.f, 0.f, 0.f};
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < 4; ii++) wd = kg_w_add(xr[i * 4 + ii], wd);
    for (int o = 16; o > 0; o >>= 1) {
        const KgW o2 = {__shfl_down_sync(0xffffffffu, wd.mean, o), __shfl_down_sync(0xffffffffu, wd.m2, o),
                        __shfl_down_sync(0xffffffffu, wd.count, o)};
        wd = kg_w_comb(o2, wd);
    }
    for (int off = nwarp / 2; off > 0; off /= 2) {
        if (lane == 0 && wy >= off && wy < 2 * off) {
            const int k = wy - off;
            buf[2 * k] = wd.mean, buf[2 * k + 1] = wd.m2, buf[2 * nwarp + k] = wd.count;
        }
        __syncthreads();
        if (lane == 0 && wy < off) wd = kg_w_comb(KgW{buf[2 * wy], buf[2 * wy + 1], buf[2 * nwarp + wy]}, wd);
        __syncthreads();
    }
    if (t == 0) buf[0] = wd.mean, buf[1] = __fdiv_rn(wd.m2, (float)dim);
    __syncthreads();
    const float mean = buf[0], rstd = rsqrtf(__fadd_rn(buf[1], eps));
    float *yr = y + (size_t)blockIdx.x * dim;
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < 4; ii++) {
            const int c = i * 4 + ii;
            const float z = __fmul_rn(rstd, __fsub_rn(xr[c], mean));
            yr[c] = bf16r(__fmaf_rn(kg_bfw(w[c]), z, kg_bfw(b[c])));
        }
}

// tests: a value per index from a seed, a BF16 value of moderate size
__global__ void kg_fill(float *x, size_t count, uint32_t seed) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
    x[i] = bf16r(((float)(h & 0xffff) - 32768.f) * (1.f / 16384.f));
}
__global__ void kg_fill16(uint16_t *x, size_t count, uint32_t seed) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    uint32_t h = (uint32_t)i * 2246822519u ^ seed;
    h ^= h >> 13, h *= 2654435761u, h ^= h >> 16;
    x[i] = (uint16_t)(__float_as_uint(bf16r(((float)(h & 0xffff) - 32768.f) * (1.f / 262144.f))) >> 16);
}
__global__ void kg_count_diff(const float *a, const float *b, size_t count, unsigned long long *out) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count && __float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(out, 1ull);
}

void kg_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("vision tower: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- host

extern "C" void stbl_gv_linear(float *y, const GvLinear *l, const float *x, const float *res, int n, int kind, int tiled, cudaStream_t st) {
    if (l->rows <= 0 || l->rows % 8 || l->k <= 0 || l->k % 8 || kind < 0 || kind > 3 || (kind == 2) != (res != nullptr && kind != 3) ||
        (kind == 0 && !l->bias) || (kind == 3 && (l->rows % 16 || (!tiled && !res))))
        throw std::runtime_error("stbl_gv_linear: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    KgG g = {};
    g.y = y, g.x = x, g.res = kind == 2 ? res : nullptr, g.w = l->w, g.bias = l->bias, g.rows = l->rows, g.k = l->k, g.n = n, g.limit = l->limit;
    g.group = tiled;
    if (tiled) {
        const dim3 grid((unsigned)GRID(g.rows, kTN), (unsigned)GRID(g.n, kTM));
        if (kind == 0) launch(kg_gemm_tiled<0>, grid, 256, 0, st, g);
        else if (kind == 1) launch(kg_gemm_tiled<1>, grid, 256, 0, st, g);
        else if (kind == 2) launch(kg_gemm_tiled<2>, grid, 256, 0, st, g);
        else launch(kg_gemm_tiled<3>, grid, 256, 0, st, g);
        return;
    }
    if (GRID(g.n, 16) > 65535) throw std::runtime_error("stbl_gv_linear: " + std::to_string(n) + " positions for the one-warp form");
    const dim3 grid((unsigned)GRID(g.rows, 64), (unsigned)GRID(g.n, 16));
    if (kind == 3) {  // the reference: kind 1 into res [n][rows] (interleaved), then the pairs
        g.y = (float *)res;
        launch(kg_gemm_warp<1>, grid, 256, 0, st, g);
        launch(kg_swiglu_pairs, dim3((unsigned)GRID((size_t)n * (g.rows / 2), 256)), 256, 0, st, y, (const float *)res, n, g.rows / 2, l->limit);
    } else if (kind == 0) launch(kg_gemm_warp<0>, grid, 256, 0, st, g);
    else if (kind == 1) launch(kg_gemm_warp<1>, grid, 256, 0, st, g);
    else launch(kg_gemm_warp<2>, grid, 256, 0, st, g);
}

extern "C" void stbl_gv_linear_b(float *y, uint16_t *yb, const GvLinear *l, const uint16_t *xb, const float *res, int n, int kind, int group,
                                 int async, cudaStream_t st) {
    if (l->rows <= 0 || l->rows % 8 || l->k <= 0 || l->k % 8 || kind < 1 || kind > 3 || (kind == 2) != (res != nullptr) ||
        (kind == 3 && l->rows % 16) || (yb != nullptr) != (kind == 3 && !y) || group < 1)
        throw std::runtime_error("stbl_gv_linear_b: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    KgG g = {};
    g.y = y, g.yb = yb, g.xb = xb, g.res = res, g.w = l->w, g.bias = l->bias, g.rows = l->rows, g.k = l->k, g.n = n, g.limit = l->limit, g.group = group;
    const dim3 grid((unsigned)GRID(g.rows, kTN), (unsigned)GRID(g.n, kTM));
    if (async) {
        if (kind == 1) launch(kg_gemm_tiled<1, true, false, true>, grid, 256, 0, st, g);
        else if (kind == 2) launch(kg_gemm_tiled<2, true, false, true>, grid, 256, 0, st, g);
        else if (yb) launch(kg_gemm_tiled<3, true, true, true>, grid, 256, 0, st, g);
        else launch(kg_gemm_tiled<3, true, false, true>, grid, 256, 0, st, g);
        return;
    }
    if (kind == 1) launch(kg_gemm_tiled<1, true>, grid, 256, 0, st, g);
    else if (kind == 2) launch(kg_gemm_tiled<2, true>, grid, 256, 0, st, g);
    else if (yb) launch(kg_gemm_tiled<3, true, true>, grid, 256, 0, st, g);
    else launch(kg_gemm_tiled<3, true>, grid, 256, 0, st, g);
}

// BF16 bits -> fp32 (the GEMM check of the BF16 output)
__global__ void kg_b2f(float *y, const uint16_t *x, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) y[i] = __uint_as_float((uint32_t)x[i] << 16);
}

// fp32 (BF16 values) -> BF16 bits, 8 a thread (the separate conversion arm of the BF16 input)
__global__ void kg_f2b(uint16_t *y, const float *x, size_t n8) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const float4 a = *(const float4 *)(x + 8 * i), b = *(const float4 *)(x + 8 * i + 4);
    uint4 v;
    v.x = kg_pack(a.x, a.y), v.y = kg_pack(a.z, a.w), v.z = kg_pack(b.x, b.y), v.w = kg_pack(b.z, b.w);
    *(uint4 *)(y + 8 * i) = v;
}

extern "C" void stbl_gv_f2b(uint16_t *y, const float *x, size_t count, cudaStream_t st) {
    if (count % 8) throw std::runtime_error("stbl_gv_f2b: a count not a multiple of 8");
    if (count) launch(kg_f2b, dim3((unsigned)GRID(count / 8, 256)), 256, 0, st, y, x, count / 8);
}

extern "C" void stbl_gv_attn64_packed(float *o, const uint16_t *pack, const int *cu, int segs, int n, int heads, cudaStream_t st) {
    if (n <= 0) return;
    const float scale = (float)(1.0 / sqrt((double)kAD));
    const float sl2 = (float)((double)scale * 1.4426950408889634074);
    launch(kg_attn64, dim3((unsigned)(GRID(n, kAQ) + segs), (unsigned)heads), 32 * kAW, 0, st, o, pack, cu, segs, n, heads, sl2);
}

extern "C" void stbl_gv_attn_v(int variant, float *o, uint16_t *o16, const uint16_t *pack, const int *cu, int segs, int n, int heads,
                               cudaStream_t st) {
    if (n <= 0) return;
    const float scale = (float)(1.0 / sqrt((double)kAD));
    const float sl2 = (float)((double)scale * 1.4426950408889634074);
    const dim3 grid((unsigned)(GRID(n, kAQ) + segs), (unsigned)heads);
    const bool ob = o16 != nullptr;
    if (variant == 1 && !ob) return launch(kg_attn64, grid, 32 * kAW, 0, st, o, pack, cu, segs, n, heads, sl2);
    if (variant == 1) return launch(kg_attn<8, false, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 2) return ob ? launch(kg_attn<4, false, true>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                : launch(kg_attn<4, false, false>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 3) return ob ? launch(kg_attn<4, true, true>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                : launch(kg_attn<4, true, false>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 4) return ob ? launch(kg_attn<8, true, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                : launch(kg_attn<8, true, false>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 5) return ob ? launch(kg_attn<8, true, true, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                : launch(kg_attn<8, true, false, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    // 6: 5 with the probabilities packed before the wait; 7: 6 with 2 blocks an SM asked; 8: 4 with the full tiles' softmax; 9: 7 and 8;
    // 10: 8 with 2 blocks an SM and the two groups a phase apart; 11: 9 with the fragments loaded a step ahead; 12: 4 declared with
    // __launch_bounds__'s first argument only (kg_attn1); 13: kg_attn128 (128 keys a tile: not these bits), 14: 13 with 2 blocks an SM asked, 15: 13 with the row sum's rescale apart, 16: kg_attn128w (13's bits in the official kernel's layout); 17: 10 with the named barriers' .aligned forms (bar.sync / bar.arrive)
#define KG_ATTN_V(V, SPLIT, OPT)                                                                                                  \
    if (variant == V) return ob ? launch(kg_attn<8, true, true, SPLIT, OPT>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2) \
                                : launch(kg_attn<8, true, false, SPLIT, OPT>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    KG_ATTN_V(6, true, 1)
    KG_ATTN_V(7, true, 5)
    KG_ATTN_V(8, false, 2)
    KG_ATTN_V(9, true, 7)
    KG_ATTN_V(10, false, 22)
    KG_ATTN_V(11, true, 39)
    KG_ATTN_V(17, false, 86)
#undef KG_ATTN_V
    if (variant == 12) return ob ? launch(kg_attn1<8, true, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                 : launch(kg_attn1<8, true, false>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 13) return ob ? launch(kg_attn128<true, 1>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                 : launch(kg_attn128<false, 1>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 14) return ob ? launch(kg_attn128<true, 2>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                 : launch(kg_attn128<false, 2>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 15) return ob ? launch(kg_attn128<true, 1, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                 : launch(kg_attn128<false, 1, true>, grid, 256, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    if (variant == 16) return ob ? launch(kg_attn128w<true>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2)
                                 : launch(kg_attn128w<false>, grid, 128, 0, st, o, o16, pack, cu, segs, n, heads, sl2);
    throw std::runtime_error("stbl_gv_attn_v: variant " + std::to_string(variant) +
                             " (1 8 warps, 2 4 warps, 3 4 warps cp.async, 4 8 warps cp.async, 5 the same with K and V apart, 6 .. 17 vision.h)");
}

extern "C" void stbl_gv_qkrope_pack(uint16_t *pack, const float *qkv, const uint16_t *qw, const uint16_t *kw, const float *cosv, const float *sinv,
                                    int n, int heads, int hd, float eps, cudaStream_t st) {
    if (hd != kAD) throw std::runtime_error("stbl_gv_qkrope_pack: head dim " + std::to_string(hd) + " (64 only)");
    if (n > 0) launch(kg_qkrope_pack, dim3((unsigned)GRID((size_t)n * heads, 8)), 256, 0, st, pack, qkv, qw, kw, cosv, sinv, n, heads, eps);
}

extern "C" void stbl_gv_attn64(float *o, const float *qkv, uint16_t *pack, const int *cu, int segs, int n, int heads, cudaStream_t st) {
    if (n <= 0) return;
    launch(kg_pack_qkv, dim3((unsigned)GRID((size_t)n * 3 * heads * (kAD / 8), 256)), 256, 0, st, pack, qkv, n, heads);
    const float scale = (float)(1.0 / sqrt((double)kAD));                    // kernels_vattn.cu's
    const float sl2 = (float)((double)scale * 1.4426950408889634074);       // its FlashAttention scale_softmax_log2
    launch(kg_attn64, dim3((unsigned)(GRID(n, kAQ) + segs), (unsigned)heads), 32 * kAW, 0, st, o, (const uint16_t *)pack, cu, segs, n, heads, sl2);
}

extern "C" void stbl_gv_rmsnorm(float *y, const float *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st) {
    if (dim % 128) throw std::runtime_error("stbl_gv_rmsnorm: dim " + std::to_string(dim));
    if (n > 0) launch(kg_rmsnorm<false>, dim3((unsigned)GRID(n, 8)), 256, 0, st, y, x, w, n, dim, eps, (uint16_t *)nullptr);
}

extern "C" void stbl_gv_rmsnorm_b(uint16_t *yb, const float *x, const uint16_t *w, int n, int dim, float eps, cudaStream_t st) {
    if (dim % 128) throw std::runtime_error("stbl_gv_rmsnorm_b: dim " + std::to_string(dim));
    if (n > 0) launch(kg_rmsnorm<true>, dim3((unsigned)GRID(n, 8)), 256, 0, st, (float *)nullptr, x, w, n, dim, eps, yb);
}

extern "C" void stbl_gv_qk_norm(float *qkv, const uint16_t *qw, const uint16_t *kw, int n, int heads, int hd, float eps, cudaStream_t st) {
    if (hd % 32) throw std::runtime_error("stbl_gv_qk_norm: head dim " + std::to_string(hd));
    if (n > 0) launch(kg_qk_norm, dim3((unsigned)GRID((size_t)n * 2 * heads, 8)), 256, 0, st, qkv, qw, kw, n, heads, hd, eps);
}

extern "C" void stbl_gv_swiglu(float *y, const float *gate, const float *up, size_t count, float limit, cudaStream_t st) {
    if (count) launch(kg_swiglu, dim3((unsigned)GRID(count, 256)), 256, 0, st, y, gate, up, count, limit);
}

extern "C" void stbl_gv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st) {
    if (dim % 4) throw std::runtime_error("stbl_gv_layernorm: dim " + std::to_string(dim));
    if (n > 0) launch(kg_layernorm, dim3((unsigned)n), 128, 0, st, y, x, w, b, dim, eps);
}

extern "C" void stbl_gv_rc(const int *grid, int images, int merge, int *rc) {
    size_t at = 0;
    for (int im = 0; im < images; im++) {
        const int T = grid[3 * im], H = grid[3 * im + 1], W = grid[3 * im + 2], bw = W / merge;
        for (int f = 0; f < T; f++)
            for (int i = 0; i < H * W; i++, at++) {
                const int in_col = i % merge, in_row = i / merge % merge, bcol = i / (merge * merge) % bw, brow = i / (merge * merge * bw);
                rc[2 * at] = brow * merge + in_row, rc[2 * at + 1] = bcol * merge + in_col;
            }
    }
}

extern "C" void stbl_gv_inv_freq(const GvCfg *c, float *inv) {
    const int sd = c->hd / 2;
    for (int i = 0; 2 * i < sd; i++) inv[i] = 1.0f / powf((float)c->theta, (float)(2 * i) / (float)sd);
}

extern "C" int stbl_gv_gemm_check(int n, int rows, int k, int kind, uint32_t seed, long long *out, char *err, int errlen) {
    std::vector<void *> mem;
    auto dev = [&](size_t bytes) {
        void *p = nullptr;
        kg_ck(cudaMalloc(&p, bytes), "cudaMalloc");
        mem.push_back(p);
        return p;
    };
    int rc = 0;
    cudaStream_t st = nullptr;
    try {
        kg_ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        float *x = (float *)dev((size_t)n * k * 4), *res = (float *)dev((size_t)n * rows * 4);
        float *y1 = (float *)dev((size_t)n * rows * 4), *y0 = (float *)dev((size_t)n * rows * 4), *scr = (float *)dev((size_t)n * rows * 4);
        uint16_t *w = (uint16_t *)dev((size_t)rows * k * 2), *bias = (uint16_t *)dev((size_t)rows * 2);
        unsigned long long *cnt = (unsigned long long *)dev(8);
        kg_fill<<<(unsigned)GRID((size_t)n * k, 256), 256, 0, st>>>(x, (size_t)n * k, seed);
        kg_fill<<<(unsigned)GRID((size_t)n * rows, 256), 256, 0, st>>>(res, (size_t)n * rows, seed ^ 0x5bd1e995u);
        kg_fill16<<<(unsigned)GRID((size_t)rows * k, 256), 256, 0, st>>>(w, (size_t)rows * k, seed ^ 0x27d4eb2fu);
        kg_fill16<<<(unsigned)GRID((size_t)rows, 256), 256, 0, st>>>(bias, (size_t)rows, seed ^ 0x165667b1u);
        GvLinear l;
        l.rows = rows, l.k = k, l.w = w, l.bias = (kind == 3 || kind == 5) ? nullptr : bias, l.limit = 0.5f;  // a limit the random values cross
        // kinds 6, 7, 8, 9: 1, 2, 4 and 4 with the BF16 output, the tiled form on x as BF16 bits (stbl_gv_linear_b); 10 .. 13: the same
        // by cp.async
        const int as = kind >= 10 ? 1 : 0;
        if (as) kind -= 4;
        const bool xbf = kind >= 6;
        const int kd = kind == 3 ? 1 : kind == 6 ? 1 : kind == 7 ? 2 : kind >= 8 ? 3 : kind >= 4 ? 3 : kind;
        const size_t outn = (size_t)n * (kd == 3 ? rows / 2 : rows);
        const char *ge = getenv("STBL_GV_GEMM_GROUP");
        const int grp = std::max(1, ge && ge[0] ? atoi(ge) : 1);  // the tiled form's raster (the tower's switch STBL_GV_GEMM_GROUP)
        uint16_t *xb = (uint16_t *)dev((size_t)n * k * 2), *yb = (uint16_t *)dev(outn * 2);
        cudaEvent_t e0, e1, e2;
        kg_ck(cudaEventCreate(&e0), "event"), kg_ck(cudaEventCreate(&e1), "event"), kg_ck(cudaEventCreate(&e2), "event");
        const float *r1 = kd == 2 ? res : nullptr, *r0 = kd == 2 ? res : kd == 3 ? scr : nullptr;
        auto fast = [&]() {
            if (!xbf) return stbl_gv_linear(y1, &l, x, r1, n, kd, grp, st);
            stbl_gv_f2b(xb, x, (size_t)n * k, st);  // (outside the timed region: the warm-up converts the same x)
            if (kind == 9) stbl_gv_linear_b(nullptr, yb, &l, xb, nullptr, n, 3, grp, as, st);
            else stbl_gv_linear_b(y1, nullptr, &l, xb, r1, n, kd, grp, as, st);
        };
        fast();  // warm-up
        stbl_gv_linear(y0, &l, x, r0, n, kd, 0, st);
        kg_ck(cudaEventRecord(e0, st), "event");
        if (xbf && kind == 9) stbl_gv_linear_b(nullptr, yb, &l, xb, nullptr, n, 3, grp, as, st);
        else if (xbf) stbl_gv_linear_b(y1, nullptr, &l, xb, r1, n, kd, grp, as, st);
        else stbl_gv_linear(y1, &l, x, r1, n, kd, grp, st);
        kg_ck(cudaEventRecord(e1, st), "event");
        if (kind == 9) kg_b2f<<<(unsigned)GRID(outn, 256), 256, 0, st>>>(y1, yb, outn);
        stbl_gv_linear(y0, &l, x, r0, n, kd, 0, st);
        kg_ck(cudaEventRecord(e2, st), "event");
        kg_ck(cudaMemsetAsync(cnt, 0, 8, st), "memset");
        kg_count_diff<<<(unsigned)GRID(outn, 256), 256, 0, st>>>(y1, y0, outn, cnt);
        unsigned long long h = 0;
        kg_ck(cudaMemcpyAsync(&h, cnt, 8, cudaMemcpyDeviceToHost, st), "copy");
        kg_ck(cudaStreamSynchronize(st), "sync");
        kg_ck(cudaGetLastError(), "kernels");
        float t1 = 0, t0 = 0;
        cudaEventElapsedTime(&t1, e0, e1), cudaEventElapsedTime(&t0, e1, e2);
        cudaEventDestroy(e0), cudaEventDestroy(e1), cudaEventDestroy(e2);
        out[0] = (long long)h, out[1] = (long long)(t1 * 1000.f), out[2] = (long long)(t0 * 1000.f);
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        rc = -1;
    }
    for (void *p : mem) cudaFree(p);
    if (st) cudaStreamDestroy(st);
    return rc;
}

extern "C" int stbl_gv_attn_run(int variant, const uint16_t *pack_h, int n, int heads, uint16_t *out_h, char *err, int errlen) {
    std::vector<void *> mem;
    auto dev = [&](size_t bytes) {
        void *p = nullptr;
        kg_ck(cudaMalloc(&p, bytes), "cudaMalloc");
        mem.push_back(p);
        return p;
    };
    int rc = 0;
    cudaStream_t st = nullptr;
    try {
        if (n <= 0 || heads <= 0) throw std::runtime_error("stbl_gv_attn_run: n " + std::to_string(n) + ", heads " + std::to_string(heads));
        kg_ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        const size_t np = (size_t)n * 3 * heads * kAD, no = (size_t)n * heads * kAD;
        uint16_t *pack = (uint16_t *)dev(np * 2), *o16 = (uint16_t *)dev(no * 2);
        int *dcu = (int *)dev(8);
        const int cu[2] = {0, n};
        kg_ck(cudaMemcpyAsync(pack, pack_h, np * 2, cudaMemcpyHostToDevice, st), "copy");
        kg_ck(cudaMemcpyAsync(dcu, cu, 8, cudaMemcpyHostToDevice, st), "copy");
        stbl_gv_attn_v(variant, nullptr, o16, pack, dcu, 1, n, heads, st);
        kg_ck(cudaMemcpyAsync(out_h, o16, no * 2, cudaMemcpyDeviceToHost, st), "copy");
        kg_ck(cudaStreamSynchronize(st), "sync");
        kg_ck(cudaGetLastError(), "kernels");
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        rc = -1;
    }
    for (void *p : mem) cudaFree(p);
    if (st) cudaStreamDestroy(st);
    return rc;
}

extern "C" int stbl_gv_attn_check(const int *lens, int segs, int heads, uint32_t seed, long long *out, char *err, int errlen) {
    std::vector<void *> mem;
    auto dev = [&](size_t bytes) {
        void *p = nullptr;
        kg_ck(cudaMalloc(&p, bytes), "cudaMalloc");
        mem.push_back(p);
        return p;
    };
    int rc = 0;
    cudaStream_t st = nullptr;
    try {
        std::vector<int> cu(1, 0);
        for (int i = 0; i < segs; i++) cu.push_back(cu.back() + lens[i]);
        const int n = cu.back();
        kg_ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
        float *qkv = (float *)dev((size_t)n * 3 * heads * kAD * 4), *o1 = (float *)dev((size_t)n * heads * kAD * 4);
        float *o0 = (float *)dev((size_t)n * heads * kAD * 4);
        uint16_t *pack = (uint16_t *)dev((size_t)n * 3 * heads * kAD * 2);
        int *dcu = (int *)dev(cu.size() * 4);
        unsigned long long *cnt = (unsigned long long *)dev(8);
        kg_ck(cudaMemcpyAsync(dcu, cu.data(), cu.size() * 4, cudaMemcpyHostToDevice, st), "copy");
        kg_fill<<<(unsigned)GRID((size_t)n * 3 * heads * kAD, 256), 256, 0, st>>>(qkv, (size_t)n * 3 * heads * kAD, seed);
        cudaEvent_t e0, e1, e2;
        kg_ck(cudaEventCreate(&e0), "event"), kg_ck(cudaEventCreate(&e1), "event"), kg_ck(cudaEventCreate(&e2), "event");
        // the fast side: the pack, then the variant of STBL_GV_FAST_ATTN (1 .. 4, stbl_gv_attn_v) into fp32, or into BF16 bits with
        // STBL_GV_XBF=2 (the tower's switches; compared after their conversion back)
        const char *fa = getenv("STBL_GV_FAST_ATTN"), *xe = getenv("STBL_GV_XBF");
        const int var = fa && fa[0] && atoi(fa) > 0 ? atoi(fa) : 1;
        uint16_t *o16 = xe && xe[0] && atoi(xe) == 2 ? (uint16_t *)dev((size_t)n * heads * kAD * 2) : nullptr;
        auto fast = [&]() {
            launch(kg_pack_qkv, dim3((unsigned)GRID((size_t)n * 3 * heads * (kAD / 8), 256)), 256, 0, st, pack, (const float *)qkv, n, heads);
            stbl_gv_attn_v(var, o16 ? nullptr : o1, o16, pack, dcu, segs, n, heads, st);
        };
        fast();  // warm-up
        stbl_qv_attention_tiled(o0, qkv, dcu, segs, n, heads, kAD, 1, 3, st);
        kg_ck(cudaEventRecord(e0, st), "event");
        fast();
        kg_ck(cudaEventRecord(e1, st), "event");
        if (o16) kg_b2f<<<(unsigned)GRID((size_t)n * heads * kAD, 256), 256, 0, st>>>(o1, o16, (size_t)n * heads * kAD);
        stbl_qv_attention_tiled(o0, qkv, dcu, segs, n, heads, kAD, 1, 3, st);
        kg_ck(cudaEventRecord(e2, st), "event");
        kg_ck(cudaMemsetAsync(cnt, 0, 8, st), "memset");
        kg_count_diff<<<(unsigned)GRID((size_t)n * heads * kAD, 256), 256, 0, st>>>(o1, o0, (size_t)n * heads * kAD, cnt);
        unsigned long long hcount = 0;
        kg_ck(cudaMemcpyAsync(&hcount, cnt, 8, cudaMemcpyDeviceToHost, st), "copy");
        kg_ck(cudaStreamSynchronize(st), "sync");
        kg_ck(cudaGetLastError(), "kernels");
        float t1 = 0, t0 = 0;
        cudaEventElapsedTime(&t1, e0, e1), cudaEventElapsedTime(&t0, e1, e2);
        cudaEventDestroy(e0), cudaEventDestroy(e1), cudaEventDestroy(e2);
        out[0] = (long long)hcount, out[1] = (long long)(t1 * 1000.f), out[2] = (long long)(t0 * 1000.f);
    } catch (const std::exception &x) {
        if (err && errlen > 0) snprintf(err, (size_t)errlen, "%s", x.what());
        rc = -1;
    }
    for (void *p : mem) cudaFree(p);
    if (st) cudaStreamDestroy(st);
    return rc;
}

// The device's and the kernels' resources (tests: occupancy and spills measured, not assumed): a JSON object into out —
// "device": SMs, registers / shared memory / threads per SM, L2 bytes; "kernels": per kernel and block size the registers a thread,
// local (spill) bytes a thread, static shared bytes, and the blocks an SM holds (cudaOccupancyMaxActiveBlocksPerMultiprocessor).
template <typename K>
static std::string kg_info1(const char *name, K k, int threads) {
    cudaFuncAttributes a = {};
    int blocks = -1;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) return std::string("\"") + name + "\": null";
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, threads, 0) != cudaSuccess) blocks = -1;
    char b[320];
    snprintf(b, sizeof b, "\"%s\": {\"threads\": %d, \"regs\": %d, \"local_bytes\": %zu, \"shared_bytes\": %zu, \"blocks_per_sm\": %d}", name, threads,
             a.numRegs, a.localSizeBytes, a.sharedSizeBytes, blocks);
    return b;
}

extern "C" int stbl_gv_kernel_info(char *out, int len) {
    int dev = 0, sms = 0, regs = 0, smem = 0, thr = 0, l2 = 0, pageable = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&regs, cudaDevAttrMaxRegistersPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    cudaDeviceGetAttribute(&thr, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, dev);
    char d[320];
    snprintf(d, sizeof d, "{\"device\": {\"sms\": %d, \"regs_per_sm\": %d, \"shared_per_sm\": %d, \"threads_per_sm\": %d, \"l2_bytes\": %d, "
             "\"pageable_memory_access\": %d}, \"kernels\": {", sms, regs, smem, thr, l2, pageable);
    std::string s = d;
    const std::string parts[] = {
        kg_info1("kg_gemm_tiled<1>", kg_gemm_tiled<1>, 256), kg_info1("kg_gemm_tiled<3>", kg_gemm_tiled<3>, 256),
        kg_info1("kg_gemm_tiled<1,xb>", kg_gemm_tiled<1, true>, 256), kg_info1("kg_gemm_tiled<3,xb,yb>", kg_gemm_tiled<3, true, true>, 256),
        kg_info1("kg_attn64", kg_attn64, 32 * kAW), kg_info1("kg_attn<8,async>", kg_attn<8, true, false>, 256),
        kg_info1("kg_attn<4>", kg_attn<4, false, false>, 128), kg_info1("kg_attn<4,async>", kg_attn<4, true, false>, 128),
        kg_info1("kg_attn<4,async,ob>", kg_attn<4, true, true>, 128), kg_info1("kg_attn<8,async,ob>", kg_attn<8, true, true>, 256),
        kg_info1("kg_attn<8,async,split>", kg_attn<8, true, false, true>, 256), kg_info1("kg_attn<8,async,ob,split>", kg_attn<8, true, true, true>, 256),
        kg_info1("kg_attn v6", kg_attn<8, true, true, true, 1>, 256), kg_info1("kg_attn v7", kg_attn<8, true, true, true, 5>, 256),
        kg_info1("kg_attn v8", kg_attn<8, true, true, false, 2>, 256), kg_info1("kg_attn v9", kg_attn<8, true, true, true, 7>, 256),
        kg_info1("kg_attn v10", kg_attn<8, true, true, false, 22>, 256), kg_info1("kg_attn v11", kg_attn<8, true, true, true, 39>, 256),
        kg_info1("kg_attn v12", kg_attn1<8, true, true>, 256), kg_info1("kg_attn v17", kg_attn<8, true, true, false, 86>, 256), kg_info1("kg_attn v13", kg_attn128<true, 1>, 256),
        kg_info1("kg_attn v14", kg_attn128<true, 2>, 256), kg_info1("kg_attn v16", kg_attn128w<true>, 128),
        kg_info1("kg_gemm_tiled<1,xb,async>", kg_gemm_tiled<1, true, false, true>, 256),
        kg_info1("kg_gemm_tiled<3,xb,yb,async>", kg_gemm_tiled<3, true, true, true>, 256), kg_info1("kg_qkrope_pack", kg_qkrope_pack, 256),
        kg_info1("kg_rmsnorm", kg_rmsnorm<false>, 256)};
    for (size_t i = 0; i < sizeof parts / sizeof parts[0]; i++) s += (i ? ", " : "") + parts[i];
    s += "}}";
    cudaGetLastError();
    if (!out || len <= 0) return -1;
    snprintf(out, (size_t)len, "%s", s.c_str());
    return (int)s.size() < len ? 0 : -1;
}
