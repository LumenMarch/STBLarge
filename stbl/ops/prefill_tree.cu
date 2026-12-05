// split_engine.py: stbl/prefill_kernels.cuh lines 1-388, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

#include <stdio.h>

namespace {

// ---- layer-wise prefill: many positions per launch, each output bit for bit the decode kernels' ----------------------
// The matrix products below are GEMMs on the CUDA cores whose every output repeats the additions of the GEMV that decode
// uses for it (tensor-core MMAs add in an order the hardware fixes, which no GEMV here reproduces).

// One matrix of a tree GEMM: column c reads x + (xi ? xi[c] : c) * ldx and writes y + (yi ? yi[c] : c) * ldy.
struct PfMat {
    const uint8_t *w, *s;  // FP8: e4m3 [rows][k] and e8m0 [rows / 32][k / 32]; MXFP4: 17-byte blocks [rows][k / 32];
                           // MXFP4 as in the checkpoint: codes [rows][k / 2], e8m0 [rows][k / 32]
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};

constexpr int kPfBC = 64;  // columns per block of the tree GEMM

// Block-tree GEMM, the arithmetic of k_gemv_fp8 / k_gemv_mxfp4 per column: per 32-value block the 32 products (exact)
// added by the xor-butterfly tree, times the block's power-of-two scale, the block sums added in block order. The first
// tree level is an FMA of one product onto the other (exact products, so the same rounding as their sum). Thread: TR
// consecutive rows, 16 columns; warps 2 along rows x 4 along columns; the columns' inputs pass through shared memory four
// blocks at a time and are read by every lane at once (broadcast). FMT 0: FP8 rows, 1: MXFP4 17-byte blocks, 2: MXFP4 in
// the checkpoint's layout (byte i of a block's 16 code bytes holds value 2i in its low nibble, 2i + 1 in its high one;
// the scales apart; w 16-byte and s 4-byte aligned): the same decoded values, so the same arithmetic.
// out_bf16: y is __nv_bfloat16 (values rounded to bf16 anyway). Needs k % 128 == 0, ldx % 4 == 0, 16-byte aligned x.
// KU: the four blocks of a stage unrolled (MXFP4 weights loaded as whole words); else one block per iteration (smaller code,
// MXFP4 weights byte by byte).
template <int FMT, int TR, bool KU, int MB = 1>  // MB: blocks per SM the registers are limited for
__global__ void __launch_bounds__(256, MB) k_pf_tree(const PfMat *mats, int rows, int k, int ldx, int ldy, int round_out,
                                                 int out_bf16) {
    constexpr int KB = 4, XP = KB * 32 + 4;  // blocks per stage, padded row of the staged inputs
    __shared__ __align__(16) float xs[kPfBC][XP];
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const PfMat &M = mats[blockIdx.z];
    const int c0 = blockIdx.x * kPfBC;
    if (c0 >= M.n) return;
    const int nc = min(kPfBC, M.n - c0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wr = warp & 1, wc = warp >> 1;
    const int rb = blockIdx.y * (64 * TR) + (wr * 32 + lane) * TR;  // the thread's first row
    const int nblk = k / 32;
    const bool live = rb < rows;
    const int rr = min(rb, rows - TR);
    float acc[TR][16];
#pragma unroll
    for (int r = 0; r < TR; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) acc[r][c] = 0.f;
    float4 xn[8];  // this thread's share of the next stage: float4 i = threadIdx.x + 256 u, column i / 32, part i % 32
    auto xload = [&](int kb0) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u, c = i / 32, q = i % 32;
            if (c < nc) {
                const int cg = c0 + c;
                xn[u] = *(const float4 *)(M.x + (size_t)(M.xi ? M.xi[cg] : cg) * ldx + (size_t)kb0 * 32 + q * 4);
            } else {
                xn[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    xload(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += KB) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u;
            *(float4 *)&xs[i / 32][(i % 32) * 4] = xn[u];
        }
        __syncthreads();
        if (kb0 + KB < nblk) xload(kb0 + KB);
        uint32_t mw[TR][17];  // MXFP4: the 4 blocks of each row (68 bytes; FMT 2: their codes, then their 4 scales)
        if constexpr (FMT == 1 && KU) {
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const uint32_t *src = (const uint32_t *)(M.w + ((size_t)(rr + r) * nblk + kb0) * 17);
#pragma unroll
                for (int t = 0; t < 17; t++) mw[r][t] = __ldg(src + t);
            }
        }
        if constexpr (FMT == 2 && KU) {
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const uint4 *src = (const uint4 *)(M.w + ((size_t)(rr + r) * nblk + kb0) * 16);
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const uint4 v = __ldg(src + t);
                    mw[r][4 * t] = v.x, mw[r][4 * t + 1] = v.y, mw[r][4 * t + 2] = v.z, mw[r][4 * t + 3] = v.w;
                }
                mw[r][16] = __ldg((const uint32_t *)(M.s + (size_t)(rr + r) * nblk + kb0));
            }
        }
#pragma unroll(KU ? KB : 1)
        for (int kbl = 0; kbl < KB; kbl++) {
            const int kb = kb0 + kbl;
            float wf[TR][32], sc[TR];
#pragma unroll
            for (int r = 0; r < TR; r++) {
                if constexpr (FMT == 0) {
                    const uint4 *wp = (const uint4 *)(M.w + (size_t)(rr + r) * k + (size_t)kb * 32);
                    const uint4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
                    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] & 0xffffu), __NV_E4M3)));
                        const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] >> 16), __NV_E4M3)));
                        wf[r][q * 4] = lo.x, wf[r][q * 4 + 1] = lo.y, wf[r][q * 4 + 2] = hi.x, wf[r][q * 4 + 3] = hi.y;
                    }
                    sc[r] = e8m0(M.s[(size_t)((rr + r) / 32) * nblk + kb]);
                } else if constexpr (FMT == 2 && KU) {
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t b = (mw[r][kbl * 4 + (q >> 2)] >> ((q & 3) * 8)) & 0xffu;
                        wf[r][2 * q] = fp4[b & 15], wf[r][2 * q + 1] = fp4[b >> 4];
                    }
                    sc[r] = e8m0((uint8_t)(mw[r][16] >> (kbl * 8)));
                } else if constexpr (FMT == 2) {
                    const uint8_t *blk = M.w + ((size_t)(rr + r) * nblk + kb) * 16;
                    sc[r] = e8m0(__ldg(M.s + (size_t)(rr + r) * nblk + kb));
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t b = __ldg(blk + q);
                        wf[r][2 * q] = fp4[b & 15], wf[r][2 * q + 1] = fp4[b >> 4];
                    }
                } else if constexpr (KU) {
#pragma unroll
                    for (int j = 0; j < 17; j++) {
                        const int o = kbl * 17 + j;
                        const uint32_t b = (mw[r][o >> 2] >> ((o & 3) * 8)) & 0xffu;
                        if (j == 0) sc[r] = e8m0((uint8_t)b);
                        else wf[r][j - 1] = fp4[b & 15], wf[r][15 + j] = fp4[b >> 4];
                    }
                } else {
                    const uint8_t *blk = M.w + ((size_t)(rr + r) * nblk + kb) * 17;
                    sc[r] = e8m0(__ldg(blk));
#pragma unroll
                    for (int j = 1; j < 17; j++) {
                        const uint32_t b = __ldg(blk + j);
                        wf[r][j - 1] = fp4[b & 15], wf[r][15 + j] = fp4[b >> 4];
                    }
                }
            }
#pragma unroll
            for (int cc = 0; cc < 16; cc++) {
                const int c = wc * 16 + cc;
                if (c >= nc) continue;
                float xv[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 v = *(const float4 *)&xs[c][kbl * 32 + q * 4];
                    xv[q * 4] = v.x, xv[q * 4 + 1] = v.y, xv[q * 4 + 2] = v.z, xv[q * 4 + 3] = v.w;
                }
#pragma unroll
                for (int r = 0; r < TR; r++) {
                    float p[16];
#pragma unroll
                    for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i], wf[r][i], __fmul_rn(xv[i + 16], wf[r][i + 16]));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1)
#pragma unroll
                        for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                    acc[r][cc] = __fadd_rn(acc[r][cc], __fmul_rn(p[0], sc[r]));
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
        const int c = wc * 16 + cc;
        if (c >= nc) continue;
        const int cg = c0 + c;
        const size_t at = (size_t)(M.yi ? M.yi[cg] : cg) * ldy;
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float v = round_out ? bf16r(acc[r][cc]) : acc[r][cc];
            if (out_bf16) ((__nv_bfloat16 *)M.y)[at + rb + r] = __float2bfloat16_rn(v);
            else ((float *)M.y)[at + rb + r] = v;
        }
    }
}

__device__ __forceinline__ void pf_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void pf_cp4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void pf_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void pf_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// k_pf_tree (FMT 0 and 2, KU) with the weights of the next stage copied into shared memory (cp.async, two buffers) while
// the current stage computes, and the column checks per four columns: the same products, tree and block order, so the
// same values. Shared row s of a stage holds tile row (s % 64) * TR + s / 64 (a warp's lanes read consecutive rows; the
// row pitch WB + 16 bytes keeps their 16-byte reads apart). Dynamic shared memory: pf_tree2_smem(FMT, TR).
constexpr int pf_tree2_smem(int fmt, int tr, int ns = 2) {
    return kPfBC * (4 * 32 + 4) * 4 + ns * 64 * tr * ((fmt == 0 ? 128 : 64) + 16) + (fmt == 0 ? 0 : ns * 64 * tr * 4);
}
template <int FMT, int TR, int NS = 2>  // NS: weight stages in flight
__global__ void __launch_bounds__(256, 1) k_pf_tree2(const PfMat *mats, int rows, int k, int ldx, int ldy, int round_out,
                                                     int out_bf16) {
    constexpr int KB = 4, XP = KB * 32 + 4, RT = 64 * TR, WB = FMT == 0 ? 128 : 64, WP = WB + 16, CH = WB / 16;
    extern __shared__ __align__(16) uint8_t pf_sm[];
    float(*xs)[XP] = (float(*)[XP])pf_sm;
    uint8_t *ws = pf_sm + kPfBC * XP * 4;   // [NS][RT][WP]
    uint32_t *ss = (uint32_t *)(ws + NS * RT * WP);  // FMT 2: [NS][RT], the 4 blocks' scales of each row
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const PfMat &M = mats[blockIdx.z];
    const int c0 = blockIdx.x * kPfBC;
    if (c0 >= M.n) return;
    const int nc = min(kPfBC, M.n - c0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wr = warp & 1, wc = warp >> 1;
    const int row0 = blockIdx.y * RT, rb = row0 + (wr * 32 + lane) * TR;  // the thread's first row
    const int nblk = k / 32;
    const bool live = rb < rows;
    const int rr = min(rb, rows - TR);
    const int ncw = nc - wc * 16;  // this warp's columns (16 at most; <= 0: none)
    float acc[TR][16];
#pragma unroll
    for (int r = 0; r < TR; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) acc[r][c] = 0.f;
    float4 xn[8];
    auto xload = [&](int kb0) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u, c = i / 32, q = i % 32;
            if (c < nc) {
                const int cg = c0 + c;
                xn[u] = *(const float4 *)(M.x + (size_t)(M.xi ? M.xi[cg] : cg) * ldx + (size_t)kb0 * 32 + q * 4);
            } else {
                xn[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto wload = [&](int kb0, int b) {
#pragma unroll
        for (int i = threadIdx.x; i < RT * CH; i += 256) {
            const int s = i / CH, q = i % CH, g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
            const uint8_t *src = FMT == 0 ? M.w + (size_t)g * k + (size_t)kb0 * 32 + q * 16 : M.w + ((size_t)g * nblk + kb0) * 16 + q * 16;
            pf_cp16(ws + ((size_t)b * RT + s) * WP + q * 16, src);
        }
        if constexpr (FMT == 2) {
            for (int s = threadIdx.x; s < RT; s += 256) {
                const int g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
                pf_cp4(ss + b * RT + s, M.s + (size_t)g * nblk + kb0);
            }
        }
        pf_commit();
    };
    xload(0);
#pragma unroll
    for (int st = 0; st < NS - 1; st++) {
        if (st * KB < nblk) wload(st * KB, st);
        else pf_commit();
    }
    for (int kb0 = 0, b = 0; kb0 < nblk; kb0 += KB, b = b + 1 == NS ? 0 : b + 1) {
        __syncthreads();  // the previous stage's xs and buffer (b + NS - 1) % NS are read
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u;
            *(float4 *)&xs[i / 32][(i % 32) * 4] = xn[u];
        }
        const int nx = kb0 + (NS - 1) * KB;  // the stage read now
        if (nx < nblk) wload(nx, b == 0 ? NS - 1 : b - 1);
        else pf_commit();
        if (kb0 + KB < nblk) xload(kb0 + KB);
        pf_wait<NS - 1>();
        __syncthreads();
        if (ncw <= 0) continue;
#pragma unroll
        for (int kbl = 0; kbl < KB; kbl++) {
            const int kb = kb0 + kbl;
            float wf[TR][32], sc[TR];
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const int s = r * 64 + wr * 32 + lane;
                const uint8_t *src = ws + ((size_t)b * RT + s) * WP + kbl * (WB / KB);
                if constexpr (FMT == 0) {
                    const uint4 w0 = *(const uint4 *)src, w1 = *(const uint4 *)(src + 16);
                    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] & 0xffffu), __NV_E4M3)));
                        const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] >> 16), __NV_E4M3)));
                        wf[r][q * 4] = lo.x, wf[r][q * 4 + 1] = lo.y, wf[r][q * 4 + 2] = hi.x, wf[r][q * 4 + 3] = hi.y;
                    }
                    sc[r] = e8m0(M.s[(size_t)((rr + r) / 32) * nblk + kb]);
                } else {
                    const uint4 v = *(const uint4 *)src;
                    const uint32_t mv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t bt = (mv[q >> 2] >> ((q & 3) * 8)) & 0xffu;
                        wf[r][2 * q] = fp4[bt & 15], wf[r][2 * q + 1] = fp4[bt >> 4];
                    }
                    sc[r] = e8m0((uint8_t)(ss[b * RT + s] >> (kbl * 8)));
                }
            }
#pragma unroll
            for (int c4 = 0; c4 < 16; c4 += 4) {
                if (c4 >= ncw) break;
#pragma unroll
                for (int cc = c4; cc < c4 + 4; cc++) {
                    const int c = wc * 16 + cc;
                    float xv[32];
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float4 v = *(const float4 *)&xs[c][kbl * 32 + q * 4];
                        xv[q * 4] = v.x, xv[q * 4 + 1] = v.y, xv[q * 4 + 2] = v.z, xv[q * 4 + 3] = v.w;
                    }
#pragma unroll
                    for (int r = 0; r < TR; r++) {
                        float p[16];
#pragma unroll
                        for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i], wf[r][i], __fmul_rn(xv[i + 16], wf[r][i + 16]));
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1)
#pragma unroll
                            for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                        acc[r][cc] = __fadd_rn(acc[r][cc], __fmul_rn(p[0], sc[r]));
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
        const int c = wc * 16 + cc;
        if (c >= nc) continue;
        const int cg = c0 + c;
        const size_t at = (size_t)(M.yi ? M.yi[cg] : cg) * ldy;
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float v = round_out ? bf16r(acc[r][cc]) : acc[r][cc];
            if (out_bf16) ((__nv_bfloat16 *)M.y)[at + rb + r] = __float2bfloat16_rn(v);
            else ((float *)M.y)[at + rb + r] = v;
        }
    }
}

// STBL_PF_TREE_DEC (default 1; 0: off): k_pf_tree2 for FMT 2 with the first tree level of the decode kernel the outputs must equal
// (stbl_gemv_mxfp4_cols_split -> k_gemv_mxfp4_cv<F = STBL_MX_FMA>): L1 1 (STBL_MX_FMA not 0) fma(x[i + 16], w[i + 16], x[i] w[i]), 2
// (STBL_MX_FMA=0) the 32 products rounded apart, then the tree from h = 16. On inputs whose products are exact the three first
// levels give the same bits; they differ only where a product overflows (|x w| >= 2^128: x[0] = 2^126, w[0] = 4, x[16] = -2^127,
// w[16] = 1 gives 2^127 in k_pf_tree2, +inf in decode). A copy of k_pf_tree2 (FMT 2) apart from that line, so that k_pf_tree2 stays as is.
// On, every FMT 2 call runs it (STBL_PF_TREE2 / STBL_PF_OCC / STBL_PF_KU pick among the other kernels with it off); FMT 0 and 1 as before.
template <int TR, int L1, int FMT = 2, int NS = 2>
__global__ void __launch_bounds__(256, 1) k_pf_tree2d(const PfMat *mats, int rows, int k, int ldx, int ldy, int round_out,
                                                     int out_bf16) {
    constexpr int KB = 4, XP = KB * 32 + 4, RT = 64 * TR, WB = FMT == 0 ? 128 : 64, WP = WB + 16, CH = WB / 16;
    extern __shared__ __align__(16) uint8_t pf_sm[];
    float(*xs)[XP] = (float(*)[XP])pf_sm;
    uint8_t *ws = pf_sm + kPfBC * XP * 4;   // [NS][RT][WP]
    uint32_t *ss = (uint32_t *)(ws + NS * RT * WP);  // FMT 2: [NS][RT], the 4 blocks' scales of each row
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const PfMat &M = mats[blockIdx.z];
    const int c0 = blockIdx.x * kPfBC;
    if (c0 >= M.n) return;
    const int nc = min(kPfBC, M.n - c0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wr = warp & 1, wc = warp >> 1;
    const int row0 = blockIdx.y * RT, rb = row0 + (wr * 32 + lane) * TR;  // the thread's first row
    const int nblk = k / 32;
    const bool live = rb < rows;
    const int rr = min(rb, rows - TR);
    const int ncw = nc - wc * 16;  // this warp's columns (16 at most; <= 0: none)
    float acc[TR][16];
#pragma unroll
    for (int r = 0; r < TR; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) acc[r][c] = 0.f;
    float4 xn[8];
    auto xload = [&](int kb0) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u, c = i / 32, q = i % 32;
            if (c < nc) {
                const int cg = c0 + c;
                xn[u] = *(const float4 *)(M.x + (size_t)(M.xi ? M.xi[cg] : cg) * ldx + (size_t)kb0 * 32 + q * 4);
            } else {
                xn[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto wload = [&](int kb0, int b) {
#pragma unroll
        for (int i = threadIdx.x; i < RT * CH; i += 256) {
            const int s = i / CH, q = i % CH, g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
            const uint8_t *src = FMT == 0 ? M.w + (size_t)g * k + (size_t)kb0 * 32 + q * 16 : M.w + ((size_t)g * nblk + kb0) * 16 + q * 16;
            pf_cp16(ws + ((size_t)b * RT + s) * WP + q * 16, src);
        }
        if constexpr (FMT == 2) {
            for (int s = threadIdx.x; s < RT; s += 256) {
                const int g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
                pf_cp4(ss + b * RT + s, M.s + (size_t)g * nblk + kb0);
            }
        }
        pf_commit();
    };
    xload(0);
#pragma unroll
    for (int st = 0; st < NS - 1; st++) {
        if (st * KB < nblk) wload(st * KB, st);
        else pf_commit();
    }
    for (int kb0 = 0, b = 0; kb0 < nblk; kb0 += KB, b = b + 1 == NS ? 0 : b + 1) {
        __syncthreads();  // the previous stage's xs and buffer (b + NS - 1) % NS are read
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u;
            *(float4 *)&xs[i / 32][(i % 32) * 4] = xn[u];
        }
        const int nx = kb0 + (NS - 1) * KB;  // the stage read now
        if (nx < nblk) wload(nx, b == 0 ? NS - 1 : b - 1);
        else pf_commit();
        if (kb0 + KB < nblk) xload(kb0 + KB);
        pf_wait<NS - 1>();
        __syncthreads();
        if (ncw <= 0) continue;
#pragma unroll
        for (int kbl = 0; kbl < KB; kbl++) {
            const int kb = kb0 + kbl;
            float wf[TR][32], sc[TR];
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const int s = r * 64 + wr * 32 + lane;
                const uint8_t *src = ws + ((size_t)b * RT + s) * WP + kbl * (WB / KB);
                if constexpr (FMT == 0) {
                    const uint4 w0 = *(const uint4 *)src, w1 = *(const uint4 *)(src + 16);
                    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] & 0xffffu), __NV_E4M3)));
                        const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] >> 16), __NV_E4M3)));
                        wf[r][q * 4] = lo.x, wf[r][q * 4 + 1] = lo.y, wf[r][q * 4 + 2] = hi.x, wf[r][q * 4 + 3] = hi.y;
                    }
                    sc[r] = e8m0(M.s[(size_t)((rr + r) / 32) * nblk + kb]);
                } else {
                    const uint4 v = *(const uint4 *)src;
                    const uint32_t mv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t bt = (mv[q >> 2] >> ((q & 3) * 8)) & 0xffu;
                        wf[r][2 * q] = fp4[bt & 15], wf[r][2 * q + 1] = fp4[bt >> 4];
                    }
                    sc[r] = e8m0((uint8_t)(ss[b * RT + s] >> (kbl * 8)));
                }
            }
#pragma unroll
            for (int c4 = 0; c4 < 16; c4 += 4) {
                if (c4 >= ncw) break;
#pragma unroll
                for (int cc = c4; cc < c4 + 4; cc++) {
                    const int c = wc * 16 + cc;
                    float xv[32];
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float4 v = *(const float4 *)&xs[c][kbl * 32 + q * 4];
                        xv[q * 4] = v.x, xv[q * 4 + 1] = v.y, xv[q * 4 + 2] = v.z, xv[q * 4 + 3] = v.w;
                    }
#pragma unroll
                    for (int r = 0; r < TR; r++) {
                        float p[32];
                        if constexpr (L1 == 1) {
#pragma unroll
                            for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i + 16], wf[r][i + 16], __fmul_rn(xv[i], wf[r][i]));
                        } else {
#pragma unroll
                            for (int i = 0; i < 32; i++) p[i] = __fmul_rn(xv[i], wf[r][i]);
                        }
#pragma unroll
                        for (int o = L1 == 1 ? 8 : 16; o > 0; o >>= 1)
#pragma unroll
                            for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                        acc[r][cc] = __fadd_rn(acc[r][cc], __fmul_rn(p[0], sc[r]));
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
        const int c = wc * 16 + cc;
        if (c >= nc) continue;
        const int cg = c0 + c;
        const size_t at = (size_t)(M.yi ? M.yi[cg] : cg) * ldy;
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float v = round_out ? bf16r(acc[r][cc]) : acc[r][cc];
            if (out_bf16) ((__nv_bfloat16 *)M.y)[at + rb + r] = __float2bfloat16_rn(v);
            else ((float *)M.y)[at + rb + r] = v;
        }
    }
}

// Lane-strided GEMM, the arithmetic of k_gemv_bf16 / k_gemv_f32 / k_gemv_wide_n / k_gemv_fp8w_n / k_hc_dot per column:
// lane l's FMA chain over the values l, l + 32, ... in order, then the warp's xor-butterfly. A warp computes 8 rows x 8
// columns, its lanes the 32 chains of each; the block's 8 warps take 8 row groups of the same 8 columns. Weights: W =
// float, __nv_bfloat16, or uint8_t (e4m3 with an e8m0 scale per 32 x 32 tile, value e4m3 * 2^s, the BF16 copy's value).
// Column c reads x + c * ldx (+ (r / group_rows) * k for row r when group_rows > 0) and writes y + c * ldy + r.
template <typename W, int NC>  // NC columns per warp
__global__ void __launch_bounds__(256) k_pf_strided(float *y, const W *w, const uint8_t *scale, const float *x, int ldx,
                                                    int ldy, int rows, int k, int n, int round_out, int group_rows) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx + (group_rows > 0 ? (size_t)(r0 / group_rows) * k : 0);
    const W *wr[8];
#pragma unroll
    for (int r = 0; r < 8; r++) wr[r] = w + (size_t)min(r0 + r, rows - 1) * k;
    // FP8: the 8 rows share one 32 x 32 scale tile (rows % 8 == 0 within a tile), one scale per 32 values
    const uint8_t *sr = sizeof(W) == 1 ? scale + (size_t)(min(r0, rows - 1) / 32) * (k / 32) : nullptr;
    for (int i = lane; i < k; i += 32) {
        float wv[8], xv[NC];
        float s = 1.f;
        if constexpr (sizeof(W) == 1) s = e8m0(sr[i / 32]);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if constexpr (sizeof(W) == 1) wv[r] = e4m3_value(wr[r][i]) * s;
            else wv[r] = to_f32(wr[r][i]);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) xv[c] = xc[c][i];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = round_out ? bf16r(a) : a;
        }
}

}  // namespace

extern "C" {

// STBL_PF_TREE2 (default 1; 0: k_pf_tree): the tree GEMMs of FP8 and checkpoint-layout MXFP4 weights run as k_pf_tree2
// (pfg6: tau-bench first turn 3823 positions 24.7 -> 22.3 s, the same logits); stbl_pf_tree_mode sets it (benchmarks).
static int g_pf_tree2 = [] {
    const char *e = getenv("STBL_PF_TREE2");
    return e && e[0] ? atoi(e) : 1;
}();
void stbl_pf_tree_mode(int tree2) { g_pf_tree2 = tree2; }
// STBL_PF_TREE_DEC (k_pf_tree2d): 0 off; else the first level of k_gemv_mxfp4_cv<F>: 1 F (STBL_MX_FMA unset or not 0), 2 not F
static int g_pf_dec = [] {
    const char *e = getenv("STBL_PF_TREE_DEC"), *f = getenv("STBL_MX_FMA");  // STBL_MX_FMA as mx_fma() in expert_cols.cu reads it
    const int v = e && e[0] && atoi(e) == 0 ? 0 : !(f && f[0]) || atoi(f) != 0 ? 1 : 2;
    if (e && e[0])
        fprintf(stderr, "stbl: STBL_PF_TREE_DEC=%s (set): the MXFP4 prefill tree's first level %s\n", e,
                v == 0 ? "as before (fma of x[i] w[i])" : v == 1 ? "as decode's (fma of x[i + 16] w[i + 16])" : "as decode's (products rounded apart)");
    return v;
}();
int stbl_pf_tree_dec(void) { return g_pf_dec; }

void stbl_pf_tree(const void *mats, int nmats, int max_cols, int fmt, int tr, int rows, int k, int ldx, int ldy,
                  int round_out, int out_bf16, cudaStream_t st) {
    const PfMat *m = (const PfMat *)mats;
    static const int ku = [] {  // STBL_PF_KU=0: one block per iteration (smaller code; slower in pf8, MXFP4 most)
        const char *e = getenv("STBL_PF_KU");
        return e && e[0] ? atoi(e) : 1;
    }();
    static const int occ = [] {  // STBL_PF_OCC=2: TR = 1 with registers for two blocks per SM (A/B)
        const char *e = getenv("STBL_PF_OCC");
        return e && e[0] ? atoi(e) : 1;
    }();
    const dim3 g(GRID(max_cols, kPfBC), GRID(rows, 64 * tr), nmats);
    if (fmt == 2 && g_pf_dec) {  // STBL_PF_TREE_DEC: the decode kernel's first level (k_pf_tree2d)
        static bool attr_d = false;
        if (!attr_d) {
#define PFA(T, L) cudaFuncSetAttribute(k_pf_tree2d<T, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf_tree2_smem(2, T))
            PFA(1, 1), PFA(2, 1), PFA(1, 2), PFA(2, 2);
#undef PFA
            attr_d = true;
        }
#define PFD(T, L) k_pf_tree2d<T, L><<<g, 256, pf_tree2_smem(2, T), st>>>(m, rows, k, ldx, ldy, round_out, out_bf16)
        if (g_pf_dec == 1) tr == 1 ? PFD(1, 1) : PFD(2, 1);
        else tr == 1 ? PFD(1, 2) : PFD(2, 2);
#undef PFD
        return;
    }
#define PFT(F, T, U) k_pf_tree<F, T, U><<<g, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16)
    if (g_pf_tree2 && fmt != 1 && occ != 2 && ku) {  // STBL_PF_TREE2: weights staged through shared memory
        static bool attr = false;
        if (!attr) {
#define PFA(F, T) cudaFuncSetAttribute(k_pf_tree2<F, T>, cudaFuncAttributeMaxDynamicSharedMemorySize, pf_tree2_smem(F, T))
            PFA(0, 1), PFA(0, 2), PFA(2, 1), PFA(2, 2);
#undef PFA
            attr = true;
        }
#define PFT2(F, T) k_pf_tree2<F, T><<<g, 256, pf_tree2_smem(F, T), st>>>(m, rows, k, ldx, ldy, round_out, out_bf16)
        if (fmt == 0) tr == 1 ? PFT2(0, 1) : PFT2(0, 2);
        else tr == 1 ? PFT2(2, 1) : PFT2(2, 2);
#undef PFT2
    } else if (occ == 2) {
        const dim3 g1(GRID(max_cols, kPfBC), GRID(rows, 64), nmats);
        if (fmt == 0) k_pf_tree<0, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
        else if (fmt == 1) k_pf_tree<1, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
        else k_pf_tree<2, 1, false, 2><<<g1, 256, 0, st>>>(m, rows, k, ldx, ldy, round_out, out_bf16);
    } else if (ku) {
        if (fmt == 0) tr == 1 ? PFT(0, 1, true) : PFT(0, 2, true);
        else if (fmt == 1) tr == 1 ? PFT(1, 1, true) : PFT(1, 2, true);
        else tr == 1 ? PFT(2, 1, true) : PFT(2, 2, true);
    } else {
        if (fmt == 0) tr == 1 ? PFT(0, 1, false) : PFT(0, 2, false);
        else if (fmt == 1) tr == 1 ? PFT(1, 1, false) : PFT(1, 2, false);
        else tr == 1 ? PFT(2, 1, false) : PFT(2, 2, false);
    }
#undef PFT
}
int stbl_pf_mat_bytes(void) { return (int)sizeof(PfMat); }
void stbl_pf_strided(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                     int n, int round_out, int group_rows, cudaStream_t st) {
    // STBL_PF_STRIDED (prefill_strided.cu): =2 its k_pf_strided_cp instead, the same outputs, for the shapes it takes; =3 both, compared
    const int sx = stbl_pf_strided_x(y, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    if (sx == 2) return;
    static const int snc = [] {  // STBL_PF_SNC: columns per warp of the lane-strided GEMM (8 or 16; default 8 for FP8, 16 else)
        const char *e = getenv("STBL_PF_SNC");
        return e && e[0] ? atoi(e) : 0;
    }();
    const int nc = snc == 8 || snc == 16 ? snc : wtype == 2 ? 8 : 16;
    static bool carve = false;  // STBL_PF_TREE2: its large shared memory need not leave these L1-bound kernels a small L1
    if (g_pf_tree2 && !carve) {
#define PFC(W, NC) cudaFuncSetAttribute(k_pf_strided<W, NC>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1)
        PFC(float, 8), PFC(__nv_bfloat16, 8), PFC(uint8_t, 8), PFC(float, 16), PFC(__nv_bfloat16, 16), PFC(uint8_t, 16);
#undef PFC
        carve = true;
    }
#define PFS(W, NC) k_pf_strided<W, NC><<<dim3(GRID(n, NC), GRID(rows, 64)), 256, 0, st>>>(y, (const W *)w, (const uint8_t *)scale, x, ldx, ldy, rows, k, n, round_out, group_rows)
    if (nc == 8) {
        if (wtype == 0) PFS(float, 8);
        else if (wtype == 1) PFS(__nv_bfloat16, 8);
        else PFS(uint8_t, 8);
    } else {
        if (wtype == 0) PFS(float, 16);
        else if (wtype == 1) PFS(__nv_bfloat16, 16);
        else PFS(uint8_t, 16);
    }
#undef PFS
    if (sx == 3) stbl_pf_strided_x_check(y, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
}

}  // extern "C"
