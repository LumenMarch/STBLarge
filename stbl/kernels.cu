// STBLarge DeepSeek-V4.1 kernels. Every activation buffer is fp32; where the official model keeps a
// tensor in bf16 the producing kernel rounds to bf16 (round to nearest even), so the values match the
// official inference/model.py. Decode only (one token): matrix products are GEMVs.
#include "kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

// STBL_PDL (Programmatic Dependent Launch): a kernel may be launched while the one before it on the stream is still
// running. Every kernel here calls pdl_wait() before it reads anything an earlier kernel wrote or writes anything:
// it returns once the previous kernel has completed and its writes are visible (a no-op for a plain launch), and then
// lets the next kernel launch. Before it a kernel only reads weights (the GEMVs load their first weight chunk), so
// the arithmetic and its order are those of a plain launch.
__device__ __forceinline__ void pdl_wait() {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
}

// L2 prefetch of the 128-byte line holding p (weights a kernel reads first, before pdl_wait()).
__device__ __forceinline__ void pdl_prefetch(const void *p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// 2^ceil(log2(t)) for positive normal t, by exponent/mantissa bits (the official fast_log2_ceil).
__device__ __forceinline__ float pow2_ceil(float t) {
    const uint32_t b = __float_as_uint(t);
    const int e = (int)((b >> 23) & 0xff) - 127 + ((b & 0x7fffffu) != 0);
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ float e8m0(uint8_t s) { return __uint_as_float((uint32_t)s << 23); }
__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float e4m3_value(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float)v;
}

__device__ __forceinline__ float e4m3_round(float x) {  // RNE to e4m3, x already within +-448
    return (float)__nv_fp8_e4m3(x);
}

__constant__ float kFp4[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float fp4_round(float v) {  // v within [-6, 6], ties to even on the e2m1 grid
    const float a = fabsf(v);
    const float step = a < 2.f ? .5f : (a < 4.f ? 1.f : 2.f);
    return copysignf(rintf(a / step) * step, v);
}

// ---- quantization -------------------------------------------------------------------------------

// act_quant(x, 32, ue8m0, inplace): per 32 values, scale = 2^ceil(log2(max(amax,1e-4)/448)),
// value -> e4m3(x/scale)*scale. One warp per block of 32.
__global__ void k_act_quant_fp8(float *x, const float *src, int n_blocks) {  // src may be x
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float v = src[b * 32 + lane];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    x[b * 32 + lane] = bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}

// fp4_act_quant(x, block, inplace): E8M0 scales (block 32, indexer) or E4M3 scales (block 16,
// compressed KV). Output rounded to bf16 like the in-place official kernel. One warp per 32 values.
__global__ void k_act_quant_fp4(float *x, int n, int block, int e4m3_scale) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    float v = i < n ? x[i] : 0.f;
    float a = fabsf(v);
    // max over each `block` lanes (16 or 32)
    for (int o = block / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    (void)lane;
    float s;
    if (e4m3_scale) {
        a = fmaxf(a, 6.f * exp2f(-9.f));
        s = e4m3_round(a / 6.f);
    } else {
        a = fmaxf(a, 6.f * exp2f(-126.f));
        s = pow2_ceil(a * (1.0f / 6.0f));
    }
    if (i < n) x[i] = bf16r(fp4_round(fminf(fmaxf(v / s, -6.f), 6.f)) * s);
}

__global__ void k_round_bf16(float *x, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16r(x[i]);
}

// ---- GEMV ---------------------------------------------------------------------------------------
// y[r] = sum_k x[k] * W[r][k]. One warp per output row; 8 rows per 256-thread block.

// Each lane takes one 32-value block at a time (two 16-byte loads) and adds its products by the
// xor-butterfly tree; the warp adds the block sums in block order. These are the additions of one
// warp per block (products summed by warp_sum, block sums added in order), bit for bit. Needs k % 32 == 0
// and 16-byte aligned rows (k % 16 == 0, w 16-byte aligned).
__device__ __forceinline__ void gemv_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                                         int round_out, int bx) {
    const int r = bx * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r < rows && lane < k / 32) pdl_prefetch(w + (size_t)r * k + (size_t)lane * 32);
    pdl_wait();
    if (r >= rows) return;
    const uint8_t *wr = w + (size_t)r * k;
    const uint8_t *sr = scale + (size_t)(r / 32) * (k / 32);
    const int nblk = k / 32;
    float acc = 0.f;
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0);
        float bs = 0.f;
        if (lane < nb) {
            const int kb = kb0 + lane;
            const uint4 w0 = ((const uint4 *)(wr + (size_t)kb * 32))[0], w1 = ((const uint4 *)(wr + (size_t)kb * 32))[1];
            const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float4 *xv = (const float4 *)(x + (size_t)kb * 32);
            float p[32];
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 xq = xv[q];
                p[q * 4] = __fmul_rn(xq.x, e4m3_value(wv[q] & 0xff));
                p[q * 4 + 1] = __fmul_rn(xq.y, e4m3_value((wv[q] >> 8) & 0xff));
                p[q * 4 + 2] = __fmul_rn(xq.z, e4m3_value((wv[q] >> 16) & 0xff));
                p[q * 4 + 3] = __fmul_rn(xq.w, e4m3_value(wv[q] >> 24));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
            bs = p[0] * e8m0(sr[kb]);  // exact: the scale is a power of two
        }
        for (int b = 0; b < nb; b++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, bs, b));
    }
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}
__global__ void k_gemv_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k, int round_out) {
    gemv_fp8(y, w, scale, x, rows, k, round_out, blockIdx.x);
}

// STBL_GEMV_MERGE: up to 3 matrices of one type and k that read the same input, one after another in a launch's grid
// (blocks b0[i] .. b0[i + 1] - 1 are matrix i's, numbered from 0 as in its own launch; b0[nm..3] = the grid size).
struct GemvM {
    float *y[3];
    const void *w[3];
    const uint8_t *s[3];
    int rows[3], round_out[3], b0[4];
};
struct GemvSel {  // this block's matrix, picked with constant indices (a runtime index would copy g to the stack)
    float *y;
    const void *w;
    const uint8_t *s;
    int rows, round_out, bx;
};
__device__ __forceinline__ GemvSel gm_pick(const GemvM &g, int b = blockIdx.x) {
    if (b >= g.b0[2]) return {g.y[2], g.w[2], g.s[2], g.rows[2], g.round_out[2], b - g.b0[2]};
    if (b >= g.b0[1]) return {g.y[1], g.w[1], g.s[1], g.rows[1], g.round_out[1], b - g.b0[1]};
    return {g.y[0], g.w[0], g.s[0], g.rows[0], g.round_out[0], b};
}
__global__ void k_gemv_fp8_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_fp8(m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}

// MXFP4 rows as packed blocks of 17 bytes: E8M0 scale, then 16 bytes holding values 0..15 in the low
// nibbles and 16..31 in the high nibbles. One warp per row: the warp stages 32 blocks (544 bytes) at a
// time in shared memory with 8-byte loads, then each lane sums one block. The additions are those of
// one warp per block (products added by the xor-butterfly tree, block sums added in block order), so
// the result matches the validated one-warp-per-block kernel bit for bit. Needs k % 256 == 0 and w
// 8-byte aligned, so that every row and every 32-block chunk starts 8-byte aligned. The value table
// sits in shared memory: lanes index it with different codes, which constant memory would serialize.
// Matrix blockIdx.y of the batch: y = W x, all of the same shape.
struct MxBatch {
    float *y[kMxBatch];
    const uint8_t *w[kMxBatch];
    const float *x[kMxBatch];
};

__global__ void k_gemv_mxfp4(MxBatch b, int rows, int k) {
    pdl_wait();
    __shared__ uint2 stage[8][68];
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    __syncthreads();
    float *y = b.y[blockIdx.y];
    const uint8_t *w = b.w[blockIdx.y];
    const float *x = b.x[blockIdx.y];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const int nblk = k / 32;
    const uint8_t *wr = w + (size_t)r * nblk * 17;
    const uint8_t *sb = (const uint8_t *)stage[warp];
    float acc = 0.f;
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0), words = nb * 17 / 8;
        const uint2 *src = (const uint2 *)(wr + (size_t)kb0 * 17);
        for (int i = lane; i < words; i += 32) stage[warp][i] = src[i];
        __syncwarp();
        float bs = 0.f;
        if (lane < nb) {
            const uint8_t *blk = sb + lane * 17;
            const float4 *xv = (const float4 *)(x + (size_t)(kb0 + lane) * 32);
            float p[32];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 lo = xv[q], hi = xv[q + 4];
                const uint8_t b0 = blk[1 + q * 4], b1 = blk[2 + q * 4], b2 = blk[3 + q * 4], b3 = blk[4 + q * 4];
                p[q * 4] = __fmul_rn(lo.x, fp4[b0 & 15]), p[q * 4 + 1] = __fmul_rn(lo.y, fp4[b1 & 15]);
                p[q * 4 + 2] = __fmul_rn(lo.z, fp4[b2 & 15]), p[q * 4 + 3] = __fmul_rn(lo.w, fp4[b3 & 15]);
                p[16 + q * 4] = __fmul_rn(hi.x, fp4[b0 >> 4]), p[17 + q * 4] = __fmul_rn(hi.y, fp4[b1 >> 4]);
                p[18 + q * 4] = __fmul_rn(hi.z, fp4[b2 >> 4]), p[19 + q * 4] = __fmul_rn(hi.w, fp4[b3 >> 4]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
            bs = p[0] * e8m0(blk[0]);  // exact: the scale is a power of two
        }
        for (int b = 0; b < nb; b++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, bs, b));
        __syncwarp();
    }
    if (lane == 0) y[r] = bf16r(acc);
}

// Several positions at once: column c reads x + c * xs and writes y + c * rows; the weights are loaded
// once for all n <= kCols columns, and every column gets exactly the arithmetic of the one-column kernel.
constexpr int kCols = 8;

// Matrix blockIdx.y with its n[] columns (positions routed to the same expert): the weights are staged
// and decoded once, each column computed exactly as k_gemv_mxfp4 computes one.
struct MxCols {
    const uint8_t *w[kMxBatch];
    const uint8_t *s[kMxBatch];  // the checkpoint layout (k_gemv_mxfp4_cv<G, R, true>): the scales; w holds the codes
    int n[kMxBatch];
    const float *x[kMxBatch][kCols];
    float *y[kMxBatch][kCols];
};

// The block sums go through shared memory and lane c adds column c's in block order (the same additions
// as the one-column kernel's shuffle loop, without every lane repeating them for every column). The
// staged inputs take dynamic shared memory sized for the launch's widest matrix.
__global__ void k_gemv_mxfp4_c(MxCols b, int rows, int k) {
    pdl_wait();
    __shared__ uint2 stage[8][68];
    __shared__ float fp4[16];
    __shared__ float ps[8][kCols][33];  // each warp's block sums by column, padded so lanes hit distinct banks
    extern __shared__ __align__(16) float xs[];  // [ncol][32 * 36]: the columns' current chunk, blocks padded to 36
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const int e = blockIdx.y, ncol = b.n[e];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    const bool live = r < rows;
    const int nblk = k / 32;
    const uint8_t *wr = b.w[e] + (size_t)min(r, rows - 1) * nblk * 17;
    const uint8_t *sb = (const uint8_t *)stage[warp];
    float acc = 0.f;  // lane c < ncol: column c
    uint2 next[3];  // the next chunk's words of this lane (a chunk has at most 68 words), loaded a chunk ahead
    auto load = [&](int kb0) {
        const uint2 *src = (const uint2 *)(wr + (size_t)kb0 * 17);
        const int words = min(32, nblk - kb0) * 17 / 8;
#pragma unroll
        for (int t = 0; t < 3; t++)
            if (lane + 32 * t < words) next[t] = __ldcs(src + lane + 32 * t);
    };
    load(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0), words = nb * 17 / 8;
        __syncthreads();
        for (int i = threadIdx.x; i < ncol * nb * 8; i += blockDim.x) {  // float4 units
            const int c = i / (nb * 8), j = i % (nb * 8), blk = j / 8, q = j % 8;
            *(float4 *)&xs[c * 32 * 36 + blk * 36 + q * 4] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + blk) * 32 + q * 4);
        }
#pragma unroll
        for (int t = 0; t < 3; t++)
            if (lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
        if (kb0 + 32 < nblk) load(kb0 + 32);
        __syncthreads();
        if (live && lane < nb) {
            const uint8_t *blk = sb + lane * 17;
            float wf[32];
#pragma unroll
            for (int q = 0; q < 16; q++) {
                const uint8_t v = blk[1 + q];
                wf[q] = fp4[v & 15], wf[16 + q] = fp4[v >> 4];
            }
            const float s = e8m0(blk[0]);
#pragma unroll
            for (int c = 0; c < kCols; c++) {
                if (c >= ncol) break;
                const float *xb = &xs[c * 32 * 36 + lane * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                ps[warp][c][lane] = p[0] * s;
            }
        }
        __syncwarp();
        if (live && lane < ncol) {
            const float *q = ps[warp][lane];
#pragma unroll 8
            for (int bb = 0; bb < nb; bb++) acc = __fadd_rn(acc, q[bb]);
        }
    }
    if (live && lane < ncol) b.y[e][lane][r] = bf16r(acc);
}

// Bytes o .. o + 19 of the 32 bytes {a, b} (o < 16) as 5 words.
__device__ __forceinline__ void mx_cut(const uint4 &a, const uint4 &b, int o, uint32_t y[5]) {
    const uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    uint32_t t[6], u[5];
#pragma unroll
    for (int i = 0; i < 6; i++) t[i] = (o & 8) ? v[i + 2] : v[i];
#pragma unroll
    for (int i = 0; i < 5; i++) u[i] = (o & 4) ? t[i + 1] : t[i];
    const int sh = (o & 3) * 8;
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = __funnelshift_r(u[i], u[i + 1], sh);
    y[4] = u[4] >> sh;
}

// k_gemv_mxfp4_c with the weights read as whole lines straight into registers. The warp's lanes form G groups of
// 32 / G: group g takes rows rb + g R .. rb + g R + R - 1, lane i of a group block i of each chunk of 32 / G blocks of
// them. A lane loads the two aligned 16-byte words holding its block's 17 bytes (a group's loads cover its chunk
// contiguously; the weights skip shared memory) and cuts the block out with funnel shifts. The groups read the same
// inputs from shared memory, each read serving the lane's R rows, and the block's 8 warps share each staged input
// chunk over 8 G R rows; with R = 1 the next input chunk is loaded ahead into registers like the weights. Products,
// trees and block sums in block order are those of k_gemv_mxfp4_c. Needs 16-byte aligned w and matrices of a multiple
// of 16 bytes (so that the aligned loads stay inside them).
// S: the checkpoint's layout instead, as read from it: codes w [rows][k / 2] (byte i of a block holds value 2i in its low
// nibble, 2i + 1 in its high one; 16-byte aligned) and E8M0 scales s [rows][k / 32]. A lane loads its block's 16 code
// bytes with one aligned 16-byte load and its scale byte; the decoded values, and so every product and addition, are the
// same as from the 17-byte blocks that stbl_mxfp4_pack makes of them.
// A8 (with S): codes at 8 bytes past a 16-byte boundary (an expert computed where it was read, STBL_NURSERY): each lane loads
// the aligned 16 bytes that start 8 before its block and takes the block's last 8 from the next lane (a group's last lane loads them).
// F (STBL_MX_FMA): the tree's first level as p[i] = fma(x[i + 16], w[i + 16], x[i] w[i]), the same additions in the same
// order: a product of an E2M1 value and an input of at most 22 significant bits (the engine's are FP8-quantized) is exact,
// so fusing it into its addition rounds as the separate product and addition do.
// SM (with S, not A8; STBL_MX_SSM): the block's scales (its 8 G R rows x k / 32 bytes, contiguous) come into shared memory at
// the start by 16-byte loads of the whole tile instead of a byte load per lane and block; the same bytes, so the same
// arithmetic. Needs rows a multiple of 8 G R and the scales 16-byte aligned with 8 G R k / 32 a multiple of 16 (mx_cv checks).
// Dynamic shared memory: [the scales, rounded up to 16][the input chunks]. Not cp.async.bulk: the first launch of a kernel
// using it makes the driver take about 1.1 GiB of memory, out of the expert cache's headroom (scalesm ssm5 / ssm6, 2026-11-16). (On host NUMA memory, which the GPU's L2 does not keep,
// the byte loads cost 12-23%; on device memory this is 2-6% faster as well: hostnuma, 2026-11-16.)
template <int G, int R, bool S = false, bool A8 = false, bool F = false, bool SM = false>
__global__ void __launch_bounds__(256, R == 1 ? 3 : 2) k_gemv_mxfp4_cv(MxCols b, int rows, int k) {
    constexpr int NB = 32 / G, NA = (G * R * kCols + 31) / 32, XQ = R == 1 ? kCols * NB * 8 / 256 : 0;
    __shared__ float fp4[16];
    __shared__ float ps[8][R * kCols][33];  // the block sums by row and column, lane-indexed, padded against bank conflicts
    extern __shared__ __align__(16) float xs[];  // [ncol][NB * 36]: the columns' current chunk, blocks padded to 36
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const int e = blockIdx.y, ncol = b.n[e];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / NB, li = lane % NB;
    const int rb = (blockIdx.x * 8 + warp) * G * R;
    const int nblk = k / 32;
    static_assert(!SM || (S && !A8), "SM: the checkpoint layout, aligned codes");
    uint8_t *const sct = (uint8_t *)xs;  // SM: the block's scales [8 G R][nblk]
    float *const xsb = SM ? (float *)(sct + (8 * G * R * nblk + 15) / 16 * 16) : xs;
    const uint8_t *row[R], *srow[R];
#pragma unroll
    for (int r = 0; r < R; r++) {  // the lane's block of chunk 0; rows past the end repeat the last one
        const size_t rr = (size_t)min(rb + g * R + r, rows - 1);
        if constexpr (S) row[r] = b.w[e] + rr * nblk * 16 + 16 * li, srow[r] = b.s[e] + rr * nblk + li;
        else row[r] = b.w[e] + rr * nblk * 17 + 17 * li;
    }
    uint4 nx[R][2] = {};
    int no[R] = {};
    uint8_t ns[R] = {};  // S: the scale bytes
    auto load = [&](int kb0) {
        if constexpr (S && A8) {  // the aligned 16 bytes from 8 before the block; its last 8 bytes come from the next lane's load
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint4 *q = (const uint4 *)(row[r] - 8 + (size_t)kb0 * 16);
                const bool on = li < nblk - kb0, last = li == NB - 1 || li == nblk - kb0 - 1;
                uint4 a = {};
                if (on) a = __ldg(q);  // cached: the line it shares with the next chunk is read again soon
                uint32_t hx = __shfl_down_sync(0xffffffffu, a.x, 1), hy = __shfl_down_sync(0xffffffffu, a.y, 1);
                if (on && last) {
                    const uint2 t = __ldg((const uint2 *)(q + 1));
                    hx = t.x, hy = t.y;
                }
                if (on) nx[r][0] = make_uint4(a.z, a.w, hx, hy), ns[r] = __ldcs(srow[r] + kb0);
            }
            return;
        }
        if (li < nblk - kb0)
#pragma unroll
            for (int r = 0; r < R; r++) {
                if constexpr (S) {
                    nx[r][0] = __ldcs((const uint4 *)(row[r] + (size_t)kb0 * 16));
                    if constexpr (!SM) ns[r] = __ldcs(srow[r] + kb0);
                } else {
                    const uintptr_t a = (uintptr_t)(row[r] + (size_t)kb0 * 17);
                    const uint4 *p = (const uint4 *)(a & ~(uintptr_t)15);
                    no[r] = (int)(a & 15);
                    nx[r][0] = __ldcs(p), nx[r][1] = __ldcs(p + 1);
                }
            }
    };
    float4 xn[XQ > 0 ? XQ : 1];
    auto xload = [&](int kb0) {  // R = 1: this thread's float4 of input chunk kb0 / NB
        const int nb = min(NB, nblk - kb0);
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < ncol * nb * 8) xn[t] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
        }
    };
    float acc[NA] = {};  // lane l + 32 a = (g R + r) ncol + c < G R ncol: row rb + g R + r, column c
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    if constexpr (SM) {  // the block's scales (weights too), while the codes of chunk 0 are in flight
        const uint4 *sg = (const uint4 *)(b.s[e] + (size_t)blockIdx.x * 8 * G * R * nblk);
        for (int i = threadIdx.x; i < 8 * G * R * nblk / 16; i += blockDim.x) ((uint4 *)sct)[i] = __ldcs(sg + i);
    }
    pdl_wait();
    xload(0);
    if constexpr (SM) __syncthreads();
    for (int kb0 = 0; kb0 < nblk; kb0 += NB) {
        const int nb = min(NB, nblk - kb0);
        uint32_t cw[R][5];  // the lane's block of each row from its first byte: scale, then the 16 code bytes (S: the
                            // code bytes, then the scale)
#pragma unroll
        for (int r = 0; r < R; r++) {
            if constexpr (SM) {
                cw[r][0] = nx[r][0].x, cw[r][1] = nx[r][0].y, cw[r][2] = nx[r][0].z, cw[r][3] = nx[r][0].w;
                cw[r][4] = li < nb ? sct[((warp * G + g) * R + r) * nblk + kb0 + li] : 0;
            } else if constexpr (S) {
                cw[r][0] = nx[r][0].x, cw[r][1] = nx[r][0].y, cw[r][2] = nx[r][0].z, cw[r][3] = nx[r][0].w, cw[r][4] = ns[r];
            } else {
                mx_cut(nx[r][0], nx[r][1], no[r], cw[r]);
            }
        }
        if (kb0 + NB < nblk) load(kb0 + NB);
        __syncthreads();
        if constexpr (R == 1) {
#pragma unroll
            for (int t = 0; t < XQ; t++) {
                const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
                if (i < ncol * nb * 8) *(float4 *)&xsb[(c * NB + j / 8) * 36 + j % 8 * 4] = xn[t];
            }
            if (kb0 + NB < nblk) xload(kb0 + NB);
        } else {
            for (int i = threadIdx.x; i < ncol * nb * 8; i += blockDim.x) {  // float4 units
                const int c = i / (nb * 8), j = i % (nb * 8);
                *(float4 *)&xsb[(c * NB + j / 8) * 36 + j % 8 * 4] = *(const float4 *)(b.x[e][c] + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
            }
        }
        __syncthreads();
        if (li < nb) {
            float wf[R][32], s[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    if constexpr (S) {
#pragma unroll
                        for (int j = 0; j < 4; j++) {  // code byte 4t + j: values 8t + 2j, 8t + 2j + 1
                            const uint32_t c = (cw[r][t] >> (8 * j)) & 0xff;
                            wf[r][8 * t + 2 * j] = fp4[c & 15], wf[r][8 * t + 2 * j + 1] = fp4[c >> 4];
                        }
                    } else {
                        const uint32_t v = __funnelshift_r(cw[r][t], cw[r][t + 1], 8);  // code bytes 4t .. 4t + 3
#pragma unroll
                        for (int j = 0; j < 4; j++) {
                            const uint32_t c = (v >> (8 * j)) & 0xff;
                            wf[r][4 * t + j] = fp4[c & 15], wf[r][16 + 4 * t + j] = fp4[c >> 4];
                        }
                    }
                }
                s[r] = e8m0((uint8_t)(S ? cw[r][4] : cw[r][0]));
            }
#pragma unroll
            for (int c = 0; c < kCols; c++) {
                if (c >= ncol) break;
                const float *xb = &xsb[(c * NB + li) * 36];
                float xv[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    xv[q * 4] = xq.x, xv[q * 4 + 1] = xq.y, xv[q * 4 + 2] = xq.z, xv[q * 4 + 3] = xq.w;
                }
#pragma unroll
                for (int r = 0; r < R; r++) {
                    float p[32];
                    if constexpr (F) {
#pragma unroll
                        for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i + 16], wf[r][i + 16], __fmul_rn(xv[i], wf[r][i]));
                    } else {
#pragma unroll
                        for (int i = 0; i < 32; i++) p[i] = __fmul_rn(xv[i], wf[r][i]);
                    }
#pragma unroll
                    for (int h = F ? 8 : 16; h > 0; h >>= 1)
#pragma unroll
                        for (int i = 0; i < h; i++) p[i] = __fadd_rn(p[i], p[i + h]);
                    ps[warp][r * kCols + c][lane] = p[0] * s[r];
                }
            }
        }
        __syncwarp();
#pragma unroll
        for (int a = 0; a < NA; a++) {
            const int l = lane + 32 * a, gg = l / (R * ncol), rc = l % (R * ncol);
            if (l < G * R * ncol) {
                const float *q = &ps[warp][rc / ncol * kCols + rc % ncol][gg * NB];
#pragma unroll 8
                for (int bb = 0; bb < nb; bb++) acc[a] = __fadd_rn(acc[a], q[bb]);
            }
        }
    }
#pragma unroll
    for (int a = 0; a < NA; a++) {
        const int l = lane + 32 * a, gg = l / (R * ncol), rc = l % (R * ncol), r = rb + gg * R + rc / ncol;
        if (l < G * R * ncol && r < rows) b.y[e][rc % ncol][r] = bf16r(acc[a]);
    }
}

// k_gemv_fp8_n in the grouping of k_gemv_mxfp4_cv<2, 1>: the warp's two half-warps take rows rb and rb + 1, lane i of a
// half block i of each 16-block chunk (its 32 bytes by two 16-byte loads), weights and inputs loaded a chunk ahead into
// registers. Both rows read the same staged inputs, and the block's 8 warps share each chunk over 16 rows; the block
// sums go through shared memory and lane h NC + c adds those of row rb + h, column c in block order. Products, trees and
// additions are those of k_gemv_fp8_n. Its shared memory comes from the kernel (CvSmem; STBL_HC_RIDE shares it).
template <int NC>
struct CvSmem {
    float ps[8][NC][33];
    __align__(16) float xs[NC * 16 * 36];
};
template <int NC>
__device__ __forceinline__ void gemv_fp8_cv(CvSmem<NC> &sm, float *y, const uint8_t *w, const uint8_t *scale, const float *x,
                                            int rows, int k, int round_out, int bx) {
    constexpr int NB = 16, XQ = (NC * NB * 8 + 255) / 256;
    auto &ps = sm.ps;
    auto &xs = sm.xs;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, h = lane / NB, li = lane % NB;
    const int rb = (bx * 8 + warp) * 2, nblk = k / 32, rr = min(rb + h, rows - 1);
    const uint8_t *wr = w + (size_t)rr * k + 32 * li, *sr = scale + (size_t)(rr / 32) * nblk + li;
    uint4 nx[2] = {};
    uint8_t ns = 0;
    auto load = [&](int kb0) {
        if (li < nblk - kb0) {
            const uint4 *q = (const uint4 *)(wr + (size_t)kb0 * 32);
            nx[0] = __ldcs(q), nx[1] = __ldcs(q + 1), ns = sr[kb0];
        }
    };
    float4 xn[XQ];
    auto xload = [&](int kb0) {
        const int nb = min(NB, nblk - kb0);
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) xn[t] = *(const float4 *)(x + (size_t)c * k + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
        }
    };
    float acc = 0.f;  // lane h NC + c < 2 NC: row rb + h, column c
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    xload(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += NB) {
        const int nb = min(NB, nblk - kb0);
        const uint32_t wv[8] = {nx[0].x, nx[0].y, nx[0].z, nx[0].w, nx[1].x, nx[1].y, nx[1].z, nx[1].w};
        const float s = e8m0(ns);
        if (kb0 + NB < nblk) load(kb0 + NB);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) *(float4 *)&xs[(c * NB + j / 8) * 36 + j % 8 * 4] = xn[t];
        }
        if (kb0 + NB < nblk) xload(kb0 + NB);
        __syncthreads();
        if (li < nb) {
            float wf[32];
#pragma unroll
            for (int q = 0; q < 8; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) wf[q * 4 + b] = e4m3_value((wv[q] >> (8 * b)) & 0xff);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xb = &xs[(c * NB + li) * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                ps[warp][c][lane] = p[0] * s;
            }
        }
        __syncwarp();
        if (lane < 2 * NC) {
            const float *q = &ps[warp][lane % NC][lane / NC * NB];
#pragma unroll 8
            for (int bb = 0; bb < nb; bb++) acc = __fadd_rn(acc, q[bb]);
        }
    }
    const int r = rb + lane / NC;
    if (lane < 2 * NC && r < rows) y[(size_t)(lane % NC) * rows + r] = round_out ? bf16r(acc) : acc;
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv(float *y, const uint8_t *w, const uint8_t *scale, const float *x,
                                                        int rows, int k, int round_out) {
    __shared__ CvSmem<NC> sm;
    gemv_fp8_cv<NC>(sm, y, w, scale, x, rows, k, round_out, blockIdx.x);
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_m(GemvM g, const float *x, int k) {
    __shared__ CvSmem<NC> sm;
    const GemvSel m = gm_pick(g);
    gemv_fp8_cv<NC>(sm, m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}

// The block's 8 rows share each 32-block chunk of the n inputs, staged in shared memory (each 32-value
// block padded to 36 floats so the lanes' 16-byte reads do not collide in a bank); the weights stream
// past the L1.
template <int NC>
__global__ void k_gemv_fp8_n(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                             int round_out) {
    pdl_wait();
    __shared__ __align__(16) float xs[NC][32 * 36];
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const bool live = r < rows;
    const uint8_t *wr = w + (size_t)min(r, rows - 1) * k;
    const uint8_t *sr = scale + (size_t)(min(r, rows - 1) / 32) * (k / 32);
    const int nblk = k / 32;
    float acc[NC] = {};
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0);
        __syncthreads();
        for (int i = threadIdx.x; i < NC * nb * 8; i += blockDim.x) {  // float4 units
            const int c = i / (nb * 8), j = i % (nb * 8), blk = j / 8, q = j % 8;
            *(float4 *)&xs[c][blk * 36 + q * 4] = *(const float4 *)(x + (size_t)c * k + (size_t)(kb0 + blk) * 32 + q * 4);
        }
        __syncthreads();
        float bs[NC] = {};
        if (live && lane < nb) {
            const int kb = kb0 + lane;
            const uint4 *wp = (const uint4 *)(wr + (size_t)kb * 32);
            const uint4 w0 = __ldcs(wp), w1 = __ldcs(wp + 1);
            const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float wf[32];
#pragma unroll
            for (int q = 0; q < 8; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) wf[q * 4 + b] = e4m3_value((wv[q] >> (8 * b)) & 0xff);
            const float s = e8m0(sr[kb]);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xb = &xs[c][lane * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                bs[c] = p[0] * s;
            }
        }
        for (int b = 0; b < nb; b++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[c] = __fadd_rn(acc[c], __shfl_sync(0xffffffffu, bs[c], b));
    }
    if (live && lane == 0)
#pragma unroll
        for (int c = 0; c < NC; c++) y[(size_t)c * rows + r] = round_out ? bf16r(acc[c]) : acc[c];
}

// bf16 (group_rows as in k_gemv_bf16; column c reads x + c * xs) and f32 weights, several columns.
template <typename W>
__global__ void k_gemv_wide_n(float *y, const W *w, const float *x, size_t xs, int rows, int k, int round_out,
                              int group_rows, int n) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const W *wr = w + (size_t)r * k;
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc[kCols] = {};
    if constexpr (sizeof(W) == 2) {
        // BF16 rows (k % 8 == 0, 16-byte aligned): the warp stages 1024 values at a time with 16-byte loads,
        // the next chunk loaded ahead into registers; each lane then takes its values i = lane + 32t from
        // shared memory in the same order as the strided loop
        __shared__ uint4 stage[8][128];
        const uint4 *src = (const uint4 *)wr;
        const int words = k / 8, warp = threadIdx.x / 32;
        uint4 next[4];
        auto load = [&](int w0) {
#pragma unroll
            for (int t = 0; t < 4; t++)
                if (w0 + lane + 32 * t < words) next[t] = __ldcs(src + w0 + lane + 32 * t);
        };
        load(0);
        for (int w0 = 0; w0 < words; w0 += 128) {
            __syncwarp();
#pragma unroll
            for (int t = 0; t < 4; t++)
                if (w0 + lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
            if (w0 + 128 < words) load(w0 + 128);
            __syncwarp();
            const W *sb = (const W *)stage[warp];
            const int base = w0 * 8, cnt = min(1024, k - base);
#pragma unroll 8
            for (int i = lane; i < cnt; i += 32) {
                const float wv = to_f32(sb[i]);
#pragma unroll
                for (int c = 0; c < kCols; c++)
                    if (c < n) acc[c] += x[(size_t)c * xs + base + i] * wv;
            }
        }
    } else {
#pragma unroll 8
        for (int i = lane; i < k; i += 32) {  // unrolled: the loads go out together, the additions keep their order
            const float wv = to_f32(wr[i]);
#pragma unroll
            for (int c = 0; c < kCols; c++)
                if (c < n) acc[c] += x[(size_t)c * xs + i] * wv;
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) {
        if (c >= n) break;
        const float a = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// FP8 rows (e4m3 with an e8m0 scale per 32 x 32 block, the model's FP8 layout) in the strided order of the
// BF16 path of k_gemv_wide_n: every value e4m3 * 2^s is exact in BF16, so this gives bit for bit what that
// kernel gives on the BF16 copy, reading half the bytes. 2048 values per warp staged at a time (16-byte loads,
// the next chunk loaded ahead into registers). Needs k % 2048 == 0 or k % 16 == 0 with 16-byte aligned rows.
__global__ void k_gemv_fp8w_n(float *y, const uint8_t *w, const uint8_t *scale, const float *x, size_t xs, int rows,
                              int k, int round_out, int group_rows, int n) {
    pdl_wait();
    __shared__ float lut[256];  // e4m3 byte -> value
    lut[threadIdx.x] = e4m3_value((uint8_t)threadIdx.x);
    __syncthreads();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (r >= rows) return;
    const uint8_t *wr = w + (size_t)r * k, *sr = scale + (size_t)(r / 32) * (k / 32);
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc[kCols] = {};
    __shared__ uint4 stage[8][128];
    const uint4 *src = (const uint4 *)wr;
    const int words = k / 16;
    uint4 next[4];
    auto load = [&](int w0) {
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (w0 + lane + 32 * t < words) next[t] = __ldcs(src + w0 + lane + 32 * t);
    };
    load(0);
    for (int w0 = 0; w0 < words; w0 += 128) {
        __syncwarp();
#pragma unroll
        for (int t = 0; t < 4; t++)
            if (w0 + lane + 32 * t < words) stage[warp][lane + 32 * t] = next[t];
        if (w0 + 128 < words) load(w0 + 128);
        __syncwarp();
        const uint8_t *sb = (const uint8_t *)stage[warp];
        const int base = w0 * 16, cnt = min(2048, k - base);
#pragma unroll 8
        for (int i = lane; i < cnt; i += 32) {
            const float wv = lut[sb[i]] * e8m0(sr[(base + i) / 32]);
#pragma unroll
            for (int c = 0; c < kCols; c++)
                if (c < n) acc[c] += x[(size_t)c * xs + base + i] * wv;
        }
    }
#pragma unroll
    for (int c = 0; c < kCols; c++) {
        if (c >= n) break;
        const float a = warp_sum(acc[c]);
        if (lane == 0) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

// k_gemv_wide_n's BF16 arithmetic (and k_gemv_fp8w_n's, the same on the exact values) with fewer instructions per value.
// Lane l of those kernels adds x[i] * w[i] for i = l, l + 32, ... by FMA, then the warp's xor-butterfly. Here a warp takes
// 4 rows and thread j of a row's 8 does the sums of lanes 4j .. 4j + 3: its weights of one 32-value block in 4 bytes (FP8:
// e4m3 pairs converted by the hardware, times the e8m0 tile scale, exact) or 8 (BF16), one float4 of x per column, and the
// butterfly by shuffles across the 8 threads (xor 16, 8, 4), then inside the thread (xor 2, 1). The warp loads kWvT blocks
// of its rows at a time with 16-byte loads (whole lines; the next blocks ahead into registers) and passes them through
// shared memory to the threads' words. Every product and addition is the one of the strided kernels. Needs rows % 4 == 0,
// k % (32 * kWvT) == 0, xs % 4 == 0 and 16-byte aligned w, scale and x.
constexpr int kWvT = 16;

__device__ __forceinline__ void e4m3x4(uint32_t v, float s, float f[4]) {  // the 4 values times s, as lut[byte] * e8m0
    const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v & 0xffffu), __NV_E4M3)));
    const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v >> 16), __NV_E4M3)));
    f[0] = lo.x * s, f[1] = lo.y * s, f[2] = hi.x * s, f[3] = hi.y * s;
}

template <typename W>
constexpr int wv_smem(int threads) {  // dynamic shared memory of a launch: per warp [row][thread][block][word]
    return threads / 32 * 4 * 8 * (kWvT * (int)sizeof(W) + 4) * 4;
}

template <int NC, typename W>  // W: uint8_t (FP8 with scales) or __nv_bfloat16
__device__ __forceinline__ void gemv_wv(float *y, const W *w, const uint8_t *scale, const float *x, size_t xs, int rows, int k,
                                        int round_out, int group_rows, int bx) {
    constexpr int WT = sizeof(W);              // words per thread per block
    constexpr int T = kWvT, P = T * WT + 4;     // words per thread column in shared memory (no bank conflicts)
    constexpr int NL = T * 32 * WT / 512;       // 16-byte loads per lane per row per stage
    extern __shared__ __align__(16) uint32_t wv_sm[];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (bx * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const uint8_t *w0 = (const uint8_t *)(w + (size_t)rw * k);
    const uint8_t *sr = scale + (size_t)(rw / 32) * (k / 32);  // FP8: the 4 rows share their 32-row scale tile
    const float *xr = x + (group_rows > 0 ? (size_t)(r / group_rows) * k : 0) + 4 * j;
    uint32_t *sw = wv_sm + threadIdx.x / 32 * 4 * 8 * P;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint4 nx[4][NL];
    auto load = [&](int t0) {
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++)
                nx[q][i] = __ldcs((const uint4 *)(w0 + ((size_t)q * k + t0 * 32) * WT) + lane + 32 * i);
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    for (int t0 = 0; t0 < k / 32; t0 += T) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < NL; i++) {  // the lane's 16 bytes: block (lane + 32i) * 16 / (32 WT), from thread 4 (lane % (2 WT)) / WT
                const int b = (lane + 32 * i) / (2 * WT), j0 = 4 * (lane % (2 * WT)) / WT;
                uint32_t *d = sw + (q * 8 + j0) * P + b * WT;
                if constexpr (WT == 1) {
                    d[0] = nx[q][i].x, d[P] = nx[q][i].y, d[2 * P] = nx[q][i].z, d[3 * P] = nx[q][i].w;
                } else {
                    *(uint2 *)d = make_uint2(nx[q][i].x, nx[q][i].y), *(uint2 *)(d + P) = make_uint2(nx[q][i].z, nx[q][i].w);
                }
            }
        __syncwarp();
        if (t0 + T < k / 32) load(t0 + T);
#pragma unroll 2
        for (int u = 0; u < T; u += 4 / WT) {  // 16 bytes of the thread's column: 4 / WT blocks
            const uint4 wq = *(const uint4 *)(col + u * WT);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
            uint32_t sv = 0;
            if constexpr (WT == 1) sv = *(const uint32_t *)(sr + t0 + u);
#pragma unroll
            for (int e = 0; e < 4 / WT; e++) {
                float wf[4];
                if constexpr (WT == 1) {
                    e4m3x4(wv[e], e8m0((uint8_t)(sv >> (8 * e))), wf);
                } else {
                    wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                    wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
                }
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(const float4 *)(xr + (size_t)c * xs + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] = acc[c][e];
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);  // lane xor 16
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);  // xor 8
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}
template <int NC, typename W>
__global__ void __launch_bounds__(256, 2) k_gemv_wv(float *y, const W *w, const uint8_t *scale, const float *x,
                                                         size_t xs, int rows, int k, int round_out, int group_rows) {
    gemv_wv<NC, W>(y, w, scale, x, xs, rows, k, round_out, group_rows, blockIdx.x);
}
template <int NC, typename W>
__global__ void __launch_bounds__(256, 2) k_gemv_wv_m(GemvM g, const float *x, size_t xs, int k) {
    const GemvSel m = gm_pick(g);
    gemv_wv<NC, W>(m.y, (const W *)m.w, m.s, x, xs, m.rows, k, m.round_out, 0, m.bx);
}

// out = bf16(in); counts the values that BF16 does not hold exactly.
// The checkpoint's routed-expert FP4 (16 bytes of codes, value 2i in the low nibble of byte i, value 2i + 1 in the
// high one, and an E8M0 scale per 32 values) as 17-byte MXFP4 blocks: the scale byte, then byte j = value j | value
// 16 + j << 4. One thread per output byte; w and s may be pinned host memory.
__global__ void k_mxfp4_pack(uint8_t *dst, const uint8_t *w, const uint8_t *s, size_t blocks) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * 17) return;
    const size_t b = i / 17;
    const int j = (int)(i % 17) - 1;
    if (j < 0) {
        dst[i] = s[b];
        return;
    }
    const int sh = 4 * (j & 1);
    dst[i] = (uint8_t)(((w[b * 16 + j / 2] >> sh) & 15) | (((w[b * 16 + 8 + j / 2] >> sh) & 15) << 4));
}

__global__ void k_f32_to_bf16(__nv_bfloat16 *out, const float *in, size_t n, unsigned *bad) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(in[i]);
    if (__bfloat162float(out[i]) != in[i]) atomicAdd(bad, 1u);
}

// Counts the values whose FP8 copy (k_quant_fp8_tiles) does not give back the BF16 value exactly.
__global__ void k_fp8_mismatch(const uint8_t *q, const uint8_t *scale, const __nv_bfloat16 *w, int rows, int k,
                               unsigned *bad) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * k) return;
    const int r = (int)(i / k), c = (int)(i % k);
    if (e4m3_value(q[i]) * e8m0(scale[(size_t)(r / 32) * (k / 32) + c / 32]) != __bfloat162float(w[i])) atomicAdd(bad, 1u);
}

// group_rows > 0: row r reads x + (r / group_rows) * k (the block-diagonal wo_a einsum).
__device__ __forceinline__ void gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                                          int group_rows, int bx) {
    pdl_wait();
    const int r = bx * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const __nv_bfloat16 *wr = w + (size_t)r * k;
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) acc += x[i] * __bfloat162float(wr[i]);
    acc = warp_sum(acc);
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}
__global__ void k_gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                            int group_rows) {
    gemv_bf16(y, w, x, rows, k, round_out, group_rows, blockIdx.x);
}
__global__ void k_gemv_bf16_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_bf16(m.y, (const __nv_bfloat16 *)m.w, x, m.rows, k, m.round_out, 0, m.bx);
}

__global__ void k_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float *wr = w + (size_t)r * k;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) acc += x[i] * wr[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}

// ---- elementwise / small ----------------------------------------------------------------------------

// RMSNorm over `dim` for `rows` rows: out = bf16(weight * x * rsqrt(mean(x^2) + eps)). One block per row.
__global__ void k_rms_norm(float *out, const float *x, const float *weight, int dim, float eps) {
    pdl_wait();
    const float *xr = x + (size_t)blockIdx.x * dim;
    float *outr = out + (size_t)blockIdx.x * dim;
    __shared__ float part[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i] * xr[i];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    const float r = rsqrtf(part[0] / dim + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) outr[i] = bf16r(weight[i] * (xr[i] * r));
}

// Rotary embedding on the last `rope` dims of each of `heads` rows of width `width`: adjacent pairs
// are complex numbers multiplied by (cos, sin) (conjugated when inverse); result rounded to bf16.
// Position blockIdx.y: x + y * xstride, cos_sin + y * rope (consecutive positions); with pos0, cos_sin is the table and
// the first position is read from *pos0 (so a CUDA graph can replay the launch at later positions).
__global__ void k_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, size_t xstride,
                       const int *pos0) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // pair index
    const int pairs = rope / 2;
    if (i >= heads * pairs) return;
    x += blockIdx.y * xstride, cos_sin += ((pos0 ? (size_t)*pos0 : 0) + blockIdx.y) * rope;
    const int h = i / pairs, p = i % pairs;
    float *v = x + (size_t)h * width + (width - rope) + 2 * p;
    const float c = cos_sin[2 * p], s = inverse ? -cos_sin[2 * p + 1] : cos_sin[2 * p + 1];
    const float a = v[0], b = v[1];
    v[0] = bf16r(a * c - b * s);
    v[1] = bf16r(a * s + b * c);
}

// Hyper-connection mixes: mixes[m] = (hc_fn[m] . x) * rsqrt(mean(x^2) + eps) over the flattened
// hc*dim stream, then the official hc_split_sinkhorn. One block of 256 threads.
// The mix dot products, one block per row (its first warp: lane-strided sums, then the warp tree), and
// as row `mix` the sum of squares (256 threads, warp sums added in order): the order of the validated
// single-block kernel, spread over mix + 1 blocks. One result buffer: the engine runs one stream.
__device__ float g_hc_part[8 * 65];  // [position][row]; blockIdx.y / blockIdx.x of the kernels below

__global__ void k_hc_dot(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    x += (size_t)blockIdx.y * n;
    float *part_out = g_hc_part + blockIdx.y * 65;
    __shared__ float part[8];
    const int m = blockIdx.x, lane = threadIdx.x & 31;
    if (m < mix) {
        if (threadIdx.x >= 32) return;
        float a = 0.f;
#pragma unroll 16
        for (int i = lane; i < n; i += 32) a += fn[(size_t)m * n + i] * x[i];  // unrolled: the loads go out together
        a = warp_sum(a);
        if (lane == 0) part_out[m] = a;
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = warp_sum(s);
    if (lane == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
        part_out[mix] = t;
    }
}

// k_hc_dot's sums with fn read once for all positions and the loads spread over the whole block: block m < mix takes row m
// of fn for the NP positions, the row and the positions' x passing through shared memory kHcChunk values at a time (every
// thread keeping the next chunks in flight in registers) while warp p adds position p's products (each lane its values
// i = lane + 32t, in order, as before); block mix + p is position p's sum of squares, as before. Needs n % 4 == 0 and
// 16-byte aligned fn and x.
constexpr int kHcChunk = 1024;

// block b of k_hc_dot_pos (also block b of k_hc_fused); its shared memory comes from the kernel (HcSmem)
template <int NP>
struct HcSmem {
    float4 sf[kHcChunk / 4], sx[NP][kHcChunk / 4];
    float part[8];
};
template <int NP>
__device__ __forceinline__ void hc_dot_block(HcSmem<NP> &sm, const float *x, const float *fn, int n, int mix, int b) {
    constexpr int A = 12 / (1 + NP) > 2 ? 12 / (1 + NP) : 2;  // chunks in flight
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (b >= mix) {
        const int p = b - mix;
        auto &part = sm.part;
        x += (size_t)p * n;
        float s = 0.f;
#pragma unroll 40
        for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
        s = warp_sum(s);
        if (lane == 0) part[warp] = s;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.f;
            for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
            g_hc_part[p * 65 + mix] = t;
        }
        return;
    }
    const int m = b;
    auto &sf = sm.sf;
    auto &sx = sm.sx;
    const float4 *f4 = (const float4 *)(fn + (size_t)m * n), *x4 = (const float4 *)x;
    const int n4 = n / 4;
    float4 rf[A], rx[A][NP];
    auto load = [&](int d, int c4) {
        const int i = c4 + threadIdx.x;  // kHcChunk / 4 == blockDim.x: one float4 of each per thread
        if (i < n4) {
            rf[d] = f4[i];
#pragma unroll
            for (int p = 0; p < NP; p++) rx[d][p] = x4[(size_t)p * n4 + i];
        }
    };
#pragma unroll
    for (int d = 0; d < A; d++) load(d, d * kHcChunk / 4);
    float a = 0.f;
    for (int c0 = 0; c0 < n; c0 += A * kHcChunk) {
#pragma unroll
        for (int d = 0; d < A; d++) {
            const int cc = c0 + d * kHcChunk;
            if (cc >= n) break;
            __syncthreads();
            sf[threadIdx.x] = rf[d];
#pragma unroll
            for (int p = 0; p < NP; p++) sx[p][threadIdx.x] = rx[d][p];
            __syncthreads();
            load(d, (cc + A * kHcChunk) / 4);
            if (warp < NP) {
                const float *pf = (const float *)sf, *px = (const float *)sx[warp];
                const int cnt = min(kHcChunk, n - cc);
#pragma unroll 16
                for (int i = lane; i < cnt; i += 32) a = fmaf(pf[i], px[i], a);
            }
        }
    }
    if (warp < NP) {
        a = warp_sum(a);
        if (lane == 0) g_hc_part[warp * 65 + m] = a;
    }
}

template <int NP>
__global__ void __launch_bounds__(256) k_hc_dot_pos(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    __shared__ HcSmem<NP> sm;
    hc_dot_block<NP>(sm, x, fn, n, mix, blockIdx.x);
}

// stbl_lens_pre: rows 0 .. hc - 1 of fn (row hc: the sum of squares) dotted with each position's x, block (c, r) over column
// chunk c of kLensCh, into g_lens_part[position][r][c].
constexpr int kLensCh = 32;
__device__ float g_lens_part[8 * 5 * kLensCh];
__global__ void __launch_bounds__(256) k_lens_dot(const float *x, const float *fn, int n, int hc, int np) {
    pdl_wait();
    const int r = blockIdx.y, len = n / kLensCh, c0 = blockIdx.x * len, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float *f = fn + (size_t)r * n;
    float a[8] = {};
    for (int i = c0 + threadIdx.x; i < c0 + len; i += blockDim.x) {
        const float w = r < hc ? f[i] : 0.f;
#pragma unroll
        for (int p = 0; p < 8; p++)
            if (p < np) {
                const float v = x[(size_t)p * n + i];
                a[p] = fmaf(r < hc ? w : v, v, a[p]);
            }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int p = 0; p < 8; p++) {
        const float s = warp_sum(a[p]);
        if (lane == 0) part[warp][p] = s;
    }
    __syncthreads();
    if ((int)threadIdx.x < np) {
        float t = 0.f;
        for (int w = 0; w < 8; w++) t += part[w][threadIdx.x];
        g_lens_part[(threadIdx.x * 5 + r) * kLensCh + blockIdx.x] = t;
    }
}
__global__ void k_lens_pre(float *pre, const float *scale, const float *base, int n, int hc, int np, float norm_eps,
                           float hc_eps) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t >= np * hc) return;
    const int p = t / hc, k = t % hc;
    const float *d = g_lens_part + (size_t)(p * 5 + k) * kLensCh, *q = g_lens_part + (size_t)(p * 5 + hc) * kLensCh;
    float a = 0.f, s = 0.f;
    for (int c = 0; c < kLensCh; c++) a += d[c], s += q[c];
    const float sq = rsqrtf(s / n + norm_eps);
    pre[p * hc + k] = 1.f / (1.f + expf(-(a * sq * scale[0] + base[k]))) + hc_eps;
}

// k_hc_mixes's arithmetic for one position by one warp from mixes (its dot products and sum of squares): lane j * hc + k
// holds comb[j][k] and gathers its row or column by shuffles, adding in index order like the serial loops of the
// reference. HC: hc known at compile time (0: hc_rt), so the shuffles of a sum go out together.
template <int HC>
__device__ __forceinline__ void hc_sinkhorn_warp(float *pre, float *post, float *comb, const float *mixes, const float *scale,
                                                 const float *base, int hc_rt, int dim, int iters, float norm_eps, float hc_eps) {
    const int hc = HC ? HC : hc_rt, n = hc * dim, mix = (2 + hc) * hc;
    const int lane = threadIdx.x & 31, j = lane / hc, k = lane % hc;
    const float sq = rsqrtf(mixes[mix] / n + norm_eps);
    if (lane < hc) {
        pre[lane] = 1.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane] * sq, scale[0]), base[lane]))) + hc_eps;
        post[lane] = 2.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane + hc] * sq, scale[1]), base[lane + hc])));
    }
    const bool on = lane < hc * hc;
    float c = on ? __fadd_rn(__fmul_rn(mixes[2 * hc + lane] * sq, scale[2]), base[2 * hc + lane]) : 0.f;
    float mx = -INFINITY;
    for (int q = 0; q < hc; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, j * hc + q));
    c = expf(c - mx);
    float sum = 0.f;
    for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
    c = c / sum + hc_eps;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.f;
            for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
            c /= sum + hc_eps;
        }
        sum = 0.f;
        for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, q * hc + k);
        c /= sum + hc_eps;
    }
    if (on) comb[lane] = c;
}

__global__ void k_hc_mixes(float *pre, float *post, float *comb, const float *scale, const float *base, int hc,
                           int dim, int iters, float norm_eps, float hc_eps) {
    pdl_wait();
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x <= mix) mixes[threadIdx.x] = g_hc_part[blockIdx.x * 65 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;  // one warp from here
    hc_sinkhorn_warp<0>(pre, post, comb, mixes, scale, base, hc, dim, iters, norm_eps, hc_eps);
}

// hc_pre: out[d] = bf16(sum_j pre[j] * x[j][d]). Like torch: each product rounded, summed in j order
// (no FMA contraction), so the result matches the reference bit for bit.
__global__ void k_hc_pre(float *out, const float *x, const float *pre, int hc, int dim) {
    pdl_wait();
    out += (size_t)blockIdx.y * dim, x += (size_t)blockIdx.y * hc * dim, pre += blockIdx.y * hc;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float s = 0.f;
    for (int j = 0; j < hc; j++) s = __fadd_rn(s, __fmul_rn(pre[j], x[(size_t)j * dim + d]));
    out[d] = bf16r(s);
}

// hc_post: out[j][d] = bf16(post[j] * x[d] + sum_i comb[i][j] * res[i][d]), rounded step by step like
// torch (see hc_pre).
__global__ void k_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb,
                          int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    out += p * hc * dim, x += p * dim, res += p * hc * dim, post += p * hc, comb += p * hc * hc;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    const int j = i / dim, d = i % dim;
    float s = 0.f;
    for (int a = 0; a < hc; a++) s = __fadd_rn(s, __fmul_rn(comb[a * hc + j], res[(size_t)a * dim + d]));
    out[i] = bf16r(__fadd_rn(__fmul_rn(post[j], x[d]), s));
}

// Sparse decode attention: q [heads][d]; idx picks rows (-1 = none) from the window cache kv1 (idx < n1)
// or the compressed cache kv2 (row idx - n1); sink per head.
// Probabilities are rounded to bf16 before the value product, output rounded to bf16. One block per head.
// Sparse attention in two launches with the arithmetic of the one-block-per-head kernel: k_attn_scores
// computes every (head, pick) dot product by one warp (lane-strided products added by the warp tree) into
// g_attn_sc; k_attn_out takes kAttnHeads heads and 256 output dims per block, adds the exps in index order and
// accumulates each output dim over the picks in order, loading 32 picks ahead of the additions.
constexpr int kAttnMax = 64 * 1024;  // heads x picks
constexpr int kAttnHeads = 4;  // heads per k_attn_out block: each kv value loaded serves them all
__device__ float g_attn_sc[8 * kAttnMax];  // [query (blockIdx.z)][head][pick]

// The rows one query reads, in order (nullptr: none): the list idx into the window cache kv1 (idx < n1) or the
// compressed cache kv2 (row idx - n1), -1 = none.
struct AttnList {
    const int *idx;
    int n_idx, n1, d;
    const float *kv1, *kv2;
    __device__ void at(int) {}
    __device__ int count() const { return n_idx; }
    __device__ const float *row(int t) const {
        const int r = idx[t];
        return r < 0 ? nullptr : r < n1 ? kv1 + (size_t)r * d : kv2 + (size_t)(r - n1) * d;
    }
    __device__ float *scores(int z) const { return g_attn_sc + (size_t)z * kAttnMax; }
};

// Query z of the positions first, first + 1, ... (first = *pos_dev when given, else pos0), each with the list that
// stbl_attn_idx builds for it: its nwin = min(w, pos + 1) window slots in slot order, then its npick = min(ktop,
// (pos + 1) / ratio) picks (none when ratio is 0; codes as AttnList with n1 = w). The window cache still holds the rows
// from before these positions: a slot that one of them at or before pos wrote last is read from its row of kvs.
struct AttnBatch {
    const float *win, *kv2, *kvs;
    const int *picks, *pos_dev;
    int w, pos0, ktop, ratio, pstride, d;
    int first, pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        first = pos_dev ? *pos_dev : pos0;
        pos = first + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)z * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;  // the latest position <= pos in slot s
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
    __device__ float *scores(int z) const { return g_attn_sc + (size_t)z * kAttnMax; }
};

// kScoreHeads heads x 16 picks per block, one pick per warp at a time: the kv row is loaded once and
// dotted with each head's q (staged in shared memory), each dot added as the reference does.
constexpr int kScoreHeads = 8;

// Query blockIdx.z (q + z * qstride; scores at rows.scores(z)) reads the rows `rows` gives for it.
template <class R, int PB = 16>  // PB picks per block
__global__ void k_attn_scores(R rows, const float *q, size_t qstride, int d, float scale) {
    pdl_wait();
    extern __shared__ float qs[];  // [kScoreHeads][d]
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;  // several queries: the grid of the longest list
    q += blockIdx.z * qstride;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * kScoreHeads, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < kScoreHeads * d; i += blockDim.x) qs[i] = q[(size_t)h0 * d + i];
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int t = blockIdx.y * PB + threadIdx.x / 32; t < t_end; t += blockDim.x / 32) {
        const float *row = rows.row(t);
        float v[16];  // d <= 512
        if (row)
#pragma unroll
            for (int c = 0; c < 16; c++) v[c] = lane + c * 32 < d ? row[lane + c * 32] : 0.f;
        for (int hh = 0; hh < kScoreHeads; hh++) {
            float a = 0.f;
            if (row)
#pragma unroll
                for (int c = 0; c < 16; c++)
                    if (lane + c * 32 < d) a += qs[hh * d + lane + c * 32] * v[c];
            a = warp_sum(a);
            if (lane == 0) g_sc[(size_t)(h0 + hh) * n_idx + t] = row ? a * scale : -INFINITY;
        }
    }
}

// warp_sum of eight values at once: each xor step adds the pairs warp_sum adds, a lane keeping half of its values and
// handing the other half to its partner; at the end lane l holds the sum of a[l >> 2] in a[0].
__device__ __forceinline__ void warp_sum8(float (&a)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const bool hi = lane & 16;
        const float send = hi ? a[j] : a[4 + j], keep = hi ? a[4 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const bool hi = lane & 8;
        const float send = hi ? a[j] : a[2 + j], keep = hi ? a[2 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const bool hi = lane & 4;
    const float send = hi ? a[0] : a[1], keep = hi ? a[1] : a[0];
    a[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
}

// k_attn_scores for d == 512 with HB heads x PB picks per block: each lane's 16 q values of a head side by side in shared
// memory (four 16-byte reads; rows padded to kScQ floats, no bank conflicts), two picks per warp at a time and the trees
// of 8 heads by warp_sum8: every (head, pick) is the same chain of 16 products from 0 and the same tree as before.
constexpr int kScQ = 20, kScHB = 16, kScPB = 32, kScSmem = kScHB * 32 * kScQ * 4;
template <class R, int HB, int PB>
__global__ void __launch_bounds__(256) k_attn_scores_t(R rows, const float *q, size_t qstride, float scale) {
    pdl_wait();
    extern __shared__ __align__(16) float qt[];  // [HB][lane][kScQ]: q[h][lane + 32c] at c
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;
    q += blockIdx.z * qstride + (size_t)blockIdx.x * HB * 512;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * HB, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int i = threadIdx.x; i < HB * 128; i += 256) {  // (head h, lane l, quarter j): c = 4j .. 4j + 3
        const int l = i & 31, j = (i >> 5) & 3, h = i >> 7;
        const float *src = q + h * 512 + l + 128 * j;
        *(float4 *)(qt + (h * 32 + l) * kScQ + 4 * j) = make_float4(src[0], src[32], src[64], src[96]);
    }
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int t = blockIdx.y * PB + 2 * warp; t < t_end; t += 16) {
        const float *r0 = rows.row(t), *r1 = t + 1 < t_end ? rows.row(t + 1) : nullptr;
        float v0[16], v1[16];
#pragma unroll
        for (int c = 0; c < 16; c++) v0[c] = r0 ? r0[lane + 32 * c] : 0.f, v1[c] = r1 ? r1[lane + 32 * c] : 0.f;
#pragma unroll 1
        for (int hb = 0; hb < HB; hb += 8) {
            float a0[8], a1[8];
#pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const float4 *qp = (const float4 *)(qt + ((hb + hh) * 32 + lane) * kScQ);
                float x0 = 0.f, x1 = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 w = qp[j];
                    x0 += w.x * v0[4 * j], x1 += w.x * v1[4 * j];
                    x0 += w.y * v0[4 * j + 1], x1 += w.y * v1[4 * j + 1];
                    x0 += w.z * v0[4 * j + 2], x1 += w.z * v1[4 * j + 2];
                    x0 += w.w * v0[4 * j + 3], x1 += w.w * v1[4 * j + 3];
                }
                a0[hh] = x0, a1[hh] = x1;
            }
            warp_sum8(a0, lane);
            warp_sum8(a1, lane);
            if ((lane & 3) == 0) {
                const size_t h = h0 + hb + (lane >> 2);
                g_sc[h * n_idx + t] = r0 ? a0[0] * scale : -INFINITY;
                if (t + 1 < t_end) g_sc[h * n_idx + t + 1] = r1 ? a1[0] * scale : -INFINITY;
            }
        }
    }
}

__global__ void k_attn_out(float *out, const float *kv1, int n1, const float *kv2, const int *idx, int n_idx,
                           const float *sink, int d) {
    pdl_wait();
    extern __shared__ float sm[];
    float *sc = sm, *pr = sc + kAttnHeads * n_idx;  // [head][pick]: exps, bf16(exp)
    int *ids = (int *)(pr + kAttnHeads * n_idx);
    __shared__ float red[kAttnHeads][2];
    const int h0 = blockIdx.x * kAttnHeads;
    for (int t = threadIdx.x; t < n_idx; t += blockDim.x) ids[t] = idx[t];
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = g_attn_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    if (threadIdx.x < kAttnHeads) {
        const float *s = sc + threadIdx.x * n_idx;
        float mx = -1e30f;
        for (int t = 0; t < n_idx; t++) mx = fmaxf(mx, s[t]);
        red[threadIdx.x][1] = mx;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    if (threadIdx.x < kAttnHeads) {
        const float *s = sc + threadIdx.x * n_idx;
        float sum = 0.f;
        for (int t = 0; t < n_idx; t++) sum += s[t];
        red[threadIdx.x][0] = sum + expf(sink[h0 + threadIdx.x] - red[threadIdx.x][1]);
    }
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) pr[t] = bf16r(sc[t]);
    __syncthreads();
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float a[kAttnHeads] = {};
    int t = 0;
    for (; t + 32 <= n_idx; t += 32) {
        float v[32];
#pragma unroll
        for (int u = 0; u < 32; u++) {
            const int r = ids[t + u];
            v[u] = r < 0 ? 0.f : (r < n1 ? kv1[(size_t)r * d + i] : kv2[(size_t)(r - n1) * d + i]);
        }
#pragma unroll
        for (int u = 0; u < 32; u++)
            if (ids[t + u] >= 0)
#pragma unroll
                for (int hh = 0; hh < kAttnHeads; hh++) a[hh] += pr[hh * n_idx + t + u] * v[u];
    }
    for (; t < n_idx; t++) {
        const int r = ids[t];
        if (r < 0) continue;
        const float v = r < n1 ? kv1[(size_t)r * d + i] : kv2[(size_t)(r - n1) * d + i];
#pragma unroll
        for (int hh = 0; hh < kAttnHeads; hh++) a[hh] += pr[hh * n_idx + t] * v;
    }
#pragma unroll
    for (int hh = 0; hh < kAttnHeads; hh++) out[(size_t)(h0 + hh) * d + i] = bf16r(a[hh] / red[hh][0]);
}

// k_attn_out with the same arithmetic in fewer instructions per pick, and the exps added off the critical path: the picks
// with a row (idx >= 0; the others add nothing) listed once per block in order with their row pointers and the 4 heads'
// bf16(exp) side by side (one 16-byte read per pick), each head's maximum by one warp (max is exact, so any order gives the
// same value), and the exps of each head added in index order by one thread of an extra warp while the other warps
// accumulate their output dims over the listed picks in order.
constexpr int kAttnDims = 256;  // output dims per block (blockDim.x = kAttnDims + 32)

// Query blockIdx.z: out + z * ostride, rows and scores as k_attn_scores.
template <class R>
__global__ void __launch_bounds__(kAttnDims + 32) k_attn_out_list(float *out, size_t ostride, R rows, const float *sink,
                                                               int d) {
    pdl_wait();
    extern __shared__ __align__(16) float sm[];
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    out += blockIdx.z * ostride;
    const float *g_sc = rows.scores(blockIdx.z);
    float *sc = sm;                                         // [head][pick] scores, then exps
    float4 *pr = (float4 *)(sc + kAttnHeads * n_idx);       // [listed pick] bf16(exp) of the 4 heads
    const float **row = (const float **)(pr + n_idx);       // [listed pick] kv row
    int *tl = (int *)(row + n_idx);                         // [listed pick] its index t
    __shared__ float red[kAttnHeads][2];
    __shared__ int n_list;
    const int h0 = blockIdx.x * kAttnHeads, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = g_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    if (warp < kAttnHeads) {
        const float *s = sc + warp * n_idx;
        float mx = -1e30f;
        for (int t = lane; t < n_idx; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        if (lane == 0) red[warp][1] = mx;
    } else if (warp == kAttnHeads) {
        int base = 0;
        for (int t0 = 0; t0 < n_idx; t0 += 32) {
            const int t = t0 + lane;
            const float *rw = t < n_idx ? rows.row(t) : nullptr;
            const unsigned m = __ballot_sync(0xffffffffu, rw != nullptr);
            if (rw) {
                const int p = base + __popc(m & ((1u << lane) - 1));
                row[p] = rw;
                tl[p] = t;
            }
            base += __popc(m);
        }
        if (lane == 0) n_list = base;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    const int nl = n_list;
    for (int p = threadIdx.x; p < nl; p += blockDim.x) {
        const int t = tl[p];
        pr[p] = make_float4(bf16r(sc[t]), bf16r(sc[n_idx + t]), bf16r(sc[2 * n_idx + t]), bf16r(sc[3 * n_idx + t]));
    }
    __syncthreads();
    const int i = blockIdx.y * kAttnDims + threadIdx.x;
    float a[kAttnHeads] = {};
    if (threadIdx.x >= kAttnDims) {  // the extra warp: the sums of exps
        if (lane < kAttnHeads) {
            const float *s = sc + lane * n_idx;
            float sum = 0.f;
            for (int t = 0; t < n_idx; t++) sum += s[t];
            red[lane][0] = sum + expf(sink[h0 + lane] - red[lane][1]);
        }
    } else if (i < d) {
        int p = 0;
        for (; p + 32 <= nl; p += 32) {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; u++) v[u] = row[p + u][i];
#pragma unroll
            for (int u = 0; u < 32; u++) {
                const float4 q = pr[p + u];
                a[0] += q.x * v[u], a[1] += q.y * v[u], a[2] += q.z * v[u], a[3] += q.w * v[u];
            }
        }
        for (; p < nl; p++) {
            const float v = row[p][i];
            const float4 q = pr[p];
            a[0] += q.x * v, a[1] += q.y * v, a[2] += q.z * v, a[3] += q.w * v;
        }
    }
    __syncthreads();
    if (threadIdx.x < kAttnDims && i < d)
#pragma unroll
        for (int hh = 0; hh < kAttnHeads; hh++) out[(size_t)(h0 + hh) * d + i] = bf16r(a[hh] / red[hh][0]);
}

// Router scores: s = sqrt(softplus(logit)) (softplus threshold 20 as torch).
__global__ void k_sqrt_softplus(float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = s[i];
    s[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

// k_sqrt_softplus of s into h (pinned host memory the host reads after the stream's event: no copy node).
__global__ void k_rows_eq(int *eq, const float *a, const float *b, int dim) {
    const unsigned *x = (const unsigned *)a + (size_t)blockIdx.x * dim, *y = (const unsigned *)b + (size_t)blockIdx.x * dim;
    int d = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) d |= x[i] != y[i];
    d = __syncthreads_or(d);
    if (!threadIdx.x) eq[blockIdx.x] = !d;
}

struct RowsMap {
    int d[64], s[64];
};

__global__ void k_rows_copy(float *dst, const float *src, RowsMap mp, int dim) {
    const float *s = src + (size_t)mp.s[blockIdx.y] * dim;
    float *d = dst + (size_t)mp.d[blockIdx.y] * dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) d[i] = s[i];
}

__global__ void k_sqrt_softplus_to(float *h, const float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = s[i];
    h[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

// SwiGLU with the training clamps: out = bf16(silu(min(g, lim)) * clamp(u, -lim, lim) * w).
struct Weights {
    float w[kMxBatch];
};

// Segment blockIdx.y of `count` consecutive n-long segments, scaled by weights.w[blockIdx.y].
__global__ void k_swiglu(float *out, const float *g, const float *u, Weights weights, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float weight = weights.w[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    out += at, g += at, u += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}

__global__ void k_axpy(float *y, const float *x, float a, int n) {  // y += a*x (fp32)
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// out[j] = bf16(((0 + eo[j][0]) + ... + eo[j][K-1]) + shared[j]): the additions of the per-expert axpy calls.
__global__ void k_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float v = 0.f;
    for (int r = 0; r < K; r++) v += eo[((size_t)j * K + r) * dim + d];
    out[i] = bf16r(v + shared[i]);
}

// FP8 copy of a BF16 matrix in the model's FP8 layout: e4m3 values [rows][k] and an e8m0 scale per 32 x 32
// tile [rows / 32][k / 32] (scale = 2^ceil(log2(amax / 448)), as the activation quantization). One block per tile.
__global__ void k_quant_fp8_tiles(uint8_t *q, uint8_t *scale, const __nv_bfloat16 *w, int k) {
    pdl_wait();
    const int tr = blockIdx.y, tc = blockIdx.x, nt = k / 32;
    __shared__ float part[8];
    float v[4], amax = 0.f;
    for (int t = 0; t < 4; t++) {
        const int e = threadIdx.x * 4 + t, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        v[t] = __bfloat162float(w[(size_t)r * k + c]);
        amax = fmaxf(amax, fabsf(v[t]));
    }
    amax = warp_max(amax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = amax;
    __syncthreads();
    amax = 0.f;
    for (int i = 0; i < 8; i++) amax = fmaxf(amax, part[i]);
    const float s = pow2_ceil(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    if (threadIdx.x == 0) scale[(size_t)tr * nt + tc] = (uint8_t)(__float_as_uint(s) >> 23);
    for (int t = 0; t < 4; t++) {
        const int e = threadIdx.x * 4 + t, r = tr * 32 + e / 32, c = tc * 32 + e % 32;
        q[(size_t)r * k + c] = __nv_fp8_e4m3(fminf(fmaxf(v[t] / s, -448.f), 448.f)).__x;
    }
}

__global__ void k_scale_bf16(float *x, float a, int n) {  // x = bf16(x * a)
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16r(x[i] * a);
}

// Engram rows as stored: 256 E4M3 bytes then 8 E8M0 scales (one per 32); out = bf16(value * scale).
__global__ void k_engram_rows(float *out, const uint8_t *rows, int n_rows) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * 256) return;
    const uint8_t *r = rows + (size_t)(i / 256) * 264;
    const int c = i % 256;
    out[i] = bf16r(e4m3_value(r[c]) * e8m0(r[256 + c / 32]));
}

// Engram gate, one block per hc copy j: key = kv[j*dim..], value = kv[hc*dim..];
// rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps); dot = sum(h*w*key)*rstd/sqrt(dim);
// gate = sigmoid(sign(dot)*sqrt(max(|dot|,1e-6))); h = bf16(h + gate*value).
__global__ void k_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc,
                              float eps, float inv_sqrt_dim) {
    pdl_wait();
    const int j = blockIdx.x;
    float *hj = h + (size_t)j * dim;
    const float *key = kv + (size_t)j * dim, *value = kv + (size_t)hc * dim;
    __shared__ float part[3][8];
    float hh = 0.f, kk = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float w = qw[(size_t)j * dim + i] * kw[(size_t)j * dim + i];
        hh += hj[i] * hj[i];
        kk += key[i] * key[i];
        dot += hj[i] * w * key[i];
    }
    hh = warp_sum(hh); kk = warp_sum(kk); dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) { part[0][threadIdx.x / 32] = hh; part[1][threadIdx.x / 32] = kk; part[2][threadIdx.x / 32] = dot; }
    __syncthreads();
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) { a += part[0][w]; b += part[1][w]; c += part[2][w]; }
        const float rstd = rsqrtf(a / dim + eps) * rsqrtf(b / dim + eps);
        const float d = c * rstd * inv_sqrt_dim;
        gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) hj[i] = bf16r(hj[i] + gate * value[i]);
}

// Indexer scores: score[t] = bf16(sum_h bf16(relu(bf16(q_h . k_t)) * w_h)), one warp per position t.
__global__ void k_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d) {
    pdl_wait();
    const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= n) return;
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        float a = 0.f;
        for (int i = lane; i < d; i += 32) a += q[(size_t)h * d + i] * k[(size_t)t * d + i];
        a = bf16r(warp_sum(a));
        acc += bf16r(fmaxf(a, 0.f) * w[h]);
    }
    if (lane == 0) score[t] = bf16r(acc);
}

// Compressor pooling over a completed group: out[c] = bf16(sum_r kv[r][c] * softmax_r(score[.][c])).
__global__ void k_compress_pool(float *out, const float *kv, const float *score, int ratio, int width) {
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float mx = -INFINITY;
    for (int r = 0; r < ratio; r++) mx = fmaxf(mx, score[(size_t)r * width + c]);
    float sum = 0.f, acc = 0.f;
    for (int r = 0; r < ratio; r++) sum += expf(score[(size_t)r * width + c] - mx);
    for (int r = 0; r < ratio; r++) acc += kv[(size_t)r * width + c] * (expf(score[(size_t)r * width + c] - mx) / sum);
    out[c] = bf16r(acc);
}

// bf16(mean of the hc copies), the official h.mean(dim=2) of the bf16 residual stream.
__global__ void k_hc_mean(float *out, const float *h, int hc, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float s = 0.f;
    for (int j = 0; j < hc; j++) s += h[(size_t)j * dim + i];
    out[i] = bf16r(s / hc);
}

__global__ void k_embed(float *h, const __nv_bfloat16 *table, int token, int dim, int hc) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float v = __bfloat162float(table[(size_t)token * dim + i]);
    for (int j = 0; j < hc; j++) h[(size_t)j * dim + i] = v;
}

// Token from device memory (one copy of the row).
__global__ void k_embed_dev(float *h, const __nv_bfloat16 *table, const int *token, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) h[i] = __bfloat162float(table[(size_t)*token * dim + i]);
}

// argmax over row + bias, the lowest index among equal maxima: each block reduces a strided share into
// (pv, pi)[block], then k_argmax_final reduces the blocks into *out.
__device__ inline void amax_merge(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
}

__global__ void k_argmax_add(const float *row, const float *bias, int n, float *pv, int *pi) {
    pdl_wait();
    __shared__ float sv[256];
    __shared__ int si[256];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) amax_merge(v, idx, row[e] + bias[e], e);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) pv[blockIdx.x] = sv[0], pi[blockIdx.x] = si[0];
}

__global__ void k_argmax_final(const float *pv, const int *pi, int nb, int *out) {
    pdl_wait();
    __shared__ float sv[256];
    __shared__ int si[256];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) amax_merge(v, idx, pv[b], pi[b]);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0];
}

// As k_argmax_add / k_argmax_final, also keeping the second-largest value (the largest over the other entries, so
// equal to the top one when tied): pv2[block] and vals[0..1] = top, second.
__device__ inline void amax2_merge(float &v, int &i, float &v2, float b, int bi, float b2) {
    if (b > v || (b == v && bi < i)) v2 = fmaxf(v, b2), v = b, i = bi;
    else v2 = fmaxf(v2, b);
}

__global__ void k_argmax2_add(const float *row, const float *bias, int n, float *pv, int *pi, float *pv2) {
    pdl_wait();
    __shared__ float sv[256], s2[256];
    __shared__ int si[256];
    float v = -INFINITY, v2 = -INFINITY;
    int idx = 0x7fffffff;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x)
        amax2_merge(v, idx, v2, row[e] + bias[e], e, -INFINITY);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx, s2[threadIdx.x] = v2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            amax2_merge(sv[threadIdx.x], si[threadIdx.x], s2[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o], s2[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) pv[blockIdx.x] = sv[0], pi[blockIdx.x] = si[0], pv2[blockIdx.x] = s2[0];
}

__global__ void k_argmax2_final(const float *pv, const int *pi, const float *pv2, int nb, int *out, float *vals) {
    pdl_wait();
    __shared__ float sv[256], s2[256];
    __shared__ int si[256];
    float v = -INFINITY, v2 = -INFINITY;
    int idx = 0x7fffffff;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) amax2_merge(v, idx, v2, pv[b], pi[b], pv2[b]);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx, s2[threadIdx.x] = v2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            amax2_merge(sv[threadIdx.x], si[threadIdx.x], s2[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o], s2[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0], vals[0] = sv[0], vals[1] = s2[0];
}

// Unsigned key in the order of the float (-0 and +0 equal).
__device__ inline unsigned fkey(float f) {
    const unsigned u = f == 0.f ? 0u : __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// picks[0..min(n, k)) = offset + the indices of the k largest s (the lowest index first among equal scores), in
// ascending order. One block of 1024 threads: a 4-pass radix select finds the k-th largest key, then one ordered
// pass places each kept index after the larger keys and the earlier equal keys before it.
__global__ void k_index_topk(int *picks, const float *s, int n, int k, int offset) {
    pdl_wait();
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ int hist[256], wg[32], we[32];
    __shared__ unsigned prefix;  // key bits fixed so far
    __shared__ int need;         // picks still wanted among the keys with that prefix
    if (threadIdx.x == 0) prefix = 0, need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned key = fkey(s[i]);
            if ((key & hi) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            while (hist[b] < need) need -= hist[b--];
            prefix |= (unsigned)b << shift;
        }
        __syncthreads();
    }
    const unsigned T = prefix;
    const int quota = need, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    int base_g = 0, base_e = 0;  // larger / equal keys before this chunk (every thread keeps the same count)
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int i = c0 + threadIdx.x;
        const unsigned key = i < n ? fkey(s[i]) : 0u;
        const bool gt = i < n && key > T, eq = i < n && key == T;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = offset + i;
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

__global__ void k_attn_idx(int *aidx, int nwin, const int *picks, int npick) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nwin) aidx[i] = i;
    else if (i < nwin + npick) aidx[i] = picks[i - nwin];
}

// Row blockIdx.y of kvs into window slot (first + y) % w (first as AttnBatch), the slot's old row to undo first.
__global__ void k_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int d) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    const int s = ((pos_dev ? *pos_dev : pos0) + blockIdx.y) % w;
    float *dst = win + (size_t)s * d + i;
    if (undo) undo[(size_t)blockIdx.y * d + i] = *dst;
    *dst = kvs[(size_t)blockIdx.y * d + i];
}

#include "prefill_kernels.cuh"

}  // namespace

// ---- host wrappers --------------------------------------------------------------------------------

#define GRID(n, b) (((n) + (b) - 1) / (b))

// STBL_PDL=1 launches every kernel of this file with programmatic stream serialization (Programmatic Dependent Launch):
// it may start while the kernel before it on the stream is still running and waits for it in pdl_wait(); in a CUDA
// graph captured from such launches the kernel-to-kernel edges are programmatic. Default on; STBL_PDL=0: plain launches.
static bool pdl_on() {
    static const bool v = [] {
        const char *e = getenv("STBL_PDL");
        return !e || !e[0] || atoi(e) != 0;
    }();
    return v;
}
template <typename... E, typename... A>
static void launch(void (*k)(E...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A &&...a) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = smem, cfg.stream = st;
    cfg.attrs = at, cfg.numAttrs = pdl_on() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, static_cast<A &&>(a)...);
}

// STBL_KOLD=1: the earlier kernels where a faster one with the same arithmetic replaced them (A/B runs); STBL_KOLD=2:
// only those of the latest round (k_gemv_mxfp4_cv, k_gemv_fp8_cv), which kernels_old(2) asks for.
static bool kernels_old(int round = 1) {
    static const int v = [] {
        const char *e = getenv("STBL_KOLD");
        return e ? atoi(e) : 0;
    }();
    return v >= 1 && v <= round;
}

// k_gemv_wv for n columns (4 rows per warp; 64-thread blocks for small matrices, so that every SM gets rows).
static bool wv_ok(const void *w, const void *s, const float *x, size_t xs, int rows, int k, int n) {
    return !kernels_old() && !(((uintptr_t)w | (uintptr_t)s | (uintptr_t)x) & 15) && k % (32 * kWvT) == 0 && rows % 4 == 0 &&
           xs % 4 == 0 && n >= 1 && n <= kCols;
}
template <typename W>
static void gemv_wv(float *y, const W *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int round_out,
                    int group_rows, int n, cudaStream_t st) {
    const int threads = rows >= 4096 ? 256 : 64, smem = wv_smem<W>(threads);
    switch (n) {
#define WV(c) case c: launch(k_gemv_wv<c, W>, GRID(rows, threads / 8), threads, smem, st, y, w, s, x, xs, rows, k, round_out, group_rows); break;
        WV(1) WV(2) WV(3) WV(4) WV(5) WV(6) WV(7) WV(8)
#undef WV
    }
}

// STBL_MX_FMA (default 1; 0: off): k_gemv_mxfp4_cv<..., F = true> (the same outputs for inputs of at most 22 significant bits).
static bool mx_fma() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_FMA");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}

// STBL_MX_SSM (default 1; 0: off): k_gemv_mxfp4_cv<..., SM = true> where it applies (the same outputs).
static bool mx_ssm() {
    static const bool v = [] {
        const char *e = getenv("STBL_MX_SSM");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}
constexpr int kSsmMax = 16384;  // SM: the largest scale tile (8 G R x k / 32 bytes) taken

// k_gemv_mxfp4_cv with G groups of R rows per warp (dynamic shared memory: the widest matrix's input chunks; SM: the
// block's scales before them).
template <int G, int R, bool S = false, bool A8 = false, bool F = false, bool SM = false>
static void mx_cv_f(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    static bool attr = false;
    const int extra = SM ? (8 * G * R * (k / 32) + 15) / 16 * 16 : 0;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             kCols * 32 / G * 36 * (int)sizeof(float) + (SM ? kSsmMax : 0));
        attr = true;
    }
    launch(k_gemv_mxfp4_cv<G, R, S, A8, F, SM>, dim3(GRID(rows, 8 * G * R), n), 256, widest * 32 / G * 36 * (int)sizeof(float) + extra, st, b,
           rows, k);
}
template <int G, int R, bool S = false, bool A8 = false>
static void mx_cv(const MxCols &b, int n, int rows, int k, int widest, cudaStream_t st) {
    if constexpr (S && !A8) {
        const int tile = 8 * G * R * (k / 32);
        bool ok = mx_ssm() && rows % (8 * G * R) == 0 && tile % 16 == 0 && tile <= kSsmMax;
        for (int j = 0; ok && j < n; j++) ok = !((uintptr_t)b.s[j] & 15);
        if (ok) {
            if (mx_fma()) return mx_cv_f<G, R, S, A8, true, true>(b, n, rows, k, widest, st);
            return mx_cv_f<G, R, S, A8, false, true>(b, n, rows, k, widest, st);
        }
    }
    if (mx_fma()) return mx_cv_f<G, R, S, A8, true>(b, n, rows, k, widest, st);
    mx_cv_f<G, R, S, A8, false>(b, n, rows, k, widest, st);
}

// ---- certified output-head screening (model.cu, STBL_HEAD_SCREEN) -----------------------------------------------------
// Row r's computed value y_r (k_gemv_bf16's fp32 arithmetic on the BF16 row w) and its FP8 copy's computed score z_r
// (k_gemv_wv on q, the same fp32 input x) differ by at most cb[r] |x|: |w.x - q.x| <= |w - q| |x| (Cauchy-Schwarz), and
// each computed dot product is within gamma sum |w_i x_i| <= gamma |w| |x| of the exact one (every product goes through
// at most k / 32 FMAs and 5 additions: gamma = n u / (1 - n u), n = k / 32 + 5). All in double, rounded up.
__global__ void k_head_bound(float *cb, const __nv_bfloat16 *w, const uint8_t *q, const uint8_t *scale, int rows, int k) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    double d2 = 0, w2 = 0, q2 = 0;
    for (int i = lane; i < k; i += 32) {
        const double a = __bfloat162float(w[(size_t)r * k + i]);
        const double b = e4m3_value(q[(size_t)r * k + i]) * e8m0(scale[(size_t)(r / 32) * (k / 32) + i / 32]);
        d2 += (a - b) * (a - b), w2 += a * a, q2 += b * b;
    }
    for (int o = 16; o > 0; o >>= 1) {
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        w2 += __shfl_xor_sync(0xffffffffu, w2, o);
        q2 += __shfl_xor_sync(0xffffffffu, q2, o);
    }
    if (lane == 0) {
        const double n = k / 32 + 5, u = 1.0 / (1 << 24), gamma = n * u / (1 - n * u);
        cb[r] = __double2float_ru((sqrt(d2) + gamma * (sqrt(w2) + sqrt(q2))) * (1 + 1e-9));
    }
}

// out[j] >= |x_j|, the 2-norm of row j (k values). One block of 256 per row.
__global__ void k_norm_ru(float *out, const float *x, int k) {
    pdl_wait();
    const float *xr = x + (size_t)blockIdx.x * k;
    __shared__ double part[8];
    double s = 0;
    for (int i = threadIdx.x; i < k; i += blockDim.x) s += (double)xr[i] * xr[i];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0;
        for (int i = 0; i < 8; i++) t += part[i];
        out[blockIdx.x] = __double2float_ru(sqrt(t) * (1 + 1e-9));
    }
}

constexpr float kScreenTiny = 1e-37f;  // covers the underflow of the dot products' roundings

// Position blockIdx.y: per block the largest lower bound z - cb |x| (rounded down) of its rows.
__global__ void k_screen_lo(float *part, const float *z, const float *cb, const float *xn, int rows) {
    pdl_wait();
    const int j = blockIdx.y;
    const float X = xn[j], *zr = z + (size_t)j * rows;
    float a = -INFINITY;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        a = fmaxf(a, __fadd_rd(__fmaf_rd(-cb[r], X, zr[r]), -kScreenTiny));
    a = warp_max(a);
    __shared__ float sa[8];
    if ((threadIdx.x & 31) == 0) sa[threadIdx.x / 32] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; i++) a = fmaxf(a, sa[i]);
        part[(size_t)j * gridDim.x + blockIdx.x] = a;
    }
}

// The candidates of position blockIdx.y: rows whose upper bound z + cb |x| (rounded up) reaches the largest lower bound L.
// One row is worth at least L, so every other row is below the top value. cand[j][< cap], count[j].
__global__ void k_screen_select(int *cand, int *count, const float *part, int nparts, const float *z, const float *cb,
                                const float *xn, int rows, int cap) {
    pdl_wait();
    const int j = blockIdx.y;
    __shared__ float L;
    if (threadIdx.x == 0) {
        float a = -INFINITY;
        for (int p = 0; p < nparts; p++) a = fmaxf(a, part[(size_t)j * nparts + p]);
        L = a;
    }
    __syncthreads();
    const float X = xn[j], t = L, *zr = z + (size_t)j * rows;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        if (__fadd_ru(__fmaf_ru(cb[r], X, zr[r]), kScreenTiny) >= t) {
            const int i = atomicAdd(count + j, 1);
            if (i < cap) cand[(size_t)j * cap + i] = r;
        }
}

// The candidate rows' values in k_gemv_bf16's arithmetic (bit for bit its value, which the multi-column kernels give too):
// one warp per row, position blockIdx.y; nothing for a position with more than cap candidates.
__global__ void k_screen_rows(float *val, const __nv_bfloat16 *w, const float *x, int k, const int *cand, const int *count,
                              int cap) {
    pdl_wait();
    const int j = blockIdx.y, lane = threadIdx.x & 31, cnt = count[j] > cap ? 0 : count[j];
    const float *xr = x + (size_t)j * k;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < cnt; i += gridDim.x * blockDim.x / 32) {
        const __nv_bfloat16 *wr = w + (size_t)cand[(size_t)j * cap + i] * k;
        float acc = 0.f;
#pragma unroll 8
        for (int e = lane; e < k; e += 32) acc += xr[e] * __bfloat162float(wr[e]);
        acc = warp_sum(acc);
        if (lane == 0) val[(size_t)j * cap + i] = acc;
    }
}

// Block j: out[j] = {greatest candidate value's row (the lowest on ties), candidate count, that value (bits), 0}.
__global__ void k_screen_reduce(int *out, const float *val, const int *cand, const int *count, int cap) {
    pdl_wait();
    const int j = blockIdx.x, cnt = count[j] > cap ? 0 : count[j];
    float v1 = -INFINITY;
    int i1 = 0x7fffffff;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) amax_merge(v1, i1, val[(size_t)j * cap + i], cand[(size_t)j * cap + i]);
    __shared__ float s1[256];
    __shared__ int si[256];
    s1[threadIdx.x] = v1, si[threadIdx.x] = i1;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(s1[threadIdx.x], si[threadIdx.x], s1[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[j * 4] = si[0], out[j * 4 + 1] = count[j], out[j * 4 + 2] = __float_as_int(s1[0]), out[j * 4 + 3] = 0;
}

// ---- MXFP6 copy of the output head for the certified screening (model.cu, STBL_HEAD_MX6) ----------------------------
// E2M3 codes (sign, 2 exponent bits with bias 1, 3 mantissa bits: magnitudes 0 .. 7.5) with an E8M0 scale per 32 values of
// a row, quantized from the BF16 rows (scale 2^ceil(log2(amax / 7.5)), at most 2^114; values rounded to nearest even).
// Three planes: lo [rows][k / 2] bytes, each code's low 4 bits (e0 m2 m1 m0); hi [rows][k / 4], its sign and e1; the scales
// [rows][k / 32]. In 32-bit word w of a lo row (values 8w .. 8w + 7), value 8w + 2p + h (p < 4, h < 2) sits at bits
// 4p + 16h .. + 3; in word v of a hi row (values 16v .. 16v + 15), value 16v + 2p + h (p < 8) has e1 at bit
// p % 4 + 8 (p / 4) + 16h and its sign 4 bits above. So a pair of values becomes an f16x2 by two shifts and a mask: as f16
// bits, sign << 15 | e1 e0 m2 m1 m0 << 7 is the E2M3 value times 2^-14 (subnormals included), exact in f32, and
// the scale byte s + 14 as an f32 exponent gives the value times its scale, exact.
__device__ __forceinline__ float2 mx6_pair(uint32_t lo, int pl, uint32_t hi, int ph, float s) {  // pl < 4, ph < 8
    const int sl = 7 - 4 * pl, sh = 11 - (ph & 3) - 8 * (ph >> 2);
    const uint32_t b = ((sl >= 0 ? lo << sl : lo >> -sl) & 0x07800780u) | ((hi << sh) & 0x88008800u);
    __half2 h;
    memcpy(&h, &b, 4);
    const float2 f = __half22float2(h);
    return make_float2(f.x * s, f.y * s);
}
__device__ __forceinline__ float mx6_scale(uint8_t s) { return __uint_as_float((uint32_t)(s + 14) << 23); }

// Value i of row r (the GEMV's weight, exactly).
__device__ __forceinline__ float mx6_value(const uint8_t *q6, int rows, int k, int r, int i) {
    const size_t rk = (size_t)rows * k;
    const uint32_t L = ((const uint32_t *)(q6 + (size_t)r * (k / 2)))[i / 8];
    const uint32_t H = ((const uint32_t *)(q6 + rk / 2 + (size_t)r * (k / 4)))[i / 16];
    const float2 f = mx6_pair(L, (i % 8) / 2, H, (i % 16) / 2, mx6_scale(q6[rk / 2 + rk / 4 + (size_t)r * (k / 32) + i / 32]));
    return (i & 1) ? f.y : f.x;
}

// One warp per 32-value block of the BF16 rows w.
__global__ void k_quant_mx6(uint8_t *q6, const __nv_bfloat16 *w, int rows, int k) {
    pdl_wait();
    const size_t b = (size_t)blockIdx.x * 8 + threadIdx.x / 32, rk = (size_t)rows * k;
    const int lane = threadIdx.x & 31;
    if (b >= rk / 32) return;
    const float v = __bfloat162float(w[b * 32 + lane]);
    const float a = fmaxf(warp_max(fabsf(v)), 7.5f * __uint_as_float(1u << 23));
    const float sc = fminf(pow2_ceil(a / 7.5f), __uint_as_float((114u + 127u) << 23));
    const float t = fminf(fmaxf(v / sc, -7.5f), 7.5f), m = fabsf(t);
    const float step = m < 2.f ? .125f : (m < 4.f ? .25f : .5f);
    const float f = rintf(m / step) * step;
    const uint32_t code = ((uint32_t)__half_as_ushort(__float2half_rn(f * 0x1p-14f)) >> 7) & 31u, sg = t < 0.f && f != 0.f;
    const int v8 = lane % 8, v16 = lane % 16, p = v16 / 2, h = lane & 1;
    uint32_t L = (code & 15u) << (4 * (v8 / 2) + 16 * h);
    const int hp = (p & 3) + 8 * (p >> 2) + 16 * h;
    uint32_t H = (code >> 4) << hp | sg << (hp + 4);
    for (int o = 1; o < 8; o <<= 1) L |= __shfl_xor_sync(0xffffffffu, L, o);
    for (int o = 1; o < 16; o <<= 1) H |= __shfl_xor_sync(0xffffffffu, H, o);
    if (v8 == 0) ((uint32_t *)q6)[b * 4 + lane / 8] = L;
    if (v16 == 0) ((uint32_t *)(q6 + rk / 2))[b * 2 + lane / 16] = H;
    if (lane == 0) q6[rk / 2 + rk / 4 + b] = (uint8_t)(__float_as_uint(sc) >> 23);
}

// cb[r] as k_head_bound's for the MXFP6 copy: k_gemv_mx6 also takes each product through at most k / 32 FMAs and 5
// additions (one accumulator per lane, row and column, then the warp's butterfly).
__global__ void k_head_bound_mx6(float *cb, const __nv_bfloat16 *w, const uint8_t *q6, int rows, int k) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    double d2 = 0, w2 = 0, q2 = 0;
    for (int i = lane; i < k; i += 32) {
        const double a = __bfloat162float(w[(size_t)r * k + i]), b = mx6_value(q6, rows, k, r, i);
        d2 += (a - b) * (a - b), w2 += a * a, q2 += b * b;
    }
    for (int o = 16; o > 0; o >>= 1) {
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        w2 += __shfl_xor_sync(0xffffffffu, w2, o);
        q2 += __shfl_xor_sync(0xffffffffu, q2, o);
    }
    if (lane == 0) {
        const double n = k / 32 + 5, u = 1.0 / (1 << 24), gamma = n * u / (1 - n * u);
        cb[r] = __double2float_ru((sqrt(d2) + gamma * (sqrt(w2) + sqrt(q2))) * (1 + 1e-9));
    }
}

// y [NC][rows] = the MXFP6 rows times x [NC][k] (stride xs). A warp takes R rows; lane l takes values 512 t + 16 l .. + 15
// of each (8 lo bytes, 4 hi bytes, a scale byte: 16-byte coalesced lines; the next stage loaded ahead) and one float4 of x
// per column and 4 values, shared by the R rows. Needs k % 512 == 0, 16-byte aligned x and xs % 4 == 0.
template <int NC, int R>
__global__ void __launch_bounds__(256, 2) k_gemv_mx6(float *y, const uint8_t *q6, const float *x, size_t xs, int rows, int k) {
    const int lane = threadIdx.x & 31, rb = (blockIdx.x * 8 + threadIdx.x / 32) * R, T = k / 512;
    const size_t rk = (size_t)rows * k;
    const uint2 *lo[R];
    const uint32_t *hi[R];
    const uint8_t *sc[R];
#pragma unroll
    for (int r = 0; r < R; r++) {  // rows past the end repeat the last one
        const size_t rr = (size_t)min(rb + r, rows - 1);
        lo[r] = (const uint2 *)(q6 + rr * (k / 2)) + lane;
        hi[r] = (const uint32_t *)(q6 + rk / 2 + rr * (k / 4)) + lane;
        sc[r] = q6 + rk / 2 + rk / 4 + rr * (k / 32) + lane / 2;
    }
    uint2 nl[R];
    uint32_t nh[R];
    uint8_t ns[R];
    auto load = [&](int t) {
#pragma unroll
        for (int r = 0; r < R; r++) nl[r] = __ldcs(lo[r] + 32 * t), nh[r] = __ldcs(hi[r] + 32 * t), ns[r] = __ldcs(sc[r] + 16 * t);
    };
    float acc[R][NC] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    const float *xl = x + 16 * lane;
    for (int t = 0; t < T; t++) {
        uint32_t cl[R][2], ch[R];
        float cs[R];
#pragma unroll
        for (int r = 0; r < R; r++) cl[r][0] = nl[r].x, cl[r][1] = nl[r].y, ch[r] = nh[r], cs[r] = mx6_scale(ns[r]);
        if (t + 1 < T) load(t + 1);
#pragma unroll
        for (int q = 0; q < 4; q++) {  // values 4q .. 4q + 3: pairs 2q, 2q + 1
            float wv[R][4];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const float2 a = mx6_pair(cl[r][q / 2], (2 * q) & 3, ch[r], 2 * q, cs[r]);
                const float2 b = mx6_pair(cl[r][q / 2], (2 * q + 1) & 3, ch[r], 2 * q + 1, cs[r]);
                wv[r][0] = a.x, wv[r][1] = a.y, wv[r][2] = b.x, wv[r][3] = b.y;
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float4 xv = *(const float4 *)(xl + c * xs + 512 * t + 4 * q);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    acc[r][c] = fmaf(xv.x, wv[r][0], acc[r][c]);
                    acc[r][c] = fmaf(xv.y, wv[r][1], acc[r][c]);
                    acc[r][c] = fmaf(xv.z, wv[r][2], acc[r][c]);
                    acc[r][c] = fmaf(xv.w, wv[r][3], acc[r][c]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == 0 && rb + r < rows) y[(size_t)c * rows + rb + r] = a;
        }
}

template <int R>
static void gemv_mx6(float *y, const uint8_t *q6, const float *x, size_t xs, int rows, int k, int n, cudaStream_t st) {
    switch (n) {
#define MX6(c) case c: launch(k_gemv_mx6<c, R>, GRID(rows, 8 * R), 256, 0, st, y, q6, x, xs, rows, k); break;
        MX6(1) MX6(2) MX6(3) MX6(4) MX6(5) MX6(6) MX6(7) MX6(8)
#undef MX6
    }
}

// ---- the drafts' output head screened by an MXFP4 copy of the FP8 copy (model.cu, STBL_DS_SCREEN) ----------------
// The draft's score of row r is S_r = L_r + B_r: L_r the FP8 copy's computed value (k_gemv_fp8_n / _cv arithmetic on the
// FP8-quantized input xq), B_r the markov bias; A_r is the MXFP4 copy's value (k_gemv_mxfp4_cv). cb[r] |xq| bounds
// |L_r - A_r| (Cauchy-Schwarz on |q8 - q4| plus the fp32 roundings), but that bound takes in most rows, so the window is
// c cb[r] |xq| (c < 1, not a proof): the rows whose A + B + c cb |xq| reaches the second-largest A + B - c cb |xq| are the
// candidates, computed exactly as the full head. The drafts only steer the verification; STBL_DS_SCREEN=2 counts the
// drafts where the full head disagrees (sim/head_screen4.py --window: c = 0.05 already kept every top two).

// The FP8 copy (q, its 32 x 32 tile scales) as MXFP4 in the checkpoint layout: codes [rows][k / 2] (byte i of a block:
// value 2i in the low nibble, 2i + 1 in the high one), E8M0 scales [rows][k / 32]. One warp per 32-value block.
__global__ void k_quant_mx4(uint8_t *codes, uint8_t *s4, const uint8_t *q, const uint8_t *scale, int rows, int k) {
    pdl_wait();
    const size_t b = (size_t)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31, nblk = k / 32;
    if (b >= (size_t)rows * nblk) return;
    const int r = (int)(b / nblk), kb = (int)(b % nblk);
    const float v = e4m3_value(q[b * 32 + lane]) * e8m0(scale[(size_t)(r / 32) * nblk + kb]);
    const float a = fmaxf(warp_max(fabsf(v)), 6.f * exp2f(-126.f));
    const float sc = pow2_ceil(a * (1.0f / 6.0f));
    const float f = fp4_round(fminf(fmaxf(v / sc, -6.f), 6.f)), m = fabsf(f);
    uint32_t c = m <= 2.f ? (uint32_t)(m * 2.f) : (m <= 4.f ? (uint32_t)m + 2u : 7u);
    if (f < 0.f) c |= 8u;
    const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
    if (!(lane & 1)) codes[b * 16 + lane / 2] = (uint8_t)(c | hi << 4);
    if (lane == 0) s4[b] = (uint8_t)(__float_as_uint(sc) >> 23);
}

// cb[r] >= |q8_r - q4_r| + gamma (|q8_r| + |q4_r|) (n = k / 32 + 8 roundings), in double, rounded up. One warp per row.
__global__ void k_ds_bound(float *cb, const uint8_t *q, const uint8_t *scale, const uint8_t *codes, const uint8_t *s4,
                           int rows, int k) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, nblk = k / 32;
    if (r >= rows) return;
    double d2 = 0, a2 = 0, b2 = 0;
    for (int i = lane; i < k; i += 32) {
        const double a = e4m3_value(q[(size_t)r * k + i]) * e8m0(scale[(size_t)(r / 32) * nblk + i / 32]);
        const uint8_t cc = codes[((size_t)r * k + i) / 2];
        const double b = kFp4[(i & 1) ? cc >> 4 : cc & 15] * (double)e8m0(s4[(size_t)r * nblk + i / 32]);
        d2 += (a - b) * (a - b), a2 += a * a, b2 += b * b;
    }
    for (int o = 16; o > 0; o >>= 1) {
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        b2 += __shfl_xor_sync(0xffffffffu, b2, o);
    }
    if (lane == 0) {
        const double n = k / 32 + 8, u = 1.0 / (1 << 24), gamma = n * u / (1 - n * u);
        cb[r] = __double2float_ru((sqrt(d2) + gamma * (sqrt(a2) + sqrt(b2))) * (1 + 1e-9));
    }
}

__device__ __forceinline__ float ds_err(float cb, float X) { return cb * X; }  // X = c |xq|

__device__ __forceinline__ void top2_merge(float &v1, float &v2, float w1, float w2) {
    const float lo = fminf(v1, w1);
    v1 = fmaxf(v1, w1), v2 = fmaxf(lo, fmaxf(v2, w2));
}

// Per block the two largest window bottoms A + B - err of its rows: part[2 block], part[2 block + 1].
__global__ void k_ds_lo(float *part, const float *a, const float *bias, const float *cb, const float *xn, float c, int rows) {
    pdl_wait();
    const float X = c * *xn;
    float v1 = -INFINITY, v2 = -INFINITY;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        top2_merge(v1, v2, a[r] + bias[r] - ds_err(cb[r], X), -INFINITY);
    for (int o = 16; o > 0; o >>= 1) top2_merge(v1, v2, __shfl_xor_sync(0xffffffffu, v1, o), __shfl_xor_sync(0xffffffffu, v2, o));
    __shared__ float s1[8], s2[8];
    if ((threadIdx.x & 31) == 0) s1[threadIdx.x / 32] = v1, s2[threadIdx.x / 32] = v2;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; i++) top2_merge(v1, v2, s1[i], s2[i]);
        part[2 * blockIdx.x] = v1, part[2 * blockIdx.x + 1] = v2;
    }
}

// The candidates: rows whose window top A + B + err reaches the second-largest bottom. cand[< cap], *count.
__global__ void k_ds_select(int *cand, int *count, const float *part, int nparts, const float *a, const float *bias,
                            const float *cb, const float *xn, float c, int rows, int cap) {
    pdl_wait();
    __shared__ float T;
    if (threadIdx.x == 0) {
        float v1 = -INFINITY, v2 = -INFINITY;
        for (int p = 0; p < nparts; p++) top2_merge(v1, v2, part[2 * p], part[2 * p + 1]);
        T = v2;
    }
    __syncthreads();
    const float X = c * *xn, t = T;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        if (a[r] + bias[r] + ds_err(cb[r], X) >= t) {
            const int i = atomicAdd(count, 1);
            if (i < cap) cand[i] = r;
        }
}

// The candidates' S = L + B, L in k_gemv_fp8_n's arithmetic (products, the 32-value tree, times the tile scale, block sums
// added in block order), bit for bit the full head's value. One warp per candidate.
__global__ void k_ds_rows(float *val, const uint8_t *w, const uint8_t *scale, const float *x, const float *bias, int k,
                          const int *cand, const int *count, int cap) {
    pdl_wait();
    const int lane = threadIdx.x & 31, cnt = min(*count, cap), nblk = k / 32;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < cnt; i += gridDim.x * blockDim.x / 32) {
        const int r = cand[i];
        const uint8_t *wr = w + (size_t)r * k, *sr = scale + (size_t)(r / 32) * nblk;
        float acc = 0.f;
        for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
            const int nb = min(32, nblk - kb0);
            float bs = 0.f;
            if (lane < nb) {
                const int kb = kb0 + lane;
                const float *xb = x + (size_t)kb * 32;
                float p[32];
#pragma unroll
                for (int e = 0; e < 32; e++) p[e] = __fmul_rn(xb[e], e4m3_value(wr[(size_t)kb * 32 + e]));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int e = 0; e < o; e++) p[e] = __fadd_rn(p[e], p[e + o]);
                bs = p[0] * e8m0(sr[kb]);
            }
            for (int b = 0; b < nb; b++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, bs, b));
        }
        if (lane == 0) val[i] = acc + bias[r];
    }
}

// k_argmax2_final over the candidates: *out = the top row (the lowest on ties), vals = {top, the largest of the others}.
__global__ void k_ds_reduce(int *out, float *vals, const float *val, const int *cand, const int *count, int cap) {
    pdl_wait();
    const int cnt = min(*count, cap);
    float v = -INFINITY, v2 = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) amax2_merge(v, idx, v2, val[i], cand[i], -INFINITY);
    __shared__ float sv[256], s2[256];
    __shared__ int si[256];
    sv[threadIdx.x] = v, si[threadIdx.x] = idx, s2[threadIdx.x] = v2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            amax2_merge(sv[threadIdx.x], si[threadIdx.x], s2[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o], s2[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0] == 0x7fffffff ? 0 : si[0], vals[0] = sv[0], vals[1] = s2[0];
}


// STBL_HEAD_MX6=2: the same for the drafts' head read from the MXFP6 copy q6 (stbl_quant_mx6) in place of the FP8 copy:
// its MXFP4 copy quantized from the MXFP6 values, the bound of their difference, and the window rows in k_gemv_mx6's
// arithmetic (lane l: values 512 t + 16 l .. + 15 by FMA in order, then the warp's butterfly), bit for bit the full head's.
__global__ void k_quant_mx4_6(uint8_t *codes, uint8_t *s4, const uint8_t *q6, int rows, int k) {
    pdl_wait();
    const size_t b = (size_t)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31, nblk = k / 32;
    if (b >= (size_t)rows * nblk) return;
    const int r = (int)(b / nblk), kb = (int)(b % nblk);
    const float v = mx6_value(q6, rows, k, r, kb * 32 + lane);
    const float a = fmaxf(warp_max(fabsf(v)), 6.f * exp2f(-126.f));
    const float sc = pow2_ceil(a * (1.0f / 6.0f));
    const float f = fp4_round(fminf(fmaxf(v / sc, -6.f), 6.f)), m = fabsf(f);
    uint32_t c = m <= 2.f ? (uint32_t)(m * 2.f) : (m <= 4.f ? (uint32_t)m + 2u : 7u);
    if (f < 0.f) c |= 8u;
    const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
    if (!(lane & 1)) codes[b * 16 + lane / 2] = (uint8_t)(c | hi << 4);
    if (lane == 0) s4[b] = (uint8_t)(__float_as_uint(sc) >> 23);
}

__global__ void k_ds_bound_6(float *cb, const uint8_t *q6, const uint8_t *codes, const uint8_t *s4, int rows, int k) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31, nblk = k / 32;
    if (r >= rows) return;
    double d2 = 0, a2 = 0, b2 = 0;
    for (int i = lane; i < k; i += 32) {
        const double a = mx6_value(q6, rows, k, r, i);
        const uint8_t cc = codes[((size_t)r * k + i) / 2];
        const double b = kFp4[(i & 1) ? cc >> 4 : cc & 15] * (double)e8m0(s4[(size_t)r * nblk + i / 32]);
        d2 += (a - b) * (a - b), a2 += a * a, b2 += b * b;
    }
    for (int o = 16; o > 0; o >>= 1) {
        d2 += __shfl_xor_sync(0xffffffffu, d2, o);
        a2 += __shfl_xor_sync(0xffffffffu, a2, o);
        b2 += __shfl_xor_sync(0xffffffffu, b2, o);
    }
    if (lane == 0) {
        const double n = k / 32 + 8, u = 1.0 / (1 << 24), gamma = n * u / (1 - n * u);
        cb[r] = __double2float_ru((sqrt(d2) + gamma * (sqrt(a2) + sqrt(b2))) * (1 + 1e-9));
    }
}

__global__ void k_ds_rows_6(float *val, const uint8_t *q6, int rows, const float *x, const float *bias, int k, const int *cand,
                            const int *count, int cap) {
    pdl_wait();
    const int lane = threadIdx.x & 31, cnt = min(*count, cap), T = k / 512;
    const size_t rk = (size_t)rows * k;
    const float *xl = x + 16 * lane;
    for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < cnt; i += gridDim.x * blockDim.x / 32) {
        const size_t r = cand[i];
        const uint2 *lo = (const uint2 *)(q6 + r * (k / 2)) + lane;
        const uint32_t *hi = (const uint32_t *)(q6 + rk / 2 + r * (k / 4)) + lane;
        const uint8_t *sc = q6 + rk / 2 + rk / 4 + r * (k / 32) + lane / 2;
        float acc = 0.f;
        for (int t = 0; t < T; t++) {
            const uint2 L = lo[32 * t];
            const uint32_t H = hi[32 * t], cl[2] = {L.x, L.y};
            const float s = mx6_scale(sc[16 * t]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float2 a = mx6_pair(cl[q / 2], (2 * q) & 3, H, 2 * q, s), b = mx6_pair(cl[q / 2], (2 * q + 1) & 3, H, 2 * q + 1, s);
                const float4 xv = *(const float4 *)(xl + 512 * t + 4 * q);
                acc = fmaf(xv.x, a.x, acc);
                acc = fmaf(xv.y, a.y, acc);
                acc = fmaf(xv.z, b.x, acc);
                acc = fmaf(xv.w, b.y, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) val[i] = acc + bias[r];
    }
}

// ---- fused small kernels (STBL_FUSE) -----------------------------------------------------------------
// Each one does in one launch what a sequence of the kernels above does, with the same arithmetic per value (same
// expressions, same per-thread sum order, same reductions), so the results are bit for bit those of the sequence.

// act_quant_fp8 of one value per lane, the 32 lanes of the warp holding one aligned 32-value block (k_act_quant_fp8).
__device__ __forceinline__ float quant8_warp(float v) {
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    return bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
}

// fp4_act_quant with E8M0 scales over the warp's 32 values (k_act_quant_fp4, block 32, e4m3_scale 0).
__device__ __forceinline__ float quant4_warp(float v) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    a = fmaxf(a, 6.f * exp2f(-126.f));
    const float s = pow2_ceil(a * (1.0f / 6.0f));
    return bf16r(fp4_round(fminf(fmaxf(v / s, -6.f), 6.f)) * s);
}

// RoPE of the lane's value at column d of a `width`-wide head row (last `rope` columns rotated, adjacent pairs in adjacent
// lanes), cs = the position's (cos, sin) pairs; as k_rope.
__device__ __forceinline__ float rope_lane(float v, int d, int width, int rope, const float *cs, int inverse) {
    const float o = __shfl_xor_sync(0xffffffffu, v, 1);
    if (d < width - rope) return v;
    const int p = (d - (width - rope)) / 2;
    const float c = cs[2 * p], s = inverse ? -cs[2 * p + 1] : cs[2 * p + 1];
    // k_rope's contractions spelled out (the compiler picks other ones here): fma(a, s, b c) and fma(a, c, -(b s))
    if (d & 1) {
        const float a = o, b = v;
        return bf16r(fmaf(a, s, __fmul_rn(b, c)));
    }
    const float a = v, b = o;
    return bf16r(fmaf(a, c, -__fmul_rn(b, s)));
}

// k_rms_norm on PER values per thread already in v[] (thread t: i = t + 256 k), 256 threads: returns r.
template <int PER>
__device__ __forceinline__ float norm_r(const float (&v)[PER], int dim, float eps) {
    __shared__ float part[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) s += v[k] * v[k];
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
        t = warp_sum(t);
        if (threadIdx.x == 0) part[0] = t;
    }
    __syncthreads();
    return rsqrtf(part[0] / dim + eps);
}

// hc_pre (t0 = bf16(sum_j pre[j] x[j])) then RMSNorm (out) and, if q, act_quant_fp8 of out into q. One block of 256 per
// position (blockIdx.x), dim <= 256 PER, dim % 256 == 0.
template <int PER, int HC>
__device__ __forceinline__ void hc_pre_norm_block(int p, float *out, float *q, float *t0, const float *x, const float *pre,
                                                  const float *weight, int hc, int dim, float eps) {
    out += (size_t)p * dim, t0 += (size_t)p * dim, x += (size_t)p * hc * dim, pre += p * hc;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int d = threadIdx.x + 256 * k;
        v[k] = 0.f;
        if (d < dim) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < HC; j++) s = __fadd_rn(s, __fmul_rn(pre[j], x[(size_t)j * dim + d]));
            v[k] = bf16r(s);
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++)
        if (threadIdx.x + 256 * k < dim) t0[threadIdx.x + 256 * k] = v[k];
    float wt[PER];  // the weights in flight during the reduction
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = norm_r<PER>(v, dim, eps);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            const float o = bf16r(wt[k] * (v[k] * r));
            out[i] = o;
            if (q) q[i] = quant8_warp(o);
        }
    }
}

template <int PER, int HC>
__global__ void __launch_bounds__(256) k_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre,
                                                     const float *weight, int hc, int dim, float eps) {
    pdl_wait();
    hc_pre_norm_block<PER, HC>(blockIdx.x, out, q, t0, x, pre, weight, hc, dim, eps);
}

// STBL_HC_FUSE: k_hc_dot_pos<NP> + k_hc_mixes + k_hc_pre_norm<PER, 4> in one launch, each value computed by the same code
// as there. Blocks 0 .. mix + NP - 1: k_hc_dot_pos's blocks;
// the last of them to finish runs the Sinkhorn of position p in warp p from g_hc_part (k_hc_mixes). Blocks mix + NP + p:
// hc_pre_norm of position p, from pre_in (written before this launch; it reads none of this launch's outputs).
__device__ unsigned g_hc_done;  // k_hc_fused's dot blocks finished; the last one sets it back to 0

// k_hc_fused's dot block b < 24 + NP (hc 4), then the Sinkhorn in the last one to finish (counted in *done, reset by it)
template <int NP>
__device__ __forceinline__ void hc_dot_sinkhorn(HcSmem<NP> &sm, unsigned *done, float *pre, float *post, float *comb,
                                                const float *scale, const float *base, int iters, float hc_eps, float eps,
                                                const float *x, const float *fn, int dim, int b) {
    constexpr int HC = 4, mix = (2 + HC) * HC;
    const int n = HC * dim;
    hc_dot_block<NP>(sm, x, fn, n, mix, b);
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == mix + NP - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    __shared__ float mixes[NP][65];
    const int w = threadIdx.x / 32;
    if (threadIdx.x == 0) *done = 0;
    if (w >= NP) return;
    for (int i = threadIdx.x & 31; i <= mix; i += 32) mixes[w][i] = __ldcg(g_hc_part + w * 65 + i);
    __syncwarp();
    hc_sinkhorn_warp<HC>(pre + w * HC, post + w * HC, comb + w * HC * HC, mixes[w], scale, base, HC, dim, iters, eps, hc_eps);
}

template <int NP, int PER>
__global__ void __launch_bounds__(256) k_hc_fused(float *pre, float *post, float *comb, const float *scale, const float *base,
                                                  int iters, float hc_eps, float *out, float *q, float *t0, const float *pre_in,
                                                  const float *weight, float eps, const float *x, const float *fn, int dim) {
    constexpr int HC = 4, mix = (2 + HC) * HC;
    const int b = blockIdx.x;
    pdl_wait();
    if (b >= mix + NP) {
        hc_pre_norm_block<PER, HC>(b - mix - NP, out, q, t0, x, pre_in, weight, HC, dim, eps);
        return;
    }
    __shared__ HcSmem<NP> sm;
    hc_dot_sinkhorn<NP>(sm, &g_hc_done, pre, post, comb, scale, base, iters, hc_eps, eps, x, fn, dim, b);
}

// STBL_HC_RIDE: k_hc_fused's dot + Sinkhorn blocks (b < 24 + NC, numbered as there) in front of a GEMV's blocks, in one
// grid of 256-thread blocks; each block runs its own code (the GEMV blocks numbered from 0 as in their own launch), the two
// sharing the kernel's shared memory. The hc blocks wait for the previous kernel (they read x) and let the next one launch
// only by exiting, after their writes.
__device__ unsigned g_hc_ride_done;  // the hc blocks of a ride launch finished; the last one sets it back to 0
template <int NC>
union RideSmem {
    CvSmem<NC> g;
    HcSmem<NC> h;
};
template <int NP>
__device__ __forceinline__ void hc_ride_block(HcSmem<NP> &sm, const StblHcRide &r) {
    cudaGridDependencySynchronize();
    hc_dot_sinkhorn<NP>(sm, &g_hc_ride_done, r.pre, r.post, r.comb, r.scale, r.base, r.iters, r.hc_eps, r.eps, r.x, r.fn, r.dim,
                        blockIdx.x);
}
// one column: the residency of k_gemv_fp8 / k_gemv_fp8_m kept (the hc blocks' registers spill instead)
__global__ void __launch_bounds__(256, 5) k_gemv_fp8_hc(StblHcRide r, float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                              int round_out) {
    __shared__ HcSmem<1> sm;
    if (blockIdx.x < 25) return hc_ride_block<1>(sm, r);
    gemv_fp8(y, w, scale, x, rows, k, round_out, blockIdx.x - 25);
}
__global__ void __launch_bounds__(256, 6) k_gemv_fp8_m_hc(StblHcRide r, GemvM g, const float *x, int k) {
    __shared__ HcSmem<1> sm;
    if (blockIdx.x < 25) return hc_ride_block<1>(sm, r);
    const GemvSel m = gm_pick(g, blockIdx.x - 25);
    gemv_fp8(m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_hc(StblHcRide r, float *y, const uint8_t *w, const uint8_t *scale,
                                                           const float *x, int rows, int k, int round_out) {
    __shared__ RideSmem<NC> sm;
    if (blockIdx.x < 24 + NC) return hc_ride_block<NC>(sm.h, r);
    gemv_fp8_cv<NC>(sm.g, y, w, scale, x, rows, k, round_out, blockIdx.x - (24 + NC));
}
template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_fp8_cv_m_hc(StblHcRide r, GemvM g, const float *x, int k) {
    __shared__ RideSmem<NC> sm;
    if (blockIdx.x < 24 + NC) return hc_ride_block<NC>(sm.h, r);
    const GemvSel m = gm_pick(g, blockIdx.x - (24 + NC));
    gemv_fp8_cv<NC>(sm.g, m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}

// RMSNorm of row blockIdx.x (out), then: q != null: act_quant_fp8 of out into q; cs != null: RoPE of out's last `rope`
// columns (one head of width dim) at position (pos0 ? *pos0 : 0) + blockIdx.x of the table cs, then act_quant_fp8 in place.
template <int PER>
__global__ void __launch_bounds__(256) k_norm_q(float *out, float *q, const float *x, const float *weight, int dim, float eps,
                                                const float *cs, const int *pos0, int rope) {
    pdl_wait();
    const int p = blockIdx.x;
    out += (size_t)p * dim, x += (size_t)p * dim;
    if (q) q += (size_t)p * dim;
    float v[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        v[k] = i < dim ? x[i] : 0.f;
    }
    float wt[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) wt[k] = threadIdx.x + 256 * k < dim ? weight[threadIdx.x + 256 * k] : 0.f;
    const float r = norm_r<PER>(v, dim, eps);
    if (cs) cs += ((pos0 ? (size_t)*pos0 : 0) + p) * rope;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i < dim) {
            float o = bf16r(wt[k] * (v[k] * r));
            if (cs) {
                o = quant8_warp(rope_lane(o, i, dim, rope, cs, 0));
                out[i] = o;
            } else {
                out[i] = o;
                if (q) q[i] = quant8_warp(o);
            }
        }
    }
}

// RoPE (k_rope: last `rope` of each `width` columns, position (pos0 ? *pos0 : 0) + blockIdx.y of the table cs; rows of
// position y at x + y xstride, heads * width values) then in place act_quant: fp4 = 0 FP8 (k_act_quant_fp8), 1 FP4 with
// E8M0 scales per 32 (k_act_quant_fp4), -1 none (the RoPE alone, for tests). width % 32 == 0.
__global__ void k_rope_quant(float *x, size_t xstride, const float *cs, const int *pos0, int heads, int width, int rope,
                             int inverse, int fp4) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * width) return;  // whole warps: heads * width % 32 == 0
    x += blockIdx.y * xstride;
    cs += ((pos0 ? (size_t)*pos0 : 0) + blockIdx.y) * rope;
    const float v = rope_lane(x[i], i % width, width, rope, cs, inverse);
    x[i] = fp4 < 0 ? v : fp4 ? quant4_warp(v) : quant8_warp(v);
}

// launches k2 / k5 / k20 by dim / 256 (the k_hc_pre_norm / k_norm_q instances); 0 when none fits
template <class K2, class K5, class K20>
static int per_launch(int dim, K2 k2, K5 k5, K20 k20) {
    if (dim % 256) return 0;
    switch (dim / 256) {
        case 2: k2(); return 1;
        case 5: k5(); return 1;
        case 20: k20(); return 1;
    }
    return 0;
}

// k_swiglu then act_quant_fp8 of the outputs (segments of n % 32 == 0 values) into q (may be g or u's segment space of
// out); out (if given) also gets the unquantized values.
__global__ void k_swiglu_q(float *out, float *q, const float *g, const float *u, Weights weights, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;  // whole warps: n % 32 == 0
    const float weight = weights.w[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    g += at, u += at, q += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    const float o = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
    if (out) out[at + i] = o;
    q[i] = quant8_warp(o);
}


extern "C" {

void stbl_act_quant_fp8(float *x, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, x, x, n / 32);
}
void stbl_act_quant_fp8_to(float *dst, const float *src, int n, cudaStream_t st) {
    launch(k_act_quant_fp8, GRID(n / 32, 8), 256, 0, st, dst, src, n / 32);
}
void stbl_act_quant_fp4(float *x, int n, int block, int e4m3_scale, cudaStream_t st) {
    launch(k_act_quant_fp4, GRID(n, 256), 256, 0, st, x, n, block, e4m3_scale);
}
void stbl_round_bf16(float *x, int n, cudaStream_t st) { launch(k_round_bf16, GRID(n, 256), 256, 0, st, x, n); }
void stbl_gemv_fp8(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out,
                   cudaStream_t st) {
    launch(k_gemv_fp8, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, rows, k, round_out);
}
void stbl_gemv_fp8_n(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out, int n,
                     cudaStream_t st) {
    if (n == 1) return stbl_gemv_fp8(y, w, scale, x, rows, k, round_out, st);
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    if (!kernels_old(2)) {
        switch (n) {
#define FP8C(c) case c: launch(k_gemv_fp8_cv<c>, GRID(rows, 16), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
            FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
        }
        return;
    }
    switch (n) {
#define FP8N(c) case c: launch(k_gemv_fp8_n<c>, GRID(rows, 8), 256, 0, st, y, wb, sb, x, rows, k, round_out); break;
        FP8N(2) FP8N(3) FP8N(4) FP8N(5) FP8N(6) FP8N(7) FP8N(8)
#undef FP8N
    }
}
void stbl_gemv_bf16_n(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows,
                      int n, cudaStream_t st) {
    if (n == 1) return stbl_gemv_bf16(y, w, x, rows, k, round_out, group_rows, st);
    if (wv_ok(w, nullptr, x, xs, rows, k, n))
        return gemv_wv(y, (const __nv_bfloat16 *)w, nullptr, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_wide_n<__nv_bfloat16>, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, xs, rows, k, round_out, group_rows, n);
}
int stbl_gemv_multi(int fp8, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                    const int *round_out, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || n < 1 || n > kCols) return 0;
    const bool wv = !fp8 && n > 1;
    const int threads = wv ? (rows[0] >= 4096 ? 256 : 64) : 256;
    const int per = wv ? threads / 8 : fp8 && n > 1 ? 16 : 8;  // rows per block, as in the single-matrix launch
    if (fp8 && n > 1 && kernels_old(2)) return 0;
    GemvM g = {};
    g.b0[0] = 0;
    for (int i = 0; i < nm; i++) {
        if (wv && (!wv_ok(w[i], nullptr, x, xs, rows[i], k, n) || (rows[i] >= 4096 ? 256 : 64) != threads)) return 0;
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = fp8 ? (const uint8_t *)s[i] : nullptr;
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    if (fp8 && n == 1) {
        launch(k_gemv_fp8_m, nb, 256, 0, st, g, x, k);
    } else if (fp8) {
        switch (n) {
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m<c>, nb, 256, 0, st, g, x, k); break;
            FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
        }
    } else if (n == 1) {
        launch(k_gemv_bf16_m, nb, 256, 0, st, g, x, k);
    } else {
        const int smem = wv_smem<__nv_bfloat16>(threads);
        switch (n) {
#define WVM(c) case c: launch(k_gemv_wv_m<c, __nv_bfloat16>, nb, threads, smem, st, g, x, xs, k); break;
            WVM(2) WVM(3) WVM(4) WVM(5) WVM(6) WVM(7) WVM(8)
#undef WVM
        }
    }
    return 1;
}
// STBL_HC_RIDE
int stbl_hc_ride_ok(int hc, int dim, const float *x, const float *fn, int n) {
    return !kernels_old() && hc == 4 && dim == 20 * 256 && n >= 1 && n <= 8 && !(((uintptr_t)x | (uintptr_t)fn) & 15);
}
static bool ride_ok(const StblHcRide *r, int n) {
    return stbl_hc_ride_ok(r->hc, r->dim, r->x, r->fn, n) && (n == 1 || !kernels_old(2));
}
int stbl_gemv_fp8_n_hc(const StblHcRide *r, float *y, const void *w, const void *scale, const float *x, int rows, int k,
                       int round_out, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    const uint8_t *wb = (const uint8_t *)w, *sb = (const uint8_t *)scale;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25 + GRID(rows, 8), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
#define FP8C(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c + GRID(rows, 16), 256, 0, st, *r, y, wb, sb, x, rows, k, round_out); break;
        FP8C(2) FP8C(3) FP8C(4) FP8C(5) FP8C(6) FP8C(7) FP8C(8)
#undef FP8C
    }
    return 1;
}
int stbl_gemv_multi_hc(const StblHcRide *r, int nm, float *const *y, const void *const *w, const void *const *s, const int *rows,
                       const int *round_out, const float *x, int k, int n, cudaStream_t st) {
    if (nm < 2 || nm > 3 || !ride_ok(r, n)) return 0;
    const int per = n > 1 ? 16 : 8;  // rows per block, as in stbl_gemv_multi
    GemvM g = {};
    for (int i = 0; i < nm; i++) {
        g.y[i] = y[i], g.w[i] = w[i], g.s[i] = (const uint8_t *)s[i];
        g.rows[i] = rows[i], g.round_out[i] = round_out[i], g.b0[i + 1] = g.b0[i] + GRID(rows[i], per);
    }
    for (int i = nm + 1; i < 4; i++) g.b0[i] = g.b0[nm];
    const int nb = g.b0[nm];
    switch (n) {
        case 1: launch(k_gemv_fp8_m_hc, 25 + nb, 256, 0, st, *r, g, x, k); break;
#define FP8M(c) case c: launch(k_gemv_fp8_cv_m_hc<c>, 24 + c + nb, 256, 0, st, *r, g, x, k); break;
        FP8M(2) FP8M(3) FP8M(4) FP8M(5) FP8M(6) FP8M(7) FP8M(8)
#undef FP8M
    }
    return 1;
}
int stbl_hc_ride_alone(const StblHcRide *r, int n, cudaStream_t st) {
    if (!ride_ok(r, n)) return 0;
    switch (n) {
        case 1: launch(k_gemv_fp8_hc, 25, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
#define HA(c) case c: launch(k_gemv_fp8_cv_hc<c>, 24 + c, 256, 0, st, *r, nullptr, nullptr, nullptr, nullptr, 0, 0, 0); break;
        HA(2) HA(3) HA(4) HA(5) HA(6) HA(7) HA(8)
#undef HA
    }
    return 1;
}
void stbl_gemv_f32_n(float *y, const float *w, const float *x, int rows, int k, int round_out, int n, cudaStream_t st) {
    if (n == 1) return stbl_gemv_f32(y, w, x, rows, k, round_out, st);
    launch(k_gemv_wide_n<float>, GRID(rows, 8), 256, 0, st, y, w, x, (size_t)k, rows, k, round_out, 0, n);
}
void stbl_gemv_mxfp4(float *y, const void *w, const float *x, int rows, int k, cudaStream_t st) {
    stbl_gemv_mxfp4_batch(&y, &w, &x, 1, rows, k, st);
}
void stbl_gemv_mxfp4_batch(float *const *y, const void *const *w, const float *const *x, int n, int rows, int k,
                           cudaStream_t st) {
    MxBatch b;
    for (int j = 0; j < n; j++) b.y[j] = y[j], b.w[j] = (const uint8_t *)w[j], b.x[j] = x[j];
    launch(k_gemv_mxfp4, dim3(GRID(rows, 8), n), 256, 0, st, b, rows, k);
}
void stbl_gemv_mxfp4_cols(const void *const *w, const int *ncol, const float *const *x, float *const *y, int n,
                          int rows, int k, cudaStream_t st) {
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    bool cv = !kernels_old(2) && (size_t)rows * (k / 32) * 17 % 16 == 0;
    for (int j = 0; j < n; j++) cv = cv && !((uintptr_t)w[j] & 15);
    if (cv) {  // the fastest grouping by shape and columns per matrix (bench_kern.py)
        if (k / 32 % 32 ? sum >= 4 * n : sum > 4 * n) return mx_cv<4, 1>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0 && sum <= 2 * n) return mx_cv<1, 2>(b, n, rows, k, widest, st);
        return mx_cv<2, 1>(b, n, rows, k, widest, st);
    }
    const int smem = widest * 32 * 36 * (int)sizeof(float);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_mxfp4_c, cudaFuncAttributeMaxDynamicSharedMemorySize, kCols * 32 * 36 * (int)sizeof(float));
        attr = true;
    }
    launch(k_gemv_mxfp4_c, dim3(GRID(rows, 8), n), 256, smem, st, b, rows, k);
}
void stbl_gemv_mxfp4_cols_split(const void *const *w, const void *const *s, const int *ncol, const float *const *x,
                                float *const *y, int n, int rows, int k, cudaStream_t st) {
    MxCols b;
    for (int j = 0; j < n; j++) {
        b.w[j] = (const uint8_t *)w[j], b.s[j] = (const uint8_t *)s[j], b.n[j] = ncol[j];
        for (int c = 0; c < ncol[j]; c++) b.x[j][c] = x[j * kCols + c], b.y[j][c] = y[j * kCols + c];
    }
    int widest = 1, sum = 0;
    for (int j = 0; j < n; j++) widest = std::max(widest, ncol[j]), sum += ncol[j];
    static const int force = [] {  // STBL_MX_G=41 / 21 / 12 (A/B): always that grouping (G, R); 2 (default): the mx3 table
        const char *e = getenv("STBL_MX_G");  // below; 0: the table after it
        return e && e[0] ? atoi(e) : 2;
    }();
    bool a16 = true;  // codes 16-byte aligned (else the 8-byte loads: experts in STBL_NURSERY slots)
    for (int j = 0; j < n; j++) a16 = a16 && !((uintptr_t)w[j] & 15);
    if (!a16) {
        if (k / 32 % 32 == 0) {
            if (sum <= 2 * n) return mx_cv<1, 2, true, true>(b, n, rows, k, widest, st);
            return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        }
        if (sum > n) return mx_cv<4, 1, true, true>(b, n, rows, k, widest, st);
        return mx_cv<2, 1, true, true>(b, n, rows, k, widest, st);
    }
    if (force == 41) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    if (force == 21) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
    if (force == 12) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
    if (force == 2 && (n > 1 || k / 32 % 32)) {  // STBL_MX_G=2: bench_mxbw disp2 (mx3) for the expert launches (not the draft
                                                 // head's one matrix); 2 groups of 2 rows from 6 columns per matrix
        if (sum >= 6 * n) return mx_cv<2, 2, true>(b, n, rows, k, widest, st);
        if (k / 32 % 32 == 0) {
            if (sum > 2 * n || (n <= 2 && sum == 2 * n)) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
            return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        }
        if (2 * sum <= 3 * n || (sum <= 2 * n && n <= 4)) return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    // the fastest grouping by shape and columns per matrix (mx2 scan, bench_split_g.py): chunks of 32 blocks (gate / up)
    // two rows per lane up to 2 columns per matrix, else 4 groups; otherwise (down) 4 groups once any matrix has 2 columns
    if (k / 32 % 32 == 0) {
        if (sum <= 2 * n) return mx_cv<1, 2, true>(b, n, rows, k, widest, st);
        return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    }
    if (sum > n) return mx_cv<4, 1, true>(b, n, rows, k, widest, st);
    return mx_cv<2, 1, true>(b, n, rows, k, widest, st);
}
void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows,
                    cudaStream_t st) {
    launch(k_gemv_bf16, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, rows, k, round_out, group_rows);
}
void stbl_scale_bf16(float *x, float a, int n, cudaStream_t st) { launch(k_scale_bf16, GRID(n, 256), 256, 0, st, x, a, n); }
void stbl_engram_rows(float *out, const void *rows, int n_rows, cudaStream_t st) {
    launch(k_engram_rows, GRID(n_rows * 256, 256), 256, 0, st, out, (const uint8_t *)rows, n_rows);
}
void stbl_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                      cudaStream_t st) {
    launch(k_engram_gate, hc, 256, 0, st, h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)));
}
void stbl_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d,
                      cudaStream_t st) {
    launch(k_index_score, GRID(n, 8), 256, 0, st, score, q, k, w, n, heads, d);
}
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st) {
    launch(k_compress_pool, GRID(width, 256), 256, 0, st, out, kv, score, ratio, width);
}
void stbl_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out, cudaStream_t st) {
    launch(k_gemv_f32, GRID(rows, 8), 256, 0, st, y, w, x, rows, k, round_out);
}
void stbl_rms_norm(float *out, const float *x, const float *weight, int rows, int dim, float eps, cudaStream_t st) {
    launch(k_rms_norm, rows, 256, 0, st, out, x, weight, dim, eps);
}
void stbl_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, cudaStream_t st) {
    launch(k_rope, GRID(heads * rope / 2, 256), 256, 0, st, x, cos_sin, heads, width, rope, inverse, 0, nullptr);
}
void stbl_rope_n(float *x, size_t xstride, const float *cos_sin, int n, int heads, int width, int rope, int inverse,
                 cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, cos_sin, heads, width, rope, inverse, xstride, nullptr);
}
void stbl_rope_n_at(float *x, size_t xstride, const float *table, const int *pos0, int n, int heads, int width, int rope,
                    int inverse, cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, table, heads, width, rope, inverse, xstride, pos0);
}
// n_pos <= 8 positions, each [hc][dim] in x, [hc] / [hc][hc] in pre, post, comb (bit for bit as one at a time).
void stbl_hc_mixes_n(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                     const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim, mix = (2 + hc) * hc;  // mix <= 64
    if (!kernels_old() && n % 4 == 0 && !(((uintptr_t)x | (uintptr_t)fn) & 15))
        switch (n_pos) {
#define HCP(c) case c: launch(k_hc_dot_pos<c>, mix + c, 256, 0, st, x, fn, n, mix); break;
            HCP(1) HCP(2) HCP(3) HCP(4) HCP(5) HCP(6) HCP(7) HCP(8)
#undef HCP
        }
    else
        launch(k_hc_dot, dim3(mix + 1, n_pos), 256, 0, st, x, fn, n, mix);
    launch(k_hc_mixes, n_pos, 96, 0, st, pre, post, comb, scale, base, hc, dim, iters, norm_eps, hc_eps);
}
int stbl_lens_pre(float *pre, const float *x, const float *fn, const float *scale, const float *base, int hc, int dim,
                  float norm_eps, float hc_eps, int n_pos, cudaStream_t st) {
    const int n = hc * dim;
    if (hc > 4 || n_pos < 1 || n_pos > 8 || n % kLensCh) return 0;
    launch(k_lens_dot, dim3(kLensCh, hc + 1), 256, 0, st, x, fn, n, hc, n_pos);
    launch(k_lens_pre, 1, 32, 0, st, pre, scale, base, n, hc, n_pos, norm_eps, hc_eps);
    return 1;
}
void stbl_hc_mixes(float *pre, float *post, float *comb, const float *x, const float *fn, const float *scale,
                   const float *base, int hc, int dim, int iters, float norm_eps, float hc_eps, cudaStream_t st) {
    stbl_hc_mixes_n(pre, post, comb, x, fn, scale, base, hc, dim, iters, norm_eps, hc_eps, 1, st);
}
void stbl_hc_pre_n(float *out, const float *x, const float *pre, int hc, int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_pre, dim3(GRID(dim, 256), n_pos), 256, 0, st, out, x, pre, hc, dim);
}
void stbl_hc_pre(float *out, const float *x, const float *pre, int hc, int dim, cudaStream_t st) {
    stbl_hc_pre_n(out, x, pre, hc, dim, 1, st);
}
void stbl_hc_post_n(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                    int dim, int n_pos, cudaStream_t st) {
    launch(k_hc_post, dim3(GRID(hc * dim, 256), n_pos), 256, 0, st, out, x, res, post, comb, hc, dim);
}
void stbl_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb, int hc,
                  int dim, cudaStream_t st) {
    stbl_hc_post_n(out, x, res, post, comb, hc, dim, 1, st);
}
void stbl_sparse_attn(float *out, const float *q, const float *kv1, int n1, const float *kv2, const int *idx,
                      int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    // heads * n_idx <= kAttnMax (64 heads, at most window + index_topk + 8 picks)
    // heads % kScoreHeads == 0, d <= 512
    const AttnList rows{idx, n_idx, n1, d, kv1, kv2};
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnList, kScHB, kScPB>, dim3(heads / kScHB, GRID(n_idx, kScPB)), 256, kScSmem, st, rows, q, 0, scale);
    else
        launch(k_attn_scores<AttnList>, dim3(heads / kScoreHeads, GRID(n_idx, 16)), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, 0, d, scale);
    // heads % kAttnHeads == 0
    if (kernels_old())
        launch(k_attn_out, dim3(heads / kAttnHeads, GRID(d, 256)), 256, (size_t)(2 * kAttnHeads + 1) * n_idx * sizeof(float), st,
            out, kv1, n1, kv2, idx, n_idx, sink, d);
    else  // smem: scores [4][n_idx], then per listed pick 4 bf16(exp), a row pointer and its index
        launch(k_attn_out_list<AttnList>, dim3(heads / kAttnHeads, GRID(d, kAttnDims)), kAttnDims + 32,
                      (size_t)n_idx * (kAttnHeads * 4 + 16 + 8 + 4), st, out, 0, rows, sink, d);
}
void stbl_sparse_attn_n(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                        const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                        int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch rows{win, kv2, kvs, picks, pos_dev, w, pos0, ktop, ratio, pstride, d};
    const size_t qd = (size_t)heads * d;
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch, kScHB, kScPB>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), n), 256, kScSmem, st,
            rows, q, qd, scale);
    else
        launch(k_attn_scores<AttnBatch>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), n), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale);
    launch(k_attn_out_list<AttnBatch>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), n), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d);
}
void stbl_win_write(float *win, int w, const float *kvs, float *undo, const int *pos_dev, int pos0, int n, int d,
                    cudaStream_t st) {
    launch(k_win_write, dim3(GRID(d, 256), n), 256, 0, st, win, w, kvs, undo, pos_dev, pos0, d);
}
void stbl_sqrt_softplus(float *s, int n, cudaStream_t st) { launch(k_sqrt_softplus, GRID(n, 256), 256, 0, st, s, n); }
void stbl_rows_eq(int *eq, const float *a, const float *b, int rows, int dim, cudaStream_t st) {
    if (rows > 0) k_rows_eq<<<rows, 256, 0, st>>>(eq, a, b, dim);
}
void stbl_rows_copy(float *dst, const float *src, const int *d, const int *s, int n, int dim, cudaStream_t st) {
    if (n <= 0) return;
    RowsMap mp;
    for (int c = 0; c < n; c++) mp.d[c] = d[c], mp.s[c] = s[c];
    k_rows_copy<<<dim3(4, n), 256, 0, st>>>(dst, src, mp, dim);
}
void stbl_sqrt_softplus_to(float *h, const float *s, int n, cudaStream_t st) {
    launch(k_sqrt_softplus_to, GRID(n, 256), 256, 0, st, h, s, n);
}
void stbl_swiglu(float *out, const float *g, const float *u, float weight, float limit, int n, cudaStream_t st) {
    stbl_swiglu_batch(out, g, u, &weight, 1, limit, n, st);
}
void stbl_swiglu_batch(float *out, const float *g, const float *u, const float *weights, int count, float limit, int n,
                       cudaStream_t st) {
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu, dim3(GRID(n, 256), count), 256, 0, st, out, g, u, ws, limit, n);
}
void stbl_gemv_fp8w_n(float *y, const void *w, const void *scale, const float *x, size_t xs, int rows, int k,
                      int round_out, int group_rows, int n, cudaStream_t st) {
    if (wv_ok(w, scale, x, xs, rows, k, n))
        return gemv_wv(y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out, group_rows, n, st);
    launch(k_gemv_fp8w_n, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, xs, rows, k, round_out,
                                                 group_rows, n);
}
unsigned stbl_f32_to_bf16(void *out, const float *in, size_t n, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_f32_to_bf16, (unsigned)((n + 255) / 256), 256, 0, st, (__nv_bfloat16 *)out, in, n, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
unsigned stbl_fp8_mismatch(const void *q, const void *scale, const void *w, int rows, int k, cudaStream_t st) {
    unsigned *bad, h = 0;
    cudaMalloc(&bad, 4);
    cudaMemsetAsync(bad, 0, 4, st);
    launch(k_fp8_mismatch, (unsigned)(((size_t)rows * k + 255) / 256), 256, 0, st, (const uint8_t *)q, (const uint8_t *)scale,
                                                                             (const __nv_bfloat16 *)w, rows, k, bad);
    cudaMemcpyAsync(&h, bad, 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    cudaFree(bad);
    return h;
}
int stbl_mxfp4_pack(void *dst, const void *w, const void *s, size_t blocks, cudaStream_t st) {
    launch(k_mxfp4_pack, (unsigned)GRID(blocks * 17, 256), 256, 0, st, (uint8_t *)dst, (const uint8_t *)w, (const uint8_t *)s,
                                                                 blocks);
    return (int)cudaGetLastError();
}
void stbl_quant_fp8_tiles(void *q, void *scale, const void *w, int rows, int k, cudaStream_t st) {
    launch(k_quant_fp8_tiles, dim3(k / 32, rows / 32), 256, 0, st, (uint8_t *)q, (uint8_t *)scale, (const __nv_bfloat16 *)w, k);
}
void stbl_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim, cudaStream_t st) {
    launch(k_moe_sum, GRID(n * dim, 256), 256, 0, st, out, eo, shared, n, K, dim);
}
void stbl_axpy(float *y, const float *x, float a, int n, cudaStream_t st) {
    launch(k_axpy, GRID(n, 256), 256, 0, st, y, x, a, n);
}
void stbl_hc_mean(float *out, const float *h, int hc, int dim, cudaStream_t st) {
    launch(k_hc_mean, GRID(dim, 256), 256, 0, st, out, h, hc, dim);
}
void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st) {
    launch(k_embed_dev, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim);
}
void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st) {
    launch(k_argmax_add, 256, 256, 0, st, row, bias, n, pv, pi);
    launch(k_argmax_final, 1, 256, 0, st, pv, pi, 256, out);
}
void stbl_argmax2_add(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2,
                      cudaStream_t st) {
    launch(k_argmax2_add, 256, 256, 0, st, row, bias, n, pv, pi, pv2);
    launch(k_argmax2_final, 1, 256, 0, st, pv, pi, pv2, 256, out, vals);
}
void stbl_index_topk(int *picks, const float *s, int n, int k, int offset, cudaStream_t st) {
    launch(k_index_topk, 1, 1024, 0, st, picks, s, n, k, offset);
}
void stbl_attn_idx(int *aidx, int nwin, const int *picks, int npick, cudaStream_t st) {
    launch(k_attn_idx, GRID(nwin + npick, 256), 256, 0, st, aidx, nwin, picks, npick);
}
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st) {
    launch(k_embed, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim, hc);
}

void stbl_head_bound(float *cb, const void *w, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    launch(k_head_bound, GRID(rows, 8), 256, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q, (const uint8_t *)scale, rows, k);
}
static constexpr int kScreenParts = 64;
size_t stbl_head_screen_scratch(int n, int cap) {
    return (size_t)n * (2 * cap * 4 + kScreenParts * 4 + 8) + 256;
}
void stbl_head_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n,
                      int cap, void *scratch, cudaStream_t st) {
    float *part = (float *)scratch;
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    launch(k_norm_ru, n, 256, 0, st, xn, x, k);
    launch(k_screen_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
    launch(k_screen_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    launch(k_screen_rows, dim3(32, n), 256, 0, st, val, (const __nv_bfloat16 *)w, x, k, cand, count, cap);
    launch(k_screen_reduce, n, 256, 0, st, out, val, cand, count, cap);
}

size_t stbl_mx6_bytes(int rows, int k) { return (size_t)rows * k * 3 / 4 + (size_t)rows * k / 32; }
void stbl_quant_mx6(void *q6, const void *w, int rows, int k, cudaStream_t st) {
    launch(k_quant_mx6, (unsigned)GRID((size_t)rows * k / 32, 8), 256, 0, st, (uint8_t *)q6, (const __nv_bfloat16 *)w, rows, k);
}
void stbl_head_bound_mx6(float *cb, const void *w, const void *q6, int rows, int k, cudaStream_t st) {
    launch(k_head_bound_mx6, GRID(rows, 8), 256, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q6, rows, k);
}
int stbl_gemv_mx6_r(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, int r, cudaStream_t st) {
    if (k % 512 || ((uintptr_t)x & 15) || xs % 4 || n < 1 || n > kCols) return 0;
    if (!r) r = 4;  // whole head: 220-231 GB/s at 1-8 columns (2 rows per warp: 173 GB/s at 8)
    if (r == 1) gemv_mx6<1>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    else if (r == 2) gemv_mx6<2>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    else gemv_mx6<4>(y, (const uint8_t *)q6, x, xs, rows, k, n, st);
    return 1;
}
int stbl_gemv_mx6_n(float *y, const void *q6, const float *x, size_t xs, int rows, int k, int n, cudaStream_t st) {
    return stbl_gemv_mx6_r(y, q6, x, xs, rows, k, n, 0, st);
}

void stbl_quant_mx4(void *codes, void *s4, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    if (!scale)
        return launch(k_quant_mx4_6, (unsigned)GRID((size_t)rows * (k / 32), 8), 256, 0, st, (uint8_t *)codes, (uint8_t *)s4,
                      (const uint8_t *)q, rows, k);
    launch(k_quant_mx4, (unsigned)GRID((size_t)rows * (k / 32), 8), 256, 0, st, (uint8_t *)codes, (uint8_t *)s4, (const uint8_t *)q,
                                                                         (const uint8_t *)scale, rows, k);
}
void stbl_ds_bound(float *cb, const void *q, const void *scale, const void *codes, const void *s4, int rows, int k,
                   cudaStream_t st) {
    if (!scale)
        return launch(k_ds_bound_6, GRID(rows, 8), 256, 0, st, cb, (const uint8_t *)q, (const uint8_t *)codes, (const uint8_t *)s4,
                      rows, k);
    launch(k_ds_bound, GRID(rows, 8), 256, 0, st, cb, (const uint8_t *)q, (const uint8_t *)scale, (const uint8_t *)codes,
                                              (const uint8_t *)s4, rows, k);
}
void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st) { launch(k_norm_ru, n, 256, 0, st, out, x, k); }
size_t stbl_ds_screen_scratch(int cap) { return (size_t)(2 * kScreenParts + 2 * cap) * 4 + 256; }
void stbl_ds_screen(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *w,
                    const void *scale, const float *x, const float *xnorm, float c, int rows, int k, int cap, void *scratch,
                    cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    launch(k_ds_lo, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, rows);
    launch(k_ds_select, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, cap);
    if (!scale) launch(k_ds_rows_6, 32, 256, 0, st, val, (const uint8_t *)w, rows, x, bias, k, cand, count, cap);
    else launch(k_ds_rows, 32, 256, 0, st, val, (const uint8_t *)w, (const uint8_t *)scale, x, bias, k, cand, count, cap);
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, cap);
}

// ---- fused small kernels (STBL_FUSE); each returns 0 (nothing queued) when the shape is not covered ----
int stbl_hc_pre_norm(float *out, float *q, float *t0, const float *x, const float *pre, const float *weight, int hc, int dim,
                     float eps, int n, cudaStream_t st) {
#define HPN(P) [&] { launch(k_hc_pre_norm<P, 4>, n, 256, 0, st, out, q, t0, x, pre, weight, hc, dim, eps); }
    if (hc != 4) return 0;
    return per_launch(dim, HPN(2), HPN(5), HPN(20));
#undef HPN
}
// stbl_hc_mixes_n (norm_eps = eps) then stbl_hc_pre_norm(out, q, t0, x, pre_in, weight, ...) in one launch (k_hc_fused)
int stbl_hc_fused(float *pre, float *post, float *comb, float *out, float *q, float *t0, const float *x, const float *fn,
                  const float *scale, const float *base, const float *pre_in, const float *weight, int hc, int dim, int iters,
                  float eps, float hc_eps, int n, cudaStream_t st) {
    if (kernels_old() || hc != 4 || dim != 20 * 256 || n < 1 || n > 8 || (((uintptr_t)x | (uintptr_t)fn) & 15)) return 0;
    switch (n) {
#define HF(c) case c: launch(k_hc_fused<c, 20>, 24 + 2 * c, 256, 0, st, pre, post, comb, scale, base, iters, hc_eps, out, q, t0, pre_in, weight, eps, x, fn, dim); break;
        HF(1) HF(2) HF(3) HF(4) HF(5) HF(6) HF(7) HF(8)
#undef HF
    }
    return 1;
}
int stbl_norm_q(float *out, float *q, const float *x, const float *weight, int rows, int dim, float eps, const float *cs,
                const int *pos0, int rope, cudaStream_t st) {
#define NQ(P) [&] { launch(k_norm_q<P>, rows, 256, 0, st, out, q, x, weight, dim, eps, cs, pos0, rope); }
    return per_launch(dim, NQ(2), NQ(5), NQ(20));
#undef NQ
}
int stbl_rope_quant_n(float *x, size_t xstride, const float *cs, const int *pos0, int n, int heads, int width, int rope,
                      int inverse, int fp4, cudaStream_t st) {
    if (width % 32 || rope % 2 || rope > width) return 0;
    launch(k_rope_quant, dim3(GRID(heads * width, 256), n), 256, 0, st, x, xstride, cs, pos0, heads, width, rope, inverse, fp4);
    return 1;
}
int stbl_swiglu_q_batch(float *out, float *q, const float *g, const float *u, const float *weights, int count, float limit,
                        int n, cudaStream_t st) {
    if (n % 32) return 0;
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu_q, dim3(GRID(n, 256), count), 256, 0, st, out, q, g, u, ws, limit, n);
    return 1;
}

#include "prefill_host.cuh"

}  // extern "C"
