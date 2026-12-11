// Qwen4Exp's vision attention by query blocks and key tiles (STBL_QV_ATTN, vision.h; 1 by default, 0 runs kernels_vision.cu's
// kv_attention). Non-causal within each segment (cu_seqlens): o [n][heads hd] from qkv [n][3][heads][hd], whose values are BF16
// (the linear layer's and the RoPE's outputs are rounded to BF16), so their BF16 forms are exact.
//   1  kva_rows    kv_attention's arithmetic, unchanged: one warp a (query, head), lane l holding dims l, l + 32, l + 64; the keys of
//                  the segment in order, each with the same scalar operations in the same order (the same warp_sum, expf, fmaxf,
//                  bf16r; every product and sum an explicitly rounded intrinsic). A block is 8 queries of one segment and one head;
//                  the keys go through shared memory 32 at a time, as stored (fp32). Its output is kv_attention's, bit for bit.
//   2  kva_mma     the BF16 tensor-core form (P rounded to BF16 before P V, STBL_QV_ATTN_PBF=1; with PBF 0 the call runs kva_rows):
//                  a block is 64 queries of one segment and one head, 4 warps of 16 (mma.sync m16n8k16, M = 16 queries); the keys
//                  64 at a time, K [key][dim] and V transposed [dim][key] in BF16 in shared memory, +0 past hd and past the
//                  segment's end. Per key tile, for each query row:
//                    S       the MMA chain over head-dim chunks of 16 in order, fp32 from +0; sc = fp32(S x scale)
//                    mt      fmaxf over the tile's keys of the segment: each lane its 16 values (n-tiles in order, the row's two
//                            columns in order), then with the lanes xor 1, xor 2; mn = fmaxf(m, mt); cf = 0 when m is -inf, else
//                            expf(m - mn)
//                    p       expf(sc - mn) (+0 past the segment's end); ts = the lane's 16 values of p summed in that order, then
//                            + xor 1, + xor 2; l = fp32(fp32(l x cf) + ts)
//                    acc     fp32(acc x cf), then the MMA chain over the tile's keys in chunks of 16 in order: A = bf16(p) (round to
//                            nearest even), B = V
//                  o = bf16(acc / l). The order of the sum inside one MMA instruction is the hardware's.
//   3, 4           kva_mma in FlashAttention-2's order and forms (its forward kernel's softmax.h with UNFUSE_FMA, as PyTorch builds
//                  it; with PBF 0 the call runs kva_rows, as 2): the key tiles from the segment's last to its first; per tile and
//                  query row
//                    S       as 2, unscaled; mt = fmaxf over the tile's keys of S (the same lanes and shuffles); mn = fmaxf(m, mt)
//                    cf      tiles after the first: exp2f(fp32(m - mn) x sl2), sl2 = fp32(scale x log2 e)
//                    p       exp2f(fp32(S x sl2) - ms), ms = fp32(mn x sl2) (+0 when mn is -inf); +0 past the segment's end
//                    l       each lane its own sum, never shuffled until the end: the first tile p0 + p1 + ... (its 16 values in
//                            order), later tiles fma(l, cf, p0) + p1 + ... (3) or fp32(l x cf) + p0 + ... (4)
//                    acc     tiles after the first fp32(acc x cf), then the MMA chain over P as 2
//                  l = (l + its lane xor 2) + its lane xor 1; o = bf16(acc x inv), inv = 1 / l (1 when l is 0 or NaN).
// Blocks: the segments' query blocks one after another in segment order (kva_seg); a block's queries and keys all belong to one
// segment. Sizes: a warp's 16 query rows are the MMA's M; the key tile is 4 MMA K chunks of 16; both kernels' shared memory stays
// under the default 48 KiB for every head dim the tower takes (hd <= 96, hd % 4 == 0: vision_tower.cpp). The row strides of the BF16
// tiles are odd multiples of 4 words, so a warp's 32 operand reads fall in 32 banks. A compile unit of its own, linked after the
// other vision units.
#include <math.h>

#include <stdexcept>
#include <string>

#include "ops/common.cuh"
#include "models/qwen4_exp/vision.h"

namespace {

constexpr int kRowsWarps = 8, kRowsKeys = 32, kRowsMaxHd = 96;  // kva_rows: queries a block (a warp each), keys a stage
constexpr int kMmaWarps = 4, kMmaQ = 16 * kMmaWarps, kMmaKeys = 64;  // kva_mma: 16 query rows a warp, keys a tile

__device__ __forceinline__ uint32_t kva_pack(float lo, float hi) {  // two BF16 values (exact in fp32) into a bf16x2 register
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
}

__device__ __forceinline__ void kva_mma16816(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// This block's segment [j0, j1) and first query q0: the segments' blocks of per queries counted in segment order; false past the last.
__device__ __forceinline__ bool kva_seg(const int *cu, int segs, int per, int &j0, int &j1, int &q0) {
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

template <int kPbf>
__global__ void __launch_bounds__(32 * kRowsWarps) kva_rows(float *o, const float *qkv, const int *cu, int segs, int heads, int hd, float scale) {
    pdl_wait();
    int j0, j1, q0;
    if (!kva_seg(cu, segs, kRowsWarps, j0, j1, q0)) return;
    __shared__ float ks[kRowsKeys * kRowsMaxHd], vs[kRowsKeys * kRowsMaxHd];
    const int h = blockIdx.y, lane = threadIdx.x & 31, i = q0 + (threadIdx.x >> 5);
    const bool live = i < j1;
    const size_t row = (size_t)3 * heads * hd;
    float q[3], acc[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int d = lane + 32 * r;
        q[r] = live && d < hd ? qkv[(size_t)i * row + (size_t)h * hd + d] : 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int t0 = j0; t0 < j1; t0 += kRowsKeys) {
        const int nk = min(kRowsKeys, j1 - t0);
        __syncthreads();  // the stage before is read
        for (int x = threadIdx.x; x < nk * hd; x += 32 * kRowsWarps) {
            const int j = x / hd, d = x % hd;
            const float *r = qkv + (size_t)(t0 + j) * row;
            ks[x] = r[(size_t)(heads + h) * hd + d];
            vs[x] = r[(size_t)(2 * heads + h) * hd + d];
        }
        __syncthreads();
        if (!live) continue;
#pragma unroll 4
        for (int j = 0; j < nk; j++) {
            const float *kr = ks + j * hd, *vr = vs + j * hd;
            float dot = 0.f;
#pragma unroll
            for (int r = 0; r < 3; r++) {
                const int d = lane + 32 * r;
                if (d < hd) dot = __fadd_rn(dot, __fmul_rn(q[r], kr[d]));
            }
            dot = warp_sum(dot);
            const float sc = __fmul_rn(dot, scale), mn = fmaxf(m, sc);
            const float cf = m == -INFINITY ? 0.f : expf(__fsub_rn(m, mn)), p = expf(__fsub_rn(sc, mn));
            l = __fadd_rn(__fmul_rn(l, cf), p);
            const float pv = kPbf ? bf16r(p) : p;
#pragma unroll
            for (int r = 0; r < 3; r++) {
                const int d = lane + 32 * r;
                if (d < hd) acc[r] = __fadd_rn(__fmul_rn(acc[r], cf), __fmul_rn(pv, vr[d]));
            }
            m = mn;
        }
    }
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int d = lane + 32 * r;
        if (d < hd) o[(size_t)i * heads * hd + (size_t)h * hd + d] = bf16r(__fdiv_rn(acc[r], l));
    }
}

// kC: head-dim chunks of 16 (hd <= 16 kC). Lane (gr, t) = (lane / 4, lane % 4): query rows gr and gr + 8 of its warp's 16; the MMA
// fragments as kernels_vision.cu kv_gemm reads them. kForm: 0 the form of 2, 1 and 2 those of 3 and 4.
template <int kC, int kForm>
__global__ void __launch_bounds__(32 * kMmaWarps) kva_mma(float *o, const float *qkv, const int *cu, int segs, int heads, int hd, float scale,
                                                         float sl2) {
    pdl_wait();
    int j0, j1, q0;
    if (!kva_seg(cu, segs, kMmaQ, j0, j1, q0)) return;
    constexpr int kD = 16 * kC, kKs = kD + 8, kVs = kMmaKeys + 8;
    __shared__ __align__(16) uint16_t ks[kMmaKeys * kKs];  // K [key][dim]
    __shared__ __align__(16) uint16_t vt[kD * kVs];        // V [dim][key]
    const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
    const size_t row = (size_t)3 * heads * hd;
    const int r0 = q0 + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < j1, l1 = r1 < j1;
    const float *x0 = qkv + (size_t)(l0 ? r0 : j0) * row + (size_t)h * hd, *x1 = qkv + (size_t)(l1 ? r1 : j0) * row + (size_t)h * hd;
    uint32_t qa[kC][4];
#pragma unroll
    for (int c = 0; c < kC; c++) {
        const int ka = 16 * c + 2 * t, kb = ka + 8;  // hd even: a pair is all in or all past hd
        qa[c][0] = l0 && ka < hd ? kva_pack(x0[ka], x0[ka + 1]) : 0u;
        qa[c][1] = l1 && ka < hd ? kva_pack(x1[ka], x1[ka + 1]) : 0u;
        qa[c][2] = l0 && kb < hd ? kva_pack(x0[kb], x0[kb + 1]) : 0u;
        qa[c][3] = l1 && kb < hd ? kva_pack(x1[kb], x1[kb + 1]) : 0u;
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (j1 - j0 + kMmaKeys - 1) / kMmaKeys;
    for (int it = 0; it < tiles; it++) {
        const int t0 = j0 + kMmaKeys * (kForm ? tiles - 1 - it : it), nk = min(kMmaKeys, j1 - t0);
        __syncthreads();  // the tile before is read
        for (int x = threadIdx.x; x < kMmaKeys * (kD / 2); x += 32 * kMmaWarps) {
            const int j = x / (kD / 2), d = 2 * (x % (kD / 2));
            float k0 = 0.f, k1 = 0.f, v0 = 0.f, v1 = 0.f;
            if (j < nk && d < hd) {
                const float *r = qkv + (size_t)(t0 + j) * row;
                k0 = r[(size_t)(heads + h) * hd + d], k1 = r[(size_t)(heads + h) * hd + d + 1];
                v0 = r[(size_t)(2 * heads + h) * hd + d], v1 = r[(size_t)(2 * heads + h) * hd + d + 1];
            }
            *(uint32_t *)&ks[j * kKs + d] = kva_pack(k0, k1);
            vt[d * kVs + j] = (uint16_t)(__float_as_uint(v0) >> 16);
            vt[(d + 1) * kVs + j] = (uint16_t)(__float_as_uint(v1) >> 16);
        }
        __syncthreads();
        float s[kMmaKeys / 8][4];
#pragma unroll
        for (int nt = 0; nt < kMmaKeys / 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const uint16_t *kr = ks + (8 * nt + gr) * kKs + 2 * t;
#pragma unroll
            for (int c = 0; c < kC; c++)
                kva_mma16816(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], *(const uint32_t *)(kr + 16 * c), *(const uint32_t *)(kr + 16 * c + 8));
        }
        float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < kMmaKeys / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                s[nt][e] = in ? (kForm ? s[nt][e] : __fmul_rn(s[nt][e], scale)) : -INFINITY;
                if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        float mn[2], cf[2], ms[2], ts[2] = {0.f, 0.f};
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            mn[r] = fmaxf(m[r], mt[r]);
            if (kForm) {
                cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn[r]), sl2)) : 0.f;
                ms[r] = mn[r] == -INFINITY ? 0.f : __fmul_rn(mn[r], sl2);
            } else {
                cf[r] = m[r] == -INFINITY ? 0.f : expf(__fsub_rn(m[r], mn[r]));
            }
            m[r] = mn[r];
        }
#pragma unroll
        for (int nt = 0; nt < kMmaKeys / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                const int r = e >> 1;
                if (kForm) {
                    const float p = in ? exp2f(__fsub_rn(__fmul_rn(s[nt][e], sl2), ms[r])) : 0.f;
                    s[nt][e] = p;
                    if (nt == 0 && (e & 1) == 0)  // the lane's first value of the row: the tile's l starts here
                        l[r] = !it ? p : kForm == 1 ? __fmaf_rn(l[r], cf[r], p) : __fadd_rn(__fmul_rn(l[r], cf[r]), p);
                    else
                        l[r] = __fadd_rn(l[r], p);
                } else {
                    const float p = in ? expf(__fsub_rn(s[nt][e], mn[r])) : 0.f;
                    s[nt][e] = p;
                    ts[r] = __fadd_rn(ts[r], p);
                }
            }
        if (!kForm) {
#pragma unroll
            for (int r = 0; r < 2; r++) {
                ts[r] = __fadd_rn(ts[r], __shfl_xor_sync(0xffffffffu, ts[r], 1));
                ts[r] = __fadd_rn(ts[r], __shfl_xor_sync(0xffffffffu, ts[r], 2));
                l[r] = __fadd_rn(__fmul_rn(l[r], cf[r]), ts[r]);
            }
        }
        if (!kForm || it) {
#pragma unroll
            for (int u = 0; u < 2 * kC; u++)
#pragma unroll
                for (int e = 0; e < 4; e++) acc[u][e] = __fmul_rn(acc[u][e], cf[e >> 1]);
        }
#pragma unroll
        for (int kc = 0; kc < kMmaKeys / 16; kc++) {
            const uint32_t a0 = kva_pack(bf16r(s[2 * kc][0]), bf16r(s[2 * kc][1])), a1 = kva_pack(bf16r(s[2 * kc][2]), bf16r(s[2 * kc][3]));
            const uint32_t a2 = kva_pack(bf16r(s[2 * kc + 1][0]), bf16r(s[2 * kc + 1][1])), a3 = kva_pack(bf16r(s[2 * kc + 1][2]), bf16r(s[2 * kc + 1][3]));
#pragma unroll
            for (int u = 0; u < 2 * kC; u++) {
                if (8 * u >= hd) break;
                const uint16_t *vr = vt + (8 * u + gr) * kVs + 16 * kc + 2 * t;
                kva_mma16816(acc[u], a0, a1, a2, a3, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
            }
        }
    }
    float inv[2];
    if (kForm) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 2));
            l[r] = __fadd_rn(l[r], __shfl_xor_sync(0xffffffffu, l[r], 1));
            inv[r] = l[r] == 0.f || l[r] != l[r] ? 1.f : __fdiv_rn(1.f, l[r]);
        }
    }
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) {
        const int d = 8 * u + 2 * t;
        if (d >= hd) break;
        if (l0) {
            float *y = o + (size_t)r0 * heads * hd + (size_t)h * hd + d;
            if (kForm) y[0] = bf16r(__fmul_rn(acc[u][0], inv[0])), y[1] = bf16r(__fmul_rn(acc[u][1], inv[0]));
            else y[0] = bf16r(__fdiv_rn(acc[u][0], l[0])), y[1] = bf16r(__fdiv_rn(acc[u][1], l[0]));
        }
        if (l1) {
            float *y = o + (size_t)r1 * heads * hd + (size_t)h * hd + d;
            if (kForm) y[0] = bf16r(__fmul_rn(acc[u][2], inv[1])), y[1] = bf16r(__fmul_rn(acc[u][3], inv[1]));
            else y[0] = bf16r(__fdiv_rn(acc[u][2], l[1])), y[1] = bf16r(__fdiv_rn(acc[u][3], l[1]));
        }
    }
}

template <int kC>
void kva_mma_launch(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, float scale, int mode, cudaStream_t st) {
    const dim3 grid((unsigned)(GRID(n, kMmaQ) + segs), (unsigned)heads);
    const float sl2 = (float)((double)scale * 1.4426950408889634074);  // FlashAttention's scale_softmax_log2: softmax_scale * M_LOG2E
    if (mode == 2) launch(kva_mma<kC, 0>, grid, 32 * kMmaWarps, 0, st, o, qkv, cu, segs, heads, hd, scale, sl2);
    else if (mode == 3) launch(kva_mma<kC, 1>, grid, 32 * kMmaWarps, 0, st, o, qkv, cu, segs, heads, hd, scale, sl2);
    else launch(kva_mma<kC, 2>, grid, 32 * kMmaWarps, 0, st, o, qkv, cu, segs, heads, hd, scale, sl2);
}

}  // namespace

extern "C" void stbl_qv_attention_tiled(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, int mode,
                                        cudaStream_t st) {
    if (hd > kRowsMaxHd || hd <= 0 || hd % 4) throw std::runtime_error("stbl_qv_attention_tiled: head dim " + std::to_string(hd));
    if (mode < 1 || mode > 4) throw std::runtime_error("stbl_qv_attention_tiled: mode " + std::to_string(mode) + " (1 to 4)");
    const float scale = (float)(1.0 / sqrt((double)hd));  // kv_attention's
    if (mode >= 2 && pbf) {
        switch ((hd + 15) / 16) {
            case 1: kva_mma_launch<1>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
            case 2: kva_mma_launch<2>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
            case 3: kva_mma_launch<3>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
            case 4: kva_mma_launch<4>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
            case 5: kva_mma_launch<5>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
            default: kva_mma_launch<6>(o, qkv, cu, segs, n, heads, hd, scale, mode, st); break;
        }
        return;
    }
    const dim3 grid((unsigned)(GRID(n, kRowsWarps) + segs), (unsigned)heads);
    if (pbf) launch(kva_rows<1>, grid, 32 * kRowsWarps, 0, st, o, qkv, cu, segs, heads, hd, scale);
    else launch(kva_rows<0>, grid, 32 * kRowsWarps, 0, st, o, qkv, cu, segs, heads, hd, scale);
}
