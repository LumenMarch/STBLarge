// DeepSeek-V4.1 vision attention (bidirectional over one image's patches) in the order and forms of the official default: PyTorch's
// F.scaled_dot_product_attention on BF16 CUDA tensors runs FlashAttention-2's forward kernel, built with UNFUSE_FMA; for head dim 64
// its tiles are 128 queries x 128 keys (run_mha_fwd_hdim64). q, k, v, o: BF16 [heads][n][hd], hd = 64. Per query row:
//   S       the MMA chain over head-dim chunks of 16 in order (mma.sync m16n8k16, fp32 from +0), unscaled
//   tiles   128 keys each, from the last (partial: keys past n are -inf) to the first
//   m       fmaxf over the tile's keys (each lane its values, then the quad: xor 1, xor 2); mn = fmaxf(m, tile max)
//   cf      tiles after the first: exp2f(fp32(m - mn) x sl2), sl2 = fp32(scale x log2 e), scale = 1 / sqrt(hd)
//   p       exp2f(fp32(S x sl2) - fp32(mn x sl2)) (+0 for keys past n; the second term +0 when mn is -inf)
//   l       each lane its own sum over its values in fragment order: the first tile p0 + p1 + ..., later tiles fma(l, cf, p0) + p1 + ...
//   acc     tiles after the first fp32(acc x cf), then the MMA chain over the tile's keys in chunks of 16 in order: A = bf16(p), B = V
//   o       l = (l + its lane xor 2) + its lane xor 1; o = bf16(acc x (1 / l)) (x 1 when l is 0 or NaN)
// The order of the sum inside one MMA instruction is the hardware's, the same instruction FlashAttention-2 issues. A block is 64
// queries of one head (4 warps of 16 rows; how rows are spread over warps does not change any row's arithmetic). Shared memory: K
// [key][dim] and V transposed [dim][key], BF16, rows padded by 8 so a warp's operand reads fall in distinct banks (35,840 B).
// The algorithm follows models/qwen4_exp/kernels_vattn.cu's kva_mma<kC, 1> (matched to FlashAttention-2 on the machine); this
// unit is DeepSeek's own and needs no cuBLAS.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include <stdexcept>
#include <string>

#include "models/deepseek_v41/vision_attn.h"

namespace {

constexpr int kWarps = 4, kQ = 16 * kWarps, kKeys = 128, kHd = 64, kC = kHd / 16;
constexpr int kKs = kHd + 8, kVs = kKeys + 8;

__device__ __forceinline__ void va_mma16816(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t va_bf16x2(float lo, float hi) {  // round each to BF16 (nearest even), lo in the low half
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
}

// Lane (gr, t) = (lane / 4, lane % 4): query rows gr and gr + 8 of its warp's 16, the m16n8k16 fragments' rows and columns.
__global__ void __launch_bounds__(32 * kWarps) k_vis_attn(uint16_t *o, const uint16_t *q, const uint16_t *k, const uint16_t *v, int n, float sl2) {
    __shared__ __align__(16) uint16_t ks[kKeys * kKs];  // K [key][dim]
    __shared__ __align__(16) uint16_t vt[kHd * kVs];    // V [dim][key]
    const int h = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
    const size_t hb = (size_t)h * n * kHd;
    const int r0 = blockIdx.x * kQ + 16 * warp + gr, r1 = r0 + 8;
    const bool l0 = r0 < n, l1 = r1 < n;
    const uint16_t *x0 = q + hb + (size_t)(l0 ? r0 : 0) * kHd, *x1 = q + hb + (size_t)(l1 ? r1 : 0) * kHd;
    uint32_t qa[kC][4];
#pragma unroll
    for (int c = 0; c < kC; c++) {
        const int ka = 16 * c + 2 * t, kb = ka + 8;
        qa[c][0] = l0 ? *(const uint32_t *)(x0 + ka) : 0u;
        qa[c][1] = l1 ? *(const uint32_t *)(x1 + ka) : 0u;
        qa[c][2] = l0 ? *(const uint32_t *)(x0 + kb) : 0u;
        qa[c][3] = l1 ? *(const uint32_t *)(x1 + kb) : 0u;
    }
    float acc[2 * kC][4];
#pragma unroll
    for (int u = 0; u < 2 * kC; u++) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const int tiles = (n + kKeys - 1) / kKeys;
    for (int it = 0; it < tiles; it++) {
        const int t0 = kKeys * (tiles - 1 - it), nk = min(kKeys, n - t0);
        __syncthreads();  // the tile before is read
        for (int x = threadIdx.x; x < kKeys * (kHd / 2); x += 32 * kWarps) {
            const int j = x / (kHd / 2), d = 2 * (x % (kHd / 2));
            uint32_t kk = 0u, vv = 0u;
            if (j < nk) {
                kk = *(const uint32_t *)(k + hb + (size_t)(t0 + j) * kHd + d);
                vv = *(const uint32_t *)(v + hb + (size_t)(t0 + j) * kHd + d);
            }
            *(uint32_t *)&ks[j * kKs + d] = kk;
            vt[d * kVs + j] = (uint16_t)(vv & 0xffffu);
            vt[(d + 1) * kVs + j] = (uint16_t)(vv >> 16);
        }
        __syncthreads();
        float s[kKeys / 8][4];
#pragma unroll
        for (int nt = 0; nt < kKeys / 8; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            const uint16_t *kr = ks + (8 * nt + gr) * kKs + 2 * t;
#pragma unroll
            for (int c = 0; c < kC; c++)
                va_mma16816(s[nt], qa[c][0], qa[c][1], qa[c][2], qa[c][3], *(const uint32_t *)(kr + 16 * c), *(const uint32_t *)(kr + 16 * c + 8));
        }
        float mt[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < kKeys / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bool in = 8 * nt + 2 * t + (e & 1) < nk;
                s[nt][e] = in ? s[nt][e] : -INFINITY;
                if (in) mt[e >> 1] = fmaxf(mt[e >> 1], s[nt][e]);
            }
        float cf[2], ms[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 1));
            mt[r] = fmaxf(mt[r], __shfl_xor_sync(0xffffffffu, mt[r], 2));
            const float mn = fmaxf(m[r], mt[r]);
            cf[r] = it ? exp2f(__fmul_rn(__fsub_rn(m[r], mn), sl2)) : 0.f;
            ms[r] = mn == -INFINITY ? 0.f : __fmul_rn(mn, sl2);
            m[r] = mn;
        }
#pragma unroll
        for (int nt = 0; nt < kKeys / 8; nt++)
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
        for (int kc = 0; kc < kKeys / 16; kc++) {
            const uint32_t a0 = va_bf16x2(s[2 * kc][0], s[2 * kc][1]), a1 = va_bf16x2(s[2 * kc][2], s[2 * kc][3]);
            const uint32_t a2 = va_bf16x2(s[2 * kc + 1][0], s[2 * kc + 1][1]), a3 = va_bf16x2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
#pragma unroll
            for (int u = 0; u < 2 * kC; u++) {
                const uint16_t *vr = vt + (8 * u + gr) * kVs + 16 * kc + 2 * t;
                va_mma16816(acc[u], a0, a1, a2, a3, *(const uint32_t *)vr, *(const uint32_t *)(vr + 8));
            }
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
        if (l0) *(uint32_t *)(o + hb + (size_t)r0 * kHd + d) = va_bf16x2(__fmul_rn(acc[u][0], inv[0]), __fmul_rn(acc[u][1], inv[0]));
        if (l1) *(uint32_t *)(o + hb + (size_t)r1 * kHd + d) = va_bf16x2(__fmul_rn(acc[u][2], inv[1]), __fmul_rn(acc[u][3], inv[1]));
    }
}

}  // namespace

void ds_vis_attention(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *o, int heads, int n, int hd, cudaStream_t st) {
    if (hd != kHd) throw std::runtime_error("deepseek_v41 vision attention: head dim " + std::to_string(hd) + " (64 only)");
    const float scale = (float)(1.0 / sqrt((double)hd));            // PyTorch's default softmax scale, as a float
    const float sl2 = (float)((double)scale * 1.4426950408889634074);  // FlashAttention's scale_softmax_log2: softmax_scale * M_LOG2E
    k_vis_attn<<<dim3((unsigned)((n + kQ - 1) / kQ), (unsigned)heads), 32 * kWarps, 0, st>>>(o, q, k, v, n, sl2);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("deepseek_v41 vision attention: ") + cudaGetErrorString(e));
}
