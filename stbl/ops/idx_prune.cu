// Higham-certified 0-ULP sub-page indexer pruning for DeepSeek-V4.1 MXFP4 long-context DSA (STBL_IDX_PRUNE=1).
//
// Mathematical guarantee (0/512 top-k diffs, 0/2048 cand-block diffs, 0-ULP on every surviving key):
//   For every complete 64-key MXFP4 index page p (D = 128: NoPE [0..63] + RoPE [64..127]), we precompute:
//     - BF16 centroid c_p[0..127] of the 64 BF16-decoded MXFP4 keys (exact representation entering mma_bf16)
//     - Split Higham-certified ball radii (R_lo, R_hi) in FP64 covering both ||k - c_p||_2 and FP32 MMA slack gamma_132
//   Given query q [32, 128] and head weights w [32], for each page p we compute the exact BF16-monotone upper bound:
//     - For w_h >= 0: term_hi = bf16r(bf16r(max(nextafterf(dot_h + delta_h + slack, +inf), 0)) * w_h)
//     - For w_h <  0: term_hi = bf16r(bf16r(max(nextafterf(dot_h - delta_h - slack, -inf), 0)) * w_h)
//     - ub[y, p] = bf16r(nextafterf(sum_h term_hi + slack, +inf))
//   Because bf16r and ReLU are monotone and every FP32 dot/sum rounding error is bounded upward,
//   EVERY key k in page p satisfies score_exact(q, k) <= ub[y, p] with zero exception.
//   After scoring the top-K_seed pages (exact mma_bf16) to obtain threshold tau (exact 512th key score, or
//   min(2048th 8-key block max, 512th key score) at cand_layer), any page with strict ub[y, p] < tau is skipped
//   and written as -INF (strict '<' preserves exact lower-index tie-breaking); all surviving pages are scored
//   with the bit-identical mma_bf16 kernel. Unfinalized tail pages and non-finite pages have ub = +INF (never pruned).
#include "ops/common.cuh"
#include "ops/fp4_kv.cuh"
#include <cuda_bf16.h>
#include <math_constants.h>

namespace {

constexpr int kIdxPage = 64;
constexpr int kIdxHead = 32;
constexpr int kIdxDim  = 128;

__device__ __forceinline__ void idx_mma_bf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp_to_ord(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) b = 0xff800000u;  // NaN -> -inf
    if ((b << 1) == 0u) b = 0u;  // -0.0 == +0.0
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ float ord_to_fp(uint32_t o) {
    const uint32_t b = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
    return __uint_as_float(b);
}

// 1. Build BF16 centroids & FP64 Higham-certified split (NoPE/RoPE) radii for complete 64-key MXFP4 pages [p0, p1).
//    Grid: (p1 - p0), Block: 128 threads.
__global__ void k_idx_build_pages_fp4(uint16_t *__restrict__ page_c, float2 *__restrict__ page_r,
                                      const uint8_t *__restrict__ idx_k, int p0, int l2_on) {
    const int p = p0 + (int)blockIdx.x;
    const int tid = (int)threadIdx.x;  // 0..127 = dimension d
    const uint64_t pol = l2_pol_el(l2_on);

    __shared__ float sK[kIdxPage][kIdxDim];
    __shared__ float sC[kIdxDim];
    __shared__ int sNonFin;
    __shared__ double sRed[4];
    __shared__ double sRlo[kIdxPage], sRhi[kIdxPage];

    if (tid == 0) sNonFin = 0;
    __syncthreads();

    // Load all 64 MXFP4 keys decoded to exact BF16 values (matching k_sm121_index_score<true>)
    const int t_base = p * kIdxPage;
    double sum_d = 0.0;
    int bad = 0;
    for (int r = 0; r < kIdxPage; r++) {
        const uint8_t *kr = idx_k + (size_t)(t_base + r) * kIdxKFp4Bytes;
        const uint8_t byte = ld_u8_l2(kr + (tid >> 1), pol);
        const uint8_t nib = (tid & 1) ? (byte >> 4) : (byte & 0xfu);
        const float sc = e8m0(ld_u8_l2(kr + 64 + (tid >> 5), pol));
        const float v = __bfloat162float(__float2bfloat16_rn(kFp4[nib] * sc));
        sK[r][tid] = v;
        if (!isfinite(v)) bad = 1;
        sum_d += (double)v;
    }
    if (bad) atomicOr(&sNonFin, 1);

    const __nv_bfloat16 c_bf = __float2bfloat16_rn((float)(sum_d * (1.0 / (double)kIdxPage)));
    page_c[(size_t)p * kIdxDim + tid] = *(const uint16_t *)&c_bf;
    const float c_f = __bfloat162float(c_bf);
    sC[tid] = c_f;
    if (!isfinite(c_f)) atomicOr(&sNonFin, 1);
    __syncthreads();

    if (sNonFin) {
        if (tid == 0) page_r[p] = make_float2(CUDART_INF_F, CUDART_INF_F);
        return;
    }

    // Compute ||c_lo||_2 (dims 0..63) and ||c_hi||_2 (dims 64..127) in FP64
    const int warp = tid >> 5, lane = tid & 31;
    double cw = (double)c_f * (double)c_f;
    for (int off = 16; off > 0; off >>= 1) cw += __shfl_xor_sync(0xffffffffu, cw, off);
    if (lane == 0) sRed[warp] = cw;
    __syncthreads();
    const double c_lo_n = sqrt(sRed[0] + sRed[1]);
    const double c_hi_n = sqrt(sRed[2] + sRed[3]);

    // Higham FP32 dot/MMA rounding factor gamma_132 = 132 * 2^-24 / (1 - 132 * 2^-24)
    constexpr double kGamma132 = 7.867876e-6;

    // 4 warps process 64 keys (16 keys per warp; 2 warps per half -> actually 1 warp per key handles 32 dims x 2!)
    // Simple exact assignment: each key r is processed by 2 threads? Better: 128 threads = 2 groups of 64 (tid 0..63 = key r, lo; tid 64..127 = key r, hi)!
    const int r = tid & 63;
    const int half = tid >> 6;  // 0: dims 0..63, 1: dims 64..127
    const int d0 = half * 64;
    double diff2 = 0.0, knorm2 = 0.0;
    for (int d = 0; d < 64; d++) {
        const double kv = (double)sK[r][d0 + d];
        const double dv = kv - (double)sC[d0 + d];
        diff2 += dv * dv;
        knorm2 += kv * kv;
    }
    const double rad = sqrt(diff2) + kGamma132 * (sqrt(knorm2) + (half == 0 ? c_lo_n : c_hi_n));
    if (half == 0) sRlo[r] = rad;
    else sRhi[r] = rad;
    __syncthreads();

    if (tid == 0) {
        double m_lo = 0.0, m_hi = 0.0;
        for (int i = 0; i < kIdxPage; i++) {
            if (sRlo[i] > m_lo) m_lo = sRlo[i];
            if (sRhi[i] > m_hi) m_hi = sRhi[i];
        }
        // Conservative upward round so float radius strictly dominates FP64 value
        const float r_lo = nextafterf((float)(m_lo * (1.0 + 1e-5)), CUDART_INF_F);
        const float r_hi = nextafterf((float)(m_hi * (1.0 + 1e-5)), CUDART_INF_F);
        page_r[p] = make_float2(r_lo, r_hi);
    }
}

// 2. Certified BF16-monotone Higham page upper bound for all queries [0, gn) x pages [0, n_pages).
//    64x fewer CTAs than exhaustive scoring! Grid: (ceil(n_pages/64), ceil(gn/bq)), Block: 256.
__global__ void __launch_bounds__(256, 3)
k_idx_page_ub(float *__restrict__ ub, size_t ldub, const float *__restrict__ q, const float *__restrict__ w,
              const uint16_t *__restrict__ page_c, const float2 *__restrict__ page_r, const int *__restrict__ n,
              int gn, int n_pages, int n_built, int bq) {
    constexpr int H = kIdxHead, D = kIdxDim, BP = 64, STR = 136;
    const int p0 = (int)blockIdx.x * BP;
    const int q0 = (int)blockIdx.y * bq;
    const int q1 = min(gn, q0 + bq);

    int max_nk = 0;
    for (int y = q0; y < q1; y++) max_nk = max(max_nk, n[y]);
    if (p0 * kIdxPage >= max_nk) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wh = warp & 1, wk = warp >> 1;

    __shared__ __align__(16) __nv_bfloat16 sC[BP][STR];
    __shared__ __align__(16) __nv_bfloat16 sQ[H][STR];
    __shared__ float sRlo[BP], sRhi[BP];
    __shared__ float sW[H], sQlo[H], sQhi[H];
    __shared__ float sPart[BP], sPartAbs[BP];

    // Load 64 page centroids [64, 128] bf16 ONCE for all queries in [q0, q1)
#pragma unroll
    for (int it = 0; it < 8; it++) {
        const int idx = tid + it * 256;
        const int r = idx >> 5, c = (idx & 31) * 4;
        const int pg = p0 + r;
        uint64_t *dst = (uint64_t *)&sC[r][c];
        if (pg < n_built) {
            *dst = *(const uint64_t *)(page_c + (size_t)pg * D + c);
        } else {
            *dst = 0ull;
        }
    }
    if (tid < BP) {
        const int pg = p0 + tid;
        if (pg < n_built) {
            const float2 rr = page_r[pg];
            sRlo[tid] = rr.x;
            sRhi[tid] = rr.y;
        } else {
            sRlo[tid] = CUDART_INF_F;
            sRhi[tid] = CUDART_INF_F;
        }
    }

    for (int y = q0; y < q1; y++) {
        const int ny = n[y];
        if (p0 * kIdxPage >= ny) continue;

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

        // Compute exact L2 norms of BF16-converted Q halves [0..63] and [64..127] (32 heads x 2 halves = 64 items)
        if (tid < 64) {
            const int h = tid & 31;
            const int half = tid >> 5;
            const int c0 = half * 64;
            float s2 = 0.f;
            for (int c = 0; c < 64; c++) {
                const float v = __bfloat162float(sQ[h][c0 + c]);
                s2 = fmaf(v, v, s2);
            }
            const float rn = nextafterf(sqrtf(s2) * (1.f + 1e-5f), CUDART_INF_F);
            if (half == 0) sQlo[h] = rn;
            else sQhi[h] = rn;
        }
        __syncthreads();

        // Exact mma_bf16: dot(sQ[32, 128], sC[64, 128]^T)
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
                const uint32_t b0 = *(const uint32_t *)&sC[rk + g][ks + 2 * t];
                const uint32_t b1 = *(const uint32_t *)&sC[rk + g][ks + 2 * t + 8];
                idx_mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

        const int h0 = wh * 16 + g, h1 = h0 + 8;
        const float w0 = sW[h0], w1 = sW[h1];
        const float qlo0 = sQlo[h0], qhi0 = sQhi[h0];
        const float qlo1 = sQlo[h1], qhi1 = sQhi[h1];

        auto head_ub = [](float dot, float qlo, float qhi, float rlo, float rhi, float wh_val) -> float {
            if (!isfinite(rlo) || !isfinite(rhi) || !isfinite(dot) || !isfinite(wh_val)) return CUDART_INF_F;
            const float delta = qlo * rlo + qhi * rhi + 1e-5f;
            if (wh_val >= 0.f) {
                const float d_hi = nextafterf(dot + delta + fabsf(dot) * 1e-5f + 1e-6f, CUDART_INF_F);
                return bf16r(bf16r(fmaxf(d_hi, 0.f)) * wh_val);
            } else {
                const float d_lo = nextafterf(dot - delta - fabsf(dot) * 1e-5f - 1e-6f, -CUDART_INF_F);
                return bf16r(bf16r(fmaxf(d_lo, 0.f)) * wh_val);
            }
        };

        float sum4[4], abs4[4];
#pragma unroll
        for (int ni = 0; ni < 2; ni++) {
#pragma unroll
            for (int ci = 0; ci < 2; ci++) {
                const int pl = wk * 16 + ni * 8 + 2 * t + ci;
                const float rlo = sRlo[pl], rhi = sRhi[pl];
                const float t0_u = head_ub(acc[ni][ci],     qlo0, qhi0, rlo, rhi, w0);
                const float t1_u = head_ub(acc[ni][2 + ci], qlo1, qhi1, rlo, rhi, w1);
                float v = t0_u + t1_u;
                float av = fabsf(t0_u) + fabsf(t1_u);
                v  += __shfl_xor_sync(0xffffffffu, v, 4);   av += __shfl_xor_sync(0xffffffffu, av, 4);
                v  += __shfl_xor_sync(0xffffffffu, v, 8);   av += __shfl_xor_sync(0xffffffffu, av, 8);
                v  += __shfl_xor_sync(0xffffffffu, v, 16);  av += __shfl_xor_sync(0xffffffffu, av, 16);
                sum4[ni * 2 + ci] = v;
                abs4[ni * 2 + ci] = av;
            }
        }
        if (wh == 0 && g == 0) {
#pragma unroll
            for (int ni = 0; ni < 2; ni++)
#pragma unroll
                for (int ci = 0; ci < 2; ci++) {
                    sPart[wk * 16 + ni * 8 + 2 * t + ci]    = sum4[ni * 2 + ci];
                    sPartAbs[wk * 16 + ni * 8 + 2 * t + ci] = abs4[ni * 2 + ci];
                }
        }
        __syncthreads();
        if (wh == 1 && g == 0) {
            float *uy = ub + (size_t)y * ldub;
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
#pragma unroll
                for (int ci = 0; ci < 2; ci++) {
                    const int pl = wk * 16 + ni * 8 + 2 * t + ci;
                    const int pg = p0 + pl;
                    if (pg >= n_pages) continue;
                    const int k_start = pg * kIdxPage;
                    if (k_start >= ny) {
                        uy[pg] = -CUDART_INF_F;
                    } else if (k_start + kIdxPage > ny || pg >= n_built) {
                        uy[pg] = CUDART_INF_F;  // partial or unbuilt tail page: NEVER prune
                    } else {
                        const float s_tot = sPart[pl] + sum4[ni * 2 + ci];
                        const float a_tot = sPartAbs[pl] + abs4[ni * 2 + ci];
                        if (!isfinite(s_tot) || !isfinite(a_tot)) uy[pg] = CUDART_INF_F;
                        else uy[pg] = bf16r(nextafterf(s_tot + a_tot * 1e-5f + 1e-6f, CUDART_INF_F));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 3. Exact 4-pass 8-bit MSB radix selection of the top `seed_pages` pages per query (1 CTA per query, 256 threads).
__global__ void k_idx_select_seeds(uint8_t *__restrict__ mask, size_t ldm, const float *__restrict__ ub, size_t ldub,
                                   const int *__restrict__ n, int gn, int n_pages, int seed_pages, int min_prune_keys) {
    const int y = (int)blockIdx.x;
    if (y >= gn) return;
    const int tid = (int)threadIdx.x;
    const int ny = n[y];
    const int np_y = (ny + kIdxPage - 1) / kIdxPage;
    uint8_t *my = mask + (size_t)y * ldm;
    const float *uy = ub + (size_t)y * ldub;

    // Short query or not enough pages to benefit: mark all valid pages as seed (1) so every page scores once
    if (ny <= min_prune_keys || np_y <= seed_pages + 1) {
        for (int p = tid; p < n_pages; p += 256) my[p] = (p < np_y) ? 1u : 0u;
        return;
    }

    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRem;
    __shared__ int sTieBudget;

    if (tid == 0) { sPrefix = 0u; sRem = seed_pages; }
    __syncthreads();

    // 4-pass 8-bit radix selection of exact `seed_pages`-th largest ordinal among uy[0..np_y-1]
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - pass * 8;
        const uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = sPrefix;
        sHist[tid] = 0u;
        __syncthreads();
        for (int p = tid; p < np_y; p += 256) {
            const uint32_t o = fp_to_ord(uy[p]);
            if ((o & mask_hi) == pref) atomicAdd(&sHist[(o >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            const int rem = sRem;
            for (int b = 255; b >= 0; b--) {
                const int c = (int)sHist[b];
                if (acc + c >= rem) {
                    sPrefix = pref | ((uint32_t)b << shift);
                    sRem = rem - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }

    const uint32_t tau_ord = sPrefix;
    if (tid == 0) sTieBudget = sRem;
    __syncthreads();

    const int tail_p = (ny - 1) / kIdxPage;
    for (int p = tid; p < n_pages; p += 256) {
        if (p >= np_y) {
            my[p] = 0u;
            continue;
        }
        if (p == tail_p) {
            my[p] = 1u;
            continue;
        }
        const uint32_t o = fp_to_ord(uy[p]);
        if (o > tau_ord) {
            my[p] = 1u;
        } else if (o == tau_ord) {
            const int slot = atomicSub(&sTieBudget, 1);
            my[p] = (slot > 0) ? 1u : 0u;
        } else {
            my[p] = 0u;
        }
    }
}

// 4. Compute exact threshold tau from scored seed pages (mask == 1), then mark remaining pages (mask == 0)
//    with ub >= tau as mask = 2 (must score), leaving strict ub < tau as mask = 0 (certified 0-ULP pruned!).
//    Supports both topk-only (cand_blocks == 0) and cand_layer (cand_blocks > 0, cand_block == 8).
__global__ void k_idx_prune_by_tau(uint8_t *__restrict__ mask, size_t ldm, const float *__restrict__ ub, size_t ldub,
                                   const float *__restrict__ score, size_t lds, const int *__restrict__ n, int gn,
                                   int n_pages, int topk, int cand_block, int cand_blocks, int min_prune_keys,
                                   unsigned long long *__restrict__ stat_pruned,
                                   unsigned long long *__restrict__ stat_total) {
    const int y = (int)blockIdx.x;
    if (y >= gn) return;
    const int tid = (int)threadIdx.x;
    const int ny = n[y];
    const int np_y = (ny + kIdxPage - 1) / kIdxPage;
    if (ny <= min_prune_keys) return;

    uint8_t *my = mask + (size_t)y * ldm;
    const float *uy = ub + (size_t)y * ldub;
    const float *sy = score + (size_t)y * lds;

    __shared__ uint32_t sHist[256];
    __shared__ uint32_t sPrefix;
    __shared__ int sRem;
    __shared__ int sSeedCount;
    __shared__ int sSeedPages[512];  // up to 512 seed pages (32,768 keys)

    if (tid == 0) sSeedCount = 0;
    __syncthreads();

    // Collect indices of seed pages (mask == 1) in compact shared array
    for (int p = tid; p < np_y; p += 256) {
        if (my[p] == 1u) {
            const int idx = atomicAdd(&sSeedCount, 1);
            if (idx < 512) sSeedPages[idx] = p;
        }
    }
    __syncthreads();
    const int n_seeds = sSeedCount;
    // Safety fallback if seed count overflowed or all pages already scored
    if (n_seeds >= np_y || n_seeds > 512) {
        for (int p = tid; p < np_y; p += 256) if (my[p] == 0u) my[p] = 2u;
        return;
    }

    // Helper: 4-pass radix selection for exact k-th largest score among seed keys
    const int n_seed_keys = n_seeds * kIdxPage;
    if (tid == 0) { sPrefix = 0u; sRem = topk; }
    __syncthreads();
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - pass * 8;
        const uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t pref = sPrefix;
        sHist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_seed_keys; i += 256) {
            const int pg = sSeedPages[i >> 6];
            const int k = (pg << 6) + (i & 63);
            if (k < ny) {
                const uint32_t o = fp_to_ord(sy[k]);
                if ((o & mask_hi) == pref) atomicAdd(&sHist[(o >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            const int rem = sRem;
            for (int b = 255; b >= 0; b--) {
                const int c = (int)sHist[b];
                if (acc + c >= rem) {
                    sPrefix = pref | ((uint32_t)b << shift);
                    sRem = rem - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
    }
    uint32_t tau_ord = sPrefix;

    // If cand_layer (cand_blocks > 0 && cand_block == 8): also compute exact `cand_blocks`-th largest 8-key block max!
    if (cand_blocks > 0 && cand_block == 8 && ny > cand_blocks * cand_block) {
        const int n_seed_blks = n_seeds * (kIdxPage / 8);
        const int last_blk = (ny - 1) / 8;
        if (tid == 0) { sPrefix = 0u; sRem = cand_blocks; }
        __syncthreads();
        for (int pass = 0; pass < 4; pass++) {
            const int shift = 24 - pass * 8;
            const uint32_t mask_hi = (pass == 0) ? 0u : (~0u << (shift + 8));
            const uint32_t pref = sPrefix;
            sHist[tid] = 0u;
            __syncthreads();
            for (int bi = tid; bi < n_seed_blks; bi += 256) {
                const int pg = sSeedPages[bi >> 3];
                const int blk = (pg << 3) + (bi & 7);
                const int k0 = blk * 8;
                if (k0 < ny) {
                    float bmax = -CUDART_INF_F;
                    if (blk == last_blk) {
                        bmax = CUDART_INF_F;
                    } else {
                        const int k1 = min(ny, k0 + 8);
                        for (int k = k0; k < k1; k++) bmax = fmaxf(bmax, sy[k]);
                    }
                    const uint32_t o = fp_to_ord(bmax);
                    if ((o & mask_hi) == pref) atomicAdd(&sHist[(o >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                const int rem = sRem;
                for (int b = 255; b >= 0; b--) {
                    const int c = (int)sHist[b];
                    if (acc + c >= rem) {
                        sPrefix = pref | ((uint32_t)b << shift);
                        sRem = rem - acc;
                        break;
                    }
                    acc += c;
                }
            }
            __syncthreads();
        }
        if (sPrefix < tau_ord) tau_ord = sPrefix;
    }

    const float tau = ord_to_fp(tau_ord);

    // Mark every non-seed page with !(ub < tau) as mask = 2 (MUST score); strict ub < tau stays 0 (PRUNED!)
    unsigned int loc_pruned = 0u;
    for (int p = tid; p < np_y; p += 256) {
        if (my[p] == 0u) {
            const float u = uy[p];
            if (u < tau) {
                loc_pruned++;
            } else {
                my[p] = 2u;
            }
        }
    }
    if (stat_pruned && stat_total) {
        // Warp-reduce local pruned count
        for (int off = 16; off > 0; off >>= 1) loc_pruned += __shfl_xor_sync(0xffffffffu, loc_pruned, off);
        if ((tid & 31) == 0 && loc_pruned) atomicAdd(stat_pruned, (unsigned long long)loc_pruned);
        if (tid == 0) atomicAdd(stat_total, (unsigned long long)np_y);
    }
}

// 5. Masked exact SM121 MXFP4 indexer scorer — LITERAL BIT-IDENTICAL MMA + BF16 arithmetic to k_sm121_index_score<true>!
//    - target_flag == 1 (Phase 1, write_ninf == 0): scores only seed pages (mask == 1); CTAs with zero active queries exit immediately!
//    - target_flag == 2 (Phase 2, write_ninf == 1): scores surviving pages (mask == 2), blasts -INF for pruned pages (mask == 0),
//      leaves already-scored seed pages (mask == 1) untouched; skips loading sK if no query has mask == 2!
__global__ void __launch_bounds__(256, 3)
k_sm121_index_score_fp4_masked(float *__restrict__ score, size_t lds, const float *__restrict__ q,
                               const void *__restrict__ k_fp4, const float *__restrict__ w, const int *__restrict__ n,
                               const uint8_t *__restrict__ mask, size_t ldm, uint8_t target_flag, int write_ninf,
                               int gn, int bq, int l2_on) {
    constexpr int H = kIdxHead, D = kIdxDim, BK = kIdxPage, STR = 136;
    const uint64_t pol = l2_pol_el(l2_on);
    const int pg = (int)blockIdx.x;
    const int t0 = pg * BK;
    const int q0 = (int)blockIdx.y * bq;
    const int q1 = min(gn, q0 + bq);

    int max_nk = 0;
    int any_score = 0;
    int any_ninf = 0;
    for (int y = q0; y < q1; y++) {
        const int ny = n[y];
        if (t0 >= ny) continue;
        const uint8_t fl = mask[(size_t)y * ldm + pg];
        if (fl == target_flag) {
            any_score = 1;
            if (ny > max_nk) max_nk = ny;
        } else if (write_ninf && fl == 0u) {
            any_ninf = 1;
        }
    }
    if (!any_score && !any_ninf) return;

    const int tid = (int)threadIdx.x;

    // Fast path: NO query in [q0, q1) needs exact scoring on this page -> skip sK load completely, only blast -INF!
    if (!any_score) {
        if (tid < BK) {
            for (int y = q0; y < q1; y++) {
                const int ny = n[y];
                if (t0 + tid < ny && mask[(size_t)y * ldm + pg] == 0u)
                    score[(size_t)y * lds + t0 + tid] = -CUDART_INF_F;
            }
        }
        return;
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wh = warp & 1, wk = warp >> 1;

    __shared__ __align__(16) __nv_bfloat16 sK[BK][STR];
    __shared__ __align__(16) __nv_bfloat16 sQ[H][STR];
    __shared__ float sW[H];
    __shared__ float sPart[BK];

    // Load K_tile [64, 128] ONCE for all active queries in [q0, q1) (identical to k_sm121_index_score<true>)
#pragma unroll
    for (int it = 0; it < 8; it++) {
        const int idx = tid + it * 256;
        const int r = idx >> 5, c = (idx & 31) * 4;
        __nv_bfloat162 *dst2 = (__nv_bfloat162 *)&sK[r][c];
        if (t0 + r < max_nk) {
            fp4_idxk_load4_bf16((const uint8_t *)k_fp4 + (size_t)(t0 + r) * kIdxKFp4Bytes, c, dst2, pol);
        } else {
            const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
            dst2[0] = z; dst2[1] = z;
        }
    }

    for (int y = q0; y < q1; y++) {
        const int ny = n[y];
        if (t0 >= ny) continue;
        const uint8_t fl = mask[(size_t)y * ldm + pg];
        if (fl != target_flag) {
            if (write_ninf && fl == 0u && tid < BK && t0 + tid < ny)
                score[(size_t)y * lds + t0 + tid] = -CUDART_INF_F;
            continue;
        }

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
                idx_mma_bf16(acc[ni], a0, a1, a2, a3, b0, b1);
            }
        }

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

}  // namespace

void stbl_idx_build_pages_fp4(uint16_t *page_c, void *page_r, const void *idx_k, int p0, int p1, cudaStream_t st) {
    if (p1 <= p0) return;
    k_idx_build_pages_fp4<<<(unsigned)(p1 - p0), 128, 0, st>>>(
        page_c, (float2 *)page_r, (const uint8_t *)idx_k, p0, l2_policy_on());
}

void stbl_idx_score_fp4_pruned(float *score, size_t lds, const float *q, const void *k_fp4, const float *w,
                               const int *n, int maxn, int heads, int gn, int topk, int cand_block, int cand_blocks,
                               const uint16_t *page_c, const void *page_r, int n_built,
                               float *ub_buf, uint8_t *mask_buf, size_t ld_pages,
                               unsigned long long *stat_pruned, unsigned long long *stat_total, cudaStream_t st) {
    if (heads != kIdxHead || gn <= 0 || maxn <= 0) return;
    const int n_pages = (maxn + kIdxPage - 1) / kIdxPage;
    const int seed_pages = (cand_blocks > 0) ? min(512, (cand_blocks * cand_block) / kIdxPage + 64) : 16;
    const int min_prune_keys = (cand_blocks > 0) ? (cand_blocks * cand_block) : topk;
    const int l2_on = l2_policy_on();

    // 1. Higham BF16-monotone page upper bounds (64x fewer tiles!)
    const int n_ptiles = (n_pages + 63) / 64;
    const int bq_ub = (n_ptiles >= 32) ? 64 : (n_ptiles >= 16 ? 32 : 16);
    k_idx_page_ub<<<dim3((unsigned)n_ptiles, (unsigned)((gn + bq_ub - 1) / bq_ub)), 256, 0, st>>>(
        ub_buf, ld_pages, q, w, page_c, (const float2 *)page_r, n, gn, n_pages, n_built, bq_ub);

    // 2. Select top seed_pages by UB
    k_idx_select_seeds<<<(unsigned)gn, 256, 0, st>>>(
        mask_buf, ld_pages, ub_buf, ld_pages, n, gn, n_pages, seed_pages, min_prune_keys);

    // 3. Score ONLY seed pages (mask == 1) with bit-identical mma_bf16
    const int bq_sc = (n_pages >= 64) ? 64 : (n_pages >= 32 ? 32 : 16);
    const dim3 sc_grid((unsigned)n_pages, (unsigned)((gn + bq_sc - 1) / bq_sc));
    k_sm121_index_score_fp4_masked<<<sc_grid, 256, 0, st>>>(
        score, lds, q, k_fp4, w, n, mask_buf, ld_pages, 1u, 0, gn, bq_sc, l2_on);

    // 4. Derive certified exact threshold tau from seeds; mark ub >= tau as mask == 2, strict ub < tau stays 0
    k_idx_prune_by_tau<<<(unsigned)gn, 256, 0, st>>>(
        mask_buf, ld_pages, ub_buf, ld_pages, score, lds, n, gn, n_pages, topk, cand_block, cand_blocks,
        min_prune_keys, stat_pruned, stat_total);

    // 5. Score surviving pages (mask == 2) & write -INF for certified-pruned pages (mask == 0)
    k_sm121_index_score_fp4_masked<<<sc_grid, 256, 0, st>>>(
        score, lds, q, k_fp4, w, n, mask_buf, ld_pages, 2u, 1, gn, bq_sc, l2_on);
}
