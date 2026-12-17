// split_engine.py: stbl/kernels.cu lines 2302-2519, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/argmax.cuh"
#include "ops/gemv_mx6.cuh"
#include "ops/head_screen.cuh"
#include "ops/gumbel.cuh"

// ---- the drafts' output head screened by an MXFP4 copy of the FP8 copy (model.cu, STBL_DS_SCREEN) ----------------
// The draft's score of row r is S_r = L_r + B_r: L_r the FP8 copy's computed value (k_gemv_fp8_n / _cv arithmetic on the
// FP8-quantized input xq), B_r the markov bias; A_r is the MXFP4 copy's value (k_gemv_mxfp4_cv). cb[r] |xq| bounds
// |L_r - A_r| (Cauchy-Schwarz on |q8 - q4| plus the fp32 roundings), but that bound takes in most rows, so the window is
// c cb[r] |xq| (c < 1, not a proof): the rows whose A + B + c cb |xq| reaches the second-largest A + B - c cb |xq| are the
// candidates, computed exactly as the full head. The drafts only steer the verification; STBL_DS_SCREEN=2 counts the
// drafts where the full head disagrees (an offline replay: c = 0.05 already kept every top two).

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

// Gumbel-Max coupled draft screening (T > 0): exact same screening window scaled by invT + gcouple * Gumbel(Philox4x64).
__global__ void k_ds_lo_gumbel(float *part, const float *a, const float *bias, const float *cb, const float *xn, float c, int rows,
                               int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple) {
    pdl_wait();
    const float X = c * *xn;
    float v1 = -INFINITY, v2 = -INFINITY;
    for (int gi = blockIdx.x * blockDim.x + threadIdx.x; gi * 4 < rows; gi += gridDim.x * blockDim.x) {
        uint64_t w[4];
        stbl_philox4x64((uint64_t)gi + 1, (uint64_t)pos, k0, k1, w);
        for (int q = 0; q < 4 && gi * 4 + q < rows; q++) {
            const int r = gi * 4 + q;
            const float g = stbl_gumbel_f32(w[q]);
            const float lo = g == -INFINITY ? -INFINITY : (a[r] + bias[r] - ds_err(cb[r], X)) * invT + gcouple * g;
            top2_merge(v1, v2, lo, -INFINITY);
        }
    }
    for (int o = 16; o > 0; o >>= 1) top2_merge(v1, v2, __shfl_xor_sync(0xffffffffu, v1, o), __shfl_xor_sync(0xffffffffu, v2, o));
    __shared__ float s1[8], s2[8];
    if ((threadIdx.x & 31) == 0) s1[threadIdx.x / 32] = v1, s2[threadIdx.x / 32] = v2;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; i++) top2_merge(v1, v2, s1[i], s2[i]);
        part[2 * blockIdx.x] = v1, part[2 * blockIdx.x + 1] = v2;
    }
}

__global__ void k_ds_select_gumbel(int *cand, int *count, const float *part, int nparts, const float *a, const float *bias,
                                   const float *cb, const float *xn, float c, int rows, int cap,
                                   int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple) {
    pdl_wait();
    __shared__ float T;
    if (threadIdx.x == 0) {
        float v1 = -INFINITY, v2 = -INFINITY;
        for (int p = 0; p < nparts; p++) top2_merge(v1, v2, part[2 * p], part[2 * p + 1]);
        T = v2;
    }
    __syncthreads();
    const float X = c * *xn, t = T;
    for (int gi = blockIdx.x * blockDim.x + threadIdx.x; gi * 4 < rows; gi += gridDim.x * blockDim.x) {
        uint64_t w[4];
        stbl_philox4x64((uint64_t)gi + 1, (uint64_t)pos, k0, k1, w);
        for (int q = 0; q < 4 && gi * 4 + q < rows; q++) {
            const int r = gi * 4 + q;
            const float g = stbl_gumbel_f32(w[q]);
            const float hi = g == -INFINITY ? -INFINITY : (a[r] + bias[r] + ds_err(cb[r], X)) * invT + gcouple * g;
            if (hi >= t) {
                const int i = atomicAdd(count, 1);
                if (i < cap) cand[i] = r;
            }
        }
    }
}

__global__ void k_ds_rows_gumbel(float *val, const uint8_t *w, const uint8_t *scale, const float *x, const float *bias, int k,
                                 const int *cand, const int *count, int cap,
                                 int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple) {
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
        if (lane == 0) {
            const float g = stbl_gumbel_at(r, pos, k0, k1);
            val[i] = g == -INFINITY ? -INFINITY : (acc + bias[r]) * invT + gcouple * g;
        }
    }
}

__global__ void k_ds_rows_6_gumbel(float *val, const uint8_t *q6, int rows, const float *x, const float *bias, int k, const int *cand,
                                   const int *count, int cap, int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple) {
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
        if (lane == 0) {
            const float g = stbl_gumbel_at((int)r, pos, k0, k1);
            val[i] = g == -INFINITY ? -INFINITY : (acc + bias[r]) * invT + gcouple * g;
        }
    }
}

extern "C" {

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
void stbl_ds_screen_v(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *q6,
                      const float *x, const float *xnorm, float c, int rows, int all, int k, int cap, void *scratch,
                      cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    // int(rows), int(cap): passed as values, these calls get launch() instances of their own; sharing stbl_ds_screen's would
    // change how the compiler inlines them there (stbl_ds_screen is DeepSeek-V4.1's draft screen, every draft)
    launch(k_ds_lo, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, int(rows));
    launch(k_ds_select, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, int(cap));
    launch(k_ds_rows_6, 32, 256, 0, st, val, (const uint8_t *)q6, all, x, bias, k, cand, count, int(cap));  // the planes: all rows'
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, int(cap));
}
void stbl_ds_screen_gumbel(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *w,
                           const void *scale, const float *x, const float *xnorm, float c, int rows, int k, int cap, void *scratch,
                           int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple, cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    launch(k_ds_lo_gumbel, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, rows, pos, k0, k1, invT, gcouple);
    launch(k_ds_select_gumbel, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, cap, pos, k0, k1, invT, gcouple);
    if (!scale) launch(k_ds_rows_6_gumbel, 32, 256, 0, st, val, (const uint8_t *)w, rows, x, bias, k, cand, count, cap, pos, k0, k1, invT, gcouple);
    else launch(k_ds_rows_gumbel, 32, 256, 0, st, val, (const uint8_t *)w, (const uint8_t *)scale, x, bias, k, cand, count, cap, pos, k0, k1, invT, gcouple);
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, cap);
}
void stbl_ds_screen_v_gumbel(int *out, float *vals, int *count, const float *a, const float *bias, const float *cb, const void *q6,
                             const float *x, const float *xnorm, float c, int rows, int all, int k, int cap, void *scratch,
                             int64_t pos, uint64_t k0, uint64_t k1, float invT, float gcouple, cudaStream_t st) {
    float *part = (float *)scratch, *val = part + 2 * kScreenParts;
    int *cand = (int *)(val + cap);
    cudaMemsetAsync(count, 0, sizeof(int), st);
    launch(k_ds_lo_gumbel, kScreenParts, 256, 0, st, part, a, bias, cb, xnorm, c, int(rows), pos, k0, k1, invT, gcouple);
    launch(k_ds_select_gumbel, kScreenParts, 256, 0, st, cand, count, part, kScreenParts, a, bias, cb, xnorm, c, rows, int(cap), pos, k0, k1, invT, gcouple);
    launch(k_ds_rows_6_gumbel, 32, 256, 0, st, val, (const uint8_t *)q6, all, x, bias, k, cand, count, int(cap), pos, k0, k1, invT, gcouple);
    launch(k_ds_reduce, 1, 256, 0, st, out, vals, val, cand, count, int(cap));
}

}  // extern "C"
