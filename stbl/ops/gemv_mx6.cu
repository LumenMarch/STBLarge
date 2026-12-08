// split_engine.py: stbl/kernels.cu lines 2154-2301, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/gemv_mx6.cuh"
#include "ops/expert_cols.cuh"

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

extern "C" {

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
int stbl_gemv_mx6_v(float *y, const void *q6, const float *x, int rows, int all, int k, cudaStream_t st) {
    if (rows == all) return stbl_gemv_mx6_n(y, q6, x, (size_t)k, rows, k, 1, st);
    if (k % 512 || ((uintptr_t)x & 15) || rows < 32 || rows % 32 || rows > all) return 0;
    // stbl_gemv_mx6_n's kernel for one column with the copy's own row count (its planes' offsets); its blocks of 32 rows end at rows
    launch(k_gemv_mx6<1, 4>, GRID(rows, 32), 256, 0, st, y, (const uint8_t *)q6, x, (size_t)k, all, k);
    return 1;
}

}  // extern "C"
