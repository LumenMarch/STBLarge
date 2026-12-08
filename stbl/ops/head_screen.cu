// split_engine.py: stbl/kernels.cu lines 2035-2153, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/argmax.cuh"
#include "ops/head_screen.cuh"
#include "core/head_rows.h"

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

extern "C" {

void stbl_head_bound(float *cb, const void *w, const void *q, const void *scale, int rows, int k, cudaStream_t st) {
    launch(k_head_bound, GRID(rows, 8), 256, 0, st, cb, (const __nv_bfloat16 *)w, (const uint8_t *)q, (const uint8_t *)scale, rows, k);
}
size_t stbl_head_screen_scratch(int n, int cap) {
    return (size_t)n * (2 * cap * 4 + kScreenParts * 4 + 8) + 256;
}
void stbl_head_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n,
                      int cap, void *scratch, cudaStream_t st) {
    if (stbl_hb_screen(out, z, cb, w, x, rows, k, n, cap, scratch, st)) return;  // the BF16 output head (ops/head_bf16.cu)
    if (stbl_hr_screen(out, z, cb, w, x, rows, k, n, cap, scratch, st)) return;  // STBL_HEAD_ROWS: the rows from the drive (core/head_rows.cpp)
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
void stbl_norm_ru(float *out, const float *x, int n, int k, cudaStream_t st) { launch(k_norm_ru, n, 256, 0, st, out, x, k); }
// STBL_HEAD_ROWS (core/head_rows.cpp): stbl_head_screen's launches in two parts, the candidates (with where the scratch keeps
// count, cand and val) and the candidates' values and the argmax, those on rows w[cand_w[j][i]] (cand for the row numbers).
void stbl_head_screen_sel(const float *z, const float *cb, const float *x, int rows, int k, int n, int cap, void *scratch,
                          cudaStream_t st, int **count_out, int **cand_out, float **val_out) {
    float *part = (float *)scratch;
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    launch(k_norm_ru, n, 256, 0, st, xn, x, k);
    launch(k_screen_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
    launch(k_screen_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    *count_out = count, *cand_out = cand, *val_out = val;
}
void stbl_head_screen_fin(int *out, float *val, const void *w, const float *x, int k, const int *cand_w, const int *cand,
                          const int *count, int n, int cap, cudaStream_t st) {
    launch(k_screen_rows, dim3(32, n), 256, 0, st, val, (const __nv_bfloat16 *)w, x, k, cand_w, count, cap);
    launch(k_screen_reduce, n, 256, 0, st, out, val, cand, count, cap);
}

}  // extern "C"
