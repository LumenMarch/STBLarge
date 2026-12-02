// GLM-5.3-Flash: KDA (Kimi Delta Attention), Glm5NextTextLinearAttention in Transformers @ 671aa77, on its recurrent path
// (recurrent_kimi_delta_attention) for every position, decode and prefill alike (the reference prefills with the chunked
// algorithm, whose fp32 sums differ: Joy's decision 11-19, the recurrent path is the bit-for-bit baseline). The state stays in
// registers while one launch runs its positions in order, so n positions of one launch are n one-position launches bit for bit;
// the multi-position forward keeps its positions as records (k, g, v, beta) that the next launch folds into the committed state
// first (core/state_list.h kRecurrent: deferred commit, a rollback only changes how many are folded). A compile unit.
#include "ops/common.cuh"
#include "models/glm5_next/kernels.h"

namespace {

constexpr int kHd = 128;              // head dim the kernels take
constexpr int kRec = 3 * kHd + 4;     // a record: k [hd], g [hd], v [hd], beta, 3 pad

__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }
__device__ __forceinline__ float silu(float x) { return __fdiv_rn(x, __fadd_rn(1.f, expf(-x))); }

// Channel c (thread) of the convolution, positions in order.
__global__ void k_conv(float *out, float *ring, const float *x, const float *w, int ch, int kw, int n, int pos0, int R, int write) {
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= ch) return;
    float win[4], wc[4];
    for (int t = 0; t < kw; t++) wc[t] = w[(size_t)c * kw + t];
    for (int t = 0; t < kw - 1; t++) {
        const int p = pos0 - (kw - 1) + t;
        win[t] = p < 0 ? 0.f : ring[(size_t)(p % R) * ch + c];
    }
    const int blk = ch / 3, part = c / blk, cc = c % blk;  // x is [3][n][ch / 3] (q, k, v)
    for (int j = 0; j < n; j++) {
        const float xv = x[((size_t)part * n + j) * blk + cc];
        win[kw - 1] = xv;
        float a = 0.f;
        for (int t = 0; t < kw; t++) a = __fadd_rn(a, __fmul_rn(wc[t], win[t]));
        out[(size_t)j * ch + c] = bf16r(silu(bf16r(a)));  // F.conv1d in BF16 (fp32 sums, BF16 out), then silu in BF16
        for (int t = 0; t + 1 < kw; t++) win[t] = win[t + 1];
        if (write && j >= n - R) ring[(size_t)((pos0 + j) % R) * ch + c] = xv;
    }
}

__device__ __forceinline__ float sum128(float v, float *sh) {  // 128 threads, the 4 warps' sums in order
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    const float s = __fadd_rn(__fadd_rn(__fadd_rn(sh[0], sh[1]), sh[2]), sh[3]);
    __syncthreads();
    return s;
}

__global__ void k_prep(float *rec, float *qn, const float *qkv, const float *fb, const float *b, const float *A_log, const float *dt,
                       float lower, int heads) {
    pdl_wait();
    __shared__ float sh[4];
    const int h = blockIdx.x, j = blockIdx.y, i = threadIdx.x, HD = heads * kHd;
    const float *row = qkv + (size_t)j * 3 * HD;
    const float q = row[h * kHd + i], k = row[HD + h * kHd + i], v = row[2 * HD + h * kHd + i];
    const float nq = sqrtf(__fadd_rn(sum128(__fmul_rn(q, q), sh), 1e-6f));
    const float nk = sqrtf(__fadd_rn(sum128(__fmul_rn(k, k), sh), 1e-6f));
    float *r = rec + ((size_t)j * heads + h) * kRec;
    r[i] = __fdiv_rn(k, nk);
    const float g = __fadd_rn(fb[(size_t)j * HD + h * kHd + i], dt[h * kHd + i]);
    r[kHd + i] = __fmul_rn(lower, sigm(__fmul_rn(expf(A_log[h]), g)));
    r[2 * kHd + i] = v;
    if (i == 0) r[3 * kHd] = bf16r(sigm(b[(size_t)j * heads + h]));
    qn[((size_t)j * heads + h) * kHd + i] = __fmul_rn(__fdiv_rn(q, nq), 0.08838834764831845f);
}

// Block (head, 32 value columns); thread (key group kg = warp of 16 key rows, value column v = lane).
__global__ void __launch_bounds__(256) k_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o,
                                             int n, int commit, int write, int heads) {
    pdl_wait();
    __shared__ float kk[kHd], ge[kHd], qq[kHd], vv[32], part[8][33], beta;
    const int h = blockIdx.x, vs = blockIdx.y * 32, v = threadIdx.x & 31, kg = threadIdx.x >> 5;
    float *Sh = S + (size_t)h * kHd * kHd;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; i++) s[i] = Sh[(size_t)(kg * 16 + i) * kHd + vs + v];
    auto step = [&](const float *r, const float *q, int j) {  // r: this position's record of the head; q null: no output
        if (threadIdx.x < kHd) kk[threadIdx.x] = r[threadIdx.x], ge[threadIdx.x] = expf(r[kHd + threadIdx.x]);
        else if (q) qq[threadIdx.x - kHd] = q[threadIdx.x - kHd];
        if (threadIdx.x < 32) vv[threadIdx.x] = r[2 * kHd + vs + threadIdx.x];
        if (threadIdx.x == 0) beta = r[3 * kHd];
        __syncthreads();
        float pm = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] = __fmul_rn(s[i], ge[kg * 16 + i]);
            pm = __fadd_rn(pm, __fmul_rn(s[i], kk[kg * 16 + i]));
        }
        part[kg][v] = pm;
        __syncthreads();
        float m = 0.f;
        for (int w = 0; w < 8; w++) m = __fadd_rn(m, part[w][v]);
        const float d = __fmul_rn(__fsub_rn(vv[v], m), beta);
        __syncthreads();
        float po = 0.f;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            s[i] = __fadd_rn(s[i], __fmul_rn(kk[kg * 16 + i], d));
            if (q) po = __fadd_rn(po, __fmul_rn(s[i], qq[kg * 16 + i]));
        }
        if (q) {
            part[kg][v] = po;
            __syncthreads();
            if (kg == 0) {
                float a = 0.f;
                for (int w = 0; w < 8; w++) a = __fadd_rn(a, part[w][v]);
                o[((size_t)j * heads + h) * kHd + vs + v] = bf16r(a);
            }
        }
        __syncthreads();
    };
    for (int j = 0; j < fold; j++) step(rec_old + ((size_t)j * heads + h) * kRec, nullptr, j);
    if (write && fold > 0 && !commit)
#pragma unroll
        for (int i = 0; i < 16; i++) Sh[(size_t)(kg * 16 + i) * kHd + vs + v] = s[i];
    for (int j = 0; j < n; j++) step(rec_new + ((size_t)j * heads + h) * kRec, qn + ((size_t)j * heads + h) * kHd, j);
    if (write && commit && (fold > 0 || n > 0))
#pragma unroll
        for (int i = 0; i < 16; i++) Sh[(size_t)(kg * 16 + i) * kHd + vs + v] = s[i];
}

__global__ void k_gated_norm(float *out, const float *x, const float *gate, const float *w, int heads, float eps) {
    pdl_wait();
    __shared__ float sh[4];
    const int h = blockIdx.x, j = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t)j * heads + h) * kHd + i;
    const float xv = x[at];
    const float ss = sum128(__fmul_rn(xv, xv), sh);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kHd), eps));
    float y = __fmul_rn(w[i], __fmul_rn(xv, r));
    y = __fmul_rn(y, sigm(gate[at]));
    out[at] = bf16r(y);
}

}  // namespace

extern "C" {

int stbl_glm_kda_rec_row(int hd) { return hd == kHd ? kRec : 0; }

void stbl_glm_kda_conv(float *out, float *ring, const float *x, const float *w, int ch, int kw, int n, int pos0, int R, int write,
                       cudaStream_t st) {
    if (n > 0 && kw >= 1 && kw <= 4) launch(k_conv, GRID(ch, 256), 256, 0, st, out, ring, x, w, ch, kw, n, pos0, R, write);
}

void stbl_glm_kda_prep(float *rec, float *qn, const float *qkv, const float *fb, const float *b, const float *A_log, const float *dt,
                       float lower, int heads, int hd, int n, cudaStream_t st) {
    if (n > 0 && hd == kHd) launch(k_prep, dim3(heads, n), kHd, 0, st, rec, qn, qkv, fb, b, A_log, dt, lower, heads);
}

void stbl_glm_kda_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o, int n, int commit,
                      int write, int heads, int hd, cudaStream_t st) {
    if (hd != kHd || (fold <= 0 && n <= 0)) return;
    launch(k_rec, dim3(heads, kHd / 32), 256, 0, st, S, rec_old, fold, rec_new, qn, o, n, commit, write, heads);
}

void stbl_glm_gated_norm(float *out, const float *x, const float *gate, const float *w, int heads, int hd, float eps, int n,
                         cudaStream_t st) {
    if (n > 0 && hd == kHd) launch(k_gated_norm, dim3(heads, n), kHd, 0, st, out, x, gate, w, heads, eps);
}

}  // extern "C"
