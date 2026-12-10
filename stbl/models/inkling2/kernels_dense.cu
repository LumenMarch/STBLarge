// Inkling 2: the dense part's elementwise and short-reduction operators (RMSNorm, the L2 clip and its position scale, the static
// and dynamic short convolutions, the router's choice and weights, the softcap, the relative position bias). Each follows the
// official forward (Transformers modeling_inkling2.py) operation by operation, with its rounding points: every product and sum
// is an explicit intrinsic (one rounding each, or an fma where the official one fuses). Sizes come from the arguments. A compile
// unit; the entry points are declared in models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

constexpr int kAcc = 4;  // accumulators a thread keeps in a reduction (its unrolled loads)

__device__ __forceinline__ float ik_sq(float h, float acc, int fma) { return fma ? fmaf(h, h, acc) : __fadd_rn(acc, __fmul_rn(h, h)); }

// Thread t's partial of a block reduction `W` wide over the n values h(i)^2, h(i) = x[i] or fp32(x[i] s[i]). vec 1: loads of kAcc
// consecutive values, accumulator a takes the values kAcc (t + jW) + a, j ascending (n a multiple of kAcc); vec 0: kAcc loads W
// apart, accumulator a takes t + (kAcc j + a) W, the tail from accumulator 0. The accumulators then combine 0, 1, 2, 3 in order.
__device__ float ik_thread_sumsq(const float *x, const float *s, int n, int W, int vec, int fma) {
    const int t = threadIdx.x;
    float acc[kAcc] = {0.f, 0.f, 0.f, 0.f};
    auto h = [&](int i) { return s ? __fmul_rn(x[i], s[i]) : x[i]; };
    if (vec) {
        for (int j = t; j * kAcc + kAcc - 1 < n; j += W)
            for (int a = 0; a < kAcc; a++) acc[a] = ik_sq(h(j * kAcc + a), acc[a], fma);
    } else {
        int i = t;
        for (; i + (kAcc - 1) * W < n; i += kAcc * W)
            for (int a = 0; a < kAcc; a++) acc[a] = ik_sq(h(i + a * W), acc[a], fma);
        for (int a = 0; a < kAcc && i < n; a++, i += W) acc[a] = ik_sq(h(i), acc[a], fma);
    }
    float v = acc[0];
    for (int a = 1; a < kAcc; a++) v = __fadd_rn(v, acc[a]);
    return v;
}

// The sum of the first W threads' partials, to every thread: a halving tree in shared memory (sm, max(W, 32) floats) down to 32,
// then within the warp with offsets 1, 2, 4, ... (thread 0 adds each aligned pair of halves, the lower first).
__device__ float ik_block_sum(float v, int W, float *sm) {
    const int t = threadIdx.x;
    if (W > 32) {
        sm[t] = v;
        for (int off = W / 2; off >= 32; off >>= 1) {
            __syncthreads();
            if (t < off) {
                v = __fadd_rn(v, sm[t + off]);
                sm[t] = v;
            }
        }
    }
    for (int off = 1; off < (W < 32 ? W : 32); off <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    __syncthreads();
    if (t == 0) sm[0] = v;
    __syncthreads();
    return sm[0];
}

// Block a row of max(W, 32) threads.
__global__ void ik_rms(float *out, const float *x, const float *w, int dim, float inv_dim, float eps, int W, int vec, int round) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const float part = (int)threadIdx.x < W ? ik_thread_sumsq(xr, nullptr, dim, W, vec, 0) : 0.f;
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ik_block_sum(part, W, ik_sm), inv_dim), eps));
    float *o = out + (size_t)blockIdx.x * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = __fmul_rn(xr[c], r);
        if (w) hv = __fmul_rn(w[c], hv);
        o[c] = round ? bf16r(hv) : hv;
    }
}

__global__ void ik_l2clip(float *out, const float *x, const float *scale, int heads, int dim, float thr, int W, int fma, int recip,
                          int round) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const float *sr = scale ? scale + (size_t)(blockIdx.x % heads) * dim : nullptr;
    const float part = (int)threadIdx.x < W ? ik_thread_sumsq(xr, sr, dim, W, 0, fma) : 0.f;
    const float den = __fadd_rn(__fsqrt_rn(ik_block_sum(part, W, ik_sm)), 1e-6f);
    const float f = fminf(recip ? __fmul_rn(__fdiv_rn(1.f, den), thr) : __fdiv_rn(thr, den), 1.f);
    float *o = out + (size_t)blockIdx.x * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        const float hv = __fmul_rn(sr ? __fmul_rn(xr[c], sr[c]) : xr[c], f);
        o[c] = round ? bf16r(hv) : hv;
    }
}

__global__ void ik_logscale(float *out, const float *x, int n, int per_pos, int pos0, float alpha, float inv_floor) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float r = fmaxf(__fmul_rn((float)(pos0 + i / per_pos + 1), inv_floor), 1.f);
    out[i] = bf16r(__fmul_rn(x[i], __fadd_rn(1.f, __fmul_rn(alpha, logf(r)))));
}

// Position p < 0 of the input: state row K - 1 + p, or none (no state: the official padded convolution skips the tap).
__device__ __forceinline__ bool ik_ctx(const float *x, const float *state, int p, int c, int C, int K, float &v) {
    if (p >= 0) v = x[(size_t)p * C + c];
    else if (state) v = state[(size_t)(K - 1 + p) * C + c];
    else return false;
    return true;
}

__global__ void ik_sconv(float *out, const float *x, const float *w, const float *state, int n, int C, int K, float inv, int fma) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * C) return;
    const int t = (int)(i / C), c = (int)(i % C);
    float acc = 0.f, v;
    for (int k = 0; k < K; k++)
        if (ik_ctx(x, state, t + k - (K - 1), c, C, K, v)) {
            const float wk = w[(size_t)c * K + k];
            acc = fma ? fmaf(wk, v, acc) : __fadd_rn(acc, __fmul_rn(wk, v));
        }
    out[i] = bf16r(__fmul_rn(__fadd_rn(acc, x[i]), inv));
}

constexpr int kMaxTaps = 8;

__global__ void ik_dconv(float *out, const float *x, const float *wdyn, const float *sw, const float *state, int n, int C, int heads,
                         int K, float inv, int pair) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * C) return;
    const int t = (int)(i / C), c = (int)(i % C), h = c / (C / heads);
    float p[kMaxTaps];
    for (int lag = 0; lag < K; lag++) {
        float v = 0.f;
        ik_ctx(x, state, t - lag, c, C, K, v);  // no state: the official zero padding
        p[lag] = __fmul_rn(v, __fadd_rn(sw[(size_t)lag * C + c], wdyn[((size_t)t * heads + h) * K + lag]));
    }
    if (pair) {
        for (int s = 1; s < K; s <<= 1)
            for (int a = 0; a + s < K; a += 2 * s) p[a] = __fadd_rn(p[a], p[a + s]);
    } else {
        for (int lag = 1; lag < K; lag++) p[0] = __fadd_rn(p[0], p[lag]);
    }
    out[i] = bf16r(__fmul_rn(__fadd_rn(p[0], x[i]), inv));
}

// The new state: the last K - 1 rows of [state; x], a thread a channel (it reads its K - 1 values before writing them).
__global__ void ik_conv_state(float *state, const float *x, int n, int C, int K) {
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float v[kMaxTaps];
    for (int j = 0; j < K - 1; j++) {
        v[j] = 0.f;
        ik_ctx(x, state, n + j - (K - 1), c, C, K, v[j]);
    }
    for (int j = 0; j < K - 1; j++) state[(size_t)j * C + c] = v[j];
}

constexpr int kMaxTopK = 32;

// Block a row of 256 threads; shared: scores and keys (2E floats), then the picks.
__global__ void ik_route(int *idx, float *wout, float *scores, const float *logits, const float *bias, int E, int k, float scale,
                         int order, int sum_mode) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    float *sc = ik_sm, *key = ik_sm + E;
    int *pick = (int *)(ik_sm + 2 * E);
    const float *lr = logits + (size_t)blockIdx.x * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float s = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-lr[e])));
        sc[e] = s;
        key[e] = __fadd_rn(s, bias ? bias[e] : 0.f);
        if (scores) scores[(size_t)blockIdx.x * E + e] = s;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int rank = 0;
        for (int j = 0; j < E && rank < k; j++) rank += key[j] > key[e] || (key[j] == key[e] && j < e);
        if (rank < k) pick[rank] = e;
    }
    __syncthreads();
    if (threadIdx.x) return;
    int p[kMaxTopK];
    float wv[kMaxTopK];
    for (int j = 0; j < k; j++) p[j] = pick[j];
    if (order == 1)
        for (int j = 1; j < k; j++)
            for (int a = j; a > 0 && p[a - 1] > p[a]; a--) {
                const int tmp = p[a];
                p[a] = p[a - 1], p[a - 1] = tmp;
            }
    for (int j = 0; j < k; j++) wv[j] = sc[p[j]];
    float s[kMaxTopK];
    for (int j = 0; j < k; j++) s[j] = wv[j];
    if (sum_mode == 1) {
        for (int st = 1; st < k; st <<= 1)
            for (int a = 0; a + st < k; a += 2 * st) s[a] = __fadd_rn(s[a], s[a + st]);
    } else if (sum_mode == 2) {
        for (int half = k / 2; half >= 1; half /= 2)
            for (int a = 0; a < half; a++) s[a] = __fadd_rn(s[a], s[a + half]);
    } else {
        for (int j = 1; j < k; j++) s[0] = __fadd_rn(s[0], s[j]);
    }
    const float den = __fadd_rn(s[0], 1e-20f);
    for (int j = 0; j < k; j++) {
        idx[(size_t)blockIdx.x * k + j] = p[j];
        wout[(size_t)blockIdx.x * k + j] = __fmul_rn(__fdiv_rn(wv[j], den), scale);
    }
}

__global__ void ik_softcap(float *out, const float *x, size_t n, float inv, float cap) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = __fmul_rn(tanhf(__fmul_rn(x[i], inv)), cap);
}

__global__ void ik_relbias(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int dr, int ext, int qpos0,
                           int kpos0) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)heads * Sq * Sk) return;
    const int kk = (int)(i % Sk), q = (int)(i / Sk % Sq), h = (int)(i / ((size_t)Sk * Sq));
    const int dist = (qpos0 + q) - (kpos0 + kk);
    float acc = 0.f;
    if (dist >= 0 && dist < ext) {
        const float *r = rs + ((size_t)q * heads + h) * dr;
        for (int d = 0; d < dr; d++) acc = fmaf(r[d], proj[(size_t)d * ext + dist], acc);
        acc = bf16r(acc);
    }
    bias[i] = acc;
}

int ik_width(int lanes, const char *who) {
    if (lanes < 1 || lanes > 1024 || (lanes & (lanes - 1)))
        throw std::runtime_error(std::string(who) + ": reduction width " + std::to_string(lanes) + " is not a power of two up to 1024");
    return lanes < 32 ? 32 : lanes;
}

float ik_inv(double d) { return 1.f / (float)d; }  // fp32(1 / fp32(d)): a tensor divided by a Python float, as torch does it

}  // namespace

extern "C" {

void stbl_ik_rms(float *out, const float *x, const float *w, int rows, int dim, float eps, int lanes, int vec, int round_bf16,
                 cudaStream_t st) {
    if (rows <= 0) return;
    const int b = ik_width(lanes, "stbl_ik_rms");
    if (vec && dim % kAcc) throw std::runtime_error("stbl_ik_rms: vectorized loads need dim a multiple of 4, not " + std::to_string(dim));
    launch(ik_rms, rows, b, b * sizeof(float), st, out, x, w, dim, 1.f / (float)dim, eps, lanes, vec, round_bf16);
}

void stbl_ik_l2clip(float *out, const float *x, const float *scale, int rows, int heads, int dim, float thr, int lanes, int fma,
                    int recip, int round_bf16, cudaStream_t st) {
    if (rows <= 0) return;
    const int b = ik_width(lanes, "stbl_ik_l2clip");
    if (heads <= 0) throw std::runtime_error("stbl_ik_l2clip: " + std::to_string(heads) + " heads");
    launch(ik_l2clip, rows, b, b * sizeof(float), st, out, x, scale, heads, dim, thr, lanes, fma, recip, round_bf16);
}

void stbl_ik_logscale(float *out, const float *x, int n, int per_pos, int pos0, float alpha, int n_floor, cudaStream_t st) {
    if (n <= 0) return;
    if (per_pos <= 0 || n_floor <= 0) throw std::runtime_error("stbl_ik_logscale: values a position and the floor must be positive");
    launch(ik_logscale, GRID(n, 256), 256, 0, st, out, x, n, per_pos, pos0, alpha, ik_inv(n_floor));
}

void stbl_ik_sconv(float *out, float *state, const float *x, const float *w, int n, int C, int K, int fma, cudaStream_t st) {
    if (n <= 0) return;
    if (K < 1 || K > kMaxTaps) throw std::runtime_error("stbl_ik_sconv: kernel size " + std::to_string(K));
    launch(ik_sconv, (unsigned)GRID((size_t)n * C, 256), 256, 0, st, out, x, w, (const float *)state, n, C, K, ik_inv(sqrt(K + 1.0)), fma);
    if (state && K > 1) launch(ik_conv_state, GRID(C, 256), 256, 0, st, state, x, n, C, K);
}

void stbl_ik_dconv(float *out, float *state, const float *x, const float *wdyn, const float *static_w, int n, int C, int heads, int K,
                   int pair, cudaStream_t st) {
    if (n <= 0) return;
    if (K < 1 || K > kMaxTaps || (pair && (K & (K - 1))) || heads <= 0 || C % heads)
        throw std::runtime_error("stbl_ik_dconv: kernel size " + std::to_string(K) + ", " + std::to_string(heads) + " heads of " +
                                 std::to_string(C) + " channels");
    launch(ik_dconv, (unsigned)GRID((size_t)n * C, 256), 256, 0, st, out, x, wdyn, static_w, (const float *)state, n, C, heads, K,
           ik_inv(sqrt(2.0 * K + 1.0)), pair);
    if (state && K > 1) launch(ik_conv_state, GRID(C, 256), 256, 0, st, state, x, n, C, K);
}

void stbl_ik_route(int *idx, float *w, float *scores, const float *logits, const float *bias, int rows, int E, int k, float scale,
                   int order, int sum_mode, cudaStream_t st) {
    if (rows <= 0) return;
    if (k < 1 || k > kMaxTopK || k > E || (sum_mode && (k & (k - 1))))
        throw std::runtime_error("stbl_ik_route: top " + std::to_string(k) + " of " + std::to_string(E));
    launch(ik_route, rows, 256, (2 * (size_t)E + k) * sizeof(float), st, idx, w, scores, logits, bias, E, k, scale, order, sum_mode);
}

void stbl_ik_softcap(float *out, const float *x, size_t n, float cap, cudaStream_t st) {
    if (n) launch(ik_softcap, (unsigned)GRID(n, 256), 256, 0, st, out, x, n, ik_inv(cap), cap);
}

void stbl_ik_relbias(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int d_rel, int extent, int qpos0,
                     int kpos0, cudaStream_t st) {
    const size_t n = (size_t)heads * Sq * Sk;
    if (n) launch(ik_relbias, (unsigned)GRID(n, 256), 256, 0, st, bias, rs, proj, Sq, Sk, heads, d_rel, extent, qpos0, kpos0);
}

}  // extern "C"
