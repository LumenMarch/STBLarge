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

// Thread t's partial of a block reduction with stride W over the n values h(i)^2, h(i) = x[i] or fp32(x[i] s[i]). vec 1: loads of
// kAcc consecutive values, accumulator a takes the values kAcc (t + jW) + a, j ascending (n a multiple of kAcc); vec 0: kAcc loads
// W apart, accumulator a takes t + (kAcc j + a) W, the tail from accumulator 0. The accumulators then combine 0, 1, 2, 3 in order.
__device__ float ik_thread_sumsq(const float *x, const float *s, int n, int t, int W, int vec, int fma) {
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

// The sum of the partials of the W H threads x + W y, to every thread. Within each of the H rows of W: a halving tree in shared
// memory (sm, max(W H, 32) floats) down to 32, then within the warp with offsets 1, 2, 4, ... (desc 0: thread 0 adds each aligned
// pair of halves, the lower first) or ..., 4, 2, 1 (desc 1: each thread adds the one `offset` above it, torch's block_x_reduce);
// then the rows' totals by a halving tree (torch's block_y_reduce, after block_x_reduce).
__device__ float ik_block_sum(float v, int W, int H, int desc, float *sm) {
    const int t = threadIdx.x, xi = t % W, yi = t / W;
    if (W > 32) {
        sm[t] = v;
        for (int off = W / 2; off >= 32; off >>= 1) {
            __syncthreads();
            if (xi < off && yi < H) {
                v = __fadd_rn(v, sm[t + off]);
                sm[t] = v;
            }
        }
    }
    const int wl = W < 32 ? W : 32;
    if (desc)
        for (int off = wl / 2; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    else
        for (int off = 1; off < wl; off <<= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
    __syncthreads();
    if (xi == 0 && yi < H) sm[yi] = v;
    for (int off = H / 2; off > 0; off >>= 1) {
        __syncthreads();
        if (t < off) sm[t] = __fadd_rn(sm[t], sm[t + off]);
    }
    __syncthreads();
    return sm[0];
}

// torch's launch shape (ATen/native/cuda/Reduce.cuh, setReduceConfig) for a reduction of `rows` fp32 rows of n values along the
// row: block width W, H rows of threads splitting one row's values (else 1), vectorized loads of 4 (vec). The row's values are
// contiguous in torch's tensor, or strided (still the fastest-striding reduced dimension, but not unit stride: no vector loads).
// Reductions that torch would split across blocks are not covered.
struct IkRed {
    int W, H, vec;
};

int ik_pow2_below(long long n) {
    int p = 1;
    while ((long long)p * 2 <= n) p *= 2;
    return p;
}

IkRed ik_torch_red(int rows, int n, int strided, const char *who) {
    constexpr int kMaxThreads = 512, kWarp = 32, kVec = 4;
    const int vec = !strided && n >= 128;
    if (vec && n % kVec) throw std::runtime_error(std::string(who) + ": torch's vectorized order needs rows of a multiple of 4, not " + std::to_string(n));
    const long long d0 = vec ? n / kVec : n;
    const int d0p = d0 < kMaxThreads ? ik_pow2_below(d0) : kMaxThreads, d1p = rows < kMaxThreads ? ik_pow2_below(rows) : kMaxThreads;
    int W = d0p < kWarp ? d0p : kWarp;
    const int H = d1p < kMaxThreads / W ? d1p : kMaxThreads / W;
    W = d0p < kMaxThreads / H ? d0p : kMaxThreads / H;
    const int per = (n + W - 1) / W, split = per >= (H * 16 < 256 ? H * 16 : 256);
    if (split && (n + W * H - 1) / (W * H) >= 256)
        throw std::runtime_error(std::string(who) + ": " + std::to_string(n) + " values a row, torch would reduce across blocks");
    return {W, split ? H : 1, vec};
}

// Block a row of max(W H, 32) threads; H > 1 or torch 1: torch's order (start x + W y, stride W H, halving trees).
__global__ void ik_rms(float *out, const float *x, const float *w, int dim, float inv_dim, float eps, int W, int H, int vec, int torch,
                       int round) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const int t = threadIdx.x;
    const float part = t < W * H ? ik_thread_sumsq(xr, nullptr, dim, t, W * H, vec, 0) : 0.f;
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ik_block_sum(part, W, H, torch, ik_sm), inv_dim), eps));
    float *o = out + (size_t)blockIdx.x * dim;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float hv = __fmul_rn(xr[c], r);
        if (w) hv = __fmul_rn(w[c], hv);
        o[c] = round ? bf16r(hv) : hv;
    }
}

__global__ void ik_l2clip(float *out, const float *x, const float *scale, int heads, int dim, float thr, int W, int H, int vec,
                          int torch, int fma, int recip, int round) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const float *sr = scale ? scale + (size_t)(blockIdx.x % heads) * dim : nullptr;
    const int t = threadIdx.x;
    const float part = t < W * H ? ik_thread_sumsq(xr, sr, dim, t, W * H, vec, fma) : 0.f;
    const float den = __fadd_rn(__fsqrt_rn(ik_block_sum(part, W, H, torch, ik_sm)), 1e-6f);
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
    if (order == 2) {  // torch.topk(sorted=False): those above the k-th key by id, then those equal to it by id
        const float kth = key[pick[k - 1]];
        int n = 0;
        for (int pass = 0; pass < 2; pass++)
            for (int e = 0; e < E && n < k; e++)
                if (pass ? key[e] == kth : key[e] > kth) {
                    int in = 0;
                    for (int j = 0; j < k; j++) in |= pick[j] == e;
                    if (in) p[n++] = e;
                }
    } else if (order == 1)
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
    } else if (sum_mode == 2) {  // torch's sum of k < 128 values: lane a < B = pow2 <= k adds a + B, ...; a halving tree over B
        int B = 1;
        while (B * 2 <= k) B *= 2;
        for (int a = 0; a < B; a++)
            for (int j = a + B; j < k; j += B) s[a] = __fadd_rn(s[a], s[j]);
        for (int half = B / 2; half >= 1; half /= 2)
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
                           int kpos0, int exact) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)heads * Sq * Sk) return;
    const int kk = (int)(i % Sk), q = (int)(i / Sk % Sq), h = (int)(i / ((size_t)Sk * Sq));
    const int dist = (qpos0 + q) - (kpos0 + kk);
    float acc = 0.f;
    if (dist >= 0 && dist < ext) {
        const float *r = rs + ((size_t)q * heads + h) * dr;
        if (exact) {  // the sum exact in fp64 (16 products of BF16 values), then one rounding to fp32
            double s = 0.;
            for (int d = 0; d < dr; d++) s += (double)r[d] * (double)proj[(size_t)d * ext + dist];
            acc = (float)s;
        } else {
            for (int d = 0; d < dr; d++) acc = fmaf(r[d], proj[(size_t)d * ext + dist], acc);
        }
        acc = bf16r(acc);
    }
    bias[i] = acc;
}

// One mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 onto c (lane g = lane / 4, t = lane % 4: a0 (row g, k 2t..2t+1),
// a1 (row g + 8), a2 (row g, k 2t + 8..), a3 (row g + 8, k 2t + 8..); b0 (k 2t.., column g), b1 (k 2t + 8..); c0 / c1 (row g,
// columns 2t, 2t + 1), c2 / c3 (row g + 8)); the lower k in the low half of a register.
__device__ __forceinline__ void ik_mma16816(float *c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Two BF16 values (held in fp32) as one register, lo in the low half.
__device__ __forceinline__ unsigned ik_bf2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// The table r P on the tensor cores as torch's BF16 matmul takes it (cuBLAS: FP32 accumulation from 0, k in chunks of 16 in
// order, one rounding to BF16), written straight into the bias [heads][Sq][Sk] at k = qpos - kpos0 - dist (the masked places
// are zeroed before). A warp a 16 x 8 tile: rows q heads + h of rs [Sq heads][dr], columns dist.
__global__ void ik_relbias_mma(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int dr, int ext, int qpos0,
                               int kpos0) {
    pdl_wait();
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4, R = Sq * heads;
    const int r0 = blockIdx.x * 16, c0 = blockIdx.y * 8;
    auto A = [&](int r, int k) { return r0 + r < R ? rs[(size_t)(r0 + r) * dr + k] : 0.f; };
    auto B = [&](int k, int n) { return c0 + n < ext ? proj[(size_t)k * ext + c0 + n] : 0.f; };
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < dr; k0 += 16)
        ik_mma16816(c, ik_bf2(A(g, k0 + 2 * t), A(g, k0 + 2 * t + 1)), ik_bf2(A(g + 8, k0 + 2 * t), A(g + 8, k0 + 2 * t + 1)),
                    ik_bf2(A(g, k0 + 2 * t + 8), A(g, k0 + 2 * t + 9)), ik_bf2(A(g + 8, k0 + 2 * t + 8), A(g + 8, k0 + 2 * t + 9)),
                    ik_bf2(B(k0 + 2 * t, g), B(k0 + 2 * t + 1, g)), ik_bf2(B(k0 + 2 * t + 8, g), B(k0 + 2 * t + 9, g)));
    for (int i = 0; i < 4; i++) {
        const int r = r0 + g + 8 * (i >> 1), dist = c0 + 2 * t + (i & 1);
        if (r >= R || dist >= ext) continue;
        const int q = r / heads, h = r % heads, kk = (qpos0 + q) - kpos0 - dist;
        if (kk >= 0 && kk < Sk) bias[((size_t)h * Sq + q) * Sk + kk] = bf16r(c[i]);
    }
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
    IkRed c{lanes, 1, vec};
    if (lanes <= 0) c = ik_torch_red(rows, dim, lanes < 0, "stbl_ik_rms");
    const int b = ik_width(c.W * c.H, "stbl_ik_rms");
    if (c.vec && dim % kAcc) throw std::runtime_error("stbl_ik_rms: vectorized loads need dim a multiple of 4, not " + std::to_string(dim));
    launch(ik_rms, rows, b, b * sizeof(float), st, out, x, w, dim, 1.f / (float)dim, eps, c.W, c.H, c.vec, int(lanes <= 0), round_bf16);
}

void stbl_ik_l2clip(float *out, const float *x, const float *scale, int rows, int heads, int dim, float thr, int lanes, int fma,
                    int recip, int round_bf16, cudaStream_t st) {
    if (rows <= 0) return;
    IkRed c{lanes, 1, 0};
    if (lanes == 0) c = ik_torch_red(rows, dim, 0, "stbl_ik_l2clip");
    const int b = ik_width(c.W * c.H, "stbl_ik_l2clip");
    if (heads <= 0) throw std::runtime_error("stbl_ik_l2clip: " + std::to_string(heads) + " heads");
    launch(ik_l2clip, rows, b, b * sizeof(float), st, out, x, scale, heads, dim, thr, c.W, c.H, c.vec, int(lanes == 0), fma, recip,
           round_bf16);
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
    if (k < 1 || k > kMaxTopK || k > E || (sum_mode == 1 && (k & (k - 1))))
        throw std::runtime_error("stbl_ik_route: top " + std::to_string(k) + " of " + std::to_string(E));
    launch(ik_route, rows, 256, (2 * (size_t)E + k) * sizeof(float), st, idx, w, scores, logits, bias, E, k, scale, order, sum_mode);
}

void stbl_ik_softcap(float *out, const float *x, size_t n, float cap, cudaStream_t st) {
    if (n) launch(ik_softcap, (unsigned)GRID(n, 256), 256, 0, st, out, x, n, ik_inv(cap), cap);
}

void stbl_ik_relbias(float *bias, const float *rs, const float *proj, int Sq, int Sk, int heads, int d_rel, int extent, int qpos0,
                     int kpos0, int mode, cudaStream_t st) {
    const size_t n = (size_t)heads * Sq * Sk;
    if (!n) return;
    if (mode != 1) {
        launch(ik_relbias, (unsigned)GRID(n, 256), 256, 0, st, bias, rs, proj, Sq, Sk, heads, d_rel, extent, qpos0, kpos0, int(mode == 2));
        return;
    }
    if (d_rel % 16) throw std::runtime_error("stbl_ik_relbias: the tensor-core table needs d_rel a multiple of 16, not " + std::to_string(d_rel));
    cudaMemsetAsync(bias, 0, n * sizeof(float), st);
    launch(ik_relbias_mma, dim3((unsigned)((Sq * heads + 15) / 16), (unsigned)((extent + 7) / 8)), 32, 0, st, bias, rs, proj, Sq, Sk, heads,
           d_rel, extent, qpos0, kpos0);
}

}  // extern "C"
