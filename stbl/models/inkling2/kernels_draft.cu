// Inkling 2: the draft head's own kernels (the DSpark block of mtp.safetensors; models/inkling2/drafter.cu runs them with the shared
// BF16 GEMV for its projections). The definition is vLLM's vllm/models/inkling2/nvidia/dspark.py and ops/dspark.py (main a5fa251,
// Apache-2.0), read, not copied. A draft only picks what gets verified, so these are fp32 in a plain order (BF16 rounding where
// that reference rounds), not bit for bit to it. A compile unit; the entry points are declared in models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

// The sum of v over the block's 256 threads (every thread gets it).
__device__ float dk_sum(float *red, float v) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float dk_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// One block a position: out = rms(sum_j alpha[j] f[j]; w), f the position's nf features [nf][dim] (fp32 math).
__global__ void dk_mix_rms(float *out, const float *f, const float *alpha, const float *w, int nf, int dim, float eps, int round) {
    pdl_wait();
    __shared__ float red[256];
    const int j = blockIdx.x, t = threadIdx.x;
    const float *fj = f + (size_t)j * nf * dim;
    float *o = out + (size_t)j * dim, ss = 0.f;
    for (int d = t; d < dim; d += 256) {
        float v = 0.f;
        for (int i = 0; i < nf; i++) v += alpha[i] * fj[(size_t)i * dim + d];
        o[d] = v, ss += v * v;
    }
    const float r = rsqrtf(dk_sum(red, ss) / dim + eps);
    for (int d = t; d < dim; d += 256) o[d] = round ? bf16r(o[d] * r * w[d]) : o[d] * r * w[d];
}

// One block a row: s = (res ? res + x : x); out = BF16(rms(s) w); res = BF16(s) (the reference's fused add + RMSNorm: the norm of
// the unrounded sum, the residual kept in BF16). res null: out = BF16(rms(x) w).
__global__ void dk_add_rms(float *out, float *res, const float *x, const float *w, int dim, float eps) {
    pdl_wait();
    __shared__ float red[256];
    const int j = blockIdx.x, t = threadIdx.x;
    const float *xj = x + (size_t)j * dim;
    float *rj = res ? res + (size_t)j * dim : nullptr, *o = out + (size_t)j * dim, ss = 0.f;
    for (int d = t; d < dim; d += 256) {
        const float v = rj ? rj[d] + xj[d] : xj[d];
        o[d] = v, ss += v * v;
    }
    const float r = rsqrtf(dk_sum(red, ss) / dim + eps);
    for (int d = t; d < dim; d += 256) {
        const float v = o[d];
        if (rj) rj[d] = bf16r(v);
        o[d] = bf16r(v * r * w[d]);
    }
}

// One block a (position, head): x [n][heads][hd] in place: (w: rms over the head's hd values times w, then rounded to BF16), then
// neox RoPE at position pos0 + j (the first half paired with the second; inv frequency theta^(-2i / hd), angles in fp64), rounded
// to BF16 (the reference stores the rotated rows in BF16).
__global__ void dk_head_norm_rope(float *x, const float *w, int heads, int hd, int pos0, double theta, float eps) {
    pdl_wait();
    __shared__ float red[256];
    const int j = blockIdx.x / heads, t = threadIdx.x;
    float *v = x + (size_t)blockIdx.x * hd;
    if (w) {
        float ss = 0.f;
        for (int d = t; d < hd; d += 256) ss += v[d] * v[d];
        const float r = rsqrtf(dk_sum(red, ss) / hd + eps);
        for (int d = t; d < hd; d += 256) v[d] = bf16r(v[d] * r * w[d]);
        __syncthreads();
    }
    const int half = hd / 2;
    for (int i = t; i < half; i += 256) {
        const double ang = (double)(pos0 + j) * pow(theta, -2.0 * i / hd);
        const float c = (float)cos(ang), s = (float)sin(ang), a = v[i], b = v[i + half];
        v[i] = bf16r(a * c - b * s), v[i + half] = bf16r(b * c + a * s);
    }
}

// fp32 rows src [n][width] into BF16 rows of dst: position p0 + j at row (p0 + j) % ring (ring 0: row p0 + j).
__global__ void dk_rows_bf16(uint16_t *dst, const float *src, int width, int p0, int ring) {
    pdl_wait();
    const int j = blockIdx.x;
    const long p = (long)p0 + j;
    uint16_t *o = dst + (size_t)(ring ? p % ring : p) * width;
    for (int d = threadIdx.x; d < width; d += 256) o[d] = __float_as_uint(bf16r(src[(size_t)j * width + d])) >> 16;
}

constexpr int kAttnWarps = 4;

// One block a (query, head), kAttnWarps warps, hd = 32 per lane-slot x (1 .. 4): softmax(q . k / sqrt(hd)) v over the context keys
// kc / vc (BF16 [row][kvh][hd]) at positions p0 .. p1 - 1 (row p % ring, ring 0: row p) and then the block's own nb keys kb / vb
// (fp32 [nb][kvh][hd]; bidirectional: every query sees all of them); o [nq][heads][hd]. Each warp takes every kAttnWarps-th key
// with an online softmax of its own; the warps' parts are merged at the end. fp32.
__global__ void dk_attn(float *o, const float *q, const uint16_t *kc, const uint16_t *vc, int p0, int p1, int ring, const float *kb,
                        const float *vb, int nb, int heads, int kvh, int hd) {
    pdl_wait();
    __shared__ float sm[kAttnWarps][2 + 128];
    const int qi = blockIdx.x / heads, h = blockIdx.x % heads, kh = h / (heads / kvh), lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int per = hd / 32;  // values a lane holds (hd a multiple of 32, <= 128)
    float qv[4], acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float sc = rsqrtf((float)hd);
    for (int i = 0; i < per; i++) qv[i] = q[((size_t)qi * heads + h) * hd + lane + 32 * i];
    float mx = -INFINITY, l = 0.f;
    const int nc = p1 - p0, nk = nc + nb;
    for (int i = wp; i < nk; i += kAttnWarps) {
        float kv[4], vv[4], dot = 0.f;
        if (i < nc) {
            const long p = (long)p0 + i;
            const size_t base = ((size_t)(ring ? p % ring : p) * kvh + kh) * hd;
            for (int r = 0; r < per; r++) kv[r] = dk_bf(kc[base + lane + 32 * r]), vv[r] = dk_bf(vc[base + lane + 32 * r]);
        } else {
            const size_t base = ((size_t)(i - nc) * kvh + kh) * hd;
            for (int r = 0; r < per; r++) kv[r] = kb[base + lane + 32 * r], vv[r] = vb[base + lane + 32 * r];
        }
        for (int r = 0; r < per; r++) dot += qv[r] * kv[r];
        const float s = warp_sum(dot) * sc, mn = fmaxf(mx, s), c = expf(mx - mn), e = expf(s - mn);
        l = l * c + e;
        for (int r = 0; r < per; r++) acc[r] = acc[r] * c + e * vv[r];
        mx = mn;
    }
    if (lane == 0) sm[wp][0] = mx, sm[wp][1] = l;
    for (int r = 0; r < per; r++) sm[wp][2 + lane + 32 * r] = acc[r];
    __syncthreads();
    if (wp) return;
    float M = -INFINITY;
    for (int w = 0; w < kAttnWarps; w++) M = fmaxf(M, sm[w][0]);
    float L = 0.f, out[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < kAttnWarps; w++) {
        if (sm[w][0] == -INFINITY) continue;  // a warp with no key
        const float f = expf(sm[w][0] - M);
        L += sm[w][1] * f;
        for (int r = 0; r < per; r++) out[r] += sm[w][2 + lane + 32 * r] * f;
    }
    for (int r = 0; r < per; r++) o[((size_t)qi * heads + h) * hd + lane + 32 * r] = out[r] / L;
}

// silu(g) u in fp32 (precise exp and division), rounded to BF16 once.
__global__ void dk_silu_mul(float *out, const float *g, const float *u, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = bf16r(__fdiv_rn(g[i], 1.f + expf(-g[i])) * u[i]);
}

// The recurrent head's gate on raw = raw + raw2 [3r] (fp32, then rounded to BF16), each op rounded to BF16 as the reference's torch
// ops: g = sigmoid, state = BF16(BF16(g s) + BF16(BF16(1 - g) tanh(c))), latent = BF16(tanh(o)).
__global__ void dk_markov_gate(float *state, float *latent, const float *raw, const float *raw2, int r) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= r) return;
    auto in = [&](int k) { return bf16r(raw2 ? raw[k * r + i] + raw2[k * r + i] : raw[k * r + i]); };
    const float g = bf16r(__fdiv_rn(1.f, 1.f + expf(-in(0)))), c = bf16r(tanhf(in(1))), o = in(2);
    const float keep = bf16r(g * state[i]), upd = bf16r(bf16r(1.f - g) * c);
    state[i] = bf16r(keep + upd), latent[i] = bf16r(tanhf(o));
}

// One block a row: acc [n][dim] = (first ? 0 : acc) + a[0] f (the mix's sum over the features, a feature at a time).
__global__ void dk_acc(float *acc, const float *f, const float *a, int first, int dim) {
    pdl_wait();
    const size_t o = (size_t)blockIdx.x * dim;
    const float w = a[0];
    for (int d = threadIdx.x; d < dim; d += 256) acc[o + d] = first ? w * f[o + d] : acc[o + d] + w * f[o + d];
}

// out = a + b + c (n values; c may be null)
__global__ void dk_add3(float *out, const float *a, const float *b, const float *c, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = c ? a[i] + b[i] + c[i] : a[i] + b[i];
}

}  // namespace

extern "C" {

void stbl_ik_draft_mix_rms(float *out, const float *f, const float *alpha, const float *w, int nf, int dim, int n, float eps, int round,
                           cudaStream_t st) {
    if (n > 0) launch(dk_mix_rms, (unsigned)n, 256, 0, st, out, f, alpha, w, nf, dim, eps, round);
}

void stbl_ik_draft_add_rms(float *out, float *res, const float *x, const float *w, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(dk_add_rms, (unsigned)n, 256, 0, st, out, res, x, w, dim, eps);
}

void stbl_ik_draft_head_norm_rope(float *x, const float *w, int n, int heads, int hd, int pos0, double theta, float eps, cudaStream_t st) {
    if (hd % 2 || hd > 256) throw std::runtime_error("stbl_ik_draft_head_norm_rope: head size " + std::to_string(hd));
    if (n > 0) launch(dk_head_norm_rope, (unsigned)(n * heads), 256, 0, st, x, w, heads, hd, pos0, theta, eps);
}

void stbl_ik_draft_rows_bf16(uint16_t *dst, const float *src, int n, int width, int p0, int ring, cudaStream_t st) {
    if (n > 0) launch(dk_rows_bf16, (unsigned)n, 256, 0, st, dst, src, width, p0, ring);
}

void stbl_ik_draft_attn(float *o, const float *q, const uint16_t *kc, const uint16_t *vc, int p0, int p1, int ring, const float *kb,
                        const float *vb, int nb, int nq, int heads, int kvh, int hd, cudaStream_t st) {
    if (hd % 32 || hd > 128 || heads % kvh || p1 < p0 || p1 - p0 + nb < 1) throw std::runtime_error("stbl_ik_draft_attn: shapes");
    if (nq > 0) launch(dk_attn, (unsigned)(nq * heads), 32 * kAttnWarps, 0, st, o, q, kc, vc, p0, p1, ring, kb, vb, nb, heads, kvh, hd);
}

void stbl_ik_draft_silu_mul(float *out, const float *g, const float *u, size_t n, cudaStream_t st) {
    if (n) launch(dk_silu_mul, (unsigned)GRID(n, 256), 256, 0, st, out, g, u, n);
}

void stbl_ik_draft_markov_gate(float *state, float *latent, const float *raw, const float *raw2, int r, cudaStream_t st) {
    launch(dk_markov_gate, (unsigned)GRID(r, 256), 256, 0, st, state, latent, raw, raw2, r);
}

void stbl_ik_draft_acc(float *acc, const float *f, const float *a, int first, int n, int dim, cudaStream_t st) {
    if (n > 0) launch(dk_acc, (unsigned)n, 256, 0, st, acc, f, a, first, dim);
}

void stbl_ik_draft_add3(float *out, const float *a, const float *b, const float *c, size_t n, cudaStream_t st) {
    if (n) launch(dk_add3, (unsigned)GRID(n, 256), 256, 0, st, out, a, b, c, n);
}

}  // extern "C"
