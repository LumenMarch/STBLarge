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

// One block a (position, head): x [n][heads][hd] in place: (w: rms over the head's hd values times w, then rounded to BF16), then
// neox RoPE at position pos0 + j (the first half paired with the second; inv frequency theta^(-2i / hd), angles in fp64).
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
        v[i] = a * c - b * s, v[i + half] = b * c + a * s;
    }
}

// One block a (query, head), 128 threads over hd (hd <= 128): softmax(q . k / sqrt(hd)) v over the context keys kc / vc
// [row][kvh][hd] at rows p0 .. p1 - 1 (row p % ring, ring 0: row p) and then the block's own nb keys kb / vb [nb][kvh][hd]
// (bidirectional: every query sees all of them); o [nq][heads][hd]. Online softmax, fp32.
__global__ void dk_attn(float *o, const float *q, const float *kc, const float *vc, int p0, int p1, int ring, const float *kb,
                        const float *vb, int nb, int heads, int kvh, int hd) {
    pdl_wait();
    __shared__ float red[128];
    const int qi = blockIdx.x / heads, h = blockIdx.x % heads, kh = h / (heads / kvh), t = threadIdx.x;
    const float qv = t < hd ? q[((size_t)qi * heads + h) * hd + t] : 0.f, sc = rsqrtf((float)hd);
    float m = -INFINITY, l = 0.f, acc = 0.f;
    const int nk = (p1 - p0) + nb;
    for (int i = 0; i < nk; i++) {
        const float *kr, *vr;
        if (i < p1 - p0) {
            const size_t row = ring ? (size_t)((p0 + i) % ring) : (size_t)(p0 + i);
            kr = kc + (row * kvh + kh) * hd, vr = vc + (row * kvh + kh) * hd;
        } else {
            kr = kb + ((size_t)(i - (p1 - p0)) * kvh + kh) * hd, vr = vb + ((size_t)(i - (p1 - p0)) * kvh + kh) * hd;
        }
        red[t] = t < hd ? qv * kr[t] : 0.f;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (t < s) red[t] += red[t + s];
            __syncthreads();
        }
        const float s_ = red[0] * sc;
        __syncthreads();
        const float mn = fmaxf(m, s_), c = expf(m - mn), e = expf(s_ - mn);
        l = l * c + e;
        if (t < hd) acc = acc * c + e * vr[t];
        m = mn;
    }
    if (t < hd) o[((size_t)qi * heads + h) * hd + t] = acc / l;
}

// silu(g) u in fp32 (precise exp and division), rounded to BF16 once.
__global__ void dk_silu_mul(float *out, const float *g, const float *u, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = bf16r(g[i] / (1.f + expf(-g[i])) * u[i]);
}

// The recurrent head's gate on raw [3r] (rounded to BF16 first): state = g s + (1 - g) tanh(c), latent = tanh(o), g = sigmoid.
__global__ void dk_markov_gate(float *state, float *latent, const float *raw, int r) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= r) return;
    const float g = 1.f / (1.f + expf(-bf16r(raw[i]))), c = tanhf(bf16r(raw[r + i])), o = tanhf(bf16r(raw[2 * r + i]));
    state[i] = g * state[i] + (1.f - g) * c, latent[i] = o;
}

}  // namespace

extern "C" {

void stbl_ik_draft_mix_rms(float *out, const float *f, const float *alpha, const float *w, int nf, int dim, int n, float eps, int round,
                           cudaStream_t st) {
    if (n > 0) launch(dk_mix_rms, (unsigned)n, 256, 0, st, out, f, alpha, w, nf, dim, eps, round);
}

void stbl_ik_draft_head_norm_rope(float *x, const float *w, int n, int heads, int hd, int pos0, double theta, float eps, cudaStream_t st) {
    if (hd % 2 || hd > 256) throw std::runtime_error("stbl_ik_draft_head_norm_rope: head size " + std::to_string(hd));
    if (n > 0) launch(dk_head_norm_rope, (unsigned)(n * heads), 256, 0, st, x, w, heads, hd, pos0, theta, eps);
}

void stbl_ik_draft_attn(float *o, const float *q, const float *kc, const float *vc, int p0, int p1, int ring, const float *kb, const float *vb,
                        int nb, int nq, int heads, int kvh, int hd, cudaStream_t st) {
    if (hd > 128 || heads % kvh || p1 < p0) throw std::runtime_error("stbl_ik_draft_attn: shapes");
    if (nq > 0) launch(dk_attn, (unsigned)(nq * heads), 128, 0, st, o, q, kc, vc, p0, p1, ring, kb, vb, nb, heads, kvh, hd);
}

void stbl_ik_draft_silu_mul(float *out, const float *g, const float *u, size_t n, cudaStream_t st) {
    if (n) launch(dk_silu_mul, (unsigned)GRID(n, 256), 256, 0, st, out, g, u, n);
}

void stbl_ik_draft_markov_gate(float *state, float *latent, const float *raw, int r, cudaStream_t st) {
    launch(dk_markov_gate, (unsigned)GRID(r, 256), 256, 0, st, state, latent, raw, r);
}

}  // extern "C"
