// Hy4-flash: Engram (HYV4FlashEngramLayer.forward) on the rows read from the table (models/hy_v4_flash/kernels.h). Every step
// is a BF16 tensor op in the reference: computed in fp32, rounded to BF16. A compile unit (S10).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

constexpr float kFltEps = 1.1920928955078125e-07f;  // torch 2.14 rms_norm with eps None: finfo(float32).eps for BF16 input

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// Block (head h, position j), thread d < hd: the row's value x; with fp8 _fp8_round_trip (modeling_hy_v4_flash.py): scale =
// x.abs().amax(-1).clamp(min=1e-12) / 448; quantized = (x / scale).clamp(-448, 448).to(e4m3).to(bf16) * scale; x + (quantized
// - x).detach(), each op rounded to BF16; then lookup_per_head_norms[h] (nn.RMSNorm(hd), torch's fused rms_norm, eps FLT_EPSILON).
__global__ void k_engram_embed(float *emb, const uint16_t *raw, const float *hnorm, int heads, int hd, int fp8) {
    pdl_wait();
    __shared__ float part[4];
    const int h = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
    const bool live = d < hd;
    float x = live ? bf(raw[((size_t)j * heads + h) * hd + d]) : 0.f;
    if (fp8) {
        float a = warp_max(fabsf(x));
        if ((d & 31) == 0) part[d / 32] = a;
        __syncthreads();
        a = fmaxf(fmaxf(part[0], part[1]), fmaxf(part[2], part[3]));
        __syncthreads();
        const float sc = bf16r(__fdiv_rn(bf16r(fmaxf(a, 1e-12f)), 448.f));
        float q = bf16r(__fdiv_rn(x, sc));
        q = fminf(fmaxf(q, -448.f), 448.f);
        q = e4m3_round(q);
        const float qd = bf16r(__fmul_rn(q, sc));
        const float dd = bf16r(__fadd_rn(qd, -x));
        x = live ? bf16r(__fadd_rn(x, dd)) : 0.f;
    }
    float s = warp_sum(__fmul_rn(x, x));
    if ((d & 31) == 0) part[d / 32] = s;
    __syncthreads();
    s = __fadd_rn(__fadd_rn(__fadd_rn(part[0], part[1]), part[2]), part[3]);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)hd), kFltEps));
    if (live) emb[((size_t)j * heads + h) * hd + d] = bf16r(__fmul_rn(__fmul_rn(x, r), hnorm[(size_t)h * hd + d]));
}

__device__ __forceinline__ float sigmoid_bf16(float x) { return bf16r(1.f / (1.f + expf(-x))); }

// Block (stream c, position j): gate = (key * query).sum(-1) * dim^-0.5 (the products BF16, their sum fp32 rounded to BF16, then
// the scale); gate.abs().clamp_min(1e-6).sqrt() * gate.sign(); sigmoid; then engram_output = gates * main + scale_c * main, and
// the layer adds it to the stream (all BF16 ops).
__global__ void k_engram_gate(float *S, const float *keyn, const float *qn, const float *mainv, const float *scales, HyEngMask mask,
                              int hc, int dim, int n, float gscale) {
    pdl_wait();
    __shared__ float part[32];
    const int c = blockIdx.x, j = blockIdx.y;
    if (!mask.on[j]) return;
    const float *k = keyn + ((size_t)c * n + j) * dim, *q = qn + ((size_t)c * n + j) * dim;
    float s = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) s = __fadd_rn(s, bf16r(__fmul_rn(k[i], q[i])));
    s = warp_sum(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < (int)blockDim.x / 32; w++) t = __fadd_rn(t, part[w]);
    const float g0 = bf16r(__fmul_rn(bf16r(t), gscale));
    const float a = bf16r(sqrtf(bf16r(fmaxf(fabsf(g0), 1e-6f))));
    const float sg = g0 > 0.f ? 1.f : g0 < 0.f ? -1.f : 0.f;
    const float gate = sigmoid_bf16(bf16r(__fmul_rn(a, sg)));
    float *row = S + ((size_t)j * hc + c) * dim;
    const float *m = mainv + (size_t)j * dim, *sc = scales + (size_t)c * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float o = bf16r(__fadd_rn(bf16r(__fmul_rn(gate, m[i])), bf16r(__fmul_rn(sc[i], m[i]))));
        row[i] = bf16r(__fadd_rn(row[i], o));
    }
}

// kernels_misc.cu's block_sum: warp sums, then the warps' added in order (the same code, so the same sums).
__device__ __forceinline__ float eng_block_sum(float v, float *part) {
    v = warp_sum(v);
    const int w = threadIdx.x / 32, nw = blockDim.x / 32;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t = __fadd_rn(t, part[i]);
    return t;
}

// Block (job, row): k_hy_add (period dim) when the job has a bias, k_hy_rms_norm_fused, k_hy_mul (period dim) when it has a
// gamma; thread t holds i = t + 256 k (k_hy_rms_norm_fused's strided sum over blockDim 256, in order).
constexpr int kEngPer = 12;
__global__ void __launch_bounds__(256) k_engram_norms(HyEngNorms J, int dim, float eps) {
    pdl_wait();
    __shared__ float part[32];
    const HyEngNormJob &b = J.j[blockIdx.x];
    const int row = blockIdx.y;
    const float *x = b.x + row * b.xs;
    float v[kEngPer];
#pragma unroll
    for (int k = 0; k < kEngPer; k++) {
        const int i = threadIdx.x + 256 * k;
        v[k] = i < dim ? x[i] : 0.f;
    }
    if (b.bias) {
#pragma unroll
        for (int k = 0; k < kEngPer; k++) {
            const int i = threadIdx.x + 256 * k;
            if (i < dim) b.xb[(size_t)row * dim + i] = v[k] = bf16r(__fadd_rn(v[k], b.bias[i]));
        }
    }
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kEngPer; k++)
        if (threadIdx.x + 256 * k < dim) s = __fadd_rn(s, __fmul_rn(v[k], v[k]));
    s = eng_block_sum(s, part);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(s, 1.f / (float)dim), eps));
#pragma unroll
    for (int k = 0; k < kEngPer; k++) {
        const int i = threadIdx.x + 256 * k;
        if (i >= dim) continue;
        const float y = __fmul_rn(v[k], r);
        float o = bf16r(b.w ? __fmul_rn(y, b.w[i]) : y);
        if (b.gamma) o = bf16r(__fmul_rn(o, b.gamma[i]));
        b.out[(size_t)row * dim + i] = o;
    }
}

}  // namespace

extern "C" {

int stbl_hy_engram_norms(const HyEngNorms *jobs, int n, int dim, float eps, cudaStream_t st) {
    if (kernels_old() || n < 1 || dim > 256 * kEngPer || jobs->nj < 1 || jobs->nj > 9) return 0;
    launch(k_engram_norms, dim3(jobs->nj, n), 256, 0, st, *jobs, dim, eps);
    return 1;
}

void stbl_hy_engram_embed(float *emb, const uint16_t *raw, const float *hnorm, int n, int heads, int hd, int fp8, cudaStream_t st) {
    if (n > 0 && hd <= 128) launch(k_engram_embed, dim3(heads, n), 128, 0, st, emb, raw, hnorm, heads, hd, fp8);
}

void stbl_hy_engram_gate(float *S, const float *keyn, const float *qn, const float *main_, const float *scales, HyEngMask mask, int hc,
                    int dim, int n, cudaStream_t st) {
    const float gscale = (float)pow((double)dim, -0.5);  // `self.hidden_size**-0.5`: a Python float, fp32 in the product
    if (n > 0 && n <= 8) launch(k_engram_gate, dim3(hc, n), 256, 0, st, S, keyn, qn, main_, scales, mask, hc, dim, n, gscale);
}

}  // extern "C"
