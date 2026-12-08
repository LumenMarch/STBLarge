// Qwen3.8-Flash-Next: the Gated Residual (4 streams of 2560) around every attention and MoE block and the final mixer. Two forms
// (models/qwen4_exp/kq_dense_dev.cuh): kVllm as the 4-bit checkpoint is served (vLLM models/qwen3_8_flash_next/hyperconnection.py
// on b12x norm/hyperconnection: the Triton grouped norm and gate mean of _kernels.py, the CuTe scaled SiLU, combine and packed
// combine_norm of _cute.py), kHf as Transformers runs it (modeling_qwen4_exp.py Qwen4ExpTextGatedResidual, 1112-1147, and the
// decoder layer's write-back, 1420-1435). Sums of squares: kVllm's grouped norm in the order of b12x's Triton kernel as the
// served build compiled it (kq_hc_order.cuh), combine_norm in the order of b12x's CuTe block reduction (its own); torch's order
// is not reproduced (kHf). A compile unit.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_hc_order.cuh"

namespace {

constexpr int kWbNorm = 0, kWbFma = 1, kWbHfTwo = 2;  // qround.h kQwWbVllmNorm, kQwWbVllmFma, kQwWbHfTwo
constexpr float kEps = 1e-6f;

// The norm's 1 / rms from the sum of squares. kVllm: the Triton norm's sum / 2560 (div.full.f32) + eps, rsqrt
// (_kernels.py:55-56); kHf: torch's mean (sum times fp32(1 / 2560)) + eps, rsqrt (modeling 169-170).
template <int M>
__device__ __forceinline__ float inv_rms(float ss) {
    const float var = M == kVllm ? div_full(ss, (float)kDim) : __fmul_rn(ss, 1.f / kDim);
    return rsqrtf(__fadd_rn(var, kEps));
}

// N = (1 + w) RMSNorm of each stream, one rounding: bf16(x * r * (1 + w)) (_kernels.py:57-59; modeling 171-174). Block
// (stream, position), 256 threads. kVllm: thread t the 16 columns of the Triton layout and its sum order (kq_hc_order.cuh);
// kHf: 10 columns each (thread + 256 i), b12x's CuTe block reduction.
template <int M>
__global__ void __launch_bounds__(256) kq_hc_norm(float *N, const float *X, const uint16_t *w) {
    pdl_wait();
    __shared__ float sh[8];
    __shared__ float tot;
    const int s = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float *x = X + ((size_t)j * kHc + s) * kDim;
    float *out = N + ((size_t)j * kHc + s) * kDim;
    if constexpr (M == kVllm) {
        float v[hcn::kPer];
#pragma unroll
        for (int e = 0; e < hcn::kPer; e++) v[e] = hcn::col(t, e) < kDim ? x[hcn::col(t, e)] : 0.f;
        float ss = hcn::thread_sum(v);
#pragma unroll
        for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
        if ((t & 31) == 0) sh[t >> 5] = ss;
        __syncthreads();
        if (t < 32) {
            float wsum = t < hcn::kWarps ? sh[t] : 0.f;
#pragma unroll
            for (int o = 4; o; o >>= 1) wsum = __fadd_rn(wsum, __shfl_xor_sync(0xffffffffu, wsum, o));
            if (t == 0) tot = wsum;
        }
        __syncthreads();
        const float r = inv_rms<M>(tot);
#pragma unroll
        for (int e = 0; e < hcn::kPer; e++) {
            const int c = hcn::col(t, e);
            if (c < kDim) out[c] = bf16r(__fmul_rn(__fmul_rn(v[e], r), __fadd_rn(1.f, bfw(w[s * kDim + c]))));
        }
        return;
    }
    float v[kDim / 256], ss = 0.f;
#pragma unroll
    for (int i = 0; i < kDim / 256; i++) v[i] = x[t + 256 * i], ss = __fadd_rn(ss, __fmul_rn(v[i], v[i]));
    const float r = inv_rms<M>(block_sum256(ss, sh));
#pragma unroll
    for (int i = 0; i < kDim / 256; i++) {
        const int c = t + 256 * i;
        out[c] = bf16r(__fmul_rn(__fmul_rn(v[i], r), __fadd_rn(1.f, bfw(w[s * kDim + c]))));
    }
}

// a = silu(d / 4). kVllm: CuTe _ScaledSilu (_cute.py:292-308): s = bf16(d / 4), bf16(s * sigmoid(s)), fast exp; kHf: F.silu on
// the BF16 bf16(d / 4) (modeling 1131).
template <int M>
__global__ void kq_hc_lowrank_act(float *a, const float *d, int cnt) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    const float s = bf16r(__fmul_rn(d[i], 0.25f));  // / 4: exact
    a[i] = bf16r(M == kVllm ? __fmul_rn(s, sig_cute(s)) : silu_torch(s));
}

// x = mean over streams of bf16(bf16(sigmoid(G)) * N), summed in stream order in fp32 from 0, times 1 / 4, rounded (kVllm: the
// Triton _gate_mean_kernel, _kernels.py:79-101; kHf: sigmoid in BF16, the BF16 product, torch's mean, modeling 1132-1136).
// inj: kVllm keeps the inject projection's raw output (the write-back kernels form their coefficients from it, each its own way:
// _cute.py:452-463, 615-623); kHf inj = 2 bf16(sigmoid(bf16(injl / 4))) (modeling 1139). Block (256 columns, position).
template <int M>
__global__ void kq_hc_mix(float *x, float *inj, const float *N, const float *G, const float *injl) {
    pdl_wait();
    const int j = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (inj && blockIdx.x == 0 && threadIdx.x < kHc) {
        const float l = injl[j * kHc + threadIdx.x];
        inj[j * kHc + threadIdx.x] = M == kVllm ? l : __fmul_rn(2.f, bf16r(sig_torch(bf16r(__fmul_rn(l, 0.25f)))));
    }
    if (c >= kDim) return;
    float tot = 0.f;
#pragma unroll
    for (int s = 0; s < kHc; s++) {
        const size_t at = ((size_t)j * kHc + s) * kDim + c;
        const float g = bf16r(M == kVllm ? sig_triton(G[at]) : sig_torch(G[at]));
        tot = __fadd_rn(tot, bf16r(__fmul_rn(g, N[at])));
    }
    x[(size_t)j * kDim + c] = bf16r(__fmul_rn(tot, 0.25f));
}

// One stream value's write-back X + o (x) inj, rounded to BF16. l: inj of the stream (kVllm forms: the raw inject logit).
// kWbFma: CuTe _Combine (_cute.py:452-463): fma(2 rcp.approx(1 + exp_fast(-l / 4)), o, X). kWbNorm: _PackedCombineNorm
// (_cute.py:615-623, 668-671): X + 2 sigmoid(l / 4) * o, the multiply and the add separate (F: fused; the caller's fma). kWbHfTwo:
// X + bf16(o * inj) (modeling 1428-1429).
template <int W, bool F>
__device__ __forceinline__ float wb_scale(float l) {
    if (W == kWbFma) return __fmul_rn(2.f, rcp_approx(__fadd_rn(1.f, exp_fast(-__fmul_rn(l, 0.25f)))));
    if (W == kWbNorm) return __fmul_rn(2.f, sig_cute(__fmul_rn(l, 0.25f)));
    return l;
}
template <int W, bool F>
__device__ __forceinline__ float wb(float X, float o, float sc) {
    if (W == kWbFma) return bf16r(__fmaf_rn(sc, o, X));
    if (W == kWbNorm) return bf16r(F ? __fmaf_rn(sc, o, X) : __fadd_rn(X, __fmul_rn(sc, o)));
    return bf16r(__fadd_rn(X, bf16r(__fmul_rn(o, sc))));
}

// Block (256 columns, stream, position).
template <int W>
__global__ void kq_hc_combine(float *Xo, const float *X, const float *o, const float *inj) {
    pdl_wait();
    const int c = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, j = blockIdx.z;
    if (c >= kDim) return;
    const float sc = wb_scale<W, false>(inj[j * kHc + s]);
    const size_t at = ((size_t)j * kHc + s) * kDim + c;
    Xo[at] = wb<W, false>(X[at], o[(size_t)j * kDim + c], sc);
}

// The write-back and the next module's grouped norm of the rounded stream (_PackedCombineNorm, _cute.py:570-736: the norm reads
// the values after their BF16 rounding, as reference.py:105-117 does). Block (stream, position), 256 threads; thread t takes the
// packs of 8 columns t and t + 256 (320 packs), squares summed in that order, then b12x's block sum; 1 / rms: kWbNorm / kWbFma
// CuTe's sum / 2560 (IEEE) + eps, rsqrt; kWbHfTwo the Transformers norm.
template <int W, bool F>
__global__ void __launch_bounds__(256) kq_hc_combine_norm(float *Xo, float *N, const float *X, const float *o, const float *inj,
                                                          const uint16_t *w) {
    pdl_wait();
    __shared__ float sh[8];
    const int s = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const float sc = wb_scale<W, F>(inj[j * kHc + s]);
    const size_t base = ((size_t)j * kHc + s) * kDim;
    const float *orow = o + (size_t)j * kDim;
    constexpr int kPacks = kDim / 8;
    float r[2][8], ss = 0.f;
#pragma unroll
    for (int it = 0; it < 2; it++) {
        const int p = t + 256 * it;
#pragma unroll
        for (int e = 0; e < 8; e++) r[it][e] = 0.f;
        if (p < kPacks) {
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const int c = p * 8 + e;
                r[it][e] = wb<W, F>(X[base + c], orow[c], sc);
                Xo[base + c] = r[it][e];
            }
        }
#pragma unroll
        for (int e = 0; e < 8; e++) ss = F ? __fmaf_rn(r[it][e], r[it][e], ss) : __fadd_rn(ss, __fmul_rn(r[it][e], r[it][e]));
    }
    const float tot = block_sum256(ss, sh);
    const float ir = W == kWbHfTwo ? inv_rms<kHf>(tot) : rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)kDim), kEps));
#pragma unroll
    for (int it = 0; it < 2; it++) {
        const int p = t + 256 * it;
        if (p >= kPacks) continue;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int c = p * 8 + e;
            N[base + c] = bf16r(__fmul_rn(__fmul_rn(r[it][e], ir), __fadd_rn(1.f, bfw(w[s * kDim + c]))));
        }
    }
}

}  // namespace

extern "C" {

void stbl_qw_hc_norm(float *N, const float *X, const uint16_t *w, int n, int mode, cudaStream_t st) {
    if (n <= 0) return;
    if (mode == kHf) launch(kq_hc_norm<kHf>, dim3(kHc, n), 256, 0, st, N, X, w);
    else launch(kq_hc_norm<kVllm>, dim3(kHc, n), 256, 0, st, N, X, w);
}

void stbl_qw_hc_lowrank_act(float *a, const float *d, int n, int mode, cudaStream_t st) {
    const int cnt = n * 320;  // QwCfg::hc_lowrank (the load checks it)
    if (n <= 0) return;
    if (mode == kHf) launch(kq_hc_lowrank_act<kHf>, GRID(cnt, 256), 256, 0, st, a, d, cnt);
    else launch(kq_hc_lowrank_act<kVllm>, GRID(cnt, 256), 256, 0, st, a, d, cnt);
}

void stbl_qw_hc_mix(float *x, float *inj, const float *N, const float *G, const float *injl, int n, int mode, cudaStream_t st) {
    if (n <= 0) return;
    const dim3 g(GRID(kDim, 256), n);
    if (mode == kHf) launch(kq_hc_mix<kHf>, g, 256, 0, st, x, inj, N, G, injl);
    else launch(kq_hc_mix<kVllm>, g, 256, 0, st, x, inj, N, G, injl);
}

void stbl_qw_hc_combine(float *Xo, const float *X, const float *o, const float *inj, int n, int mode, cudaStream_t st) {
    if (n <= 0) return;
    const dim3 g(GRID(kDim, 256), kHc, n);
    if (mode == kWbFma) launch(kq_hc_combine<kWbFma>, g, 256, 0, st, Xo, X, o, inj);
    else if (mode == kWbNorm) launch(kq_hc_combine<kWbNorm>, g, 256, 0, st, Xo, X, o, inj);
    else launch(kq_hc_combine<kWbHfTwo>, g, 256, 0, st, Xo, X, o, inj);
}

void stbl_qw_hc_combine_norm(float *Xo, float *N, const float *X, const float *o, const float *inj, const uint16_t *w, int n,
                             int mode, int fma, cudaStream_t st) {
    if (n <= 0) return;
    const dim3 g(kHc, n);
    if (mode == kWbNorm && fma) launch(kq_hc_combine_norm<kWbNorm, true>, g, 256, 0, st, Xo, N, X, o, inj, w);
    else if (mode == kWbNorm) launch(kq_hc_combine_norm<kWbNorm, false>, g, 256, 0, st, Xo, N, X, o, inj, w);
    else if (mode == kWbFma) launch(kq_hc_combine_norm<kWbFma, false>, g, 256, 0, st, Xo, N, X, o, inj, w);
    else launch(kq_hc_combine_norm<kWbHfTwo, false>, g, 256, 0, st, Xo, N, X, o, inj, w);
}

}  // extern "C"
