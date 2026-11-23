// Hy4-flash: iHC (identity Hyper-Connections, no mixing matrix and no Sinkhorn) around each sublayer, and the head's
// collapse of the streams (models/hy_v4_flash/kernels.h). A compile unit (S10).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

constexpr int kMix = 8;  // 2 hc for hc 4

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }

// HYV4FlashHyperConnection.forward (fp32 throughout, autocast off): flat = streams.flatten(2).float();
// mixes = F.linear(flat, fn.float()) * input_norm(flat), input_norm = rsqrt(flat.square().mean(-1) + eps) (eps: rms_norm_eps);
// pre = sigmoid(pre_logits * pre_scale + pre_b) + hc_eps; post = hc_post_magnitude * sigmoid(post_logits * post_scale + post_b)
// + hc_eps. HYV4FlashHyperHead.forward: mixes the same way with hc_fn [hc][hc dim], pre = sigmoid(mixes * hc_scale + hc_base)
// + eps. Products and sums are separate fp32 operations (separate torch kernels); the dot products' order is cuBLAS's in the
// reference (here: per thread strided, then the block's tree).
__global__ void k_ihc_mixes(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base,
                            int nmix, int hc, int dim, float eps, float hc_eps, float mag) {
    pdl_wait();
    __shared__ float part[kMix + 1][8];
    __shared__ float tot[kMix + 1];
    const int j = blockIdx.x, len = hc * dim;
    const float *x = S + (size_t)j * len;
    float sq = 0.f, d[kMix] = {};
    for (int i = threadIdx.x; i < len; i += blockDim.x) {
        const float v = x[i];
        sq = __fadd_rn(sq, __fmul_rn(v, v));
#pragma unroll
        for (int k = 0; k < kMix; k++)
            if (k < nmix) d[k] = fmaf(v, fn[(size_t)k * len + i], d[k]);
    }
    const int w = threadIdx.x / 32, lane = threadIdx.x & 31;
    sq = warp_sum(sq);
    if (lane == 0) part[kMix][w] = sq;
#pragma unroll
    for (int k = 0; k < kMix; k++) {
        const float v = warp_sum(d[k]);
        if (lane == 0) part[k][w] = v;
    }
    __syncthreads();
    if (threadIdx.x <= kMix) {
        float t = 0.f;
        for (int q = 0; q < (int)blockDim.x / 32; q++) t = __fadd_rn(t, part[threadIdx.x][q]);
        tot[threadIdx.x] = t;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    const float rinv = rsqrtf(__fadd_rn(__fmul_rn(tot[kMix], 1.f / (float)len), eps));
    for (int k = 0; k < nmix; k++) {
        const float mix = __fmul_rn(tot[k], rinv);
        const bool is_post = nmix == 2 * hc && k >= hc;
        const float z = __fadd_rn(__fmul_rn(mix, scale[is_post ? 1 : 0]), base[k]);
        if (is_post) post[(size_t)j * hc + k - hc] = __fadd_rn(__fmul_rn(mag, sigmoid_f32(z)), hc_eps);
        else pre[(size_t)j * hc + k] = __fadd_rn(sigmoid_f32(z), hc_eps);
    }
}

// k_ihc_mixes spread over (nmix + 1) x 8 one-warp blocks, all n positions each: block (k, w) is warp w of k_ihc_mixes for mix k
// (k = nmix: the sum of squares), lane l the same strided fma chain as that kernel's thread 32 w + l (blockDim 256 there),
// then the same warp_sum. The warp sums go to scr; the last block to finish (counted in scr past them, reset by it) adds them
// over w = 0 .. 7 in order and finishes position j in lane j as thread 0 of k_ihc_mixes does. scr: one per stream that may
// run this concurrently, kMixScr floats, the counter zero at the first launch.
constexpr int kMixW = 8, kMixScr = 8 * (kMix + 1) * kMixW + 32, kMixPf = 8;
// Sout (else null): the streams are first made from the previous layer's ffn_hc post, Sout = bf16(pold * sub + res) as
// k_ihc_post computes it (S unused), and the sum-of-squares blocks store them into Sout. pold is the post buffer the last block
// rewrites: every block reads it before it counts itself done.
__global__ void __launch_bounds__(32) k_ihc_mixes_s(float *pre, float *post, const float *S, const float *fn, const float *scale,
                                                    const float *base, int nmix, int hc, int dim, float eps, float hc_eps, float mag,
                                                    int n, float *scr, float *Sout, const float *res, const float *sub, const float *pold) {
    const int k = blockIdx.x, w = blockIdx.y, lane = threadIdx.x, len = hc * dim, i0 = 32 * w + lane;
    const bool sqb = k == nmix;
    const float *f = fn + (size_t)(sqb ? 0 : k) * len;
    float fv[kMixPf];  // the weights of kMixPf steps (the first ones before pdl_wait: weights only)
#pragma unroll
    for (int m = 0; m < kMixPf; m++) fv[m] = !sqb && i0 + 256 * m < len ? f[i0 + 256 * m] : 0.f;
    pdl_wait();
    float d[8];
#pragma unroll
    for (int j = 0; j < 8; j++) d[j] = 0.f;
    for (int m0 = 0; i0 + 256 * m0 < len; m0 += kMixPf) {  // kMixPf steps' values read at once, then the chains in order
        float sv[kMixPf][8], fnx[kMixPf];
#pragma unroll
        for (int m = 0; m < kMixPf; m++) {
            const int i = i0 + 256 * (m0 + m), in = i + 256 * kMixPf;
            if (Sout) {
                const int cs = i / dim, d = i - cs * dim;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    sv[m][j] = 0.f;
                    if (j < n && i < len) {
                        sv[m][j] = bf16r(__fadd_rn(__fmul_rn(pold[(size_t)j * hc + cs], sub[(size_t)j * dim + d]), res[(size_t)j * len + i]));
                        if (sqb) Sout[(size_t)j * len + i] = sv[m][j];
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; j++) sv[m][j] = j < n && i < len ? S[(size_t)j * len + i] : 0.f;
            }
            fnx[m] = !sqb && in < len ? f[in] : 0.f;
        }
#pragma unroll
        for (int m = 0; m < kMixPf; m++) {
            if (i0 + 256 * (m0 + m) >= len) break;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (j >= n) break;
                const float v = sv[m][j];
                d[j] = sqb ? __fadd_rn(d[j], __fmul_rn(v, v)) : fmaf(v, fv[m], d[j]);
            }
        }
#pragma unroll
        for (int m = 0; m < kMixPf; m++) fv[m] = fnx[m];
    }
    unsigned *cnt = reinterpret_cast<unsigned *>(scr + 8 * (kMix + 1) * kMixW);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (j >= n) break;
        const float v = warp_sum(d[j]);
        if (lane == 0) scr[((size_t)j * (kMix + 1) + (sqb ? kMix : k)) * kMixW + w] = v;
    }
    __threadfence();
    unsigned last = 0;
    if (lane == 0) last = atomicAdd(cnt, 1u) == (unsigned)((nmix + 1) * kMixW - 1);
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    if (lane == 0) *cnt = 0;
    if (lane >= n) return;
    const int j = lane;
    float tot[kMix + 1];
    for (int q = 0; q <= kMix; q++) {
        if (q < nmix || q == kMix) {
            float t = 0.f;
            for (int u = 0; u < kMixW; u++) t = __fadd_rn(t, __ldcg(scr + ((size_t)j * (kMix + 1) + q) * kMixW + u));
            tot[q] = t;
        }
    }
    const float rinv = rsqrtf(__fadd_rn(__fmul_rn(tot[kMix], 1.f / (float)len), eps));
    for (int q = 0; q < nmix; q++) {
        const float mix = __fmul_rn(tot[q], rinv);
        const bool is_post = nmix == 2 * hc && q >= hc;
        const float z = __fadd_rn(__fmul_rn(mix, scale[is_post ? 1 : 0]), base[q]);
        if (is_post) post[(size_t)j * hc + q - hc] = __fadd_rn(__fmul_rn(mag, sigmoid_f32(z)), hc_eps);
        else pre[(size_t)j * hc + q] = __fadd_rn(sigmoid_f32(z), hc_eps);
    }
}

// HYV4FlashDecoderLayer.forward: (post.float().unsqueeze(-1) * hidden.float().unsqueeze(-2) + residual.float()).to(dtype).
__global__ void k_ihc_post(float *S_out, const float *S_in, const float *x, const float *post, int hc, int dim) {
    pdl_wait();
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    const int c = i / dim, d = i % dim;
    const size_t at = (size_t)j * hc * dim + i;
    S_out[at] = bf16r(__fadd_rn(__fmul_rn(post[(size_t)j * hc + c], x[(size_t)j * dim + d]), S_in[at]));
}

}  // namespace

extern "C" {

void stbl_hy_ihc_mixes(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                  int dim, float eps, float hc_eps, float mag, int n, cudaStream_t st) {
    if (n > 0 && nmix <= kMix) launch(k_ihc_mixes, n, 256, 0, st, pre, post, S, fn, scale, base, nmix, hc, dim, eps, hc_eps, mag);
}
int stbl_hy_ihc_mix_scratch() { return kMixScr; }
void stbl_hy_ihc_mixes_s(float *pre, float *post, const float *S, const float *fn, const float *scale, const float *base, int nmix, int hc,
                         int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st) {
    if (n < 1 || nmix > kMix) return;
    if (!scr || kernels_old() || n > 8 || hc * dim < 256 * kMixPf)
        return stbl_hy_ihc_mixes(pre, post, S, fn, scale, base, nmix, hc, dim, eps, hc_eps, mag, n, st);
    launch(k_ihc_mixes_s, dim3(nmix + 1, kMixW), 32, 0, st, pre, post, S, fn, scale, base, nmix, hc, dim, eps, hc_eps, mag, n, scr,
           (float *)nullptr, (const float *)nullptr, (const float *)nullptr, (const float *)nullptr);
}
void stbl_hy_ihc_post_mixes(float *S, const float *res, const float *sub, float *pre, float *post, const float *fn, const float *scale,
                            const float *base, int nmix, int hc, int dim, float eps, float hc_eps, float mag, int n, float *scr, cudaStream_t st) {
    if (n < 1 || nmix > kMix) return;
    if (!scr || kernels_old() || n > 8 || hc * dim < 256 * kMixPf) {
        stbl_hy_ihc_post(S, res, sub, post, hc, dim, n, st);
        return stbl_hy_ihc_mixes(pre, post, S, fn, scale, base, nmix, hc, dim, eps, hc_eps, mag, n, st);
    }
    launch(k_ihc_mixes_s, dim3(nmix + 1, kMixW), 32, 0, st, pre, post, (const float *)S, fn, scale, base, nmix, hc, dim, eps, hc_eps, mag, n,
           scr, S, res, sub, (const float *)post);
}
void stbl_hy_ihc_post(float *S_out, const float *S_in, const float *x, const float *post, int hc, int dim, int n, cudaStream_t st) {
    if (n > 0) launch(k_ihc_post, dim3(GRID(hc * dim, 256), n), 256, 0, st, S_out, S_in, x, post, hc, dim);
}

}  // extern "C"
