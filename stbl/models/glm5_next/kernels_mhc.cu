// GLM-5.3-Flash: mHC (Glm5NextTextHyperConnection / Glm5NextTextHyperHead, Transformers @ 671aa77) on the 4 residual streams.
// Its arithmetic differs from DeepSeek-V4.1's (ops/hc_mhc.cu): the flattened stream is normalized first and then multiplied by
// fn (BF16, used in fp32), and the merge runs in BF16 (post and comb rounded to BF16, BF16 products and sums). A compile unit.
#include "ops/common.cuh"
#include "models/glm5_next/kernels.h"

namespace {

// Block sum of 256 threads' values, the warps' sums added in warp order (every thread gets it).
__device__ __forceinline__ float block_sum256(float v, float *sh) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < 8; w++) s = __fadd_rn(s, sh[w]);
    __syncthreads();
    return s;
}

// Row r (blockIdx.x) of the mixes of position blockIdx.y: the stream's sum of squares (each block the same order), the
// normalized values times fn's row.
__global__ void k_hc_mix(float *part, const float *S, const __nv_bfloat16 *fn, int N, int mix, float eps) {
    pdl_wait();
    __shared__ float sh[8];
    const int r = blockIdx.x, j = blockIdx.y;
    const float *x = S + (size_t)j * N;
    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += 256) ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
    ss = block_sum256(ss, sh);
    const float rf = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / (float)N), eps));
    const __nv_bfloat16 *f = fn + (size_t)r * N;
    float d = 0.f;
    for (int i = threadIdx.x; i < N; i += 256) d = __fadd_rn(d, __fmul_rn(__fmul_rn(x[i], rf), __bfloat162float(f[i])));
    d = block_sum256(d, sh);
    if (threadIdx.x == 0) part[(size_t)j * mix + r] = d;
}

__device__ __forceinline__ float sigm(float x) { return __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x))); }

// The coefficients of position blockIdx.x (one thread; hc <= 4).
__global__ void k_hc_coef(float *pre, float *post, float *comb, const float *part, const float *scale, const float *base, int hc,
                          int iters, float hc_eps) {
    pdl_wait();
    if (threadIdx.x) return;
    const int j = blockIdx.x, mix = (2 + hc) * hc;
    const float *mx = part + (size_t)j * mix;
    for (int i = 0; i < hc; i++) {
        pre[j * hc + i] = __fadd_rn(sigm(__fadd_rn(__fmul_rn(mx[i], scale[0]), base[i])), hc_eps);
        post[j * hc + i] = __fmul_rn(2.f, sigm(__fadd_rn(__fmul_rn(mx[hc + i], scale[1]), base[hc + i])));
    }
    float c[4][4];
    for (int a = 0; a < hc; a++) {
        float l[4], m = -INFINITY, s = 0.f;
        for (int b = 0; b < hc; b++) l[b] = __fadd_rn(__fmul_rn(mx[2 * hc + a * hc + b], scale[2]), base[2 * hc + a * hc + b]), m = fmaxf(m, l[b]);
        for (int b = 0; b < hc; b++) l[b] = expf(__fadd_rn(l[b], -m)), s = __fadd_rn(s, l[b]);
        for (int b = 0; b < hc; b++) c[a][b] = __fadd_rn(__fdiv_rn(l[b], s), hc_eps);
    }
    auto colnorm = [&] {
        for (int b = 0; b < hc; b++) {
            float s = 0.f;
            for (int a = 0; a < hc; a++) s = __fadd_rn(s, c[a][b]);
            s = __fadd_rn(s, hc_eps);
            for (int a = 0; a < hc; a++) c[a][b] = __fdiv_rn(c[a][b], s);
        }
    };
    colnorm();
    for (int it = 0; it < iters - 1; it++) {
        for (int a = 0; a < hc; a++) {
            float s = 0.f;
            for (int b = 0; b < hc; b++) s = __fadd_rn(s, c[a][b]);
            s = __fadd_rn(s, hc_eps);
            for (int b = 0; b < hc; b++) c[a][b] = __fdiv_rn(c[a][b], s);
        }
        colnorm();
    }
    for (int a = 0; a < hc; a++)
        for (int b = 0; b < hc; b++) comb[(size_t)j * hc * hc + a * hc + b] = c[a][b];
}

// The pre coefficients alone of position blockIdx.x (the look-ahead lens).
__global__ void k_hc_pre_coef(float *pre, const float *part, const float *scale, const float *base, int hc, float hc_eps) {
    pdl_wait();
    const int j = blockIdx.x, i = threadIdx.x, mix = (2 + hc) * hc;
    if (i < hc) pre[j * hc + i] = __fadd_rn(sigm(__fadd_rn(__fmul_rn(part[(size_t)j * mix + i], scale[0]), base[i])), hc_eps);
}

__global__ void k_hc_post(float *So, const float *Si, const float *x, const float *post, const float *comb, int hc, int dim) {
    pdl_wait();
    const int j = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= dim) return;
    const size_t H = (size_t)hc * dim;
    float r[4];
    for (int i = 0; i < hc; i++) r[i] = Si[j * H + (size_t)i * dim + d];
    const float xv = x[(size_t)j * dim + d];
    for (int i = 0; i < hc; i++) {
        float a = 0.f;
        for (int k = 0; k < hc; k++) a = fmaf(bf16r(comb[(size_t)j * hc * hc + k * hc + i]), r[k], a);
        So[j * H + (size_t)i * dim + d] = bf16r(__fadd_rn(bf16r(__fmul_rn(bf16r(post[j * hc + i]), xv)), bf16r(a)));
    }
}

__global__ void k_hc_mean(float *out, const float *S, int hc, int dim) {
    pdl_wait();
    const int j = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= dim) return;
    float s = 0.f;
    for (int i = 0; i < hc; i++) s = __fadd_rn(s, S[(size_t)j * hc * dim + (size_t)i * dim + d]);
    out[(size_t)j * dim + d] = bf16r(__fmul_rn(s, 1.f / (float)hc));
}

}  // namespace

extern "C" {

void stbl_glm_hc_coef(float *pre, float *post, float *comb, const float *S, const void *fn, const float *scale, const float *base,
                      int hc, int dim, int iters, float eps, float hc_eps, int n, float *part, cudaStream_t st) {
    if (n < 1 || hc > 4) return;
    const int mix = (2 + hc) * hc;
    launch(k_hc_mix, dim3(mix, n), 256, 0, st, part, S, (const __nv_bfloat16 *)fn, hc * dim, mix, eps);
    launch(k_hc_coef, n, 32, 0, st, pre, post, comb, (const float *)part, scale, base, hc, iters, hc_eps);
}

void stbl_glm_hc_pre_only(float *pre, const float *S, const void *fn, const float *scale, const float *base, int hc, int dim, float eps,
                          float hc_eps, int n, float *part, cudaStream_t st) {
    if (n < 1 || hc > 4) return;
    const int mix = (2 + hc) * hc;
    launch(k_hc_mix, dim3(hc, n), 256, 0, st, part, S, (const __nv_bfloat16 *)fn, hc * dim, mix, eps);
    launch(k_hc_pre_coef, n, 32, 0, st, pre, (const float *)part, scale, base, hc, hc_eps);
}

void stbl_glm_hc_post(float *S_out, const float *S_in, const float *x, const float *post, const float *comb, int hc, int dim, int n,
                      cudaStream_t st) {
    if (n > 0 && hc <= 4) launch(k_hc_post, dim3(GRID(dim, 256), n), 256, 0, st, S_out, S_in, x, post, comb, hc, dim);
}

void stbl_glm_hc_mean(float *out, const float *S, int hc, int dim, int n, cudaStream_t st) {
    if (n > 0) launch(k_hc_mean, dim3(GRID(dim, 256), n), 256, 0, st, out, S, hc, dim);
}

}  // extern "C"
