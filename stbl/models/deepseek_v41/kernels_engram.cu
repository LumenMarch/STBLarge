// split_engine.py: stbl/kernels.cu lines 1684-1725, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// Engram rows as stored: 256 E4M3 bytes then 8 E8M0 scales (one per 32); out = bf16(value * scale).
__global__ void k_engram_rows(float *out, const uint8_t *rows, int n_rows) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * 256) return;
    const uint8_t *r = rows + (size_t)(i / 256) * 264;
    const int c = i % 256;
    out[i] = bf16r(e4m3_value(r[c]) * e8m0(r[256 + c / 32]));
}

// Engram gate, one block per hc copy j: key = kv[j*dim..], value = kv[hc*dim..];
// rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps); dot = sum(h*w*key)*rstd/sqrt(dim);
// gate = sigmoid(sign(dot)*sqrt(max(|dot|,1e-6))); h = bf16(h + gate*value).
__global__ void k_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc,
                              float eps, float inv_sqrt_dim) {
    pdl_wait();
    const int j = blockIdx.x;
    float *hj = h + (size_t)j * dim;
    const float *key = kv + (size_t)j * dim, *value = kv + (size_t)hc * dim;
    __shared__ float part[3][8];
    float hh = 0.f, kk = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float w = qw[(size_t)j * dim + i] * kw[(size_t)j * dim + i];
        hh += hj[i] * hj[i];
        kk += key[i] * key[i];
        dot += hj[i] * w * key[i];
    }
    hh = warp_sum(hh); kk = warp_sum(kk); dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) { part[0][threadIdx.x / 32] = hh; part[1][threadIdx.x / 32] = kk; part[2][threadIdx.x / 32] = dot; }
    __syncthreads();
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) { a += part[0][w]; b += part[1][w]; c += part[2][w]; }
        const float rstd = rsqrtf(a / dim + eps) * rsqrtf(b / dim + eps);
        const float d = c * rstd * inv_sqrt_dim;
        gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) hj[i] = bf16r(hj[i] + gate * value[i]);
}

}  // namespace

extern "C" {

void stbl_engram_rows(float *out, const void *rows, int n_rows, cudaStream_t st) {
    launch(k_engram_rows, GRID(n_rows * 256, 256), 256, 0, st, out, (const uint8_t *)rows, n_rows);
}
void stbl_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                      cudaStream_t st) {
    launch(k_engram_gate, hc, 256, 0, st, h, kv, qw, kw, dim, hc, eps, (float)(1.0 / sqrt((double)dim)));
}

}  // extern "C"
