// split_engine.py: stbl/kernels.cu lines 1726-1753, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/fp4_kv.cuh"

namespace {

// Indexer scores: score[t] = bf16(sum_h bf16(relu(bf16(q_h . k_t)) * w_h)), one warp per position t.
__global__ void k_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d) {
    pdl_wait();
    const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= n) return;
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        float a = 0.f;
        for (int i = lane; i < d; i += 32) a += q[(size_t)h * d + i] * k[(size_t)t * d + i];
        a = bf16r(warp_sum(a));
        acc += bf16r(fmaxf(a, 0.f) * w[h]);
    }
    if (lane == 0) score[t] = bf16r(acc);
}

// Same arithmetic on packed MXFP4 indexer keys (d == 128 -> 68 B/row: 64 B E2M1 + 4 B UE8M0 scales).
__global__ void k_index_score_fp4(float *score, const float *q, const uint8_t *k_fp4, const float *w, int n, int heads, int d,
                                  int l2_on) {
    pdl_wait();
    const uint64_t pol = l2_pol_el(l2_on);
    const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= n) return;
    const size_t row_bytes = (size_t)(d >> 1) + (size_t)(d >> 5);
    const uint8_t *kr = k_fp4 + (size_t)t * row_bytes;
    // Preload lane's elements (d <= 128 -> 4 elements per lane) once across all heads!
    float kv[4];
    for (int u = 0; u < 4 && lane + u * 32 < d; u++) {
        const int i = lane + u * 32;
        const uint8_t byte = ld_u8_l2(kr + (i >> 1), pol);
        const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xfu);
        const float s = e8m0(ld_u8_l2(kr + (d >> 1) + (i >> 5), pol));
        kv[u] = bf16r(kFp4[nib] * s);
    }
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        float a = 0.f;
        for (int u = 0; u < 4 && lane + u * 32 < d; u++) a += q[(size_t)h * d + lane + u * 32] * kv[u];
        a = bf16r(warp_sum(a));
        acc += bf16r(fmaxf(a, 0.f) * w[h]);
    }
    if (lane == 0) score[t] = bf16r(acc);
}

// Compressor pooling over a completed group: out[c] = bf16(sum_r kv[r][c] * softmax_r(score[.][c])).
__global__ void k_compress_pool(float *out, const float *kv, const float *score, int ratio, int width) {
    pdl_wait();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float mx = -INFINITY;
    for (int r = 0; r < ratio; r++) mx = fmaxf(mx, score[(size_t)r * width + c]);
    float sum = 0.f, acc = 0.f;
    for (int r = 0; r < ratio; r++) sum += expf(score[(size_t)r * width + c] - mx);
    for (int r = 0; r < ratio; r++) acc += kv[(size_t)r * width + c] * (expf(score[(size_t)r * width + c] - mx) / sum);
    out[c] = bf16r(acc);
}

}  // namespace

extern "C" {

void stbl_index_score(float *score, const float *q, const float *k, const float *w, int n, int heads, int d,
                      cudaStream_t st) {
    launch(k_index_score, GRID(n, 8), 256, 0, st, score, q, k, w, n, heads, d);
}
void stbl_index_score_fp4(float *score, const float *q, const void *k_fp4, const float *w, int n, int heads, int d,
                          cudaStream_t st) {
    launch(k_index_score_fp4, GRID(n, 8), 256, 0, st, score, q, (const uint8_t *)k_fp4, w, n, heads, d, l2_policy_on());
}
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st) {
    launch(k_compress_pool, GRID(width, 256), 256, 0, st, out, kv, score, ratio, width);
}

}  // extern "C"
