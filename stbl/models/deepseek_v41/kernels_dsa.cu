// split_engine.py: stbl/kernels.cu lines 1726-1753, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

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
void stbl_compress_pool(float *out, const float *kv, const float *score, int ratio, int width, cudaStream_t st) {
    launch(k_compress_pool, GRID(width, 256), 256, 0, st, out, kv, score, ratio, width);
}

}  // extern "C"
