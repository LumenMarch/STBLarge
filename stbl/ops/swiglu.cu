// split_engine.py: stbl/kernels.cu lines 1618-1635, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/swiglu.cuh"

namespace {

// Segment blockIdx.y of `count` consecutive n-long segments, scaled by weights.w[blockIdx.y].
__global__ void k_swiglu(float *out, const float *g, const float *u, Weights weights, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float weight = weights.w[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    out += at, g += at, u += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}

}  // namespace

extern "C" {

void stbl_swiglu(float *out, const float *g, const float *u, float weight, float limit, int n, cudaStream_t st) {
    stbl_swiglu_batch(out, g, u, &weight, 1, limit, n, st);
}
void stbl_swiglu_batch(float *out, const float *g, const float *u, const float *weights, int count, float limit, int n,
                       cudaStream_t st) {
    Weights ws;
    for (int j = 0; j < count; j++) ws.w[j] = weights[j];
    launch(k_swiglu, dim3(GRID(n, 256), count), 256, 0, st, out, g, u, ws, limit, n);
}

}  // extern "C"
