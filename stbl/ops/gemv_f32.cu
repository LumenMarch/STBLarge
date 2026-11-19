// split_engine.py: stbl/kernels.cu lines 980-991, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

__global__ void k_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float *wr = w + (size_t)r * k;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) acc += x[i] * wr[i];
    acc = warp_sum(acc);
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}

}  // namespace

extern "C" {

void stbl_gemv_f32(float *y, const float *w, const float *x, int rows, int k, int round_out, cudaStream_t st) {
    launch(k_gemv_f32, GRID(rows, 8), 256, 0, st, y, w, x, rows, k, round_out);
}

}  // extern "C"
