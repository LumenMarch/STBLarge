// split_engine.py: stbl/kernels.cu lines 109-180, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/gemv_fp8_block.cuh"

namespace {

__global__ void k_gemv_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k, int round_out) {
    gemv_fp8(y, w, scale, x, rows, k, round_out, blockIdx.x);
}

}  // namespace

extern "C" {

void stbl_gemv_fp8(float *y, const void *w, const void *scale, const float *x, int rows, int k, int round_out,
                   cudaStream_t st) {
    launch(k_gemv_fp8, GRID(rows, 8), 256, 0, st, y, (const uint8_t *)w, (const uint8_t *)scale, x, rows, k, round_out);
}

}  // extern "C"
