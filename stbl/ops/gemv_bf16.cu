// split_engine.py: stbl/kernels.cu lines 957-979, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/gemv_bf16.cuh"

namespace {

__global__ void k_gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                            int group_rows, int l2_on) {
    gemv_bf16(y, w, x, rows, k, round_out, group_rows, blockIdx.x, l2_on);
}

}  // namespace

extern "C" {

void stbl_gemv_bf16(float *y, const void *w, const float *x, int rows, int k, int round_out, int group_rows,
                    cudaStream_t st) {
    launch(k_gemv_bf16, GRID(rows, 8), 256, 0, st, y, (const __nv_bfloat16 *)w, x, rows, k, round_out, group_rows, l2_policy_on());
}

}  // extern "C"
