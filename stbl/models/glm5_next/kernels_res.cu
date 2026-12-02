// GLM-5.3-Flash's STBL_F12_RES prefill decode (models/glm5_next/kernels.h): a wv12 block back into its BF16 matrix, for the
// prefill's lane-strided GEMM on a sub-chunk of more than kMaxPos positions (GlmResRecipe::pf_gemv, res_copy_pf.cu). A compile unit.
#include "ops/common.cuh"
#include "models/glm5_next/kernels.h"
#include "models/glm5_next/res_dec.h"

namespace {

// One thread a (row, lane): rows x 32 threads.
__global__ void k_glm_wv12_dec(uint16_t *out, const uint8_t *dense, const uint8_t *rec, const uint16_t *esc, int rows, int k) {
    pdl_wait();  // out may still be read by the kernel before (the previous layer's GEMM on the same buffer)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 32) return;
    glm_res_dec_lane(out, dense, rec, esc, k, i / 32, i % 32);
}

}  // namespace

extern "C" {

int stbl_glm_wv12_decode(uint16_t *out, const void *dense, const void *rec, const uint16_t *esc, int rows, int k, cudaStream_t st) {
    if (rows < 4 || rows % 4 || k <= 0 || k % 512) return 0;
    launch(k_glm_wv12_dec, GRID(rows * 32, 256), 256, 0, st, out, (const uint8_t *)dense, (const uint8_t *)rec, esc, rows, k);
    return 1;
}

}  // extern "C"
