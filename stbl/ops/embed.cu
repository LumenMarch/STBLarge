// split_engine.py: stbl/kernels.cu lines 1764-1778, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

__global__ void k_embed(float *h, const __nv_bfloat16 *table, int token, int dim, int hc) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const float v = __bfloat162float(table[(size_t)token * dim + i]);
    for (int j = 0; j < hc; j++) h[(size_t)j * dim + i] = v;
}

// Token from device memory (one copy of the row).
__global__ void k_embed_dev(float *h, const __nv_bfloat16 *table, const int *token, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) h[i] = __bfloat162float(table[(size_t)*token * dim + i]);
}

}  // namespace

extern "C" {

void stbl_embed_dev(float *h, const void *table, const int *token, int dim, cudaStream_t st) {
    launch(k_embed_dev, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim);
}
void stbl_embed(float *h, const void *table, int token, int dim, int hc, cudaStream_t st) {
    launch(k_embed, GRID(dim, 256), 256, 0, st, h, (const __nv_bfloat16 *)table, token, dim, hc);
}

}  // extern "C"
