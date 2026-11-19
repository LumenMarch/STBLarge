// split_engine.py: stbl/prefill_kernels.cuh lines 1121-1182, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// Tensor-core comparison (measurement only): block sums of one 32-value block by mma.sync m16n8k32 e4m3 (fp32
// accumulate from zero), 16 rows x 8 columns per warp; a [tile][16][32] e4m3 rows, b [tile][8][32] e4m3 columns.
__global__ void k_pf_mma_blocksum(float *out, const uint8_t *a, const uint8_t *b, int tiles) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (warp >= tiles) return;
    const uint8_t *A = a + (size_t)warp * 16 * 32, *B = b + (size_t)warp * 8 * 32;
    const int g = lane / 4, t = lane % 4;
    uint32_t ra[4], rb[2];
    ra[0] = *(const uint32_t *)(A + g * 32 + t * 4);
    ra[1] = *(const uint32_t *)(A + (g + 8) * 32 + t * 4);
    ra[2] = *(const uint32_t *)(A + g * 32 + 16 + t * 4);
    ra[3] = *(const uint32_t *)(A + (g + 8) * 32 + 16 + t * 4);
    rb[0] = *(const uint32_t *)(B + g * 32 + t * 4);
    rb[1] = *(const uint32_t *)(B + g * 32 + 16 + t * 4);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
    float *o = out + (size_t)warp * 16 * 8;
    o[g * 8 + t * 2] = c[0], o[g * 8 + t * 2 + 1] = c[1], o[(g + 8) * 8 + t * 2] = c[2], o[(g + 8) * 8 + t * 2 + 1] = c[3];
}

// The tree block sums of the same tiles (k_gemv_fp8's products and butterfly), to compare with the MMA's.
__global__ void k_pf_tree_blocksum(float *out, const uint8_t *a, const uint8_t *b, int tiles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 128) return;
    const int tile = i / 128, r = i % 128 / 8, c = i % 8;
    const uint8_t *A = a + ((size_t)tile * 16 + r) * 32, *B = b + ((size_t)tile * 8 + c) * 32;
    float p[32];
    for (int j = 0; j < 32; j++) p[j] = __fmul_rn(e4m3_value(A[j]), e4m3_value(B[j]));
    for (int o = 16; o > 0; o >>= 1)
        for (int j = 0; j < o; j++) p[j] = __fadd_rn(p[j], p[j + o]);
    out[i] = p[0];
}

// FP8 MMA throughput (measurement only): each warp issues 4 x iters independent m16n8k32 e4m3 MMAs.
__global__ void k_pf_mma_rate(float *out, int iters) {
    const uint32_t ra[4] = {0x38383838u ^ threadIdx.x, 0x30303030u, 0x28282828u, 0x38303830u}, rb[2] = {0x38383838u, 0x30383038u};
    float c[4][4] = {};
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[q][0]), "+f"(c[q][1]), "+f"(c[q][2]), "+f"(c[q][3])
                         : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
    float s = 0.f;
    for (int q = 0; q < 4; q++) s += c[q][0] + c[q][1] + c[q][2] + c[q][3];
    if (s == 12345.f) out[0] = s;
}

// FP32 FMA throughput (measurement only): 8 independent chains per thread.
__global__ void k_pf_ffma_rate(float *out, int iters) {
    float a[8];
    for (int q = 0; q < 8; q++) a[q] = threadIdx.x * 1e-3f + q;
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = fmaf(a[q], 0.999f, 0.5f);
    float s = 0.f;
    for (int q = 0; q < 8; q++) s += a[q];
    if (s == 12345.f) out[0] = s;
}

}  // namespace

extern "C" {

void stbl_pf_mma_blocksum(float *mma, float *tree, const void *a, const void *b, int tiles, cudaStream_t st) {
    k_pf_mma_blocksum<<<GRID(tiles * 32, 256), 256, 0, st>>>(mma, (const uint8_t *)a, (const uint8_t *)b, tiles);
    k_pf_tree_blocksum<<<GRID(tiles * 128, 256), 256, 0, st>>>(tree, (const uint8_t *)a, (const uint8_t *)b, tiles);
}
void stbl_pf_rate(float *out, int mma, int blocks, int iters, cudaStream_t st) {
    if (mma) k_pf_mma_rate<<<blocks, 256, 0, st>>>(out, iters);
    else k_pf_ffma_rate<<<blocks, 256, 0, st>>>(out, iters);
}

}  // extern "C"
