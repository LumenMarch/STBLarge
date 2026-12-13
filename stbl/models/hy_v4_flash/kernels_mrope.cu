// Hy4-flash: the RoPE rows of positions with a 3-D position (models/hy_v4_flash/images.cu hy_mm_tables). A compile unit (stbl/Makefile
// HY_VISION_LAST: linked after everything else, so that the code before keeps its place).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

// dst [rows][rope / 2][cos, sin] of positions pos3 [rows][3] (t, h, w) from the text table cs [pos][rope / 2][cos, sin]
// (stbl_rope_table_il's: BF16 values of fp32 p x inv_freq[f]): frequency f takes the H plane's position when f % 3 == 1 and f < lh
// (3 x mrope_section[1]), the W plane's when f % 3 == 2 and f < lw (3 x mrope_section[2]), else T's (recomposition_frequencies,
// modeling_hy_v4_flash.py 133-141: the angle of each plane computed alike, then the frequencies picked). Each value a copy of the
// text table's at that plane's position, so a row of three equal positions p is the table's row p.
__global__ void k_hy_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int half, int lh, int lw) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)rows * half) return;
    const int r = (int)(i / half), f = (int)(i % half);
    const int ax = (f % 3 == 1 && f < lh) ? 1 : (f % 3 == 2 && f < lw) ? 2 : 0;
    const size_t src = ((size_t)pos3[3 * r + ax] * half + f) * 2;
    dst[2 * i] = cs[src];
    dst[2 * i + 1] = cs[src + 1];
}

}  // namespace

extern "C" void stbl_hy_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rope, int lh, int lw, cudaStream_t st) {
    const int half = rope / 2;
    if (rows > 0) launch(k_hy_mrope_rows, dim3((unsigned)GRID((size_t)rows * half, 256)), 256, 0, st, dst, cs, pos3, rows, half, lh, lw);
}
