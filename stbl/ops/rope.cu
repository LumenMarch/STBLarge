// split_engine.py: stbl/kernels.cu lines 1015-1033, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// Rotary embedding on the last `rope` dims of each of `heads` rows of width `width`: adjacent pairs
// are complex numbers multiplied by (cos, sin) (conjugated when inverse); result rounded to bf16.
// Position blockIdx.y: x + y * xstride, cos_sin + y * rope (consecutive positions); with pos0, cos_sin is the table and
// the first position is read from *pos0 (so a CUDA graph can replay the launch at later positions).
__global__ void k_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, size_t xstride,
                       const int *pos0) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // pair index
    const int pairs = rope / 2;
    if (i >= heads * pairs) return;
    x += blockIdx.y * xstride, cos_sin += ((pos0 ? (size_t)*pos0 : 0) + blockIdx.y) * rope;
    const int h = i / pairs, p = i % pairs;
    float *v = x + (size_t)h * width + (width - rope) + 2 * p;
    const float c = cos_sin[2 * p], s = inverse ? -cos_sin[2 * p + 1] : cos_sin[2 * p + 1];
    const float a = v[0], b = v[1];
    v[0] = bf16r(a * c - b * s);
    v[1] = bf16r(a * s + b * c);
}

}  // namespace

extern "C" {

void stbl_rope(float *x, const float *cos_sin, int heads, int width, int rope, int inverse, cudaStream_t st) {
    launch(k_rope, GRID(heads * rope / 2, 256), 256, 0, st, x, cos_sin, heads, width, rope, inverse, 0, nullptr);
}
void stbl_rope_n(float *x, size_t xstride, const float *cos_sin, int n, int heads, int width, int rope, int inverse,
                 cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, cos_sin, heads, width, rope, inverse, xstride, nullptr);
}
void stbl_rope_n_at(float *x, size_t xstride, const float *table, const int *pos0, int n, int heads, int width, int rope,
                    int inverse, cudaStream_t st) {
    launch(k_rope, dim3(GRID(heads * rope / 2, 256), n), 256, 0, st, x, table, heads, width, rope, inverse, xstride, pos0);
}

}  // extern "C"
