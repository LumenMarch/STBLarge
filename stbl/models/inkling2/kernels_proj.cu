// Inkling 2: the dense projections (y [n][rows] = x [n][k] W^T) with each output summed in the order of a summation tree
// (W, tile, comb) (tree_dot.cuh), a thread an output. BF16 or FP32 weights; x holds the values the products take (exact in
// fp32 for BF16 x BF16 values, so fma and multiply-then-add agree). A compile unit; the entry point is declared in
// models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "models/inkling2/tree_dot.cuh"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

__global__ void ik_proj_tree(float *y, const void *w, int wbf16, const float *x, int rows, int k, int n, int W, int tile, int comb,
                             int round_out) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n * rows) return;
    const int c = (int)(i / rows), r = (int)(i % rows);
    const float *xc = x + (size_t)c * k;
    const float a = ik_tree_dot(
        [&](int j, float &xv, float &wv) {
            xv = xc[j];
            wv = wbf16 ? __uint_as_float((uint32_t)((const uint16_t *)w)[(size_t)r * k + j] << 16) : ((const float *)w)[(size_t)r * k + j];
        },
        k, W, tile, comb);
    y[i] = round_out ? bf16r(a) : a;
}

}  // namespace

extern "C" {

void stbl_ik_proj_tree(float *y, const void *w, int wbf16, const float *x, int rows, int k, int n, int W, int tile, int comb, int round_out,
                       cudaStream_t st) {
    if (n <= 0) return;
    if (rows <= 0 || k <= 0 || W < 1 || W > 32 || tile < 1 || comb < 0 || comb > 1 || (comb == 1 && (W & (W - 1))))
        throw std::runtime_error("stbl_ik_proj_tree: " + std::to_string(rows) + " x " + std::to_string(k) + " tree " + std::to_string(W) + " / " +
                                 std::to_string(tile) + " / " + std::to_string(comb));
    launch(ik_proj_tree, (unsigned)GRID((size_t)n * rows, 256), 256, 0, st, y, w, wbf16, x, rows, k, n, W, tile, comb, round_out);
}

}  // extern "C"
