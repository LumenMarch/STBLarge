// ops/expert_cols.cuh: what other compile units use of ops/expert_cols.cu (S10): the multi-column launch's layout
// (ops/gemv_n.cu).
#pragma once
#include "ops/common.cuh"

namespace {

// Several positions at once: column c reads x + c * xs and writes y + c * rows; the weights are loaded
// once for all n <= kCols columns, and every column gets exactly the arithmetic of the one-column kernel.
constexpr int kCols = 8;

// Matrix blockIdx.y with its n[] columns (positions routed to the same expert): the weights are staged
// and decoded once, each column computed exactly as k_gemv_mxfp4 computes one.
struct MxCols {
    const uint8_t *w[kMxBatch];
    const uint8_t *s[kMxBatch];  // the checkpoint layout (k_gemv_mxfp4_cv<G, R, true>): the scales; w holds the codes
    int n[kMxBatch];
    const float *x[kMxBatch][kCols];
    float *y[kMxBatch][kCols];
};

}  // namespace
