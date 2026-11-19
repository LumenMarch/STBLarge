// ops/swiglu.cuh: what other compile units use of ops/swiglu.cu (S10): the routing weights' argument
// (models/deepseek_v41/kernels_fused.cu).
#pragma once
#include "ops/common.cuh"

namespace {

// SwiGLU with the training clamps: out = bf16(silu(min(g, lim)) * clamp(u, -lim, lim) * w).
struct Weights {
    float w[kMxBatch];
};

}  // namespace
