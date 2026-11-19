// split_engine.py: stbl/kernels.cu lines 1618-1635, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// SwiGLU with the training clamps: out = bf16(silu(min(g, lim)) * clamp(u, -lim, lim) * w).
struct Weights {
    float w[kMxBatch];
};

// Segment blockIdx.y of `count` consecutive n-long segments, scaled by weights.w[blockIdx.y].
__global__ void k_swiglu(float *out, const float *g, const float *u, Weights weights, float limit, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float weight = weights.w[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    out += at, g += at, u += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}
