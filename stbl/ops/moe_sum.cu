// split_engine.py: stbl/kernels.cu lines 1636-1652, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

__global__ void k_axpy(float *y, const float *x, float a, int n) {  // y += a*x (fp32)
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += a * x[i];
}

// out[j] = bf16(((0 + eo[j][0]) + ... + eo[j][K-1]) + shared[j]): the additions of the per-expert axpy calls.
__global__ void k_moe_sum(float *out, const float *eo, const float *shared, int n, int K, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float v = 0.f;
    for (int r = 0; r < K; r++) v += eo[((size_t)j * K + r) * dim + d];
    out[i] = bf16r(v + shared[i]);
}
