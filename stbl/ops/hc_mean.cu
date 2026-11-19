// split_engine.py: stbl/kernels.cu lines 1754-1763, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// bf16(mean of the hc copies), the official h.mean(dim=2) of the bf16 residual stream.
__global__ void k_hc_mean(float *out, const float *h, int hc, int dim) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float s = 0.f;
    for (int j = 0; j < hc; j++) s += h[(size_t)j * dim + i];
    out[i] = bf16r(s / hc);
}
