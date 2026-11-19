// split_engine.py: stbl/kernels.cu lines 1582-1617, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// Router scores: s = sqrt(softplus(logit)) (softplus threshold 20 as torch).
__global__ void k_sqrt_softplus(float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = s[i];
    s[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
}

// k_sqrt_softplus of s into h (pinned host memory the host reads after the stream's event: no copy node).
__global__ void k_rows_eq(int *eq, const float *a, const float *b, int dim) {
    const unsigned *x = (const unsigned *)a + (size_t)blockIdx.x * dim, *y = (const unsigned *)b + (size_t)blockIdx.x * dim;
    int d = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) d |= x[i] != y[i];
    d = __syncthreads_or(d);
    if (!threadIdx.x) eq[blockIdx.x] = !d;
}

struct RowsMap {
    int d[64], s[64];
};

__global__ void k_rows_copy(float *dst, const float *src, RowsMap mp, int dim) {
    const float *s = src + (size_t)mp.s[blockIdx.y] * dim;
    float *d = dst + (size_t)mp.d[blockIdx.y] * dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x) d[i] = s[i];
}

__global__ void k_sqrt_softplus_to(float *h, const float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = s[i];
    h[i] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
}
