// split_engine.py: stbl/kernels.cu lines 1582-1617, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

#include <algorithm>

namespace {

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

}  // namespace

extern "C" {

void stbl_sqrt_softplus(float *s, int n, cudaStream_t st) { launch(k_sqrt_softplus, GRID(n, 256), 256, 0, st, s, n); }
void stbl_rows_eq(int *eq, const float *a, const float *b, int rows, int dim, cudaStream_t st) {
    if (rows > 0) k_rows_eq<<<rows, 256, 0, st>>>(eq, a, b, dim);
}
void stbl_rows_copy(float *dst, const float *src, const int *d, const int *s, int n, int dim, cudaStream_t st) {
    for (int r0 = 0; r0 < n; r0 += 64) {  // RowsMap holds 64 rows: one launch per 64 (any n)
        const int k = std::min(64, n - r0);
        RowsMap mp;
        for (int c = 0; c < k; c++) mp.d[c] = d[r0 + c], mp.s[c] = s[r0 + c];
        k_rows_copy<<<dim3(4, k), 256, 0, st>>>(dst, src, mp, dim);
    }
}
void stbl_sqrt_softplus_to(float *h, const float *s, int n, cudaStream_t st) {
    launch(k_sqrt_softplus_to, GRID(n, 256), 256, 0, st, h, s, n);
}

}  // extern "C"
