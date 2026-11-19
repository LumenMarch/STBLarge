// split_engine.py: stbl/kernels.cu lines 1779-1858, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/argmax.cuh"

namespace {

__global__ void k_argmax_add(const float *row, const float *bias, int n, float *pv, int *pi) {
    pdl_wait();
    __shared__ float sv[256];
    __shared__ int si[256];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) amax_merge(v, idx, row[e] + bias[e], e);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) pv[blockIdx.x] = sv[0], pi[blockIdx.x] = si[0];
}

__global__ void k_argmax_final(const float *pv, const int *pi, int nb, int *out) {
    pdl_wait();
    __shared__ float sv[256];
    __shared__ int si[256];
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) amax_merge(v, idx, pv[b], pi[b]);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0];
}

__global__ void k_argmax2_add(const float *row, const float *bias, int n, float *pv, int *pi, float *pv2) {
    pdl_wait();
    __shared__ float sv[256], s2[256];
    __shared__ int si[256];
    float v = -INFINITY, v2 = -INFINITY;
    int idx = 0x7fffffff;
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x)
        amax2_merge(v, idx, v2, row[e] + bias[e], e, -INFINITY);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx, s2[threadIdx.x] = v2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            amax2_merge(sv[threadIdx.x], si[threadIdx.x], s2[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o], s2[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) pv[blockIdx.x] = sv[0], pi[blockIdx.x] = si[0], pv2[blockIdx.x] = s2[0];
}

__global__ void k_argmax2_final(const float *pv, const int *pi, const float *pv2, int nb, int *out, float *vals) {
    pdl_wait();
    __shared__ float sv[256], s2[256];
    __shared__ int si[256];
    float v = -INFINITY, v2 = -INFINITY;
    int idx = 0x7fffffff;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) amax2_merge(v, idx, v2, pv[b], pi[b], pv2[b]);
    sv[threadIdx.x] = v, si[threadIdx.x] = idx, s2[threadIdx.x] = v2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o)
            amax2_merge(sv[threadIdx.x], si[threadIdx.x], s2[threadIdx.x], sv[threadIdx.x + o], si[threadIdx.x + o], s2[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = si[0], vals[0] = sv[0], vals[1] = s2[0];
}

}  // namespace

extern "C" {

void stbl_argmax_add(int *out, const float *row, const float *bias, int n, float *pv, int *pi, cudaStream_t st) {
    launch(k_argmax_add, 256, 256, 0, st, row, bias, n, pv, pi);
    launch(k_argmax_final, 1, 256, 0, st, pv, pi, 256, out);
}
void stbl_argmax2_add(int *out, float *vals, const float *row, const float *bias, int n, float *pv, int *pi, float *pv2,
                      cudaStream_t st) {
    launch(k_argmax2_add, 256, 256, 0, st, row, bias, n, pv, pi, pv2);
    launch(k_argmax2_final, 1, 256, 0, st, pv, pi, pv2, 256, out, vals);
}

}  // extern "C"
