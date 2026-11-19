// split_engine.py: stbl/kernels.cu lines 1779-1858, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// argmax over row + bias, the lowest index among equal maxima: each block reduces a strided share into
// (pv, pi)[block], then k_argmax_final reduces the blocks into *out.
__device__ inline void amax_merge(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) v = v2, i = i2;
}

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

// As k_argmax_add / k_argmax_final, also keeping the second-largest value (the largest over the other entries, so
// equal to the top one when tied): pv2[block] and vals[0..1] = top, second.
__device__ inline void amax2_merge(float &v, int &i, float &v2, float b, int bi, float b2) {
    if (b > v || (b == v && bi < i)) v2 = fmaxf(v, b2), v = b, i = bi;
    else v2 = fmaxf(v2, b);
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
