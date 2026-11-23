// Hy4-flash: the indexer's steps that take the position from the device (a CUDA graph's replay of an indexed layer's attention;
// models/hy_v4_flash/kernels.h). A compile unit (S10).
#include "ops/common.cuh"
#include "ops/topk.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

// Row j of x (BF16 values) into tk row *dpos + j as BF16 (k_hy_to_bf16's conversion).
__global__ void k_hy_tk_write(uint16_t *tk, const float *x, const int *dpos, int dim) {
    pdl_wait();
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) tk[((size_t)*dpos + j) * dim + i] = (uint16_t)(__float_as_uint(x[(size_t)j * dim + i]) >> 16);
}

// ops/topk.cu's k_index_topk (the same code), on score row blockIdx.x with its count from the position *dpos + blockIdx.x:
// (q / ratio) from q >= dense_max on; below it nothing (the recipe launches no top-k for such a position).
__global__ void k_hy_index_topk(int *picks_all, const float *s_all, size_t lds, const int *dpos, int dense_max, int ratio, int k) {
    pdl_wait();
    const int q = *dpos + (int)blockIdx.x;
    if (q < dense_max) return;
    const int n = q / ratio, offset = 0;
    int *picks = picks_all + (size_t)blockIdx.x * k;
    const float *s = s_all + (size_t)blockIdx.x * lds;
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ int hist[256], wg[32], we[32];
    __shared__ unsigned prefix;  // key bits fixed so far
    __shared__ int need;         // picks still wanted among the keys with that prefix
    if (threadIdx.x == 0) prefix = 0, need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned key = fkey(s[i]);
            if ((key & hi) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            while (hist[b] < need) need -= hist[b--];
            prefix |= (unsigned)b << shift;
        }
        __syncthreads();
    }
    const unsigned T = prefix;
    const int quota = need, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    int base_g = 0, base_e = 0;  // larger / equal keys before this chunk (every thread keeps the same count)
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int i = c0 + threadIdx.x;
        const unsigned key = i < n ? fkey(s[i]) : 0u;
        const bool gt = i < n && key > T, eq = i < n && key == T;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = offset + i;
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

}  // namespace

extern "C" {

void stbl_hy_tk_write(uint16_t *tk, const float *x, const int *dpos, int n, int dim, cudaStream_t st) {
    if (n > 0) launch(k_hy_tk_write, dim3(GRID(dim, 128), n), 128, 0, st, tk, x, dpos, dim);
}
void stbl_hy_index_topk_dev(int *picks, const float *s, size_t lds, const int *dpos, int dense_max, int ratio, int k, int n, cudaStream_t st) {
    if (n > 0) launch(k_hy_index_topk, n, 1024, 0, st, picks, s, lds, dpos, dense_max, ratio, k);
}

}  // extern "C"
