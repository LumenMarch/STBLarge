// split_engine.py: stbl/kernels.cu lines 1859-1913, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/topk.cuh"

namespace {

// picks[0..min(n, k)) = offset + the indices of the k largest s (the lowest index first among equal scores), in
// ascending order. One block of 1024 threads: a 4-pass radix select finds the k-th largest key, then one ordered
// pass places each kept index after the larger keys and the earlier equal keys before it.
__global__ void k_index_topk(int *picks, const float *s, int n, int k, int offset) {
    pdl_wait();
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

void stbl_index_topk(int *picks, const float *s, int n, int k, int offset, cudaStream_t st) {
    launch(k_index_topk, 1, 1024, 0, st, picks, s, n, k, offset);
}

}  // extern "C"
