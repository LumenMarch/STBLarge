// The GPU's cold read time of one buffer (a measurement: STBL_BW_PROBE in core/bw_probe.cu). A compile unit (kernels.h).
#include "ops/common.cuh"

#include <algorithm>
#include <vector>

namespace {

// 16-byte streaming loads, strided over the grid (a warp's loads consecutive, as the GEMV kernels read)
__global__ void k_bw_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    const size_t step = (size_t)gridDim.x * blockDim.x;
#pragma unroll 8
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += step) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

}  // namespace

extern "C" {

// Microseconds of one read of `bytes` (rounded down to 16) at p by `blocks` blocks (0: four per SM) of 256 threads, each read right after a
// read of `flush` (flush_bytes, larger than the L2) so that p comes from memory; the median of `reps` reads, each timed alone
// with events on st (the launch's own cost included: subtract the time of a tiny read).
double stbl_bw_read_us(const void *p, size_t bytes, const void *flush, size_t flush_bytes, int blocks, int reps, cudaStream_t st) {
    unsigned *out = nullptr;  // (the kernel's never-taken store: this call's own, freed before it returns)
    if (cudaMalloc(&out, sizeof(unsigned)) != cudaSuccess) return -1;
    if (blocks <= 0) {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        blocks = 4 * std::max(sms, 1);
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    std::vector<float> ms;
    for (int r = 0; r < reps; r++) {
        if (flush) k_bw_read<<<blocks, 256, 0, st>>>((const uint4 *)flush, flush_bytes / 16, out);
        cudaEventRecord(a, st);
        k_bw_read<<<blocks, 256, 0, st>>>((const uint4 *)p, bytes / 16, out);
        cudaEventRecord(b, st);
        cudaEventSynchronize(b);
        float t = 0;
        cudaEventElapsedTime(&t, a, b);
        ms.push_back(t);
    }
    cudaEventDestroy(a), cudaEventDestroy(b);
    cudaFree(out);
    if (cudaGetLastError() != cudaSuccess || ms.empty()) return -1;
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.0;
}

}  // extern "C"
