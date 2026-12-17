// Shared Philox4x64-10 and Gumbel-Max helpers (exact match to serve.py's numpy Philox4x64-10 and core/sample.cu).
#pragma once
#include <math.h>
#include <stdint.h>

namespace {

__host__ __device__ __forceinline__ uint64_t gmb_mulhi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (uint64_t)(((unsigned __int128)a * b) >> 64);
#endif
}

// numpy's Philox4x64-10 (random/src/philox/philox.h): block at counter (c0, c1, 0, 0), key (k0, k1).
__host__ __device__ __forceinline__ void stbl_philox4x64(uint64_t c0, uint64_t c1, uint64_t k0, uint64_t k1, uint64_t *out) {
    uint64_t c2 = 0, c3 = 0;
#pragma unroll
    for (int r = 0; r < 10; r++) {
        if (r) k0 += 0x9E3779B97F4A7C15ull, k1 += 0xBB67AE8584CAA73Bull;
        const uint64_t a = 0xD2E7470EE14C6C93ull, b = 0xCA5A826395121157ull;
        const uint64_t hi0 = gmb_mulhi(a, c0), lo0 = a * c0, hi1 = gmb_mulhi(b, c2), lo1 = b * c2;
        const uint64_t n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0, c1 = lo1, c2 = n2, c3 = lo0;
    }
    out[0] = c0, out[1] = c1, out[2] = c2, out[3] = c3;
}

// -ln(-ln u), u = (w >> 11) * 2^-53, matching core/sample.cu sg_gumbel() and numpy's Gumbel noise.
__host__ __device__ __forceinline__ float stbl_gumbel_f32(uint64_t w) {
    const uint64_t q = w >> 11;
    if (!q) return -INFINITY;
    const float a = q > (1ull << 52) ? -log1pf(-(float)((1ull << 53) - q) * 0x1p-53f) : -logf((float)q * 0x1p-53f);
    return -logf(a);
}

__host__ __device__ __forceinline__ float stbl_gumbel_at(int v, int64_t pos, uint64_t k0, uint64_t k1) {
    uint64_t w[4];
    stbl_philox4x64((uint64_t)(v >> 2) + 1, (uint64_t)pos, k0, k1, w);
    return stbl_gumbel_f32(w[v & 3]);
}

}  // namespace
