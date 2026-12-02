// Hy4-flash: the scout's 4-bit weights (STBL_HY_SCOUT_Q4; models/hy_v4_flash/kernels.h). MXFP4 copies of BF16 matrices made at
// load (e2m1 values, an E8M0 scale per 32 along a row, the engine's MXFP4 rounding: ops/draft_screen.cu k_quant_mx4), in the
// checkpoint layout the expert kernels read (codes [rows][k / 2], value 2i in the low nibble of byte i; scales [rows][k / 32]),
// and the two attention kernels that read kv_b column-wise or with the gate. Only the stall-time guess / scout reads them; the
// forwards keep the BF16 weights. A compile unit (S10).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

namespace {

// One warp per 32-value block of a row: a = max(|v|, 6 * 2^-126), scale = 2^ceil(log2(a / 6)), value = the e2m1 grid point
// nearest v / scale (ties to even), clamped to +-6; as k_quant_mx4 (there from an FP8 copy, here from BF16).
__global__ void k_hy_quant_mx4(uint8_t *codes, uint8_t *s4, const __nv_bfloat16 *w, size_t blocks) {
    const size_t b = (size_t)blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= blocks) return;
    const float v = __bfloat162float(w[b * 32 + lane]);
    const float a = fmaxf(warp_max(fabsf(v)), 6.f * exp2f(-126.f));
    const float sc = pow2_ceil(a * (1.0f / 6.0f));
    const float f = fp4_round(fminf(fmaxf(v / sc, -6.f), 6.f)), m = fabsf(f);
    uint32_t c = m <= 2.f ? (uint32_t)(m * 2.f) : (m <= 4.f ? (uint32_t)m + 2u : 7u);
    if (f < 0.f) c |= 8u;
    const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);
    if (!(lane & 1)) codes[b * 16 + lane / 2] = (uint8_t)(c | hi << 4);
    if (lane == 0) s4[b] = (uint8_t)(__float_as_uint(sc) >> 23);
}

__device__ __forceinline__ void fp4_lut(float *lut) {
    if (threadIdx.x < 16) {
        const float t[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        lut[threadIdx.x] = threadIdx.x & 8 ? -t[threadIdx.x & 7] : t[threadIdx.x];
    }
}

// k_q_absorb_v on the MXFP4 kv_b: qa[j][h][c] = the fma chain over d = 0 .. nope - 1 of q[j][h][d] * w[d][c], w the decoded
// value (code times scale, exact). Thread = 2 adjacent columns (one code byte a row; a warp reads 32 contiguous bytes of a row),
// 256 threads a head of 512 columns; kQ4U rows in flight (read before pdl_wait: weights only).
constexpr int kQ4T = 256, kQ4U = 16, kQ4Nope = 256;
template <int NP>
__global__ void __launch_bounds__(kQ4T) k_q_absorb_q4(float *qa, const float *q, const uint8_t *codes, const uint8_t *s4, int heads,
                                                      int nope, int rope, int vdim, int rank) {
    __shared__ float qs[NP][kQ4Nope];
    __shared__ float lut[16];
    const int h = blockIdx.x, c0 = threadIdx.x * 2, qk = nope + rope, la = rank + rope, rb = rank / 2, rs = rank / 32;
    const size_t r0 = (size_t)h * (nope + vdim);
    uint8_t cw[kQ4U], sw[kQ4U];
#pragma unroll
    for (int u = 0; u < kQ4U; u++) {
        cw[u] = __ldcs(codes + (r0 + u) * rb + threadIdx.x);
        sw[u] = s4[(r0 + u) * rs + c0 / 32];
    }
    pdl_wait();
    fp4_lut(lut);
    for (int t = threadIdx.x; t < NP * nope; t += kQ4T) qs[t / nope][t % nope] = q[((size_t)(t / nope) * heads + h) * qk + t % nope];
    __syncthreads();
    float a0[NP], a1[NP];
#pragma unroll
    for (int j = 0; j < NP; j++) a0[j] = a1[j] = 0.f;
    for (int d0 = 0; d0 < nope; d0 += kQ4U) {
#pragma unroll
        for (int u = 0; u < kQ4U; u++) {
            const float sc = e8m0(sw[u]), w0 = lut[cw[u] & 15] * sc, w1 = lut[cw[u] >> 4] * sc;
            if (d0 + kQ4U + u < nope) {
                cw[u] = __ldcs(codes + (r0 + d0 + kQ4U + u) * rb + threadIdx.x);
                sw[u] = s4[(r0 + d0 + kQ4U + u) * rs + c0 / 32];
            }
#pragma unroll
            for (int j = 0; j < NP; j++) {
                const float qv = qs[j][d0 + u];
                a0[j] = fmaf(qv, w0, a0[j]);
                a1[j] = fmaf(qv, w1, a1[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NP; j++) {
        float *o = qa + ((size_t)j * heads + h) * la + c0;
        o[0] = a0[j], o[1] = a1[j];
    }
    for (int r = threadIdx.x; r < rope; r += kQ4T)
        for (int j = 0; j < NP; j++) qa[((size_t)j * heads + h) * la + rank + r] = q[((size_t)j * heads + h) * qk + nope + r];
}

// k_attn_vup_gate_v on the MXFP4 kv_b: out[j][h][v] = bf16(bf16(the row's dot product with olat[j][h]) * bf16(sigmoid(gate))).
// Warp = kQ4R rows; lane l the row's columns 16 l .. 16 l + 15 (8 bytes of codes, scale byte l / 2), in order, then the warp's
// butterfly; olat of the NP positions staged in shared memory, column c at c + c / 16 * 4 (the lanes' 16-byte reads, 20 floats
// apart, on distinct banks).
constexpr int kQ4R = 2, kQ4Rank = 512, kQ4Pad = kQ4Rank + kQ4Rank / 4;
template <int NP>
__global__ void __launch_bounds__(256) k_vup_gate_q4(float *out, const float *olat, const uint8_t *codes, const uint8_t *s4, const float *gate,
                                                     int heads, int nope, int vdim) {
    __shared__ __align__(16) float os[NP][kQ4Pad];
    __shared__ float lut[16];
    const int h = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x & 31, v0 = (blockIdx.y * 8 + w) * kQ4R;
    uint2 cw[kQ4R];
    uint8_t sw[kQ4R];
#pragma unroll
    for (int rr = 0; rr < kQ4R; rr++) {
        const size_t row = (size_t)h * (nope + vdim) + nope + v0 + rr;
        cw[rr] = __ldcs(reinterpret_cast<const uint2 *>(codes + row * (kQ4Rank / 2)) + lane);
        sw[rr] = s4[row * (kQ4Rank / 32) + lane / 2];
    }
    pdl_wait();
    fp4_lut(lut);
    for (int t = threadIdx.x; t < NP * kQ4Rank; t += 256)
        os[t / kQ4Rank][t % kQ4Rank + t % kQ4Rank / 16 * 4] = olat[((size_t)(t / kQ4Rank) * heads + h) * kQ4Rank + t % kQ4Rank];
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < kQ4R; rr++) {
        const float sc = e8m0(sw[rr]);
        float wv[16];
#pragma unroll
        for (int e = 0; e < 8; e++) {
            wv[e] = lut[(cw[rr].x >> (4 * e)) & 15] * sc;
            wv[8 + e] = lut[(cw[rr].y >> (4 * e)) & 15] * sc;
        }
        float acc[NP];
#pragma unroll
        for (int j = 0; j < NP; j++) {
            acc[j] = 0.f;
            const float4 *ov = reinterpret_cast<const float4 *>(&os[j][20 * lane]);
#pragma unroll
            for (int f = 0; f < 4; f++) {
                const float4 x = ov[f];
                acc[j] = fmaf(x.x, wv[4 * f], acc[j]);
                acc[j] = fmaf(x.y, wv[4 * f + 1], acc[j]);
                acc[j] = fmaf(x.z, wv[4 * f + 2], acc[j]);
                acc[j] = fmaf(x.w, wv[4 * f + 3], acc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NP; j++) {
            const float a = warp_sum(acc[j]);
            if (lane == 0) {
                const size_t at = (size_t)j * heads * vdim + (size_t)h * vdim + v0 + rr;
                const float g = bf16r(1.f / (1.f + expf(-gate[at])));
                out[at] = bf16r(__fmul_rn(bf16r(a), g));
            }
        }
    }
}

}  // namespace

extern "C" {

int stbl_hy_quant_mx4(void *codes, void *s4, const void *w, int rows, int k, cudaStream_t st) {
    if (rows < 1 || k % 32) return 0;
    const size_t blocks = (size_t)rows * (k / 32);
    k_hy_quant_mx4<<<(unsigned)GRID(blocks, 8), 256, 0, st>>>((uint8_t *)codes, (uint8_t *)s4, (const __nv_bfloat16 *)w, blocks);
    return 1;
}

int stbl_hy_q_absorb_q4(float *qa, const float *q, const void *codes, const void *s4, int n, int heads, int nope, int rope, int vdim,
                        int rank, cudaStream_t st) {
    if (n < 1 || n > 8 || rank != kQ4T * 2 || nope % kQ4U || nope > kQ4Nope) return 0;
    switch (n) {
#define QA(c) case c: launch(k_q_absorb_q4<c>, heads, kQ4T, 0, st, qa, q, (const uint8_t *)codes, (const uint8_t *)s4, heads, nope, rope, vdim, rank); break;
        QA(1) QA(2) QA(3) QA(4) QA(5) QA(6) QA(7) QA(8)
#undef QA
    }
    return 1;
}

int stbl_hy_vup_gate_q4(float *out, const float *olat, const void *codes, const void *s4, const float *gate, int n, int heads, int nope,
                        int vdim, int rank, cudaStream_t st) {
    if (n < 1 || n > 8 || rank != kQ4Rank || vdim % (8 * kQ4R) || ((uintptr_t)codes & 7)) return 0;
    const dim3 g(heads, vdim / (8 * kQ4R));
    switch (n) {
#define VG(c) case c: launch(k_vup_gate_q4<c>, g, 256, 0, st, out, olat, (const uint8_t *)codes, (const uint8_t *)s4, gate, heads, nope, vdim); break;
        VG(1) VG(2) VG(3) VG(4) VG(5) VG(6) VG(7) VG(8)
#undef VG
    }
    return 1;
}

}  // extern "C"
