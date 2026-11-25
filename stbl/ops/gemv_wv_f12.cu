// The wide-row BF16 GEMV (k_gemv_wv<NC, __nv_bfloat16>, ops/gemv_n.cu) on a lossless 12-bit packing of its matrix laid out
// for that kernel's loads (STBL_F12_RES: Hy4-flash's resident linear_gate / q_b / o_proj, called through hy_gemv in
// models/hy_v4_flash/attn_mla.cu; the format core/wv12_format.h, the converter stbl/f12resconv.cpp). Only the step that
// brings a stage of weights into shared memory differs: instead of a lane's two 16-byte BF16 loads per row it loads 16 raw
// bytes and 8 bytes of 4-bit exponent indexes, rebuilds the same 16 BF16 values (escapes from the matrix's list by a
// per-lane cursor) and writes them to the same shared-memory words. The multiply-add
// loop and the reduction are gemv_wv's, so every output is bit for bit the one of stbl_gemv_bf16_n on the decoded matrix
// (which for n = 1 is stbl_gemv_bf16, the same products and additions).
//
// The wv12 layout of a rows x k matrix (rows % 4 == 0, k % 512 == 0; core/wv12_format.h encodes and decodes it):
//   dense   rows x (k / 512) stages x 768 bytes; stage s of row r at (r * (k / 512) + s) * 768: 512 raw bytes then 256 bytes
//           of nibbles. Lane l of the warp covers the stage's values v = (l + 32 i) * 8 + e, i = 0, 1, e = 0..7 (the values
//           its two 16-byte BF16 loads would bring): raw byte at l * 16 + i * 8 + e = the value's sign and 7 mantissa bits,
//           nibble at byte 512 + l * 8 + (i * 8 + e) / 2, shift 4 * (e & 1) = its exponent minus the row's base, 15 = escape.
//   records rows x 48 bytes (Wv12Rec): the row's first escape in the list, its base, and each lane's escape count.
//   escapes all BF16 values of the matrix that escape, row by row, in each row lane by lane, each lane's in stage order.
#include "ops/common.cuh"

namespace {

struct Wv12Rec {
    uint32_t start;  // the row's first escape in the list
    uint8_t base;    // the exponent of nibble 0
    uint8_t pad[11];
    uint8_t cnt[32];  // escapes of lanes 0..31 in the row
};
static_assert(sizeof(Wv12Rec) == 48, "wv12 record");

constexpr int kWv12T = 16;  // blocks of 32 values per stage: gemv_n.cu's kWvT, the stage the layout is cut in (512 values)

__device__ __forceinline__ uint32_t wv12_val(uint32_t raw, uint32_t nib, uint32_t base, const uint16_t *esc, uint32_t &cur) {
    if (nib == 15u) return esc[cur++];
    return ((raw & 0x80u) << 8) | ((base + nib) << 7) | (raw & 0x7fu);
}

template <int NC>
__global__ void __launch_bounds__(256, 2) k_gemv_wv_f12(float *y, const uint8_t *dense, const Wv12Rec *rec, const uint16_t *esc,
                                                        const float *x, size_t xs, int rows, int k, int round_out) {
    constexpr int T = kWv12T, P = T * 2 + 4;  // gemv_wv's WT = 2 (BF16)
    extern __shared__ __align__(16) uint32_t wv_sm[];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const int ns = k / (32 * T);
    const uint8_t *d0 = dense + (size_t)rw * ns * 768;
    const float *xr = x + 4 * j;
    uint32_t *sw = wv_sm + threadIdx.x / 32 * 4 * 8 * P;
    const uint32_t *col = sw + (g * 8 + j) * P;
    uint32_t base[4], cur[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {  // the lane's first escape in row q: the row's start plus the counts of the lanes before it
        const Wv12Rec &R = rec[rw + q];
        const uint32_t c = R.cnt[lane];
        uint32_t incl = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o);
            if (lane >= o) incl += v;
        }
        base[q] = R.base, cur[q] = R.start + incl - c;
    }
    uint4 nr[4];
    uint2 nn[4];
    auto load = [&](int s) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint8_t *p = d0 + ((size_t)q * ns + s) * 768;
            nr[q] = __ldcs((const uint4 *)p + lane);
            nn[q] = __ldcs((const uint2 *)(p + 512) + lane);
        }
    };
    float acc[NC][4] = {};
    load(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    for (int s = 0; s < ns; s++) {
        __syncwarp();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t rv[4] = {nr[q].x, nr[q].y, nr[q].z, nr[q].w};
            const uint64_t nb = ((uint64_t)nn[q].y << 32) | nn[q].x;
#pragma unroll
            for (int i = 0; i < 2; i++) {  // gemv_wv's store of the lane's 16-byte load i: block (lane + 32 i) / 4, thread 2 (lane % 4)
                uint32_t wd[4];
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const int t = i * 8 + 2 * p;
                    const uint32_t lo = wv12_val((rv[t / 4] >> (8 * (t % 4))) & 0xffu, (uint32_t)(nb >> (4 * t)) & 15u, base[q], esc, cur[q]);
                    const uint32_t hi = wv12_val((rv[(t + 1) / 4] >> (8 * ((t + 1) % 4))) & 0xffu, (uint32_t)(nb >> (4 * (t + 1))) & 15u,
                                                 base[q], esc, cur[q]);
                    wd[p] = lo | (hi << 16);
                }
                const int b = (lane + 32 * i) / 4, j0 = 2 * (lane % 4);
                uint32_t *d = sw + (q * 8 + j0) * P + b * 2;
                *(uint2 *)d = make_uint2(wd[0], wd[1]), *(uint2 *)(d + P) = make_uint2(wd[2], wd[3]);
            }
        }
        __syncwarp();
        if (s + 1 < ns) load(s + 1);
        const int t0 = s * T;
#pragma unroll 2
        for (int u = 0; u < T; u += 2) {  // gemv_wv's loop for W = BF16, word for word
            const uint4 wq = *(const uint4 *)(col + u * 2);
            const uint32_t wv[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
            for (int e = 0; e < 2; e++) {
                float wf[4];
                wf[0] = __uint_as_float(wv[2 * e] << 16), wf[1] = __uint_as_float(wv[2 * e] & 0xffff0000u);
                wf[2] = __uint_as_float(wv[2 * e + 1] << 16), wf[3] = __uint_as_float(wv[2 * e + 1] & 0xffff0000u);
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float4 xv = *(const float4 *)(xr + (size_t)c * xs + (t0 + u + e) * 32);
                    acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                    acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                    acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                    acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            v[e] = acc[c][e];
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 4);  // lane xor 16
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 2);  // xor 8
            v[e] += __shfl_xor_sync(0xffffffffu, v[e], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) y[(size_t)c * rows + r] = round_out ? bf16r(a) : a;
    }
}

}  // namespace

extern "C" {

// y[n][rows] = W x[n][k] with W in the wv12 layout (dense, rec, esc); bit for bit stbl_gemv_bf16_n(y, decoded W, x, xs, rows,
// k, round_out, 0, n). 0 = not covered (n outside 1..8, rows % 4, k % 512, xs % 4, 16-byte alignment of dense or x).
int stbl_gemv_wv_f12(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, size_t xs, int rows, int k,
                     int round_out, int n, cudaStream_t st) {
    if (n < 1 || n > 8 || rows < 4 || rows % 4 || k % (32 * kWv12T) || xs % 4 || (((uintptr_t)dense | (uintptr_t)x) & 15)) return 0;
    const int threads = rows >= 4096 ? 256 : 64, smem = threads / 32 * 4 * 8 * (kWv12T * 2 + 4) * 4;
    const uint8_t *d = (const uint8_t *)dense;
    const Wv12Rec *r = (const Wv12Rec *)rec;
    switch (n) {
#define WV(c) case c: launch(k_gemv_wv_f12<c>, GRID(rows, threads / 8), threads, smem, st, y, d, r, esc, x, xs, rows, k, round_out); break;
        WV(1) WV(2) WV(3) WV(4) WV(5) WV(6) WV(7) WV(8)
#undef WV
    }
    return 1;
}

}  // extern "C"
