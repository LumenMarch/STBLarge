// Qwen3.8-Flash-Next's official BF16 checkpoint: the routed experts' F11 launches (core/f11_store.cu's slots; experts_bf16.cu
// qw_f12_gemv) with STBL_QW_F11_ROWRD=1 (read at load, load.cu qw_f11rd_switch; off by default) through a copy of ops/gemv_f11.cu's
// K kernel (k_f11k: f11_dot and its helpers, line for line) that differs in one place, how a segment's 192 code bytes reach the
// threads. There a row's thread j reads its own 24 bytes (512 + 24 j) by a 16-byte and an 8-byte load, so each of the two loads of
// the row's eight threads spans all six 32-byte sectors of the 192 bytes, and every sector is fetched twice. Here thread j reads
// the 16 bytes at 512 + 16 j and the 8 bytes at 640 + 8 j: the row's 192 bytes once, each sector by one load. At the segment's turn
// the row's threads put them in the warp's part of shared memory (behind the same __syncthreads() the activations' tile takes) and
// each takes its 24 bytes from there into the same six words as before.
// The bytes a thread decodes, the order it adds in and every rounding are k_f11k's: each output bit for bit stbl_f11_cols's
// (kq_bf16.h stbl_qw_f11rd_cols). The tail's codes (k % 512 values) are read as there: for the experts' shapes (down: k 640, 8 code
// bytes a thread) its one 8-byte load per thread already reads each sector once.
// A compile unit of its own (linked after the others).
#include <stdint.h>  // core/f11_format.h has no includes of its own: its includer brings these (as ops/gemv_f11.cu does)
#include <string.h>

#include <algorithm>
#include <vector>

#include "core/f11_format.h"
#include "models/qwen4_exp/kq_bf16.h"
#include "ops/common.cuh"

namespace {

constexpr int kZrExcW = 256;   // gemv_f11.cu kF11ExcW
constexpr int kZrCols = 8;     // gemv_f11.cu kF11Cols
constexpr int kZrCodeB = 192;  // a segment's code bytes of a row (f11::kSegBytesK - 512)

__device__ __forceinline__ uint32_t *zr_smem() {
    extern __shared__ __align__(16) uint32_t zr_sm[];
    return zr_sm;
}

// ---------------------------------------------------------------- gemv_f11.cu's helpers, as they are there
__device__ __forceinline__ void zr_stage(uint32_t *sw, const uint8_t *esc, uint32_t s0, uint32_t s1, int lane, const uint32_t *&ep,
                                         uint32_t &off) {
    const uint32_t s0a = s0 & ~3u, words = (s1 - s0a) / 4 + 2;
    const uint32_t *g = reinterpret_cast<const uint32_t *>(esc + s0a);
    if (words <= (uint32_t)kZrExcW) {
        for (uint32_t i = lane; i < words; i += 32) sw[i] = __ldg(g + i);
        __syncwarp();
        ep = sw, off = s0a;
    } else {
        ep = reinterpret_cast<const uint32_t *>(esc), off = 0;
    }
}

__device__ __forceinline__ void zr_ew(const uint32_t *ep, uint32_t off, uint32_t cur, uint32_t &e0, uint32_t &e1) {
    const uint32_t i = (cur - off) >> 2;
    e0 = ep[i], e1 = ep[i + 1];
}

template <int N>
__device__ __forceinline__ uint32_t zr_c12(const uint32_t (&w)[N], int b) {
    const int i = b / 32, s = b % 32;
    return (s <= 20 ? w[i] >> s : f11::fsr(w[i], w[i + 1], s)) & 0xfffu;
}

struct ZrCols {
    const uint8_t *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kZrCols];
    float *y[kMxBatch][kZrCols];
};

// gemv_f11.cu's F11Seg with the code bytes as read here: ca the row's code bytes 16 j .. 16 j + 15, cb 128 + 8 j .. + 7
struct ZrSeg {
    uint4 raw[4], ca;
    uint2 cb;
};

// Segment s of a row (row4: its first uint4): thread j's 4 raw words (as f11_seg) and its share of the row's code bytes
__device__ __forceinline__ ZrSeg zr_seg(const uint4 *row4, int s, int j) {
    const uint4 *p = row4 + s * (f11::kSegBytesK / 16);
    const uint8_t *c = reinterpret_cast<const uint8_t *>(p) + 512;
    ZrSeg v;
#pragma unroll
    for (int g = 0; g < 4; g++) v.raw[g] = __ldcs(p + g * 8 + j);
    v.ca = __ldcs(reinterpret_cast<const uint4 *>(c) + j);
    v.cb = __ldcs(reinterpret_cast<const uint2 *>(c + 128) + j);
    return v;
}

template <int NC>
__device__ __forceinline__ void zr_fma(float (&acc)[NC > 0 ? NC : 1][4], const float4 *tile, int i, uint32_t ab, uint32_t cd) {
    const float w0 = __uint_as_float(ab << 16), w1 = __uint_as_float(ab & 0xffff0000u);
    const float w2 = __uint_as_float(cd << 16), w3 = __uint_as_float(cd & 0xffff0000u);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 a = tile[128 * c + i];
        acc[c][0] = __fmaf_rn(a.x, w0, acc[c][0]);
        acc[c][1] = __fmaf_rn(a.y, w1, acc[c][1]);
        acc[c][2] = __fmaf_rn(a.z, w2, acc[c][2]);
        acc[c][3] = __fmaf_rn(a.w, w3, acc[c][3]);
    }
}

// gemv_f11.cu's f11_dot; codes: the warp's 4 rows x kZrCodeB bytes of shared memory (the only difference: the segments' code bytes)
template <int NC>
__device__ __forceinline__ void zr_dot(const ZrCols &b, const uint8_t *esc, int rows, int k, int ro, float4 *tile, uint32_t *se_all,
                                       uint8_t *codes) {
    const int e = blockIdx.y, lane = threadIdx.x & 31, j = threadIdx.x & 7;
    const int rb = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    const int r = min(rb, rows - 4) + (lane >> 3);  // past the end: repeat the last rows (the shuffles need every thread)
    const int segs = k / 512, t = k % 512, nb = t / 32;
    const uint64_t rowb = (uint64_t)segs * f11::kSegBytesK + (t ? (uint64_t)t + 8ull * (((3 * t + 63) / 64 + 7) / 8 * 8) : 0);
    const uint8_t *w = b.w[e];
    const uint4 *row4 = reinterpret_cast<const uint4 *>(w + rowb * r);
    const uint4 rec = __ldcs(reinterpret_cast<const uint4 *>(w + rowb * rows) + r);
    ZrSeg cur_s = {};
    if (segs) cur_s = zr_seg(row4, 0, j);
    uint32_t traw[12] = {}, tpw[3] = {}, tc[6] = {};
    const int g4 = nb / 4, p = nb % 4;
    if (t) {
        const uint8_t *t0 = w + rowb * r + (uint64_t)segs * f11::kSegBytesK;
#pragma unroll
        for (int g = 0; g < 3; g++)
            if (g < g4) {
                const uint4 v = __ldcs(reinterpret_cast<const uint4 *>(t0 + 128 * g + 16 * j));
                traw[4 * g] = v.x, traw[4 * g + 1] = v.y, traw[4 * g + 2] = v.z, traw[4 * g + 3] = v.w;
            }
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (i < p) tpw[i] = __ldcs(reinterpret_cast<const unsigned *>(t0 + 128 * g4 + 4 * p * j + 4 * i));
        const int cb = ((3 * t + 63) / 64 + 7) / 8 * 8;
#pragma unroll
        for (int i = 0; i < 3; i++)
            if (8 * i < cb) {
                const uint2 v = __ldcs(reinterpret_cast<const uint2 *>(t0 + t + cb * j + 8 * i));
                tc[2 * i] = v.x, tc[2 * i + 1] = v.y;
            }
    }
    pdl_wait();  // weights only before it (STBL_PDL)

    const uint32_t base4 = (rec.y & 255u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;
    const uint32_t s0 = (uint32_t)__shfl_sync(0xffffffffu, (int)rec.x, 0);
    const uint32_t s1 = (uint32_t)__shfl_sync(0xffffffffu, (int)(rec.x + (rec.w & 0xffffu)), 24);
    const uint32_t *ep;
    uint32_t off;
    zr_stage(se_all + (threadIdx.x / 32) * kZrExcW, esc, s0, s1, lane, ep, off);

    const float4 *x[NC > 0 ? NC : 1];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = reinterpret_cast<const float4 *>(b.x[e][c]);
    float acc[NC > 0 ? NC : 1][4] = {};
    uint8_t *rc = codes + (lane >> 3) * kZrCodeB;  // this row's code bytes
#pragma unroll 1
    for (int s = 0; s < segs; ++s) {
        const ZrSeg v = cur_s;
        if (s + 1 < segs) cur_s = zr_seg(row4, s + 1, j);
        if (s) __syncthreads();  // every reader of the previous segment's tile (and code bytes) is done
#pragma unroll
        for (int c = 0; c < NC; ++c) tile[128 * c + threadIdx.x] = x[c][128 * s + threadIdx.x];
        *reinterpret_cast<uint4 *>(rc + 16 * j) = v.ca;
        *reinterpret_cast<uint2 *>(rc + 128 + 8 * j) = v.cb;
        __syncthreads();
        const int odd = j & 1;  // f11_seg's two loads of the thread's 24 bytes, from shared memory
        const uint4 c4 = *reinterpret_cast<const uint4 *>(rc + 24 * j + 8 * odd);
        const uint2 c2 = *reinterpret_cast<const uint2 *>(rc + 24 * j + 16 - 16 * odd);
        const uint32_t cw[6] = {odd ? c2.x : c4.x, odd ? c2.y : c4.y, odd ? c4.x : c4.z,
                                odd ? c4.y : c4.w, odd ? c4.z : c2.x, odd ? c4.w : c2.y};
#pragma unroll
        for (int bb = 0; bb < 16; ++bb) {
            const uint4 &rr = v.raw[bb / 4];
            const uint32_t raw = (bb & 3) == 0 ? rr.x : (bb & 3) == 1 ? rr.y : (bb & 3) == 2 ? rr.z : rr.w;
            uint32_t e0, e1, ab, cd;
            zr_ew(ep, off, cursor, e0, e1);
            f11::dec4(raw, zr_c12(cw, 12 * bb), base4, e0, e1, cursor, ab, cd);
            zr_fma<NC>(acc, tile, 8 * bb + j, ab, cd);
        }
    }
    if (t) {  // nb blocks: the activations' float4s 128 segs .. 128 segs + 8 nb - 1 of each column
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if ((int)threadIdx.x < 8 * nb) tile[128 * c + threadIdx.x] = x[c][128 * segs + threadIdx.x];
        __syncthreads();
#pragma unroll
        for (int bb = 0; bb < 15; ++bb)
            if (bb < nb) {
                const int pi = bb - 4 * g4;
                const uint32_t raw = bb < 4 * g4 ? traw[bb < 12 ? bb : 0] : pi == 0 ? tpw[0] : pi == 1 ? tpw[1] : tpw[2];
                uint32_t e0, e1, ab, cd;
                zr_ew(ep, off, cursor, e0, e1);
                f11::dec4(raw, zr_c12(tc, 12 * bb), base4, e0, e1, cursor, ab, cd);
                zr_fma<NC>(acc, tile, 8 * bb + j, ab, cd);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float &v = acc[c][m];
#pragma unroll
            for (int d = 4; d; d /= 2) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));  // lane xor 16, 8, 4
        }
        const float out = __fadd_rn(__fadd_rn(acc[c][0], acc[c][2]), __fadd_rn(acc[c][1], acc[c][3]));  // xor 2, then xor 1
        if (!j && rb < rows) b.y[e][c][r] = ro ? bf16r(out) : out;
    }
}

// k_f11k with the code bytes above: NC > 0 every matrix NC columns; NC 0 each block its matrix's count (0: no columns)
template <int NC>
__global__ __launch_bounds__(128) void kq_f11rd_k(const __grid_constant__ ZrCols b, const uint8_t *esc, int rows, int k, int ro) {
    uint32_t *sm = zr_smem();
    uint32_t *se = sm;  // 4 warps x kZrExcW words, then 4 warps x 4 rows x kZrCodeB code bytes, then the tile
    uint8_t *codes = reinterpret_cast<uint8_t *>(sm + 4 * kZrExcW) + (threadIdx.x / 32) * 4 * kZrCodeB;
    float4 *tile = reinterpret_cast<float4 *>(reinterpret_cast<uint8_t *>(sm + 4 * kZrExcW) + 4 * 4 * kZrCodeB);
    if constexpr (NC > 0) {
        zr_dot<NC>(b, esc, rows, k, ro, tile, se, codes);
    } else {
#define ZR_N(c) \
    case c: zr_dot<c>(b, esc, rows, k, ro, tile, se, codes); break;
        switch (b.n[blockIdx.y]) {
            ZR_N(1) ZR_N(2) ZR_N(3) ZR_N(4) ZR_N(5) ZR_N(6) ZR_N(7) ZR_N(8)
            default: pdl_wait(); break;  // a matrix without columns
        }
#undef ZR_N
    }
}

}  // namespace

extern "C" {

int stbl_qw_f11rd_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, const uint8_t *esc,
                       int round_out, cudaStream_t st) {
    // stbl_f11_cols's checks and arguments, as they are there
    if (n < 1 || n > kMxBatch || !f11::shape_k(rows, k) || ((uintptr_t)esc & 3)) return 0;
    ZrCols b = {};
    int fixed = nc[0], widest = 0;
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kZrCols || ((uintptr_t)w[j] & 15)) return 0;
        b.w[j] = (const uint8_t *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
        if (nc[j] != fixed) fixed = 0;
        widest = std::max(widest, nc[j]);
    }
    const dim3 grid(GRID(rows, 16), n);
    const size_t smem = 4 * kZrExcW * 4 + 4 * 4 * kZrCodeB + 2048 * (size_t)widest;
#define ZR_LAUNCH(c) \
    case c: launch(kq_f11rd_k<c>, grid, 128, smem, st, b, esc, rows, k, round_out); break;
    switch (fixed) {
        ZR_LAUNCH(0) ZR_LAUNCH(1) ZR_LAUNCH(2) ZR_LAUNCH(3) ZR_LAUNCH(4)
        ZR_LAUNCH(5) ZR_LAUNCH(6) ZR_LAUNCH(7) ZR_LAUNCH(8)
    }
#undef ZR_LAUNCH
    return 1;
}

}  // extern "C"
