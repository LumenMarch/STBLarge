// Qwen4Exp (qwen3.8-flash-next) official BF16 checkpoint: the routed experts' products read from f12 blocks (STBL_F12;
// core/f12_format.h format 2; kq_bf16.h stbl_qw_expert_f12_gemv): gate_up [1280][2560] (k / 8 = 320, the escape counts checked
// by the converter on the data) and down [2560][640] (two segments and a tail of 128 values). The kernel is ops/expert_f12.cu's
// kc5_f12 in its shared form (the engine's default for Hy4-flash, STBL_F12_NCOL=2): four rows a warp, a thread's 32 values of a
// half segment decoded four at a time by integer operations, the columns' activations staged in shared memory, a launch of mixed
// column counts by the per-block count instance; here with a tail after the halves (a thread's 16 raw bytes and 8 index bytes,
// its 4 blocks of 32 values decoded and added the same way, the escapes from the same cursor). Every column's FMA chains run over
// the blocks in order, then the same shuffles and last additions as stbl_gemv_bf16_cols and kernels_bf16x.cu's tail kernel, so
// each column is bit for bit stbl_qw_expert_bf16_gemv's on the decoded matrix (stbl/test_qwen_bf16.py checks it). A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_bf16.h"

namespace {

constexpr int kFqCols = 8;

struct FqCols {
    const uint8_t *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kFqCols];
    float *y[kMxBatch][kFqCols];
};

struct FqHalf {
    uint4 raw0, raw1, index;
};

__device__ __forceinline__ uint32_t fq_u4w(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// Half h of a row's segments (h / 2 the segment, h % 2 its blocks 8 (h % 2) .. 8 (h % 2) + 7): thread j's two raw words and its
// index word.
__device__ __forceinline__ FqHalf fq_half(const uint4 *row, int h, int j) {
    const uint4 *p = row + (h >> 1) * 48 + j;
    const int side = h & 1;
    return {__ldcs(p + side * 16), __ldcs(p + side * 16 + 8), __ldcs(p + 32 + side * 8)};
}

// A thread's 4 values of one block: raw (their 4 raw bytes), nib (their 4 index nibbles in the low 16 bits), the row's base split as
// kc5_f12 splits it; an index of 15 takes the thread's next escape (cursor), in the values' order.
__device__ __forceinline__ void fq_decode(uint32_t raw, uint32_t nib, uint32_t base_lo, uint32_t base_hi, const uint16_t *esc,
                                          uint32_t &cursor, uint32_t bits[4]) {
    const uint32_t ids = __byte_perm(nib, nib >> 4, 0x5140) & 0x0f0f0f0fu;
    const uint32_t exp4 = (base_lo + ids) ^ base_hi;  // the low seven base bits plus a nibble cannot carry into the next byte
    const uint32_t lo = (raw & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
    const uint32_t hi = (raw & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
    const uint32_t ab = __byte_perm(lo, hi, 0x5140), cd = __byte_perm(lo, hi, 0x7362);
    bits[0] = ab << 16, bits[1] = ab & 0xffff0000u, bits[2] = cd << 16, bits[3] = cd & 0xffff0000u;
    const uint32_t pairs = nib & (nib >> 1);
    const uint32_t mask = pairs & (pairs >> 2) & 0x1111u;  // bit 4 m: value m's index is 15
    if (mask) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t bit = 1u << (4 * m);
            if (mask & bit) bits[m] = uint32_t(esc[cursor + __popc(mask & (bit - 1))]) << 16;
        }
        cursor += __popc(mask);
    }
}

template <int NC>
__device__ __forceinline__ void fq_fma(float (&acc)[NC > 0 ? NC : 1][4], const float4 *tile, int i, const uint32_t bits[4]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float4 a = tile[64 * c + i];
        acc[c][0] = __fmaf_rn(a.x, __uint_as_float(bits[0]), acc[c][0]);
        acc[c][1] = __fmaf_rn(a.y, __uint_as_float(bits[1]), acc[c][1]);
        acc[c][2] = __fmaf_rn(a.z, __uint_as_float(bits[2]), acc[c][2]);
        acc[c][3] = __fmaf_rn(a.w, __uint_as_float(bits[3]), acc[c][3]);
    }
}

// NC columns of matrix blockIdx.y; tile: 64 float4 a column (1 KiB, a half segment's activations). k / 512 segments (2 halves each),
// then with k % 512 == 128 the tail. Needs k >= 512.
template <int NC>
__device__ __forceinline__ void fq_dot(const FqCols &b, const uint16_t *esc, int rows, int k, int ro, float4 *tile) {
    const int e = blockIdx.y, j = threadIdx.x & 7;
    const int rb = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    const int r = min(rb, rows - 4) + ((threadIdx.x & 31) >> 3);  // past the end: repeat the last rows (the shuffles need every thread)
    const int segs = k / 512, halves = 2 * segs;
    const bool tail = k % 512 != 0;
    const uint4 *w = reinterpret_cast<const uint4 *>(b.w[e]);
    const int stride = k * 3 / 32;  // uint4s per row
    const uint4 *row = w + size_t(r) * stride;
    const uint4 rec = __ldcs(w + size_t(rows) * stride + r);
    FqHalf current = fq_half(row, 0, j), next = fq_half(row, 1, j);
    uint4 traw = make_uint4(0, 0, 0, 0);  // the tail: thread j's 16 raw bytes, then its 8 index bytes
    uint2 tidx = make_uint2(0, 0);
    if (tail) traw = __ldcs(row + segs * 48 + j), tidx = __ldcs(reinterpret_cast<const uint2 *>(row + segs * 48 + 8) + j);
    pdl_wait();  // weights only before it (STBL_PDL)

    const uint32_t base_lo = (rec.y & 127u) * 0x01010101u;
    const uint32_t base_hi = (rec.y & 128u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;

    const float4 *x[NC > 0 ? NC : 1];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = reinterpret_cast<const float4 *>(b.x[e][c]);
    float acc[NC > 0 ? NC : 1][4] = {};
#pragma unroll 1
    for (int h = 0; h < halves; ++h) {
        const FqHalf v = current;
        current = next;
        if (h + 2 < halves) next = fq_half(row, h + 2, j);
        if (h) __syncthreads();  // every reader of the previous half's tile is done
#pragma unroll
        for (int pair = 0; pair < (NC + 1) / 2; ++pair) {  // constant column indexes keep the pointer array in registers
            const int t = threadIdx.x;
            if (t < 64) tile[128 * pair + t] = x[2 * pair][64 * h + t];
            else if (2 * pair + 1 < NC) tile[128 * pair + t] = x[2 * pair + 1][64 * h + t - 64];
        }
        __syncthreads();
#pragma unroll
        for (int bb = 0; bb < 8; ++bb) {
            uint32_t bits[4];
            fq_decode(fq_u4w(bb < 4 ? v.raw0 : v.raw1, bb & 3), fq_u4w(v.index, bb / 2) >> (16 * (bb & 1)), base_lo, base_hi, esc, cursor, bits);
            fq_fma<NC>(acc, tile, 8 * bb + j, bits);
        }
    }
    if (tail) {  // 4 blocks: the activations' float4s 64 halves .. 64 halves + 31 of each column
        __syncthreads();
#pragma unroll
        for (int pair = 0; pair < (NC + 1) / 2; ++pair) {
            const int t = threadIdx.x;
            if ((t & 63) < 32) {
                if (t < 64) tile[128 * pair + t] = x[2 * pair][64 * halves + t];
                else if (2 * pair + 1 < NC) tile[128 * pair + t] = x[2 * pair + 1][64 * halves + t - 64];
            }
        }
        __syncthreads();
#pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            uint32_t bits[4];
            fq_decode(fq_u4w(traw, bb), (bb < 2 ? tidx.x : tidx.y) >> (16 * (bb & 1)), base_lo, base_hi, esc, cursor, bits);
            fq_fma<NC>(acc, tile, 8 * bb + j, bits);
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

// NC > 0: every matrix of the launch has NC columns; NC 0: each block takes its matrix's count (0: no columns).
template <int NC>
__global__ __launch_bounds__(128) void kq_f12q(const __grid_constant__ FqCols b, const uint16_t *esc, int rows, int k, int ro) {
    extern __shared__ float4 fq_tile[];
    if constexpr (NC > 0) {
        fq_dot<NC>(b, esc, rows, k, ro, fq_tile);
    } else {
#define KQ_F12Q_N(c) \
    case c: fq_dot<c>(b, esc, rows, k, ro, fq_tile); break;
        switch (b.n[blockIdx.y]) {
            KQ_F12Q_N(1) KQ_F12Q_N(2) KQ_F12Q_N(3) KQ_F12Q_N(4) KQ_F12Q_N(5) KQ_F12Q_N(6) KQ_F12Q_N(7) KQ_F12Q_N(8)
            default: pdl_wait(); break;  // a matrix without columns
        }
#undef KQ_F12Q_N
    }
}

}  // namespace

extern "C" {

int stbl_qw_expert_f12_gemv(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                            const uint16_t *esc, int round_out, cudaStream_t st) {
    if (n < 1 || n > kMxBatch || rows < 4 || rows % 4 || k < 512 || (k % 512 != 0 && k % 512 != 128)) return 0;
    FqCols b = {};
    int fixed = nc[0], widest = 0;
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kFqCols || ((uintptr_t)w[j] & 15)) return 0;
        b.w[j] = (const uint8_t *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
        if (nc[j] != fixed) fixed = 0;
        widest = std::max(widest, nc[j]);
    }
    const dim3 grid(GRID(rows, 16), n);
    const size_t smem = 1024 * (size_t)widest;
#define KQ_F12Q_LAUNCH(c) \
    case c: launch(kq_f12q<c>, grid, 128, smem, st, b, esc, rows, k, round_out); break;
    switch (fixed) {
        KQ_F12Q_LAUNCH(0) KQ_F12Q_LAUNCH(1) KQ_F12Q_LAUNCH(2) KQ_F12Q_LAUNCH(3) KQ_F12Q_LAUNCH(4)
        KQ_F12Q_LAUNCH(5) KQ_F12Q_LAUNCH(6) KQ_F12Q_LAUNCH(7) KQ_F12Q_LAUNCH(8)
    }
#undef KQ_F12Q_LAUNCH
    return 1;
}

}  // extern "C"
