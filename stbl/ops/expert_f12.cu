// The routed experts' BF16 products read from f12 blocks (STBL_F12; core/f12_format.h): several matrices of one shape per launch,
// each with its own columns, every column bit for bit stbl_gemv_bf16_cols's (ops/expert_bf16.cu) on the decoded matrix. A
// compile unit: its kernel and the C entry point that launches it (kernels.h).
#include "ops/common.cuh"

namespace {

constexpr int kF12Cols = 8;  // columns per matrix, as stbl_gemv_bf16_cols

// Matrix blockIdx.y: an f12 block (rows x k), n[] columns, column c reads x[.][c] (k floats) and writes y[.][c] (rows floats).
struct F12Cols {
    const uint8_t *w[kMxBatch];
    int n[kMxBatch];
    const float *x[kMxBatch][kF12Cols];
    float *y[kMxBatch][kF12Cols];
};

__device__ __forceinline__ uint32_t u4w(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// k_gemv_bf16_cols's threads and arithmetic (a warp takes 4 rows, thread j of a row's 8 adds lanes 4j .. 4j + 3 of each block of
// 32 values by FMA in block order, then the same shuffles and the same last additions), the weights from the f12 block: per
// segment of 512 values a thread's 4 + 2 coalesced 16-byte words (raw bytes, then indexes), one segment ahead, the BF16 bits
// put together in registers; an index of 15 takes the next value of the thread's escapes in the escape list esc (its first
// from the row record: start + the counts of threads 0 .. j - 1). Checked against stbl_gemv_bf16_cols by stbl/test_f12.py
// (scripts/lossless/gpu_f12.cu measured the same kernel). Needs rows % 4 == 0, k % 512 == 0.
__global__ void __launch_bounds__(128) k_gemv_f12_cols(F12Cols b, const uint16_t *__restrict__ esc, int rows, int k, int round_out) {
    const int e = blockIdx.y, ncol = b.n[e];
    const int lane = threadIdx.x & 31, g = lane / 8, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const size_t rowb = (size_t)k / 2 * 3;
    const uint8_t *wr = b.w[e] + (size_t)r * rowb;
    uint4 R[4], N[2];
    auto ld = [&](int s) {
        const uint4 *q = (const uint4 *)(wr + (size_t)s * 768);
#pragma unroll
        for (int i = 0; i < 4; i++) R[i] = __ldcs(q + i * 8 + j);
#pragma unroll
        for (int i = 0; i < 2; i++) N[i] = __ldcs(q + 32 + i * 8 + j);
    };
    // the row record: x start, y base | cnt[0..2] << 8.., z cnt[3..6]
    const uint4 rec = __ldcs((const uint4 *)(b.w[e] + (size_t)rows * rowb) + r);
    ld(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    const uint32_t base = rec.y & 0xffu;
    uint32_t cur = rec.x;
    for (int t = 0; t < j; t++) cur += t < 3 ? (rec.y >> (8 * (t + 1))) & 0xffu : (rec.z >> (8 * (t - 3))) & 0xffu;
    float acc[kF12Cols][4] = {};
    const int ns = k / 512;
    for (int s = 0; s < ns; s++) {
        const uint4 Rc[4] = {R[0], R[1], R[2], R[3]}, Nc[2] = {N[0], N[1]};
        if (s + 1 < ns) ld(s + 1);
#pragma unroll
        for (int bb = 0; bb < 16; bb++) {
            const int t = s * 16 + bb;
            const uint32_t rv = u4w(Rc[bb / 4], bb % 4), nv = u4w(Nc[bb / 8], (bb % 8) / 2) >> (16 * (bb & 1));
            float wf[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const uint32_t raw = (rv >> (8 * m)) & 0xffu, id = (nv >> (4 * m)) & 15u;
                uint32_t bits = ((raw & 0x80u) << 8) | ((base + id) << 7) | (raw & 0x7fu);
                if (id == 15u) bits = esc[cur++];
                wf[m] = __uint_as_float(bits << 16);
            }
#pragma unroll
            for (int c = 0; c < kF12Cols; c++) {
                if (c >= ncol) break;
                const float4 xv = *(const float4 *)(b.x[e][c] + 4 * j + (size_t)t * 32);
                acc[c][0] = fmaf(xv.x, wf[0], acc[c][0]);
                acc[c][1] = fmaf(xv.y, wf[1], acc[c][1]);
                acc[c][2] = fmaf(xv.z, wf[2], acc[c][2]);
                acc[c][3] = fmaf(xv.w, wf[3], acc[c][3]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kF12Cols; c++) {
        if (c >= ncol) break;  // ncol is the block's: every thread of a row leaves together
        float v[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            v[q] = acc[c][q];
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 4);  // lane xor 16
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 2);  // xor 8
            v[q] += __shfl_xor_sync(0xffffffffu, v[q], 1);  // xor 4
        }
        const float a = (v[0] + v[2]) + (v[1] + v[3]);  // xor 2, then xor 1
        if (j == 0 && rb < rows) b.y[e][c][r] = round_out ? bf16r(a) : a;
    }
}

// STBL_F12_NCOL=1: k_gemv_f12_cols with the column count a template constant NC (1 to 8), NC x 4 accumulators in place of its
// 8 x 4. Written as f12_one (scripts/generic/kernreview-1128/answer-astra-2.md, kernel 3: one column, measured bit for bit
// k_gemv_f12_cols and faster, kerncand-1128), NC columns where it has one; the rest is k_gemv_f12_cols's: the row record, then
// segment 0 before pdl_wait(), one segment ahead, the same decode, the escapes taken in segment -> bb -> m order from the same
// cursor, each column's four FMA chains in block order, the same shuffles and last additions, the same stores, so each column
// bit for bit k_gemv_f12_cols's. NC is the launch's largest count: a matrix with fewer columns leaves the others out (the count
// is the block's, so all its threads alike). Needs every count >= 1. The loads (ld) and the 128 threads are k_gemv_f12_cols's.
template <int NC>
__global__ void __launch_bounds__(128) k_gemv_f12_n(F12Cols b, const uint16_t *__restrict__ esc, int rows, int k, int round_out) {
    const int e = blockIdx.y, ncol = b.n[e];
    const int lane = threadIdx.x & 31, g = lane >> 3, j = lane & 7;
    const int rb = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 4;
    const int rw = min(rb, rows - 4), r = rw + g;  // past the end: repeat the last rows (the shuffles need every thread)
    const size_t rowbytes = size_t(k) * 3 / 2;
    const uint8_t *row = b.w[e] + size_t(r) * rowbytes;
    const uint4 rec = __ldcs(reinterpret_cast<const uint4 *>(b.w[e] + size_t(rows) * rowbytes) + r);
    uint4 raw[4], idx[2];
    auto ld = [&](int s) {
        const uint4 *p = reinterpret_cast<const uint4 *>(row + size_t(s) * 768);
#pragma unroll
        for (int q = 0; q < 4; ++q) raw[q] = __ldcs(p + 8 * q + j);
#pragma unroll
        for (int q = 0; q < 2; ++q) idx[q] = __ldcs(p + 32 + 8 * q + j);
    };
    ld(0);  // weights only: before the previous kernel completes (STBL_PDL)
    pdl_wait();
    const uint32_t base = rec.y & 255u;
    uint32_t cur = rec.x;
    for (int i = 0; i < j; ++i) {
        const uint32_t n = i < 3 ? (rec.y >> (8 * (i + 1))) : (rec.z >> (8 * (i - 3)));
        cur += n & 255u;
    }
    const float *x[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = b.x[e][c];
    float a[NC][4] = {};
    const int ns = k / 512;
    for (int s = 0; s < ns; ++s) {
        const uint4 R[4] = {raw[0], raw[1], raw[2], raw[3]};
        const uint4 N[2] = {idx[0], idx[1]};
        if (s + 1 < ns) ld(s + 1);
#pragma unroll
        for (int bb = 0; bb < 16; ++bb) {
            const uint32_t rv = u4w(R[bb / 4], bb % 4);
            const uint32_t nv = u4w(N[bb / 8], (bb % 8) / 2) >> (16 * (bb & 1));
            float xx[NC][4];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (c > 0 && c >= ncol) break;
                const float4 xv = *reinterpret_cast<const float4 *>(x[c] + size_t(s * 16 + bb) * 32 + 4 * j);
                xx[c][0] = xv.x, xx[c][1] = xv.y, xx[c][2] = xv.z, xx[c][3] = xv.w;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t rawbyte = (rv >> (8 * m)) & 255u;
                const uint32_t id = (nv >> (4 * m)) & 15u;
                uint32_t bits = ((rawbyte & 128u) << 8) | ((base + id) << 7) | (rawbyte & 127u);
                if (id == 15u) bits = esc[cur++];
                const float w = __uint_as_float(bits << 16);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c > 0 && c >= ncol) break;
                    a[c][m] = __fmaf_rn(xx[c][m], w, a[c][m]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c > 0 && c >= ncol) break;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            a[c][m] = __fadd_rn(a[c][m], __shfl_xor_sync(0xffffffffu, a[c][m], 4));  // lane xor 16
            a[c][m] = __fadd_rn(a[c][m], __shfl_xor_sync(0xffffffffu, a[c][m], 2));  // xor 8
            a[c][m] = __fadd_rn(a[c][m], __shfl_xor_sync(0xffffffffu, a[c][m], 1));  // xor 4
        }
        const float y = __fadd_rn(__fadd_rn(a[c][0], a[c][2]), __fadd_rn(a[c][1], a[c][3]));  // xor 2, then xor 1
        if (j == 0 && rb < rows) b.y[e][c][r] = round_out ? bf16r(y) : y;
    }
}

}  // namespace

// ---- STBL_F12_NCOL=2: gpt-6.2-astra's round-5 kernel (kernreview-1128 answer-astra-5.md, branch kern-astra-1128 81f1958, measured by
// stblarge-kc5-1128: bit for bit k_gemv_f12_cols at every cell, the "shared" arm), its code as given but for three edits: this
// header line (the entry that dispatches it), kc5_body without the round-4 "fixed" arm (Mode 2), and the test-only entry
// stbl_kc5_f12 left out (its dispatch is cand 2 of stbl_gemv_f12_cols_nc). Only kc5_f12<NC, 1> (NC 0..8) is instantiated.
// Round 5. Layout A, 128 threads, four rows per warp. stbl_gemv_f12_cols_nc's cand 2 below
// dispatches the Mode 1 specializations. One half-segment holds eight groups of 32.
namespace {
struct F12Half { uint4 raw0, raw1, index; };

__device__ __forceinline__ F12Half kc5_half(const uint4 *row, int h, int j) {
    const uint4 *p = row + (h >> 1) * 48 + j;
    const int side = h & 1;
    return {__ldcs(p + side * 16), __ldcs(p + side * 16 + 8), __ldcs(p + 32 + side * 8)};
}

template<int NC, bool Stage>
__device__ __forceinline__ void kc5_dot(const F12Cols &b, const uint16_t *esc,
                                        int rows, int k, int ro, float4 *tile) {
    const int e = blockIdx.y, j = threadIdx.x & 7;
    const int rb = (blockIdx.x * 4 + threadIdx.x / 32) * 4;
    const int r = min(rb, rows - 4) + ((threadIdx.x & 31) >> 3);
    const int halves = k / 256;
    const uint4 *w = reinterpret_cast<const uint4 *>(b.w[e]);
    const int stride = k * 3 / 32;  // uint4s per row
    const uint4 *row = w + size_t(r) * stride;
    const uint4 rec = __ldcs(w + size_t(rows) * stride + r);
    F12Half current = kc5_half(row, 0, j), next = kc5_half(row, 1, j);
    pdl_wait();

    const uint32_t base_lo = (rec.y & 127u) * 0x01010101u;
    const uint32_t base_hi = (rec.y & 128u) * 0x01010101u;
    uint32_t cursor = rec.x;
    for (int i = 0; i < j; ++i)
        cursor += (i < 3 ? rec.y >> (8*(i+1)) : rec.z >> (8*(i-3))) & 255u;

    const float4 *x[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) x[c] = reinterpret_cast<const float4 *>(b.x[e][c]);
    float acc[NC][4] = {};
#pragma unroll 1
    for (int h = 0; h < halves; ++h) {
        F12Half v = current;
        current = next;
        if (h + 2 < halves) next = kc5_half(row, h + 2, j);
        if constexpr (Stage) {
            if (h) __syncthreads(); // all previous readers finished
            // Constant column indices keep the pointer array scalarizable.
#pragma unroll
            for (int pair = 0; pair < (NC+1)/2; ++pair) {
                const int t = threadIdx.x;
                if (t < 64) tile[128*pair + t] = x[2*pair][64*h + t];
                else if (2*pair+1 < NC)
                    tile[128*pair + t] = x[2*pair+1][64*h + t-64];
            }
            __syncthreads();
        }
#pragma unroll
        for (int bb = 0; bb < 8; ++bb) {
            const uint32_t raw = u4w(bb < 4 ? v.raw0 : v.raw1, bb & 3);
            const uint32_t nib = u4w(v.index, bb / 2) >> (16*(bb & 1));
            const uint32_t ids = __byte_perm(nib, nib >> 4, 0x5140) & 0x0f0f0f0fu;
            // Low seven base bits plus a nibble cannot carry into the next byte.
            const uint32_t exp4 = (base_lo + ids) ^ base_hi;
            const uint32_t lo = (raw & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
            const uint32_t hi = (raw & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
            const uint32_t ab = __byte_perm(lo, hi, 0x5140), cd = __byte_perm(lo, hi, 0x7362);
            uint32_t bits[4] = {ab << 16, ab & 0xffff0000u, cd << 16, cd & 0xffff0000u};

            // Set bit 4*m iff this quartet's m-th nibble equals 15.
            // Rank in the mask gives independent addresses in original escape order.
            const uint32_t pairs = nib & (nib >> 1);
            const uint32_t mask = pairs & (pairs >> 2) & 0x1111u;
            if (mask) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t bit = 1u << (4*m);
                    if (mask & bit)
                        bits[m] = uint32_t(esc[cursor + __popc(mask & (bit-1))]) << 16;
                }
                cursor += __popc(mask);
            }
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int i = 8*bb + j;
                float4 a;
                if constexpr (Stage) a = tile[64*c + i];
                else a = x[c][64*h + i];
                acc[c][0] = __fmaf_rn(a.x, __uint_as_float(bits[0]), acc[c][0]);
                acc[c][1] = __fmaf_rn(a.y, __uint_as_float(bits[1]), acc[c][1]);
                acc[c][2] = __fmaf_rn(a.z, __uint_as_float(bits[2]), acc[c][2]);
                acc[c][3] = __fmaf_rn(a.w, __uint_as_float(bits[3]), acc[c][3]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float &v = acc[c][m];
#pragma unroll
            for (int d = 4; d; d /= 2)
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
        }
        const float out = __fadd_rn(__fadd_rn(acc[c][0], acc[c][2]), __fadd_rn(acc[c][1], acc[c][3]));
        if (!j && rb < rows) b.y[e][c][r] = ro ? bf16r(out) : out;
    }
}

template<int NC, int Mode>
__device__ __forceinline__ void kc5_body(const F12Cols &b, const uint16_t *esc,
                                         int rows, int k, int ro, float4 *tile) {
    kc5_dot<NC,Mode == 1>(b,esc,rows,k,ro,tile);
}

template<int NC, int Mode>
__global__ __launch_bounds__(128) void kc5_f12(const __grid_constant__ F12Cols b, const uint16_t *esc,
                                               int rows, int k, int ro) {
    extern __shared__ float4 tile[];
    if constexpr (NC > 0) {
        kc5_body<NC,Mode>(b,esc,rows,k,ro,tile);
    } else {
#define KC5_EXPERT(c) case c: kc5_body<c,Mode>(b,esc,rows,k,ro,tile); break;
        switch (b.n[blockIdx.y]) {
            KC5_EXPERT(1) KC5_EXPERT(2) KC5_EXPERT(3) KC5_EXPERT(4)
            KC5_EXPERT(5) KC5_EXPERT(6) KC5_EXPERT(7) KC5_EXPERT(8)
            default: pdl_wait(); break; // inactive expert
        }
#undef KC5_EXPERT
    }
}
} // namespace

extern "C" {

int stbl_f12_ncol(void);  // STBL_F12_NCOL (models/hy_v4_flash/f12_ncol.cpp)

// stbl_gemv_f12_cols with the kernel chosen by cand: 0 k_gemv_f12_cols; 1 k_gemv_f12_n<the largest nc[j]> where every nc[j] >= 1
// (k_gemv_f12_cols where one is 0); 2 kc5_f12<NC, 1> as stbl_kc5_f12 mode 1 dispatched it: every nc[j] the same NC -> that
// instance, else the NC 0 instance (each block takes its matrix's count; 0: no columns), 1 KiB of shared memory a column of the
// widest matrix (k_gemv_f12_cols where rows < 4 or k < 512, the shapes stbl_kc5_f12 refused); other values: not covered. Returns 0
// (nothing queued) for shapes, alignments or a cand it does not cover, 1 when it launched k_gemv_f12_cols, 2 when a per-count
// kernel (the outputs the same).
int stbl_gemv_f12_cols_nc(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                          const uint16_t *esc, int round_out, cudaStream_t st, int cand) {
    if (cand < 0 || cand > 2 || n < 1 || n > kMxBatch || rows % 4 || k % 512 || k / 8 > 255) return 0;
    F12Cols b = {};
    for (int j = 0; j < n; j++) {
        if (nc[j] < 0 || nc[j] > kF12Cols || ((uintptr_t)w[j] & 15)) return 0;
        b.w[j] = (const uint8_t *)w[j], b.n[j] = nc[j];
        for (int c = 0; c < nc[j]; c++) {
            if ((uintptr_t)x[j * 8 + c] & 15) return 0;
            b.x[j][c] = x[j * 8 + c], b.y[j][c] = y[j * 8 + c];
        }
    }
    constexpr int threads = 128;
    if (cand == 1) {
        int lo = kF12Cols, hi = 0;
        for (int j = 0; j < n; j++) lo = std::min(lo, nc[j]), hi = std::max(hi, nc[j]);
        if (lo >= 1) {
            const dim3 grid(GRID(rows, threads / 8), n);
            switch (hi) {
            case 1: launch(k_gemv_f12_n<1>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 2: launch(k_gemv_f12_n<2>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 3: launch(k_gemv_f12_n<3>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 4: launch(k_gemv_f12_n<4>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 5: launch(k_gemv_f12_n<5>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 6: launch(k_gemv_f12_n<6>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            case 7: launch(k_gemv_f12_n<7>, grid, threads, 0, st, b, esc, rows, k, round_out); break;
            default: launch(k_gemv_f12_n<8>, grid, threads, 0, st, b, esc, rows, k, round_out);
            }
            return 2;
        }
    }
    if (cand == 2 && rows >= 4 && k >= 512) {  // stbl_kc5_f12's dispatch (mode 1), the batch checked above as it checked it
        int fixed = nc[0], widest = 0;
        for (int e = 0; e < n; ++e) {
            if (nc[e] != fixed) fixed = 0;
            if (nc[e] > widest) widest = nc[e];
        }
        const dim3 grid(GRID(rows,16),n);
#define KC5_LAUNCH(c) case c: \
    launch(kc5_f12<c,1>,grid,128,1024*widest,st,b,esc,rows,k,round_out); break;
        switch (fixed) {
            KC5_LAUNCH(0) KC5_LAUNCH(1) KC5_LAUNCH(2) KC5_LAUNCH(3) KC5_LAUNCH(4)
            KC5_LAUNCH(5) KC5_LAUNCH(6) KC5_LAUNCH(7) KC5_LAUNCH(8)
        }
#undef KC5_LAUNCH
        return 2;
    }
    launch(k_gemv_f12_cols, dim3(GRID(rows, threads / 8), n), threads, 0, st, b, esc, rows, k, round_out);
    return 1;
}

// n <= kMxBatch f12 blocks w[j] of rows x k matrices (core/f12_format.h; esc: the escape list), matrix j with nc[j] <= 8
// columns x[j * 8 + c] -> y[j * 8 + c]; each column bit for bit stbl_gemv_bf16_cols on the decoded matrix. Returns 0 (nothing
// queued) for shapes or alignments it does not cover. STBL_F12_NCOL=1 / 2: cand 1 / 2 of stbl_gemv_f12_cols_nc where it applies.
int stbl_gemv_f12_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                       const uint16_t *esc, int round_out, cudaStream_t st) {
    return stbl_gemv_f12_cols_nc(w, nc, x, y, n, rows, k, esc, round_out, st, stbl_f12_ncol()) ? 1 : 0;
}

}  // extern "C"
