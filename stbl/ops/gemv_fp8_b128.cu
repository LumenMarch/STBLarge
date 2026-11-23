// FP8 linear layers with 128 x 128 block scales and dynamic per-128 activation quantization (W8A8; GLM-5.3-Flash's
// checkpoint, quantization_config weight_block_size [128, 128], activation_scheme dynamic). A compile unit (S10).
//
// Reference arithmetic: Transformers @ 671aa77 integrations/finegrained_fp8.py fp8_linear with the kernels-community
// finegrained-fp8 dynamic block path, as its pure-torch form (ref/glm_fp8.py on branch glm-ref) states it:
//   - per row and per 128-wide K block: a_s = max|a| * fp32(1 / 448) (torch's tensor / scalar multiplies by the scalar's fp32
//     reciprocal; STBL_FP8_ACT_DIV=1: max|a| / 448, ops/common.cuh), codes = e4m3(clamp(a / max(a_s, 1e-12), +-448)) (a true division)
//     (round to nearest even);
//   - acc = 0; for every K block kb in order: acc = fma(dot(codes_kb, w_kb) * a_s[kb], w_s[row / 128][kb], acc) (fp32; the hub
//     Triton kernel's `acc += tl.dot(a, b) * a_s * b_s` under its default fp fusion: one FMA, as ref/glm_fp8.py FMA = True);
//   - the output rounded to BF16.
// The dot of one 128 block, two implementations (the `dot` argument of the entry points):
//   dot 1 (MMA, GLM-5.3-Flash's): as the official Triton kernel computes it (its PTX, glm-ref stblarge-glm-fp8chk-1119): four
//     chained mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 over the block's k32 slices in order, the accumulator from 0,
//     A the activations (m16: tokens), B the weights (n8: output rows); the tensor cores' own fixed-point accumulation, which no
//     fp32 adder order reproduces. Then t = d * a_s (mul.rn) and acc = fma(t, w_s, acc) in block order.
//   dot 0 (tree): 128 exact fp32 products added in one fixed order: lane l of the 8 lanes that take a block holds its values
//     16 l .. 16 l + 15, adds their products by a pairwise tree (16 -> 8 -> 4 -> 2 -> 1), then the 8 lane sums by the xor
//     butterfly over 1, 2, 4.
// Either way every output depends on its own column's codes and its row's weights only, so the one-column, the multi-column,
// the experts' and the prefill's launches give every column bit for bit the same value.
//
// The quantized activation (QA128) of a k-vector: its k e4m3 codes as bytes, then its k / 128 fp32 scales at byte offset k
// (k / 4 + k / 128 floats; callers keep the column strides they had in floats).
#include "ops/common.cuh"

namespace {

constexpr int kB = 128;  // block edge

__device__ __forceinline__ float e4(uint32_t c) { return e4m3_value((uint8_t)c); }

// The dot of 16 codes of w (one uint4) with 16 codes of x, as the file's order adds it.
__device__ __forceinline__ float dot16(const uint4 w, const uint4 x) {
    const uint32_t wv[4] = {w.x, w.y, w.z, w.w}, xv[4] = {x.x, x.y, x.z, x.w};
    float p[16];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int b = 0; b < 4; b++) p[q * 4 + b] = __fmul_rn(e4(wv[q] >> (8 * b)), e4(xv[q] >> (8 * b)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
    return p[0];
}

// Row r of W (codes w [rows][k], block scales ws [ceil(rows / 128)][k / 128]) times the nc <= NC quantized columns x[c]
// (QA128), one warp: the 4 lane groups of 8 take 4 consecutive blocks per step; acc[c] = fma(dot * a_s, w_s, acc[c]) in block
// order. k % 128 == 0, codes 16-byte aligned.
template <int NC>
__device__ __forceinline__ void fp8b_row(float *acc, const uint8_t *w, const float *ws, const uint8_t *const *x, int nc, int r,
                                         int k) {
    const int lane = threadIdx.x & 31, grp = lane >> 3, sub = lane & 7, nblk = k / kB;
    const uint8_t *wr = w + (size_t)r * k;
    const float *wsr = ws + (size_t)(r / kB) * nblk;
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.f;
    for (int kb0 = 0; kb0 < nblk; kb0 += 4) {
        const int kb = kb0 + grp;
        const bool in = kb < nblk;  // the lanes of a block past the end add zeros (the shuffles stay convergent)
        const uint4 wq = in ? *(const uint4 *)(wr + (size_t)kb * kB + sub * 16) : make_uint4(0, 0, 0, 0);
        const float wsv = in ? wsr[kb] : 0.f;
        float bv[NC];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if (c >= nc) break;
            const uint4 xq = in ? *(const uint4 *)(x[c] + (size_t)kb * kB + sub * 16) : make_uint4(0, 0, 0, 0);
            float d = dot16(wq, xq);
            d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 1));
            d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 2));
            d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, 4));
            const float as = in ? ((const float *)(x[c] + k))[kb] : 0.f;
            bv[c] = __fmul_rn(d, as);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {
            if (c >= nc) break;
            for (int g = 0; g < 4 && kb0 + g < nblk; g++)
                acc[c] = __fmaf_rn(__shfl_sync(0xffffffffu, bv[c], g * 8), __shfl_sync(0xffffffffu, wsv, g * 8), acc[c]);
        }
    }
}

// Activation quantization: one warp per 128-value block of column j (blockIdx.y), lane l its values 4 l .. 4 l + 3.
__global__ void k_qa128(uint8_t *dst, size_t ds, const float *x, size_t xs, int k, int div) {
    pdl_wait();
    const int j = blockIdx.y, kb = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (kb >= k / kB) return;
    const float4 v = *(const float4 *)(x + (size_t)j * xs + (size_t)kb * kB + 4 * lane);
    const float amax = warp_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float s = fp8_act_scale(amax, div);
    auto q = [&](float a) { return fp8_act_code(a, s, div); };
    uint8_t *col = dst + (size_t)j * ds * 4;
    ((uint32_t *)(col + (size_t)kb * kB))[lane] = q(v.x) | q(v.y) << 8 | q(v.z) << 16 | q(v.w) << 24;
    if (lane == 0) ((float *)(col + k))[kb] = s;
}

template <int NC>
__global__ void k_gemv_fp8b(float *y, size_t ys, const uint8_t *w, const float *ws, const uint8_t *x, size_t xs, int rows, int k,
                            int round_out, int nc) {
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r < rows) pdl_prefetch(w + (size_t)r * k + (size_t)lane * 16);
    pdl_wait();
    if (r >= rows) return;
    const uint8_t *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)(c < nc ? c : 0) * xs * 4;
    float acc[NC];
    fp8b_row<NC>(acc, w, ws, xc, nc, r, k);
    if (lane == 0)
#pragma unroll
        for (int c = 0; c < NC; c++)
            if (c < nc) y[(size_t)c * ys + r] = round_out ? bf16r(acc[c]) : acc[c];
}

// Experts: matrix j (blockIdx.y) at w[j], its block scales right after its codes (w[j] + rows * k: the slot's companion
// scales), nc[j] <= 8 columns.
struct ColsArg {
    const uint8_t *w[16];
    const uint8_t *x[16][8];
    float *y[16][8];
    int nc[16];
};
__global__ void k_fp8b_cols(ColsArg a, int rows, int k, int round_out) {
    const int j = blockIdx.y, r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r < rows) pdl_prefetch(a.w[j] + (size_t)r * k + (size_t)lane * 16);
    pdl_wait();
    if (r >= rows) return;
    float acc[8];
    const float *ws = (const float *)(a.w[j] + (size_t)rows * k);
    fp8b_row<8>(acc, a.w[j], ws, a.x[j], a.nc[j], r, k);
    if (lane == 0)
        for (int c = 0; c < a.nc[j]; c++) a.y[j][c][r] = round_out ? bf16r(acc[c]) : acc[c];
}

// ---- dot 1: the MMA chain
__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return *(const uint32_t *)p; }

// Token columns of an MMA launch: column c's QA128 codes at col(c) (c < ncol).
struct MmaCols {
    const uint8_t *base;   // strided form: column c at base + c * stride bytes
    size_t stride;
    const uint8_t *const *ptr;  // pointer form (ptr non-null): column c at ptr[c]
    __device__ __forceinline__ const uint8_t *col(int c) const { return ptr ? ptr[c] : base + (size_t)c * stride; }
};

// Warp w of the block: output rows n0 .. n0 + 7 (n0 = (blockIdx.x * 4 + w) * 8), token columns m0 .. m0 + 16 MT - 1 (m-tile i:
// columns m0 + 16 i + g and + 8). The fragments as the PTX ISA lays them out for m16n8k32 with 8-bit operands (g = lane / 4,
// t = lane % 4): A reg 0 row g k 4t..4t+3, reg 1 row g+8, reg 2 row g k 16+4t.., reg 3 row g+8 k 16+4t..; B reg 0 col g k
// 4t..4t+3, reg 1 col g k 16+4t..; D 0, 1 row g cols 2t, 2t+1, 2, 3 row g+8.
template <int MT>
__device__ __forceinline__ void fp8b_mma_tile(float (&acc)[MT][4], const uint8_t *w, const float *ws, MmaCols X, int m0, int ncol,
                                              int n0, int rows, int k) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nblk = k / kB;
    const int wr = n0 + g;  // the weight row this lane loads (B column g)
    const uint8_t *wp = wr < rows ? w + (size_t)wr * k : nullptr;
    const uint8_t *xa[MT], *xb[MT];
#pragma unroll
    for (int i = 0; i < MT; i++) {
        const int ca = m0 + 16 * i + g, cb = ca + 8;
        xa[i] = ca < ncol ? X.col(ca) : nullptr, xb[i] = cb < ncol ? X.col(cb) : nullptr;
#pragma unroll
        for (int e = 0; e < 4; e++) acc[i][e] = 0.f;
    }
    const int r0 = n0 + 2 * t;  // this lane's two output rows r0, r0 + 1
    for (int kb = 0; kb < nblk; kb++) {
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const size_t o = (size_t)kb * kB + kk * 32 + 4 * t;
            b0[kk] = wp ? ld32(wp + o) : 0u, b1[kk] = wp ? ld32(wp + o + 16) : 0u;
        }
        const float s0 = r0 < rows ? ws[(size_t)(r0 / kB) * nblk + kb] : 0.f, s1 = r0 + 1 < rows ? ws[(size_t)((r0 + 1) / kB) * nblk + kb] : 0.f;
#pragma unroll
        for (int i = 0; i < MT; i++) {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const size_t o = (size_t)kb * kB + kk * 32 + 4 * t;
                const uint32_t a0 = xa[i] ? ld32(xa[i] + o) : 0u, a1 = xb[i] ? ld32(xb[i] + o) : 0u;
                const uint32_t a2 = xa[i] ? ld32(xa[i] + o + 16) : 0u, a3 = xb[i] ? ld32(xb[i] + o + 16) : 0u;
                mma_e4m3(d, a0, a1, a2, a3, b0[kk], b1[kk]);
            }
            const float asa = xa[i] ? ((const float *)(xa[i] + k))[kb] : 0.f, asb = xb[i] ? ((const float *)(xb[i] + k))[kb] : 0.f;
            acc[i][0] = __fmaf_rn(__fmul_rn(d[0], asa), s0, acc[i][0]);
            acc[i][1] = __fmaf_rn(__fmul_rn(d[1], asa), s1, acc[i][1]);
            acc[i][2] = __fmaf_rn(__fmul_rn(d[2], asb), s0, acc[i][2]);
            acc[i][3] = __fmaf_rn(__fmul_rn(d[3], asb), s1, acc[i][3]);
        }
    }
}

// y + c * ys + r (column c, output row r), or with yp the pointer form yp[c] + r.
template <int MT>
__device__ __forceinline__ void fp8b_mma_store(const float (&acc)[MT][4], float *y, size_t ys, float *const *yp, int m0, int ncol, int n0,
                                               int rows, int round_out) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, r0 = n0 + 2 * t;
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int c = m0 + 16 * i + g + (e >= 2 ? 8 : 0), r = r0 + (e & 1);
            if (c >= ncol || r >= rows) continue;
            float *dst = (yp ? yp[c] : y + (size_t)c * ys) + r;
            *dst = round_out ? bf16r(acc[i][e]) : acc[i][e];
        }
}

constexpr int kMmaWarps = 4;  // warps (8 output rows each) per block

template <int MT>
__global__ void __launch_bounds__(kMmaWarps * 32) k_fp8b_mma(float *y, size_t ys, const uint8_t *w, const float *ws, const uint8_t *x,
                                                             size_t xs, int rows, int k, int round_out, int ncol) {
    const int n0 = (blockIdx.x * kMmaWarps + threadIdx.x / 32) * 8, m0 = blockIdx.y * 16 * MT;
    if (n0 < rows) pdl_prefetch(w + (size_t)(n0 + ((threadIdx.x & 31) >> 2)) * k);
    pdl_wait();
    if (n0 >= rows) return;
    float acc[MT][4];
    fp8b_mma_tile<MT>(acc, w, ws, MmaCols{x, xs * 4, nullptr}, m0, ncol, n0, rows, k);
    fp8b_mma_store<MT>(acc, y, ys, nullptr, m0, ncol, n0, rows, round_out);
}

__global__ void __launch_bounds__(kMmaWarps * 32) k_fp8b_mma_cols(ColsArg a, int rows, int k, int round_out) {
    const int j = blockIdx.y, n0 = (blockIdx.x * kMmaWarps + threadIdx.x / 32) * 8;
    if (n0 < rows) pdl_prefetch(a.w[j] + (size_t)(n0 + ((threadIdx.x & 31) >> 2)) * k);
    pdl_wait();
    if (n0 >= rows) return;
    float acc[1][4];
    const float *ws = (const float *)(a.w[j] + (size_t)rows * k);
    fp8b_mma_tile<1>(acc, a.w[j], ws, MmaCols{nullptr, 0, a.x[j]}, 0, a.nc[j], n0, rows, k);
    fp8b_mma_store<1>(acc, nullptr, 0, a.y[j], 0, a.nc[j], n0, rows, round_out);
}

// ---- dot 1, decode form (up to 8 columns): the 8 warps of a block share 8 output rows and split the K blocks among them
// (warp w takes blocks w, w + 8, ...), each block's chain of 4 MMAs as above; t = d * a_s goes to shared memory, and after the
// block barrier one thread per (column, row) adds acc = fma(t, w_s, acc) over the blocks in order: the same operations in the
// same order as k_fp8b_mma, so bit for bit its values, with 8 times the warps in flight. LDV 1: the warp stages its 8 rows'
// 128-byte block slices in shared memory with 16-byte streaming loads (rows 36 words apart: the fragment reads are free of bank
// conflicts) instead of loading the fragments' scattered words from global memory (LDV 0).
constexpr int kDecWarps = 8;
template <int LDV>
__device__ __forceinline__ void fp8b_mma_dec(const uint8_t *w, const float *ws, MmaCols X, int ncol, float *y, size_t ys,
                                             float *const *yp, int rows, int k, int round_out) {
    extern __shared__ float T[];  // [nblk][8 columns][8 rows]
    __shared__ __align__(16) uint32_t wst[kDecWarps][8][36];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nblk = k / kB;
    const int n0 = blockIdx.x * 8;
    const uint8_t *xa = g < ncol ? X.col(g) : nullptr;
    const uint8_t *wrow = w + (size_t)(n0 + g) * k;                  // LDV 0: this lane's B column
    const uint8_t *wst_src = w + (size_t)(n0 + (lane >> 2)) * k + (lane & 3) * 32;  // LDV 1: this lane's 32 staged bytes
    for (int kb = warp; kb < nblk; kb += kDecWarps) {
        uint32_t b0[4], b1[4];
        if (LDV) {
            const uint4 *src = (const uint4 *)(wst_src + (size_t)kb * kB);
            const uint4 v0 = __ldcs(src), v1 = __ldcs(src + 1);
            uint4 *dst = (uint4 *)&wst[warp][lane >> 2][(lane & 3) * 8];
            dst[0] = v0, dst[1] = v1;
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 4; kk++) b0[kk] = wst[warp][g][kk * 8 + t], b1[kk] = wst[warp][g][kk * 8 + 4 + t];
            __syncwarp();
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const size_t o = (size_t)kb * kB + kk * 32 + 4 * t;
                b0[kk] = ld32(wrow + o), b1[kk] = ld32(wrow + o + 16);
            }
        }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            const size_t o = (size_t)kb * kB + kk * 32 + 4 * t;
            const uint32_t a0 = xa ? ld32(xa + o) : 0u, a2 = xa ? ld32(xa + o + 16) : 0u;
            mma_e4m3(d, a0, 0u, a2, 0u, b0[kk], b1[kk]);
        }
        if (xa) {
            const float as = ((const float *)(xa + k))[kb];
            T[((size_t)kb * 8 + g) * 8 + 2 * t] = __fmul_rn(d[0], as);
            T[((size_t)kb * 8 + g) * 8 + 2 * t + 1] = __fmul_rn(d[1], as);
        }
    }
    __syncthreads();
    const int i = threadIdx.x, c = i / 8, r = i % 8;
    if (c >= ncol || n0 + r >= rows) return;
    const float *wsr = ws + (size_t)((n0 + r) / kB) * nblk;
    float acc = 0.f;
    for (int kb = 0; kb < nblk; kb++) acc = __fmaf_rn(T[((size_t)kb * 8 + c) * 8 + r], wsr[kb], acc);
    float *dst = (yp ? yp[c] : y + (size_t)c * ys) + n0 + r;
    *dst = round_out ? bf16r(acc) : acc;
}

template <int LDV>
__global__ void __launch_bounds__(kDecWarps * 32) k_fp8b_mmad(float *y, size_t ys, const uint8_t *w, const float *ws, const uint8_t *x,
                                                              size_t xs, int rows, int k, int round_out, int ncol) {
    pdl_prefetch(w + (size_t)(blockIdx.x * 8 + (threadIdx.x & 7)) * k + (size_t)((threadIdx.x >> 3) * 128 % k));
    pdl_wait();
    fp8b_mma_dec<LDV>(w, ws, MmaCols{x, xs * 4, nullptr}, ncol, y, ys, nullptr, rows, k, round_out);
}

template <int LDV>
__global__ void __launch_bounds__(kDecWarps * 32) k_fp8b_mmad_cols(ColsArg a, int rows, int k, int round_out) {
    const int j = blockIdx.y;
    pdl_prefetch(a.w[j] + (size_t)(blockIdx.x * 8 + (threadIdx.x & 7)) * k + (size_t)((threadIdx.x >> 3) * 128 % k));
    pdl_wait();
    fp8b_mma_dec<LDV>(a.w[j], (const float *)(a.w[j] + (size_t)rows * k), MmaCols{nullptr, 0, a.x[j]}, a.nc[j], nullptr, 0, a.y[j], rows,
                      k, round_out);
}

// STBL_FP8B_DEC (for measuring): 0 the one-warp-per-8-rows MMA kernels for decode too, 1 the K-split decode kernels with
// scattered fragment loads, 2 (default) with staged 16-byte loads.
int g_fp8b_dec = -1;  // stbl_fp8b_set_dec
static int fp8b_dec() {
    if (g_fp8b_dec < 0) {
        const char *e = getenv("STBL_FP8B_DEC");
        g_fp8b_dec = e && e[0] ? atoi(e) : 2;
    }
    return g_fp8b_dec;
}

}  // namespace

extern "C" {

size_t stbl_qa128_floats(int k) { return (size_t)k / 4 + (size_t)k / kB; }

// the decode kernels' choice (STBL_FP8B_DEC; for measuring): 0, 1, 2
void stbl_fp8b_set_dec(int v) { g_fp8b_dec = v; }

void stbl_act_quant_b128(float *dst, size_t ds, const float *x, size_t xs, int k, int n, cudaStream_t st) {
    if (n > 0) launch(k_qa128, dim3(GRID(k / kB, 8), n), 256, 0, st, (uint8_t *)dst, ds, x, xs, k, fp8_act_div());
}

void stbl_gemv_fp8b_n(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k,
                      int round_out, int n, int dot, cudaStream_t st) {
    if (n <= 0) return;
    if (dot == 1) {  // up to 8 columns: the K-split decode kernel; up to 16 a warp in one m-tile, else 64 (four m-tiles)
        const int blocks = GRID(rows, kMmaWarps * 8), dec = fp8b_dec();
        if (n <= 8 && dec && rows % 8 == 0) {
            const size_t sm = (size_t)(k / kB) * 64 * sizeof(float);
            if (dec == 2) launch(k_fp8b_mmad<1>, rows / 8, kDecWarps * 32, sm, st, y, ys, (const uint8_t *)w, ws, (const uint8_t *)xq, xs, rows, k, round_out, n);
            else launch(k_fp8b_mmad<0>, rows / 8, kDecWarps * 32, sm, st, y, ys, (const uint8_t *)w, ws, (const uint8_t *)xq, xs, rows, k, round_out, n);
        } else if (n <= 16)
            launch(k_fp8b_mma<1>, dim3(blocks, 1), kMmaWarps * 32, 0, st, y, ys, (const uint8_t *)w, ws, (const uint8_t *)xq, xs, rows, k,
                   round_out, n);
        else
            launch(k_fp8b_mma<4>, dim3(blocks, GRID(n, 64)), kMmaWarps * 32, 0, st, y, ys, (const uint8_t *)w, ws, (const uint8_t *)xq, xs,
                   rows, k, round_out, n);
        return;
    }
    for (int c0 = 0; c0 < n; c0 += 8) {
        const int nc = n - c0 < 8 ? n - c0 : 8;
        const uint8_t *x = (const uint8_t *)(xq + (size_t)c0 * xs);
        float *yc = y + (size_t)c0 * ys;
        if (nc == 1)
            launch(k_gemv_fp8b<1>, GRID(rows, 8), 256, 0, st, yc, ys, (const uint8_t *)w, ws, x, xs, rows, k, round_out, nc);
        else if (nc <= 4)
            launch(k_gemv_fp8b<4>, GRID(rows, 8), 256, 0, st, yc, ys, (const uint8_t *)w, ws, x, xs, rows, k, round_out, nc);
        else
            launch(k_gemv_fp8b<8>, GRID(rows, 8), 256, 0, st, yc, ys, (const uint8_t *)w, ws, x, xs, rows, k, round_out, nc);
    }
}

int stbl_gemv_fp8b_cols(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k,
                        int round_out, int dot, cudaStream_t st) {
    if (k % kB || rows % kB) return 0;
    for (int j0 = 0; j0 < n; j0 += 16) {
        ColsArg a = {};
        const int cnt = n - j0 < 16 ? n - j0 : 16;
        for (int j = 0; j < cnt; j++) {
            a.w[j] = (const uint8_t *)w[j0 + j], a.nc[j] = nc[j0 + j];
            for (int c = 0; c < 8; c++) {
                const int cc = c < nc[j0 + j] ? c : 0;
                a.x[j][c] = (const uint8_t *)x[(j0 + j) * 8 + cc], a.y[j][c] = y[(j0 + j) * 8 + cc];
            }
        }
        const int dec = fp8b_dec();
        if (dot == 1 && dec == 2) launch(k_fp8b_mmad_cols<1>, dim3(rows / 8, cnt), kDecWarps * 32, (size_t)(k / kB) * 64 * sizeof(float), st, a, rows, k, round_out);
        else if (dot == 1 && dec == 1) launch(k_fp8b_mmad_cols<0>, dim3(rows / 8, cnt), kDecWarps * 32, (size_t)(k / kB) * 64 * sizeof(float), st, a, rows, k, round_out);
        else if (dot == 1) launch(k_fp8b_mma_cols, dim3(GRID(rows, kMmaWarps * 8), cnt), kMmaWarps * 32, 0, st, a, rows, k, round_out);
        else launch(k_fp8b_cols, dim3(GRID(rows, 8), cnt), 256, 0, st, a, rows, k, round_out);
    }
    return 1;
}

}  // extern "C"
