// STBL_PF_FP8GEMM (off unless set; GLM-5.3-Flash's recipe sets 1): the layer-wise prefill's FP8 linear layers with 128 x 128 block scales (ops/gemv_fp8_b128.cu,
// `dot` 1: GLM-5.3-Flash's) for many token columns at once on a tiled tensor-core GEMM. A compile unit of its own, linked last;
// GLM-5.3-Flash's prefill calls it (models/glm5_next/res_copy_pf.cu).
//
// The arithmetic is ops/gemv_fp8_b128.cu's dot 1 operation for operation. For every output (token column c, weight row r) and every
// 128 block kb in order: four chained mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 over the block's k32 slices kk = 0 .. 3,
// the accumulator from +0, A the activations (m16: tokens), B the weights (n8: output rows), every operand byte at the k position
// the decode kernels give it (g = lane / 4, t = lane % 4: A reg 0 row g bytes kk 32 + 4t .. + 3, reg 1 row g + 8, reg 2 row g
// bytes kk 32 + 16 + 4t .., reg 3 row g + 8; B reg 0 column g bytes kk 32 + 4t .., reg 1 column g bytes kk 32 + 16 + 4t ..); then
// t = d * a_s (mul.rn) and acc = fma(t, w_s, acc) (fma.rn), a_s the column's scale of block kb, w_s the scale of row block r / 128;
// the output rounded to BF16 when round_out. Which tokens and rows share an MMA differs from the decode kernel (k_fp8b_mmad: 8
// tokens in the m rows g, the rows g + 8 zero; here 16 tokens and 8 rows): the PTX ISA gives D[i][j] = sum over k of A[i][k] B[k][j]
// plus C[i][j] element by element, and this GPU's FP8 MMA gives each element from its own row, column and C (the multi-column and
// the decode kernels of ops/gemv_fp8_b128.cu agree bit for bit on every input tried). Everything after the MMA is IEEE fp32 with
// the library's flags (no FTZ, no contraction of the explicit __fmul_rn / __fmaf_rn).
//
// Tiles: a block of MW x NW warps takes 32 MW token columns x 32 NW weight rows (32 NW divides 128, so one weight scale a block); a
// warp 32 x 32: 2 m16 x 4 n8 tiles, eight independent chains interleaved. K in stages of one 128 block through shared memory by
// cp.async, two stages; staged rows 144 bytes apart, so the 32-bit fragment reads hit 32 different banks. Grid x the token tiles
// (fastest: the blocks of one weight tile run together and read it from DRAM about once), y the weight row tiles.
//
// STBL_PF_FP8GEMM: 0 / unset / any other value: off (stbl_pf_fp8gemm returns 0 and the caller runs stbl_gemv_fp8b_n); 1: on -- the
// first call of a shape (rows, k and the class of the column count) times the current kernel and every tile that fits on that
// call's own inputs (all write the same bits) and keeps the fastest, the current kernel unless a tile is faster; 2: check -- the
// current kernel's outputs are used, every tile that fits computes into scratch and is compared bit for bit. Read once a process,
// at the first call; on, a line on stderr; a line for each shape decided; at exit a line of counts.
#include "ops/common.cuh"
#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>

namespace {

constexpr int kQ8B = 128;   // block edge: k blocks and the weight scales' row blocks
constexpr int kQ8Row = 144;  // a staged row: 128 bytes and 16 of padding

__device__ __forceinline__ void q8_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 16 bytes from global memory into shared memory, asynchronously; bytes 0: 16 zero bytes (src is not read)
__device__ __forceinline__ void q8_cp16(void *dst, const void *src, int bytes) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void q8_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void q8_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
__device__ __forceinline__ uint32_t q8_ld(const uint8_t *p) { return *(const uint32_t *)p; }

// y + c * ys + r (floats) = row r of W (codes [rows][k], block scales ws [ceil(rows / 128)][k / 128]) times QA128 column c (its k
// codes at x + c * xsb bytes, its k / 128 scales after them), c < ncol. MODE 0 the engine's; 1 .. 3 for measuring the kernel: 1 also
// writes every block's d (after its four MMAs) and acc (after its fma) into dd / da ([kb][c][r], ncol x rows a block), 2 without the
// scaling (acc += d), 3 loads only (no MMA).
template <int MW, int NW, int MODE>
__global__ void __launch_bounds__(MW * NW * 32) k_q8_gemm(float *y, size_t ys, const uint8_t *w, const float *ws, const uint8_t *x, size_t xsb,
                                                        int rows, int k, int ncol, int round_out, float *dd, float *da) {
    constexpr int BM = 32 * MW, BN = 32 * NW, NT = MW * NW * 32, CH = (BM + BN) * 8, SB = (BM + BN) * kQ8Row;
    extern __shared__ __align__(16) uint8_t q8_sm[];  // [2 stages][BM token rows, BN weight rows][kQ8Row]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp % MW, wn = warp / MW, m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, nblk = k / kQ8B;
    if (tid < BN) pdl_prefetch(w + (size_t)(n0 + tid) * k);
    pdl_wait();
    auto load = [&](int kb, int s) {  // stage s <- block kb of the tile's token columns and weight rows
        uint8_t *st = q8_sm + s * SB;
        for (int q = tid; q < CH; q += NT) {
            const int r = q >> 3, c16 = (q & 7) * 16;
            if (r < BM) {
                const int c = m0 + r;
                q8_cp16(st + r * kQ8Row + c16, c < ncol ? x + (size_t)c * xsb + (size_t)kb * kQ8B + c16 : x, c < ncol ? 16 : 0);
            } else {
                q8_cp16(st + r * kQ8Row + c16, w + (size_t)(n0 + r - BM) * k + (size_t)kb * kQ8B + c16, 16);
            }
        }
        q8_commit();
    };
    const uint8_t *xs[2][2];  // this lane's token columns m0 + 32 wm + 16 i + g + 8 h (null: past ncol)
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int c = m0 + 32 * wm + 16 * i + g + 8 * h;
            xs[i][h] = c < ncol ? x + (size_t)c * xsb : nullptr;
        }
    const float *wsr = ws + (size_t)(n0 / kQ8B) * nblk;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
    load(0, 0);
    for (int kb = 0; kb < nblk; kb++) {
        if (kb + 1 < nblk) {
            load(kb + 1, (kb + 1) & 1);
            q8_wait<1>();
        } else {
            q8_wait<0>();
        }
        __syncthreads();
        const uint8_t *As = q8_sm + (kb & 1) * SB + 32 * wm * kQ8Row, *Bs = q8_sm + (kb & 1) * SB + (BM + 32 * wn) * kQ8Row;
        float d[2][4][4];
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) d[i][j][e] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint8_t *p = As + (16 * i + g) * kQ8Row + kk * 32 + 4 * t;
                a[i][0] = q8_ld(p), a[i][1] = q8_ld(p + 8 * kQ8Row), a[i][2] = q8_ld(p + 16), a[i][3] = q8_ld(p + 8 * kQ8Row + 16);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint8_t *p = Bs + (8 * j + g) * kQ8Row + kk * 32 + 4 * t;
                b[j][0] = q8_ld(p), b[j][1] = q8_ld(p + 16);
            }
            if (MODE != 3) {
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) q8_mma(d[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
            } else {
#pragma unroll
                for (int i = 0; i < 2; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) d[i][j][0] += __uint_as_float((a[i][0] ^ a[i][1] ^ a[i][2] ^ a[i][3] ^ b[j][0] ^ b[j][1]) & 0x3fffffu);
            }
        }
        const float wsv = wsr[kb];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const float as0 = xs[i][0] ? ((const float *)(xs[i][0] + k))[kb] : 0.f, as1 = xs[i][1] ? ((const float *)(xs[i][1] + k))[kb] : 0.f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (MODE == 2 || MODE == 3) {
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[i][j][e] += d[i][j][e];
                } else {
                    acc[i][j][0] = __fmaf_rn(__fmul_rn(d[i][j][0], as0), wsv, acc[i][j][0]);
                    acc[i][j][1] = __fmaf_rn(__fmul_rn(d[i][j][1], as0), wsv, acc[i][j][1]);
                    acc[i][j][2] = __fmaf_rn(__fmul_rn(d[i][j][2], as1), wsv, acc[i][j][2]);
                    acc[i][j][3] = __fmaf_rn(__fmul_rn(d[i][j][3], as1), wsv, acc[i][j][3]);
                }
                if (MODE == 1) {
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        const int c = m0 + 32 * wm + 16 * i + g + 8 * (e >> 1), r = n0 + 32 * wn + 8 * j + 2 * t + (e & 1);
                        if (c < ncol) {
                            const size_t o = ((size_t)kb * ncol + c) * rows + r;
                            dd[o] = d[i][j][e], da[o] = acc[i][j][e];
                        }
                    }
                }
            }
        }
        __syncthreads();  // the stage is overwritten by block kb + 2's loads
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int c = m0 + 32 * wm + 16 * i + g + 8 * (e >> 1), r = n0 + 32 * wn + 8 * j + 2 * t + (e & 1);
                if (c < ncol) y[(size_t)c * ys + r] = round_out ? bf16r(acc[i][j][e]) : acc[i][j][e];
            }
}

// Check mode: rows words of n columns of a and b (column strides lda, ldb words) compared; the differences counted, the first five
// places kept (column * rows + row).
__global__ void k_q8_cmp(const uint32_t *a, size_t lda, const uint32_t *b, size_t ldb, int rows, int n, unsigned long long *cnt) {
    pdl_wait();
    const size_t all = (size_t)rows * n;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < all; i += (size_t)gridDim.x * blockDim.x) {
        const size_t c = i / rows, r = i % rows;
        if (a[c * lda + r] != b[c * ldb + r]) {
            const unsigned long long q = atomicAdd(cnt, 1ull);
            if (q < 5) cnt[1 + q] = i;
        }
    }
}

// ---- host side ----------------------------------------------------------------------------------------------------------------
constexpr int kQ8Tiles = 4;  // the tiles (MW x NW warps): 1 x 2 (32 columns x 64 rows), 2 x 2 (64 x 64), 4 x 2 (128 x 64), 2 x 4 (64 x 128)
const int kQ8Mw[kQ8Tiles] = {1, 2, 4, 2}, kQ8Nw[kQ8Tiles] = {2, 2, 2, 4};

// Tile v takes this shape and these pointers (else the caller's kernel): k a positive multiple of 128, rows a multiple of the tile's
// rows, 16-byte aligned codes and column stride, a grid within its limits.
bool q8_fits(int v, const void *w, const void *x, size_t xsb, int rows, int k, int n) {
    const int bm = 32 * kQ8Mw[v], bn = 32 * kQ8Nw[v];
    return v >= 0 && v < kQ8Tiles && n >= 1 && k >= kQ8B && k % kQ8B == 0 && rows >= bn && rows % bn == 0 && kQ8B % bn == 0 &&
           rows / bn <= 65535 && (n + bm - 1) / bm <= 0x7fffffff && !(((uintptr_t)w | (uintptr_t)x | xsb) & 15);
}

template <int MW, int NW, int MODE>
bool q8_go(float *y, size_t ys, const uint8_t *w, const float *ws, const uint8_t *x, size_t xsb, int rows, int k, int n, int round_out,
           float *dd, float *da, cudaStream_t st) {
    constexpr int BM = 32 * MW, BN = 32 * NW;
    constexpr size_t SM = 2 * (BM + BN) * kQ8Row;
    static int ok = -1;  // the shared memory limit raised (1) or not to be had (0)
    if (ok < 0) {
        ok = SM <= 48 * 1024 || cudaFuncSetAttribute(k_q8_gemm<MW, NW, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) == cudaSuccess;
        if (!ok) cudaGetLastError();
    }
    if (!ok) return false;
    launch(k_q8_gemm<MW, NW, MODE>, dim3((n + BM - 1) / BM, rows / BN), MW * NW * 32, SM, st, y, ys, w, ws, x, xsb, rows, k, n, round_out, dd, da);
    return true;
}

bool q8_tile(int v, float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int n, int round_out,
             cudaStream_t st) {
    const uint8_t *W = (const uint8_t *)w, *X = (const uint8_t *)xq;
    const size_t xsb = xs * 4;
    if (!q8_fits(v, w, xq, xsb, rows, k, n)) return false;
    switch (v) {
        case 0: return q8_go<1, 2, 0>(y, ys, W, ws, X, xsb, rows, k, n, round_out, nullptr, nullptr, st);
        case 1: return q8_go<2, 2, 0>(y, ys, W, ws, X, xsb, rows, k, n, round_out, nullptr, nullptr, st);
        case 2: return q8_go<4, 2, 0>(y, ys, W, ws, X, xsb, rows, k, n, round_out, nullptr, nullptr, st);
        default: return q8_go<2, 4, 0>(y, ys, W, ws, X, xsb, rows, k, n, round_out, nullptr, nullptr, st);
    }
}

// A shape's decision: the tile kept (-1: the current kernel), by rows, k and the column class (up to 16, 32, 64, 128, 256, more).
struct Q8Shape {
    int rows, k, cls, pick;
};
constexpr int kQ8Shapes = 64;
Q8Shape g_q8_shape[kQ8Shapes];
int g_q8_nshape = 0;
long long g_q8_calls = 0, g_q8_new = 0, g_q8_cur = 0, g_q8_undecided = 0, g_q8_outs = 0, g_q8_differ = 0, g_q8_unchecked = 0;
int g_q8_mode = 0;
unsigned long long *g_q8_cnt = nullptr;
float *g_q8_tmp = nullptr;
size_t g_q8_tmp_n = 0;

int q8_cls(int n) { return n <= 16 ? 0 : n <= 32 ? 1 : n <= 64 ? 2 : n <= 128 ? 3 : n <= 256 ? 4 : 5; }

void q8_exit() {
    fprintf(stderr, "stbl: STBL_PF_FP8GEMM=%d: calls %lld (tiled %lld, current %lld, undecided %lld), shapes %d; check: outputs %lld, differ %lld, "
            "unchecked %lld\n", g_q8_mode, g_q8_calls, g_q8_new, g_q8_cur, g_q8_undecided, g_q8_nshape, g_q8_outs, g_q8_differ, g_q8_unchecked);
}

int q8_mode() {
    static const int v = [] {
        const char *e = getenv("STBL_PF_FP8GEMM");
        const int c = e && e[0] ? atoi(e) : 0;
        if (c != 1 && c != 2) return 0;
        g_q8_mode = c;
        fprintf(stderr, "stbl: STBL_PF_FP8GEMM: on, %d (%s)\n", c,
                c == 1 ? "the tiled FP8 GEMM where it is faster, decided per shape at its first call" : "check the tiled FP8 GEMM against the current kernel");
        atexit(q8_exit);
        return c;
    }();
    return v;
}

void q8_cur(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n, cudaStream_t st) {
    stbl_gemv_fp8b_n(y, ys, w, ws, xq, xs, rows, k, round_out, n, 1, st);
}

// The first call of a shape in mode 1: the current kernel and every tile that fits, each twice (current, tiles, tiles backwards,
// current) on this call's inputs into y (every run writes the same bits), timed by events; the fastest kept, the current kernel on
// ties. -2: not timed (the stream is being captured, or the events failed): the current kernel's outputs are in y.
int q8_decide(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n,
              cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        cudaGetLastError();
        q8_cur(y, ys, w, ws, xq, xs, rows, k, round_out, n, st);
        return -2;
    }
    int arm[2 * (kQ8Tiles + 1)], na = 0;
    arm[na++] = -1;
    for (int v = 0; v < kQ8Tiles; v++)
        if (q8_fits(v, w, xq, xs * 4, rows, k, n)) arm[na++] = v;
    for (int i = na - 1; i >= 0; i--) arm[na + (na - 1 - i)] = arm[i];
    cudaEvent_t ev[2 * (2 * (kQ8Tiles + 1))];
    int ne = 0;
    for (; ne < 4 * na; ne++)
        if (cudaEventCreate(&ev[ne]) != cudaSuccess) break;
    float best[kQ8Tiles + 1];
    for (int v = 0; v <= kQ8Tiles; v++) best[v] = -1.f;
    bool timed = ne == 4 * na;
    for (int r = 0; r < 2 * na; r++) {
        if (timed && cudaEventRecord(ev[2 * r], st) != cudaSuccess) timed = false;
        if (arm[r] < 0 || !q8_tile(arm[r], y, ys, w, ws, xq, xs, rows, k, n, round_out, st)) q8_cur(y, ys, w, ws, xq, xs, rows, k, round_out, n, st);
        if (timed && cudaEventRecord(ev[2 * r + 1], st) != cudaSuccess) timed = false;
    }
    if (timed && cudaEventSynchronize(ev[4 * na - 1]) != cudaSuccess) timed = false;
    for (int r = 0; timed && r < 2 * na; r++) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, ev[2 * r], ev[2 * r + 1]) != cudaSuccess) {
            timed = false;
            break;
        }
        float &b = best[arm[r] + 1];
        if (b < 0.f || ms < b) b = ms;
    }
    for (int i = 0; i < ne; i++) cudaEventDestroy(ev[i]);
    if (!timed) {
        cudaGetLastError();
        return -2;
    }
    int pick = -1;
    for (int v = 0; v < kQ8Tiles; v++)
        if (best[v + 1] >= 0.f && best[v + 1] < best[pick + 1]) pick = v;
    char line[512];
    int o = snprintf(line, sizeof line, "stbl: STBL_PF_FP8GEMM: %d x %d, %d columns: current %.1f us", rows, k, n, best[0] * 1e3f);
    for (int v = 0; v < kQ8Tiles && o > 0 && o < (int)sizeof line; v++)
        if (best[v + 1] >= 0.f) o += snprintf(line + o, sizeof line - o, ", %dx%d %.1f us", 32 * kQ8Mw[v], 32 * kQ8Nw[v], best[v + 1] * 1e3f);
    if (pick < 0) fprintf(stderr, "%s -> current\n", line);
    else fprintf(stderr, "%s -> %dx%d\n", line, 32 * kQ8Mw[pick], 32 * kQ8Nw[pick]);
    return pick;
}

// Check mode: the current kernel into y, every tile that fits into scratch, each compared with y bit for bit (on st, synchronously).
void q8_check(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n,
              cudaStream_t st) {
    q8_cur(y, ys, w, ws, xq, xs, rows, k, round_out, n, st);
    const size_t need = (size_t)n * rows, all = need;
    if (need > g_q8_tmp_n) {
        if (g_q8_tmp) cudaFree(g_q8_tmp);
        g_q8_tmp = nullptr, g_q8_tmp_n = 0;
        if (cudaMalloc(&g_q8_tmp, need * 4) != cudaSuccess) cudaGetLastError();
        else g_q8_tmp_n = need;
    }
    if (!g_q8_cnt && cudaMalloc(&g_q8_cnt, 6 * sizeof(unsigned long long)) != cudaSuccess) g_q8_cnt = nullptr, cudaGetLastError();
    for (int v = 0; v < kQ8Tiles; v++) {
        if (!q8_fits(v, w, xq, xs * 4, rows, k, n)) continue;
        unsigned long long h[6] = {};
        if (!g_q8_tmp || !g_q8_cnt || cudaMemsetAsync(g_q8_cnt, 0, sizeof h, st) != cudaSuccess ||
            !q8_tile(v, g_q8_tmp, rows, w, ws, xq, xs, rows, k, n, round_out, st)) {
            cudaGetLastError();
            g_q8_unchecked += (long long)all;
            continue;
        }
        launch(k_q8_cmp, 256, 256, 0, st, (const uint32_t *)g_q8_tmp, (size_t)rows, (const uint32_t *)y, ys, rows, n, g_q8_cnt);
        if (cudaMemcpyAsync(h, g_q8_cnt, sizeof h, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            g_q8_unchecked += (long long)all;
            continue;
        }
        g_q8_outs += (long long)all, g_q8_differ += (long long)h[0];
        for (unsigned long long i = 0; i < h[0] && i < 5; i++)
            fprintf(stderr, "stbl: STBL_PF_FP8GEMM=2: differ: %d x %d, %d columns, tile %dx%d: column %llu row %llu\n", rows, k, n, 32 * kQ8Mw[v],
                    32 * kQ8Nw[v], h[1 + i] / (unsigned long long)rows, h[1 + i] % (unsigned long long)rows);
    }
}

}  // namespace

extern "C" {

int stbl_pf_fp8gemm_mode(void) { return q8_mode(); }

// y + c * ys = W x column c (QA128 at xq + c * xs floats), n columns, ops/gemv_fp8_b128.cu's dot 1, each output bit for bit
// stbl_gemv_fp8b_n's. 1: this call's outputs are in y (or queued); 0: off, or a shape left to the current kernel -- the caller runs
// stbl_gemv_fp8b_n.
int stbl_pf_fp8gemm(float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out, int n,
                    cudaStream_t st) {
    const int mode = q8_mode();
    if (!mode || n <= 0) return 0;
    g_q8_calls++;
    if (mode == 2) {
        q8_check(y, ys, w, ws, xq, xs, rows, k, round_out, n, st);
        g_q8_cur++;
        return 1;
    }
    const int cls = q8_cls(n);
    int i = 0;
    while (i < g_q8_nshape && (g_q8_shape[i].rows != rows || g_q8_shape[i].k != k || g_q8_shape[i].cls != cls)) i++;
    if (i == g_q8_nshape) {
        if (i == kQ8Shapes) {
            g_q8_undecided++, g_q8_cur++;
            return 0;
        }
        const int pick = q8_decide(y, ys, w, ws, xq, xs, rows, k, round_out, n, st);
        if (pick == -2) {
            g_q8_undecided++, g_q8_cur++;
            return 1;
        }
        g_q8_shape[g_q8_nshape++] = Q8Shape{rows, k, cls, pick};
        ++(pick < 0 ? g_q8_cur : g_q8_new);
        return 1;
    }
    const int pick = g_q8_shape[i].pick;
    if (pick >= 0 && q8_tile(pick, y, ys, w, ws, xq, xs, rows, k, n, round_out, st)) {
        g_q8_new++;
        return 1;
    }
    g_q8_cur++;
    return 0;
}

// Measuring: tile v (0 .. 3; stbl_pf_fp8gemm_tile_shape gives its columns x rows) on these inputs; 0 when it does not take them.
int stbl_pf_fp8gemm_tile(int v, float *y, size_t ys, const void *w, const float *ws, const float *xq, size_t xs, int rows, int k, int round_out,
                         int n, cudaStream_t st) {
    return q8_tile(v, y, ys, w, ws, xq, xs, rows, k, n, round_out, st);
}
int stbl_pf_fp8gemm_tile_shape(int v, int *cols, int *rows) {
    if (v < 0 || v >= kQ8Tiles) return 0;
    *cols = 32 * kQ8Mw[v], *rows = 32 * kQ8Nw[v];
    return 1;
}

}  // extern "C"
