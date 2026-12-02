// STBL_PF_XBATCH (0: off; GLM-5.3-Flash's recipe sets 1 when it is not set, models/glm5_next/res_io.cpp): GLM-5.3-Flash's
// layer-wise prefill experts on the kc10 slots (glm_expert_batch_10) as one
// batched kernel per matrix: an expert's weights are read and rebuilt once for up to kXbP of its (position, rank) pairs, where
// the existing path (kc13::batch -> stbl_gemv_fp8b_cols_kc10 -> k_kc10_cols) reads and rebuilds them once per 8 pairs. Every
// output bit for bit k_kc10_cols's. A compile unit of its own, linked last (Makefile): its kernel, the switch and its counts,
// so that no other unit's code or layout changes; glm_expert_batch_10 (model.cu) asks it first (core/kc10_api.h).
//
// Why the outputs are the same. k_kc10_cols computes output (row n0 + r, pair c) of an 8-pair chunk (the pairs a0 .. a0 + 7
// of an item, a0 a multiple of 8 from the item's first pair) as follows: warp w of the CTA of rows n0 .. n0 + 7 rebuilds tile
// (n0 / 8) * nblk + kb (kc10_words: 8 rows x 128 values as e4m3 bytes) for kb = w, w + 8, ..; per tile 4 chained
// mma.sync.m16n8k32.e4m3 from d = 0 with A row g = pair g's bytes kb * 128 + kk * 32 + 4 t (+ 16) (rows of absent pairs and
// rows 8..15 zero) and B = the tile's words; d[0..1] (pair g, rows 2 t, 2 t + 1) times the pair's activation scale of block
// kb (__fmul_rn); then one thread per (pair, row) accumulates acc = __fmaf_rn(part_kb, ws_kb, acc) over kb = 0 .. nblk - 1 from
// 0 (ws_kb the weight scale of the row's 128 x 128 block), bf16r, stored once. k_kc10_xb issues, for every 8-pair chunk and
// tile, the same 4 mma.sync with the same register operands in every lane (the same chunks, pair g in row g, the same zero
// rows, the same rebuilt words by the same kc10_words, d from 0): the instruction's result does not depend on anything else.
// It multiplies by the same scale (the same 32 bits, staged through shared memory as integers) with the same __fmul_rn and
// accumulates with the same __fmaf_rn in the same kb order from 0, rounds with the same bf16r, stores once. What changes:
// a warp owns 8 rows for all kb and all the chunks of its CTA (accumulators in registers instead of a shared-memory
// reduction across warps), the CTA's pairs' bytes of block kb are staged in shared memory once for its 8 warps, and the
// tile is rebuilt once for all of them. No quantity depends on how pairs are grouped into launches: scales are per pair and
// per weight block, the accumulation order is kb's, round_out is the same flag.
//
// STBL_PF_XBATCH=1: on (shapes it does not take -- rows % 64 or k % 128 not 0, input rows not 16-byte aligned -- go to the
// existing path, and so does a batch whose every item has at most kXbMin = 8 pairs: the existing path's chunk is 8 columns, so
// it too reads and rebuilds each matrix once there, and the batched kernel would only change the launch's shape; a batch goes
// one way or the other as a whole, each output bit for bit the same either way). =2 (check): the existing path gives the
// outputs, then each matrix is computed again by k_kc10_xb into scratch (128 MiB at most, cudaMalloc once, kept to the end of
// the process) from the same inputs and compared bit for bit with it (the counts in a line on stderr at exit). No workspace
// beyond the existing pair buffers: =1 borrows nothing more from the cache.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/kc10_api.h"
#include "core/kc10_layout.h"
#define pdl_on kc10_xb_pdl_enabled
#include "ops/common.cuh"
#undef pdl_on
#include "models/glm5_next/kernels.h"

namespace {
namespace kc10xb {

constexpr int kXbP = 128;       // pairs a CTA computes (a multiple of 8)
constexpr int kXbItems = 64;    // matrices a launch reads
constexpr int kXbChunks = 160;  // CTA rows (chunks of at most kXbP pairs) a launch computes
constexpr int kXbRow = 144;     // shared-memory bytes per staged pair (128 + 16: lanes of a row group hit distinct banks)
constexpr int kXbMin = 8;       // the existing path's chunk (batch_p7.cuh, k_kc10_cols: 8 columns): batches no wider go there

// kc10_gpu.cu's mma_e4m3, P7Mat, kc10_fix and kc10_words, verbatim.
__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct P7Mat {
    const uint8_t *codes, *base;
    const uint32_t *rowoff;
    const uint16_t *cur;
    const uint8_t *exc;
    const float *ws;
};

__device__ __forceinline__ uint32_t kc10_fix(const P7Mat &m, size_t tile, unsigned lane) {
    const uint32_t *h = m.rowoff + tile * 3;
    const uint32_t start = h[0], a = h[1], b = h[2];
    const uint32_t bit = 1u << lane, below = bit - 1;
    const uint32_t pos = start + __popc(a & below) + 2 * __popc(b & below) + __popc((a & b) & below);
    const uint32_t *p = (const uint32_t *)m.exc + (pos >> 2);
    const uint32_t record = __funnelshift_r(p[0], p[1], (pos & 3) * 8);
    const uint32_t single = 1u << (record & 31);
    const uint32_t pair = single | (1u << ((record >> 8) & 31));
    return (b & bit) ? ((a & bit) ? record : pair) : ((a & bit) ? single : 0u);
}
__device__ __forceinline__ void kc10_words(uint32_t (&w)[8], const P7Mat &m, size_t tile,
                                            unsigned lane, uint32_t base) {
    const uint32_t *p = (const uint32_t *)m.codes + tile * 224;
    const uint4 lo = __ldcs((const uint4 *)p + lane);
    const uint2 mid = __ldcs((const uint2 *)(p + 128) + lane);
    const uint32_t hi = __ldcs(p + 192 + lane);
    const uint32_t fix = kc10_fix(m, tile, lane);
    const uint32_t packed[7] = {lo.x, lo.y, lo.z, lo.w, mid.x, mid.y, hi};
    constexpr uint32_t hole = 0x40404040u;
    uint32_t last = 0;
#pragma unroll
    for (int q = 0; q < 7; ++q) {
        const uint32_t h = packed[q] & hole;
        last |= q == 6 ? h << 1 : h >> (6 - q);
        w[q] = ((packed[q] & ~hole) + base) ^ ((fix << (6 - q)) & hole);
    }
    w[7] = (last + base) ^ ((fix >> 1) & hole);
}

struct XbChunk {
    int q;            // its first pair (the pair buffers' index)
    uint16_t item, n;  // its matrix (XbArgs::w), its pairs (1 .. kXbP)
};
struct XbArgs {
    const uint8_t *w[kXbItems];  // the matrices (slot + mat_at)
    XbChunk c[kXbChunks];
    uint64_t base, codes, directory, side;  // kc10::layout's offsets (bytes from a matrix)
};

// CTA (blockIdx.x, blockIdx.y): rows blockIdx.x * 64 .. + 63 (warp w: 8 rows from blockIdx.x * 64 + 8 w) of chunk blockIdx.y's
// pairs q .. q + n - 1; the input of pair q is the QA128 row x + (xi ? xi[q] : q) * ldx (k e4m3 bytes, then k / 128 F32 scales),
// its output y + q * ldy (F32 holding bf16r values when ro).
template <int Blocks>
__global__ void __launch_bounds__(256) k_kc10_xb(const __grid_constant__ XbArgs a, const float *x, int ldx, const int *xi, float *y, int ldy,
                                                 int k, int ro) {
    __shared__ __align__(16) uint8_t xs[kXbP * kXbRow];
    __shared__ uint32_t xsc[kXbP];
    const int nblk = Blocks ? Blocks : k / 128;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const XbChunk ch = a.c[blockIdx.y];
    const uint8_t *mb = a.w[ch.item];
    const P7Mat m = {mb + a.codes, mb + a.base, (const uint32_t *)(mb + a.directory), nullptr, mb + a.side, (const float *)mb};
    const int n0 = blockIdx.x * 64 + warp * 8, np = ch.n;
    const uint32_t base = m.base[n0 + g] * 0x01010101u;
    const float *ws = m.ws + size_t(n0 / 128) * nblk;
    const size_t tile0 = size_t(n0 / 8) * nblk;
    float acc[kXbP / 8][2];
#pragma unroll
    for (int G = 0; G < kXbP / 8; ++G) acc[G][0] = acc[G][1] = 0.f;
    for (int kb = 0; kb < nblk; ++kb) {
        __syncthreads();  // the stage of kb - 1 is consumed
        for (int i = tid; i < np * 8; i += 256) {
            const int r = i / 8, c = i % 8, q = ch.q + r;
            const uint8_t *row = (const uint8_t *)(x + (size_t)(xi ? xi[q] : q) * ldx);
            *(uint4 *)(xs + r * kXbRow + c * 16) = *(const uint4 *)(row + (size_t)kb * 128 + c * 16);
        }
        for (int r = tid; r < np; r += 256) {
            const int q = ch.q + r;
            const uint8_t *row = (const uint8_t *)(x + (size_t)(xi ? xi[q] : q) * ldx);
            xsc[r] = ((const uint32_t *)(row + k))[kb];
        }
        __syncthreads();
        uint32_t w[8];
        kc10_words(w, m, tile0 + kb, lane, base);
        const float wsk = ws[kb];
#pragma unroll
        for (int G = 0; G < kXbP / 8; ++G) {
            if (G * 8 < np) {  // the same for the whole CTA
                const int r = G * 8 + g;
                const bool v = r < np;
                const uint8_t *xr = xs + r * kXbRow;
                float d[4] = {};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int off = kk * 32 + 4 * t;
                    mma_e4m3(d, v ? *(const uint32_t *)(xr + off) : 0u, 0u, v ? *(const uint32_t *)(xr + off + 16) : 0u, 0u, w[2 * kk], w[2 * kk + 1]);
                }
                if (v) {
                    const float as = __uint_as_float(xsc[r]);
                    acc[G][0] = __fmaf_rn(__fmul_rn(d[0], as), wsk, acc[G][0]);
                    acc[G][1] = __fmaf_rn(__fmul_rn(d[1], as), wsk, acc[G][1]);
                }
            }
        }
    }
#pragma unroll
    for (int G = 0; G < kXbP / 8; ++G) {
        const int r = G * 8 + g;
        if (r < np) {
            float *o = y + (size_t)(ch.q + r) * ldy + n0 + 2 * t;
            o[0] = ro ? bf16r(acc[G][0]) : acc[G][0];
            o[1] = ro ? bf16r(acc[G][1]) : acc[G][1];
        }
    }
}

// Count the pairs' outputs whose bits differ: y and z [q][ldy], the first rows of each.
__global__ void k_xb_cmp(const float *y, const float *z, int ldy, int rows, int q, unsigned long long *cnt) {
    const long long i = blockIdx.x * 256ll + threadIdx.x;
    if (i >= (long long)rows * q) return;
    const size_t at = (size_t)(i / rows) * ldy + (size_t)(i % rows);
    if (__float_as_uint(y[at]) != __float_as_uint(z[at])) atomicAdd(cnt, 1ull);
}

void go(const XbArgs &a, int chunks, int rows, int k, const float *x, int ldx, const int *xi, float *y, int ldy, int ro, cudaStream_t st) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(rows / 64, chunks), cfg.blockDim = dim3(256), cfg.dynamicSmemBytes = 0, cfg.stream = st, cfg.attrs = nullptr, cfg.numAttrs = 0;
    const cudaError_t e = k == 4096 ? cudaLaunchKernelEx(&cfg, k_kc10_xb<32>, a, x, ldx, xi, y, ldy, k, ro)
                          : k == 2048 ? cudaLaunchKernelEx(&cfg, k_kc10_xb<16>, a, x, ldx, xi, y, ldy, k, ro)
                                      : cudaLaunchKernelEx(&cfg, k_kc10_xb<0>, a, x, ldx, xi, y, ldy, k, ro);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("STBL_PF_XBATCH: k_kc10_xb launch failed: ") + cudaGetErrorName(e) + " (rows " + std::to_string(rows) + ", k " +
                                 std::to_string(k) + ", chunks " + std::to_string(chunks) + ")");
}

// The switch's state (this compile unit only).
struct XbState {
    long long batches = 0, items = 0, pairs = 0, used = 0, existing = 0, narrow = 0, check_calls = 0, unchecked = 0;
    unsigned long long outputs = 0, differ = 0;
    std::vector<int> per_item;
    float *scratch = nullptr;
    size_t scratch_n = 0;
    unsigned long long *cnt = nullptr;
    int printed = 0, mode = 0;
    bool exit_line = false, traced = false;
} g_xb;

int g_pf_xbatch = [] {
    const char *e = getenv("STBL_PF_XBATCH");
    const int v = e && e[0] ? atoi(e) : 0;
    return v == 1 || v == 2 ? v : 0;
}();

void exit_line() {
    std::vector<int> v = g_xb.per_item;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    const int p50 = n ? v[(n - 1) / 2] : 0, p90 = n ? v[std::min(n - 1, n * 9 / 10)] : 0, mx = n ? v.back() : 0;
    if (g_xb.mode == 2)
        fprintf(stderr, "stbl: STBL_PF_XBATCH=2: batches %lld, items %lld, pairs %lld, batched kernel %lld, existing path %lld (%lld at most %d pairs an item); "
                "pairs per item p50 %d, p90 %d, max %d; check: outputs %llu, differ %llu, unchecked %lld\n", g_xb.batches, g_xb.items, g_xb.pairs, g_xb.used,
                g_xb.existing, g_xb.narrow, kXbMin, p50, p90, mx, g_xb.outputs, g_xb.differ, g_xb.unchecked);
    else
        fprintf(stderr, "stbl: STBL_PF_XBATCH=1: batches %lld, items %lld, pairs %lld, batched kernel %lld, existing path %lld (%lld at most %d pairs an item); "
                "pairs per item p50 %d, p90 %d, max %d\n", g_xb.batches, g_xb.items, g_xb.pairs, g_xb.used, g_xb.existing, g_xb.narrow, kXbMin, p50, p90, mx);
}

bool takes(int rows, int k) { return rows > 0 && k > 0 && rows % 64 == 0 && k % 128 == 0; }
bool rows16(const float *x, int ldx) { return ldx % 4 == 0 && !((uintptr_t)x & 15); }  // the uint4 reads of the inputs

}  // namespace kc10xb
}  // namespace

extern "C" {

void stbl_pf_xbatch_mode(int mode) { kc10xb::g_pf_xbatch = mode == 1 || mode == 2 ? mode : 0; }

int stbl_kc10_xbatch(const void *const *w, const int *q0, const int *cnt, int ne, const float *x, const int *xi, int ldx, float *y, int ldy,
                     int rows, int k, int ro, cudaStream_t st) {
    using namespace kc10xb;
    if (!takes(rows, k) || !rows16(x, ldx) || ne < 0) return 0;
    const auto l = kc10::layout(rows, k, false);
    XbArgs a{};
    a.base = l.base, a.codes = l.codes, a.directory = l.directory, a.side = l.side;
    int items = 0, chunks = 0;
    auto flush = [&] {
        if (chunks) go(a, chunks, rows, k, x, ldx, xi, y, ldy, ro, st);
        items = chunks = 0;
    };
    for (int j = 0; j < ne; ++j) {
        if (cnt[j] <= 0) continue;
        if (items == kXbItems) flush();
        a.w[items] = (const uint8_t *)w[j];
        for (int o = 0; o < cnt[j]; o += kXbP) {
            if (chunks == kXbChunks) {
                const uint8_t *keep = a.w[items];
                flush();
                a.w[0] = keep;
            }
            a.c[chunks++] = {q0[j] + o, (uint16_t)items, (uint16_t)std::min(kXbP, cnt[j] - o)};
        }
        ++items;
    }
    flush();
    return 1;
}

int stbl_pf_xbatch_glm(const StblXbGlm *b, cudaStream_t main, cudaStream_t st) {
    using namespace kc10xb;
    const int mode = g_pf_xbatch;
    if (!mode) return 0;
    if (!g_xb.exit_line) {
        atexit(exit_line);
        g_xb.exit_line = true, g_xb.mode = mode;
    }
    g_xb.batches++;
    g_xb.items += b->ne, g_xb.pairs += b->q;
    for (int j = 0; j < b->ne; ++j) g_xb.per_item.push_back(b->cnt[j]);
    if (!takes(b->inter, b->dim) || !takes(b->dim, b->inter) || !rows16(b->xq, b->dim) || !rows16(b->mid, b->inter)) {
        g_xb.existing++;
        return 0;
    }
    int widest = 0;
    for (int j = 0; j < b->ne; ++j) widest = std::max(widest, b->cnt[j]);
    if (widest <= kXbMin) {  // every item in one chunk of the existing path
        g_xb.existing++, g_xb.narrow++;
        return 0;
    }
    if (mode == 2) return 2;
    if (b->trace && !g_xb.traced) {
        fputs("kc10: layer-wise prefill entered glm_expert_batch_10 (STBL_PF_XBATCH=1: batched kernel)\n", stderr);
        g_xb.traced = true;
    }
    const int D = b->dim, I = b->inter;
    std::vector<const void *> w(b->ne);
    for (int s = 0; s < 3; ++s) {
        for (int j = 0; j < b->ne; ++j) w[j] = b->slot[j] + b->mat_at[s];
        if (s == 0) stbl_kc10_xbatch(w.data(), b->q0, b->cnt, b->ne, b->xq, b->xi, D, b->g, I, I, D, 1, main);
        if (s == 1) {
            stbl_kc10_xbatch(w.data(), b->q0, b->cnt, b->ne, b->xq, b->xi, D, b->u, I, I, D, 1, main);
            stbl_glm_swiglu_q(b->mid, b->g, b->u, I, b->q, I, b->limit, st);
        }
        if (s == 2) stbl_kc10_xbatch(w.data(), b->q0, b->cnt, b->ne, b->mid, nullptr, I, b->dout, D, D, I, 1, main);
    }
    stbl_glm_scatter_bf16(b->eo, b->dout, b->yi, b->q, D, st);
    g_xb.used++;
    return 1;
}

void stbl_pf_xbatch_glm_check(const StblXbGlm *b, cudaStream_t st) {
    using namespace kc10xb;
    g_xb.check_calls++;
    const int D = b->dim, I = b->inter;
    const size_t need = (size_t)b->q * std::max(D, I);
    auto skip = [&] {
        g_xb.unchecked++;
        cudaGetLastError();
    };
    if (need > g_xb.scratch_n) {
        if (g_xb.scratch) cudaFree(g_xb.scratch);
        g_xb.scratch = nullptr, g_xb.scratch_n = 0;
        if (cudaMalloc(&g_xb.scratch, need * 4) != cudaSuccess) return skip();
        g_xb.scratch_n = need;
    }
    if (!g_xb.cnt && cudaMalloc(&g_xb.cnt, 8) != cudaSuccess) {
        g_xb.cnt = nullptr;
        return skip();
    }
    std::vector<const void *> w(b->ne);
    const char *name[3] = {"gate", "up", "down"};
    for (int s = 0; s < 3; ++s) {
        for (int j = 0; j < b->ne; ++j) w[j] = b->slot[j] + b->mat_at[s];
        const int rows = s < 2 ? I : D, k = s < 2 ? D : I;
        const float *ref = s == 0 ? b->g : s == 1 ? b->u : b->dout;
        cudaMemsetAsync(g_xb.cnt, 0, 8, st);
        if (s < 2) stbl_kc10_xbatch(w.data(), b->q0, b->cnt, b->ne, b->xq, b->xi, D, g_xb.scratch, I, I, D, 1, st);
        else stbl_kc10_xbatch(w.data(), b->q0, b->cnt, b->ne, b->mid, nullptr, I, g_xb.scratch, D, D, I, 1, st);
        const long long tot = (long long)rows * b->q;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned)GRID(tot, 256)), cfg.blockDim = dim3(256), cfg.stream = st, cfg.attrs = nullptr, cfg.numAttrs = 0;
        const float *zc = g_xb.scratch;
        cudaLaunchKernelEx(&cfg, k_xb_cmp, ref, zc, rows, rows, b->q, g_xb.cnt);
        unsigned long long d = 0;
        if (cudaMemcpyAsync(&d, g_xb.cnt, 8, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) return skip();
        g_xb.outputs += (unsigned long long)tot, g_xb.differ += d;
        if (d && g_xb.printed < 5) {
            g_xb.printed++;
            fprintf(stderr, "stbl: STBL_PF_XBATCH=2: differ: batch %lld %s (rows %d, k %d, items %d, pairs %d): %llu of %lld outputs\n", g_xb.batches,
                    name[s], rows, k, b->ne, b->q, d, tot);
        }
    }
}

}  // extern "C"
