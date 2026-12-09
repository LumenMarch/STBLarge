// The sdpa form of the QSA attention (models/qwen4_exp/kq_qsa_sdpa.cuh, kernels_qsa.cu's kq_qsa_sdpa) with its key blocks spread over
// many thread blocks, bit for bit the same as kq_qsa_sdpa. kq_qsa_sdpa runs one (position, kv head) in one thread block that walks the
// key blocks with selected keys one after another; per key block it takes the scores, the block max, the running max and its rise,
// P = bf16(exp2(y - mu)), the block's sums, P V from zero, then the running sum and the fp32 output D. Of these only the running max,
// the running sum and D carry from block to block; mu, the max a block's exponents subtract, is the running max after the block,
// i.e. the max over the block maxima of it and the blocks before. Three kernels:
//   kq_qsp_score (key block b of (position, kv head)): the scores of the block's selected keys and the block max, as kq_qsa_sdpa's
//     score step and the max half of its softmax step: the same MMAs on the same operands (the same 8-key groups, rows and lanes;
//     the warp that runs a group differs, which no operand depends on), x = logit(S), y = ylog2(x), the block max over the same
//     lanes in the same order. Writes y of the selected keys, the block max and the run table.
//   kq_qsp_soft (key block b): the running max before the block folded from the earlier blocks' maxima, then kq_qsa_sdpa's
//     softmax step on the block's y tile rebuilt (-inf at keys not selected): rise (its r and whether the max rose), p, P, the
//     4 warp blocks' sums of every row. Writes P of the selected keys and per row the sums, r and the rise.
//   kq_qsp_chain (position, kv head, a 32-dim slice): the blocks in order: the running sum (s *= r when the max rose, then
//     qsdpa::block_total), P V of the block's 8-key groups with a selected key from zero (the same MMA operands: P and V of
//     keys not selected are +0, as kq_qsa_sdpa's tile holds them; one MMA of zeros when a group up to the block's keys had
//     none), D by qsdpa::out_update; the last block's scaling when it had no selected key; o = bf16(bf16(D) bf16(sigmoid(gate))).
// Why the fold of the running max may be grouped (kq_qsp_soft): it is fmaxf over block maxima from -inf; fmaxf of non-NaN values
// is exact and drops NaN, and the fold starts at -inf, so the running max is the same value in any grouping, NaN never; only
// the sign of a zero max could differ, and no output depends on it (rise compares (-0 < +0 is false); sub(m, mi) runs only when
// m < mi, where a zero operand is exact either sign; mu enters only y - mu, which is y for y != 0 and +-0 for y = +-0, and
// exp2f(+-0) = 1). Why P and V of a key not selected are +0: its y is ylog2(-inf) = -inf, mu is never NaN, so p = exp2f(-inf) = +0;
// kq_qsa_sdpa loads zeros for the V rows of keys not selected.
// The selection rows are ascending (kq_dense.h: the sdpa form's selection; kq_idx_select<false>, the draft head's appended
// positions): a key block's selected keys are one run of the row. A row that is not strictly ascending within [0, p] is not
// run: its outputs are NaN and err[j] is set.
// Two more forms (run's form; form 1 is the above):
//   form 2: kq_qsp_soft<true> also takes the block's P V, kq_qsa_sdpa's P V step verbatim (the same pieces and 8-key groups in
//     the same order from zero, the same skips and the closing MMA of zeros, the same warp and lane per output; P = bf16(p) of
//     all 128 columns, +0 at keys not selected as kq_qsa_sdpa's tile; V rows of keys not selected zero), and stores it, rows
//     0..kG-1, to acc [jk][block][kG][256] (fp32 stores and loads keep every bit). kq_qsp_fold then runs the chain per output
//     element: the running sum and D as kq_qsp_chain, with the block's P V read back.
//   form 3: form 2 with the run table (kq_qsp_score's runs) made once a position by kq_qsp_table: the same scan and the same
//     T, first and end index and run count per run, the same err; kq_qsp_score<true> reads it instead of scanning.
#pragma once
#include <algorithm>
#include <stdexcept>
#include <string>

#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_qsa_sdpa.cuh"

#ifdef QSP_EMU
#define QSP_SMEM(T, name, dims) \
    static __attribute__((aligned(16))) T name dims; \
    qse_smem(name, sizeof name)
#else
#define QSP_SMEM(T, name, dims) __shared__ __align__(16) T name dims
#endif

namespace qspar {

// The query heads are each kernel's template parameter kQ (KQ_QH: 24 or 16; a kv head's kG = kQ / 2 of them in the 16 MMA
// rows, rows kG.. zero as kq_qsa_sdpa's); kQhMax sizes the scratch.
constexpr int kQhMax = 24, kKvh = 2, kHd = 256, kB = qsdpa::kBlock;
constexpr int kSelCap = KQ_SEL_CAP, kBlkCap = KQ_SEL_CAP;  // a row's tokens; its key blocks with a selected key (one each at most)
constexpr int kMaxN = 8;                                   // positions a call (the engine's kMaxPos)
constexpr int kS = kHd + 8, kX = kB + 4;                   // shared rows (as kq_qsa_sdpa's kS, kX)
constexpr int kChunk = (kSelCap + 127) / 128;              // selection entries a thread scans
constexpr int kInfo = 96;                                  // a block's row facts: 16 rows x {sum of warp blocks 0..3, r, rose}
constexpr int kKR = 256, kIR = 8;                          // the chain's ring: keys, blocks
constexpr int kDs = kHd / 32;                              // the chain's dim slices (4 warps x 8 dims)
constexpr int kP = kB + 8;                                 // form 2's P tile row (as kq_qsa_sdpa's kP)
constexpr int kAccMax = kQhMax / kKvh * kHd;              // form 2's P V of a block at kQhMax: rows 0..11 x 256 dims
constexpr int kFu = 16;                                    // kq_qsp_fold: blocks whose loads are in flight together

// The key blocks of a call (the grid of kq_qsp_score / kq_qsp_soft; acc's block stride).
inline int blocks_of(int pos0, int n) { return std::min((pos0 + n - 1) / kB + 1, kBlkCap); }
// Floats of acc for a call of n positions.
inline size_t acc_floats(int n, int blocks) { return (size_t)n * kKvh * blocks * kAccMax; }

// Device scratch, per (position j, kv head) jk = 2 j + kv: y [jk][kSelCap][16] (by selection index), P [jk][kSelCap][16] (BF16
// bits), the block maxima [jk][kBlkCap][16], the row facts [jk][kBlkCap][kInfo]; the run table [j][kBlkCap][4] (T or -1, first
// index, end index, run count); err [j].
struct Ws {
    float *y;
    uint16_t *p;
    float *bm;
    float *info;
    int *meta;
    int *err;
    int lc = -1, lp = 0;  // a leaf (core/leaf.h): its column and position (run sets them; -1: none)
};
inline size_t ws_bytes() {
    const size_t jk = (size_t)kMaxN * kKvh;
    return jk * kSelCap * 16 * 4 + jk * kSelCap * 16 * 2 + jk * kBlkCap * 16 * 4 + jk * kBlkCap * kInfo * 4 + (size_t)kMaxN * kBlkCap * 4 * 4 +
           kMaxN * 4 + 7 * 256;
}
inline Ws ws_carve(char *base) {  // 256-byte aligned pieces of ws_bytes()
    Ws w;
    size_t at = 0;
    auto take = [&](size_t n) {
        char *r = base + at;
        at += (n + 255) / 256 * 256;
        return r;
    };
    const size_t jk = (size_t)kMaxN * kKvh;
    w.y = (float *)take(jk * kSelCap * 16 * 4);
    w.p = (uint16_t *)take(jk * kSelCap * 16 * 2);
    w.bm = (float *)take(jk * kBlkCap * 16 * 4);
    w.info = (float *)take(jk * kBlkCap * kInfo * 4);
    w.meta = (int *)take((size_t)kMaxN * kBlkCap * 4 * 4);
    w.err = (int *)take(kMaxN * 4);
    return w;
}

#ifdef QSP_EMU
inline void mma1688(float *c, uint32_t a0, uint32_t a1, uint32_t b0) { qse_mma1688(c, a0, a1, b0); }
inline void cp16(void *dst, const void *src, bool ok) { qse_cp16(dst, src, ok); }
inline void cp_commit() { qse_commit(); }
inline void cp_wait_n(int n) { qse_wait(n); }
inline void l2_prefetch(const void *) {}
#else
// kernels_qsa.cu's mma1688: mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 onto c
__device__ __forceinline__ void mma1688(float *c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
// 16 bytes global -> shared, asynchronous (cp.async.cg: through L2 only); ok false: 16 zero bytes (src-size 0, nothing read)
__device__ __forceinline__ void cp16(void *dst, const void *src, bool ok) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
// wait until at most n of this thread's newest copy groups are pending (n 0..7)
__device__ __forceinline__ void cp_wait_n(int n) {
    switch (n) {
        case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
        case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
        case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
        case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
    }
}
__device__ __forceinline__ void l2_prefetch(const void *p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
#endif
__device__ __forceinline__ uint32_t ld32(const uint16_t *p) { return *(const uint32_t *)p; }
// A leaf (Ws::lc): its column's position is lp, and the key at lp is its own, in the cache row of its column (pos0 + lc).
__device__ __forceinline__ int lpos(const Ws &w, int pos0, int j) { return j == w.lc ? w.lp : pos0 + j; }
__device__ __forceinline__ int lrow(const Ws &w, int pos0, int j, int tk) { return j == w.lc && tk == w.lp ? pos0 + j : tk; }
__device__ __forceinline__ uint32_t pair16(uint16_t lo, uint16_t hi) { return (uint32_t)lo | (uint32_t)hi << 16; }

// Run b of selection row sl (ns entries; a run: consecutive entries in one key block): its key block T, first index i0, end index
// i1, the run count nvis, bad (not strictly ascending within [0, p]). 128 threads; thread t scans entries kChunk t ...; sh: 8 ints.
struct Runs {
    int T, i0, i1, nvis, bad;
};
__device__ __forceinline__ Runs runs_of(const int *sl, int ns, int p, int b, int *sh) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, c0 = t * kChunk;
    int v[kChunk];
#pragma unroll
    for (int k = 0; k < kChunk; k++) v[k] = c0 + k < ns ? sl[c0 + k] : 0;
    int prev = c0 > 0 && c0 < ns ? sl[c0 - 1] : -1, cnt = 0, bad = 0;
    unsigned fl = 0;  // bit k: entry c0 + k starts a run
#pragma unroll
    for (int k = 0; k < kChunk; k++) {
        if (c0 + k >= ns) break;
        const int x = v[k];
        bad |= x < 0 || x > p || (c0 + k > 0 && x <= prev);
        if (c0 + k == 0 || (x >> 7) != (prev >> 7)) fl |= 1u << k, cnt++;
        prev = x;
    }
    int inc = cnt;  // inclusive count over the warp's threads
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += u;
    }
    if (lane == 31) sh[w] = inc;
    if (t == 0) sh[4] = -1, sh[5] = ns, sh[6] = -1;
    const int anybad = __syncthreads_or(bad);
    int r = inc - cnt;
    for (int k = 0; k < w; k++) r += sh[k];
    const int total = sh[0] + sh[1] + sh[2] + sh[3];
#pragma unroll
    for (int k = 0; k < kChunk; k++)
        if (fl >> k & 1) {
            if (r == b) sh[4] = c0 + k, sh[6] = v[k] >> 7;
            if (r == b + 1) sh[5] = c0 + k;
            r++;
        }
    __syncthreads();
    Runs R;
    R.i0 = sh[4], R.i1 = sh[5], R.T = sh[6], R.nvis = total, R.bad = anybad;
    __syncthreads();
    return R;
}

// Form 3: block (position j), 128 threads: the run table of row j, as kq_qsp_score's blocks write it (runs_of's scan, every run
// at once): run r < nvis {T, first index, end index, nvis}; runs nvis .. blocks - 1 (all of them when the row is bad) {-1, -, -,
// nvis}; err[j].
__global__ void __launch_bounds__(128) kq_qsp_table(Ws ws, const int *sel, const int *nsel, int pos0, int blocks) {
    pdl_wait();
    QSP_SMEM(int, sh, [4]);
    const int j = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5, c0 = t * kChunk;
    const int p = lpos(ws, pos0, j), ns = nsel[j];
    const int *sl = sel + (size_t)j * kSelCap;
    int v[kChunk];
#pragma unroll
    for (int k = 0; k < kChunk; k++) v[k] = c0 + k < ns ? sl[c0 + k] : 0;
    int prev = c0 > 0 && c0 < ns ? sl[c0 - 1] : -1, cnt = 0, bad = 0;
    unsigned fl = 0;  // bit k: entry c0 + k starts a run
#pragma unroll
    for (int k = 0; k < kChunk; k++) {
        if (c0 + k >= ns) break;
        const int x = v[k];
        bad |= x < 0 || x > p || (c0 + k > 0 && x <= prev);
        if (c0 + k == 0 || (x >> 7) != (prev >> 7)) fl |= 1u << k, cnt++;
        prev = x;
    }
    int inc = cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += u;
    }
    if (lane == 31) sh[w] = inc;
    const int anybad = __syncthreads_or(bad);
    int r = inc - cnt;
    for (int k = 0; k < w; k++) r += sh[k];
    const int total = sh[0] + sh[1] + sh[2] + sh[3];
    int *mt = ws.meta + (size_t)j * kBlkCap * 4;
    if (!anybad)
#pragma unroll
        for (int k = 0; k < kChunk; k++)
            if (fl >> k & 1) {
                mt[4 * r] = v[k] >> 7, mt[4 * r + 1] = c0 + k, mt[4 * r + 3] = total;
                if (r > 0) mt[4 * (r - 1) + 2] = c0 + k;
                if (r == total - 1) mt[4 * r + 2] = ns;
                r++;
            }
    for (int b = (anybad ? 0 : total) + t; b < blocks; b += 128) mt[4 * b] = -1, mt[4 * b + 3] = total;
    if (t == 0) ws.err[j] = anybad;
}

// Block (run b, kv head, position j), 128 threads. kTab (form 3): the run from kq_qsp_table's table.
template <bool kTab, int kQ>
__global__ void __launch_bounds__(128) kq_qsp_score(Ws ws, const float *q, const uint16_t *kc, const int *sel, const int *nsel, int pos0) {
    pdl_wait();
    constexpr int kQh = kQ, kG = kQ / kKvh;
    static_assert(kQ % kKvh == 0 && kG <= 16, "a kv head's query heads in the 16 MMA rows");
    QSP_SMEM(uint16_t, qs, [kG * kS]);
    QSP_SMEM(uint16_t, kb, [4 * 8 * kS]);
    QSP_SMEM(float, xs, [16 * kX]);
    QSP_SMEM(int, tok, [kB]);
    QSP_SMEM(int, rsh, [8]);
    QSP_SMEM(unsigned, colm, [4]);
    const int b = blockIdx.x, kvh = blockIdx.y, j = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, qd = lane & 3;
    const int p = lpos(ws, pos0, j), ns = nsel[j], jk = j * kKvh + kvh;
    const int *sl = sel + (size_t)j * kSelCap;
    int T, i0, i1;
    if constexpr (kTab) {
        const int *mt = ws.meta + ((size_t)j * kBlkCap + b) * 4;
        T = mt[0], i0 = mt[1], i1 = mt[2];
        if (T < 0) return;
    } else {
        const Runs R = runs_of(sl, ns, p, b, rsh);
        if (kvh == 0 && t == 0) {
            int *mt = ws.meta + ((size_t)j * kBlkCap + b) * 4;
            mt[0] = R.bad || b >= R.nvis ? -1 : R.T, mt[1] = R.i0, mt[2] = R.i1, mt[3] = R.nvis;
            if (b == 0) ws.err[j] = R.bad;
        }
        if (R.bad || b >= R.nvis) return;
        T = R.T, i0 = R.i0, i1 = R.i1;
    }
    for (int i = t; i < kG * kHd; i += 128) {
        const int r = i / kHd, d = i % kHd;
        qs[r * kS + d] = bf16bits(q[((size_t)j * kQh + kvh * kG + r) * kHd + d]);
    }
    tok[t] = -1;
    for (int i = t; i < 16 * kX; i += 128) xs[i] = -INFINITY;
    __syncthreads();
    for (int i = i0 + t; i < i1; i += 128) tok[sl[i] - T * kB] = i;
    __syncthreads();
    const unsigned cm = __ballot_sync(0xffffffffu, tok[t] >= 0);  // columns 32 w .. 32 w + 31
    if (lane == 0) colm[w] = cm;
    __syncthreads();
    unsigned gmk = 0;  // bit gi: the 8-key group gi has a selected key
#pragma unroll
    for (int gi = 0; gi < 16; gi++) gmk |= ((colm[gi >> 2] >> (8 * (gi & 3))) & 0xffu ? 1u : 0u) << gi;
    const int ng = __popc(gmk);
    uint16_t *kw = kb + w * 8 * kS;
    for (int r0 = 0; r0 < ng; r0 += 4) {  // warp w the (r0 + w)-th group
        if (r0 + w < ng) {
            unsigned m = gmk;
            for (int k = 0; k < r0 + w; k++) m &= m - 1;
            const int gi = __ffs(m) - 1;
#pragma unroll
            for (int rr = 0; rr < 8; rr++) {  // its 8 K rows (zeros for keys not selected), lane the 16-byte piece
                const int c = 8 * gi + rr;
                const bool on = tok[c] >= 0;
                cp16(kw + rr * kS + lane * 8, kc + (on ? ((size_t)lrow(ws, pos0, j, T * kB + c) * kKvh + kvh) * kHd + lane * 8 : 0), on);
            }
            cp_commit();
            cp_wait_n(0);
            __syncwarp();
            float c4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 8
            for (int kk = 0; kk < kHd / qsdpa::kStep; kk++) {
                const int k0 = kk * qsdpa::kStep + 2 * qd;
                mma1688(c4, ld32(qs + g * kS + k0), g + 8 < kG ? ld32(qs + (g + 8) * kS + k0) : 0u, ld32(kw + g * kS + k0));
            }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int col = 8 * gi + 2 * qd + (e & 1);
                xs[(g + 8 * (e >> 1)) * kX + col] = tok[col] >= 0 ? qsdpa::logit(c4[e]) : -INFINITY;
            }
        }
        __syncwarp();
    }
    __syncthreads();
    {  // kq_qsa_sdpa's softmax step, its max half: lane u of row rr
        const int rr = t >> 3, u = t & 7;
        float *x = xs + rr * kX + 32 * (u >> 1);
        float bm = -INFINITY;
#pragma unroll
        for (int c = 0; c < 32; c++)
            if ((c >> 2 & 1) == (u & 1)) x[c] = qsdpa::ylog2(x[c]), bm = fmaxf(bm, x[c]);
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
        if (u == 0) ws.bm[((size_t)jk * kBlkCap + b) * 16 + rr] = bm;
    }
    __syncthreads();
    for (int e = t; e < (i1 - i0) * 16; e += 128) {
        const int i = i0 + (e >> 4), r = e & 15;
        ws.y[((size_t)jk * kSelCap + i) * 16 + r] = xs[r * kX + sl[i] - T * kB];
    }
}

// Block (run b, kv head, position j), 128 threads. kPV (forms 2, 3): also the block's P V into acc (vc, pos0 and acc only then).
template <bool kPV, int kQ>
__global__ void __launch_bounds__(128) kq_qsp_soft(Ws ws, const int *sel, const uint16_t *vc, float *acc, int pos0) {
    pdl_wait();
    constexpr int kG = kQ / kKvh, kAcc = kG * kHd;
    QSP_SMEM(float, xs, [16 * kX]);
    QSP_SMEM(int, tok, [kB]);
    QSP_SMEM(uint16_t, ps, [kPV ? 16 * kP : 8]);       // P of all 128 columns (kq_qsa_sdpa's ps)
    QSP_SMEM(uint16_t, vb, [kPV ? 2 * 32 * kS : 8]);   // two 32-key pieces of V (kq_qsa_sdpa's kv, a ring of two)
    QSP_SMEM(unsigned, colm, [4]);                     // selected columns of each 32-key piece
    const int b = blockIdx.x, kvh = blockIdx.y, j = blockIdx.z, t = threadIdx.x, lane = t & 31, jk = j * kKvh + kvh;
    const int *mt = ws.meta + ((size_t)j * kBlkCap + b) * 4;
    const int T = mt[0], i0 = mt[1], i1 = mt[2];
    if (T < 0) return;
    const int *sl = sel + (size_t)j * kSelCap;
    const int rr = t >> 3, u = t & 7;
    float m = -INFINITY;  // the running max before block b: the 8 lanes of a row fold blocks u, u + 8, ..., then the butterfly
    const float *bmr = ws.bm + (size_t)jk * kBlkCap * 16 + rr;
    for (int k = u; k < b; k += 8) m = fmaxf(m, bmr[(size_t)k * 16]);
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    tok[t] = -1;
    for (int i = t; i < 16 * kX; i += 128) xs[i] = -INFINITY;
    __syncthreads();
    for (int i = i0 + t; i < i1; i += 128) tok[sl[i] - T * kB] = i;
    for (int e = t; e < (i1 - i0) * 16; e += 128) {
        const int i = i0 + (e >> 4), r = e & 15;
        xs[r * kX + sl[i] - T * kB] = ws.y[((size_t)jk * kSelCap + i) * 16 + r];
    }
    __syncthreads();
    const int w = t >> 5, g = lane >> 2, qd = lane & 3;
    int npc = 0, pcs[4];  // kPV: the pieces with a selected key, in order
    if constexpr (kPV) {
        const unsigned cm = __ballot_sync(0xffffffffu, tok[t] >= 0);  // columns 32 w .. 32 w + 31
        if (lane == 0) colm[w] = cm;
        __syncthreads();
        const int keys = min(kB, lpos(ws, pos0, j) + 1 - T * kB), pieces = (keys + 31) / 32;
        for (int pc = 0; pc < pieces; pc++)
            if (colm[pc]) pcs[npc++] = pc;
        for (int k = 0; k < npc && k < 2; k++) {  // V rows of the piece (zeros for keys not selected), one copy group a piece
            for (int lin = t; lin < 32 * 32; lin += 128) {
                const int rw = lin >> 5, ch = lin & 31, c = 32 * pcs[k] + rw;
                const bool on = tok[c] >= 0;
                cp16(vb + (k * 32 + rw) * kS + ch * 8, vc + (on ? ((size_t)lrow(ws, pos0, j, T * kB + c) * kKvh + kvh) * kHd + ch * 8 : 0), on);
            }
            cp_commit();
        }
    }
    // kq_qsa_sdpa's softmax step (the tile holds y already)
    float *x = xs + rr * kX + 32 * (u >> 1);
    float bm = -INFINITY;
#pragma unroll
    for (int c = 0; c < 32; c++)
        if ((c >> 2 & 1) == (u & 1)) bm = fmaxf(bm, x[c]);
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
    const float m0 = m;
    float r, mu, sd = 0.f;
    qsdpa::rise(m, sd, r, mu, bm);
    const bool rose = m0 < m;
#pragma unroll
    for (int c = 0; c < 32; c++)
        if ((c >> 2 & 1) == (u & 1)) {
            x[c] = qsdpa::pexp(x[c], mu);
            if constexpr (kPV) {
                ps[rr * kP + 32 * (u >> 1) + c] = bf16bits(x[c]);
            } else {
                const int ti = tok[32 * (u >> 1) + c];
                if (ti >= 0) ws.p[((size_t)jk * kSelCap + ti) * 16 + rr] = bf16bits(x[c]);
            }
        }
    const float pair = qsdpa::add(qsdpa::lane_sum(x, 2 * (u & 1)), qsdpa::lane_sum(x, 2 * (u & 1) + 1));
    const float wsum = qsdpa::add(pair, __shfl_xor_sync(0xffffffffu, pair, 1));
    float wb[4];
#pragma unroll
    for (int k = 0; k < 4; k++) wb[k] = __shfl_sync(0xffffffffu, wsum, (lane & ~7) + 2 * k);
    if (u == 0) {
        float *f = ws.info + ((size_t)jk * kBlkCap + b) * kInfo + rr * 6;
        f[0] = wb[0], f[1] = wb[1], f[2] = wb[2], f[3] = wb[3], f[4] = r, f[5] = rose ? 1.f : 0.f;
    }
    if constexpr (kPV) {  // kq_qsa_sdpa's P V step: warp w the dims 64 w .. 64 w + 63
        float a[32];
#pragma unroll
        for (int i = 0; i < 32; i++) a[i] = 0.f;
        const int keys = min(kB, lpos(ws, pos0, j) + 1 - T * kB), pieces = (keys + 31) / 32;
        bool skipped = npc < pieces;  // a piece with no selected key
        for (int k = 0; k < npc; k++) {
            cp_wait_n(k + 1 < npc ? 1 : 0);
            __syncthreads();
            const int pc = pcs[k];
            const uint16_t *kv = vb + (k & 1) * 32 * kS;
            for (int ck = 0; ck < 4; ck++) {
                const int c0 = 32 * pc + 8 * ck;
                if (!(colm[pc] >> (8 * ck) & 0xffu)) {
                    skipped = true;
                    continue;
                }
                const uint32_t a0 = ld32(ps + g * kP + c0 + 2 * qd), a1 = ld32(ps + (g + 8) * kP + c0 + 2 * qd);
                const uint16_t *vr = kv + (8 * ck + 2 * qd) * kS;
#pragma unroll
                for (int nb = 0; nb < 8; nb++) {
                    const int d = 64 * w + 8 * nb + g;
                    mma1688(a + 4 * nb, a0, a1, pair16(vr[d], vr[kS + d]));
                }
            }
            __syncthreads();
            if (k + 2 < npc) {
                for (int lin = t; lin < 32 * 32; lin += 128) {
                    const int rw = lin >> 5, ch = lin & 31, c = 32 * pcs[k + 2] + rw;
                    const bool on = tok[c] >= 0;
                    cp16(vb + ((k & 1) * 32 + rw) * kS + ch * 8, vc + (on ? ((size_t)lrow(ws, pos0, j, T * kB + c) * kKvh + kvh) * kHd + ch * 8 : 0), on);
                }
                cp_commit();
            }
        }
        if (skipped)
#pragma unroll
            for (int nb = 0; nb < 8; nb++) mma1688(a + 4 * nb, 0u, 0u, 0u);
        float *ap = acc + ((size_t)jk * gridDim.x + b) * kAcc;
#pragma unroll
        for (int nb = 0; nb < 8; nb++) {
            const int d = 64 * w + 8 * nb + 2 * qd;
            *(float2 *)(ap + g * kHd + d) = make_float2(a[4 * nb], a[4 * nb + 1]);
            if (g + 8 < kG) *(float2 *)(ap + (g + 8) * kHd + d) = make_float2(a[4 * nb + 2], a[4 * nb + 3]);
        }
    }
}

// Forms 2, 3: block (128 output elements x 128 blockIdx.x .. of rows 0..11 x 256 dims, kv head, position j), 128 threads, one element a
// thread: kq_qsp_chain's walk of the blocks in order with the block's P V read from acc: the running sum (s *= r when the max rose,
// then qsdpa::block_total), D by qsdpa::out_update; the last block's scaling when it had no selected key; o as kq_qsa_sdpa.
// The loads of kFu blocks go out together, then their kFu updates in order.
template <int kEpi, int kQ>
__global__ void __launch_bounds__(128) kq_qsp_fold(float *o, Ws ws, const float *acc, const float *gate, int pos0, int blocks) {
    pdl_wait();
    constexpr int kQh = kQ, kG = kQ / kKvh, kAcc = kG * kHd;
    const int e = blockIdx.x * 128 + threadIdx.x, hr = e / kHd, d = e % kHd, kvh = blockIdx.y, j = blockIdx.z, jk = j * kKvh + kvh;
    const int p = lpos(ws, pos0, j), last = p / kB;
    const size_t at = ((size_t)j * kQh + kvh * kG + hr) * kHd + d;
    const int *mt = ws.meta + (size_t)j * kBlkCap * 4;
    const int nvis = mt[3];
    if (ws.err[j]) {
        o[at] = NAN;
        return;
    }
    const float *ap = acc + (size_t)jk * blocks * kAcc + e, *inf = ws.info + (size_t)jk * kBlkCap * kInfo + hr * 6;
    float D = 0.f, s = 0.f;
    int done = -1;
    for (int c0 = 0; c0 < nvis; c0 += kFu) {
        float av[kFu], f[kFu][6];
        int Tv[kFu];
#pragma unroll
        for (int u = 0; u < kFu; u++) {
            const int cb = min(c0 + u, nvis - 1);
            av[u] = ap[(size_t)cb * kAcc], Tv[u] = mt[4 * cb];
            const float2 *f2 = (const float2 *)(inf + (size_t)cb * kInfo);
            const float2 x0 = f2[0], x1 = f2[1], x2 = f2[2];
            f[u][0] = x0.x, f[u][1] = x0.y, f[u][2] = x1.x, f[u][3] = x1.y, f[u][4] = x2.x, f[u][5] = x2.y;
        }
#pragma unroll
        for (int u = 0; u < kFu; u++)
            if (c0 + u < nvis) {
                if (f[u][5] != 0.f) s = qsa::mul(s, f[u][4]);
                s = qsdpa::block_total(s, f[u]);
                D = qsdpa::out_update<kEpi>(av[u], D, f[u][4], s, Tv[u] == 0, Tv[u] == last);
                done = Tv[u];
            }
    }
    if (done < last) D = qsdpa::out_tail<kEpi>(D, s);
#ifdef QSP_EMU
    qse_dbg_D(at, D);
#endif
    o[at] = bf16r(__fmul_rn(bf16r(D), bf16r(sig_torch(gate[at]))));
}

// The chain's copies of block bb (keys [bi0[bb], bi0[bb + 1]): V of the slice and P into the key ring, the row facts into the block
// ring), one copy group; with pfb > 0 the L2 prefetch of block bb + pfb's V.
__device__ __forceinline__ void chain_issue(int bb, int nvis, int pfb, const uint16_t *bi0, const int *ssl, uint16_t *rv, uint16_t *rp, float *ri,
                                            const Ws &ws, const uint16_t *vc, int jk, int kvh, int dsl, int pos0, int j) {
    const int t = threadIdx.x, a = bi0[bb], nk = bi0[bb + 1] - a;
    for (int lin = t; lin < nk * 6; lin += 128) {
        const int k = a + lin / 6, part = lin % 6, slot = k % kKR;
        if (part < 4) cp16(rv + slot * 32 + part * 8, vc + ((size_t)lrow(ws, pos0, j, ssl[k]) * kKvh + kvh) * kHd + dsl + part * 8, true);
        else cp16(rp + slot * 16 + (part - 4) * 8, ws.p + ((size_t)jk * kSelCap + k) * 16 + (part - 4) * 8, true);
    }
    for (int lin = t; lin < kInfo / 4; lin += 128) cp16(ri + (bb % kIR) * kInfo + lin * 4, ws.info + ((size_t)jk * kBlkCap + bb) * kInfo + lin * 4, true);
    if (pfb > 0 && bb + pfb < nvis)
        for (int k = bi0[bb + pfb] + t; k < bi0[bb + pfb + 1]; k += 128) l2_prefetch(vc + ((size_t)ssl[k] * kKvh + kvh) * kHd + dsl);
    cp_commit();
}

// Block (dim slice blockIdx.x: dims 32 x .. 32 x + 31, kv head, position j), 128 threads: warp w the dims 32 x + 8 w .. + 7.
template <int kEpi, int kQ>
__global__ void __launch_bounds__(128) kq_qsp_chain(float *o, Ws ws, const float *gate, const uint16_t *vc, const int *sel, const int *nsel, int pos0,
                                                    int pfb) {
    pdl_wait();
    constexpr int kQh = kQ, kG = kQ / kKvh;
    QSP_SMEM(uint16_t, rv, [kKR * 32]);
    QSP_SMEM(uint16_t, rp, [kKR * 16]);
    QSP_SMEM(float, ri, [kIR * kInfo]);
    QSP_SMEM(int, ssl, [kSelCap]);
    QSP_SMEM(uint16_t, bi0, [kBlkCap + 1]);
    const int ds = blockIdx.x, kvh = blockIdx.y, j = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, qd = lane & 3;
    const int p = lpos(ws, pos0, j), ns = nsel[j], last = p / kB, jk = j * kKvh + kvh, dsl = 32 * ds;
    const int *sl = sel + (size_t)j * kSelCap;
    const int nvis = ws.meta[(size_t)j * kBlkCap * 4 + 3], bad = ws.err[j];
    if (bad) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int hr = g + 8 * (i >> 1), d = dsl + 8 * w + 2 * qd + (i & 1);
            if (hr < kG) o[((size_t)j * kQh + kvh * kG + hr) * kHd + d] = NAN;
        }
        return;
    }
    for (int i = t; i < ns; i += 128) ssl[i] = sl[i];
    for (int k = t; k < nvis; k += 128) bi0[k] = (uint16_t)ws.meta[((size_t)j * kBlkCap + k) * 4 + 1];
    if (t == 0) bi0[nvis] = (uint16_t)ns;
    __syncthreads();
    float D[4] = {0.f, 0.f, 0.f, 0.f}, s0 = 0.f, s1 = 0.f;  // rows g, g + 8: the running sums
    int done = -1, pb = 0;
    while (pb < nvis && pb < kIR && bi0[pb + 1] - bi0[0] <= kKR)
        chain_issue(pb++, nvis, pfb, bi0, ssl, rv, rp, ri, ws, vc, jk, kvh, dsl, pos0, j);
    for (int cb = 0; cb < nvis; cb++) {
        cp_wait_n(pb - cb - 1);
        __syncthreads();
        const int a = bi0[cb], e = bi0[cb + 1], T = ssl[a] >> 7;
        const float *inf = ri + (cb % kIR) * kInfo;
        {
            const float *f = inf + g * 6;
            if (f[5] != 0.f) s0 = qsa::mul(s0, f[4]);
            s0 = qsdpa::block_total(s0, f);
        }
        {
            const float *f = inf + (g + 8) * 6;
            if (f[5] != 0.f) s1 = qsa::mul(s1, f[4]);
            s1 = qsdpa::block_total(s1, f);
        }
        unsigned wd0 = 0, wd1 = 0, wd2 = 0, wd3 = 0;  // the block's selected columns
        for (int k = a + lane; k < e; k += 32) {
            const int c = ssl[k] - T * kB;
            const unsigned bit = 1u << (c & 31);
            if (c < 32) wd0 |= bit;
            else if (c < 64) wd1 |= bit;
            else if (c < 96) wd2 |= bit;
            else wd3 |= bit;
        }
        wd0 = __reduce_or_sync(0xffffffffu, wd0), wd1 = __reduce_or_sync(0xffffffffu, wd1);
        wd2 = __reduce_or_sync(0xffffffffu, wd2), wd3 = __reduce_or_sync(0xffffffffu, wd3);
        const int keys = min(kB, p + 1 - T * kB), pieces = (keys + 31) / 32;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        bool skipped = false;
        int rk = a;  // the selection index of the group's first selected key
        for (int gi = 0; gi < 4 * pieces; gi++) {
            const unsigned wd = gi < 4 ? wd0 : gi < 8 ? wd1 : gi < 12 ? wd2 : wd3, gm = (wd >> (8 * (gi & 3))) & 0xffu;
            if (!gm) {
                skipped = true;
                continue;
            }
            const int e0 = 2 * qd, e1 = e0 + 1;
            const bool h0 = gm >> e0 & 1, h1 = gm >> e1 & 1;
            const int k0 = (rk + __popc(gm & ((1u << e0) - 1))) % kKR, k1 = (rk + __popc(gm & ((1u << e1) - 1))) % kKR;
            const uint32_t a0 = (h0 ? (uint32_t)rp[k0 * 16 + g] : 0u) | (h1 ? (uint32_t)rp[k1 * 16 + g] : 0u) << 16;
            const uint32_t a1 = (h0 ? (uint32_t)rp[k0 * 16 + g + 8] : 0u) | (h1 ? (uint32_t)rp[k1 * 16 + g + 8] : 0u) << 16;
            const uint32_t b0 = (h0 ? (uint32_t)rv[k0 * 32 + 8 * w + g] : 0u) | (h1 ? (uint32_t)rv[k1 * 32 + 8 * w + g] : 0u) << 16;
            mma1688(acc, a0, a1, b0);
            rk += __popc(gm);
        }
        if (skipped) mma1688(acc, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int hr = g + 8 * (i >> 1);
            D[i] = qsdpa::out_update<kEpi>(acc[i], D[i], inf[hr * 6 + 4], i >> 1 ? s1 : s0, T == 0, T == last);
        }
        done = T;
        __syncthreads();
        while (pb < nvis && pb - (cb + 1) < kIR && bi0[pb + 1] - bi0[cb + 1] <= kKR)
            chain_issue(pb++, nvis, pfb, bi0, ssl, rv, rp, ri, ws, vc, jk, kvh, dsl, pos0, j);
    }
    if (done < last)  // the last block had no selected key (or there were none): it only scales
#pragma unroll
        for (int i = 0; i < 4; i++) D[i] = qsdpa::out_tail<kEpi>(D[i], i >> 1 ? s1 : s0);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int hr = g + 8 * (i >> 1), d = dsl + 8 * w + 2 * qd + (i & 1);
        if (hr >= kG) continue;
        const size_t at = ((size_t)j * kQh + kvh * kG + hr) * kHd + d;
#ifdef QSP_EMU
        qse_dbg_D(at, D[i]);
#endif
        o[at] = bf16r(__fmul_rn(bf16r(D[i]), bf16r(sig_torch(gate[at]))));
    }
}

// The launches for positions pos0 .. pos0 + n - 1 (n <= kMaxN) at kQ query heads; kEpi as kq_qsa_sdpa's; form 1, 2 or 3 (above); pfb
// form 1's chain L2 prefetch distance in blocks (0: none). ws: ws_carve of ws_bytes(); acc (forms 2, 3): acc_floats(n, blocks_of(pos0, n))
// floats.
template <int kQ>
inline void run_q(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel, int pos0,
                  int n, int epi, int form, int pfb, const Ws &ws, float *acc, cudaStream_t st) {
    constexpr int kAcc = kQ / kKvh * kHd;
    const int blocks = blocks_of(pos0, n);
    const dim3 gb(blocks, kKvh, n);
    if (form == 3) launch(kq_qsp_table, dim3(n), 128, 0, st, ws, sel, nsel, pos0, blocks);
    if (form == 3) launch(kq_qsp_score<true, kQ>, gb, 128, 0, st, ws, q, kc, sel, nsel, pos0);
    else launch(kq_qsp_score<false, kQ>, gb, 128, 0, st, ws, q, kc, sel, nsel, pos0);
    if (form == 1) {
        launch(kq_qsp_soft<false, kQ>, gb, 128, 0, st, ws, sel, vc, (float *)nullptr, pos0);
        const dim3 gc(kDs, kKvh, n);
        if (epi == 1) launch(kq_qsp_chain<1, kQ>, gc, 128, 0, st, o, ws, gate, vc, sel, nsel, pos0, pfb);
        else if (epi == 2) launch(kq_qsp_chain<2, kQ>, gc, 128, 0, st, o, ws, gate, vc, sel, nsel, pos0, pfb);
        else launch(kq_qsp_chain<0, kQ>, gc, 128, 0, st, o, ws, gate, vc, sel, nsel, pos0, pfb);
        return;
    }
    launch(kq_qsp_soft<true, kQ>, gb, 128, 0, st, ws, sel, vc, acc, pos0);
    const dim3 gf(kAcc / 128, kKvh, n);
    if (epi == 1) launch(kq_qsp_fold<1, kQ>, gf, 128, 0, st, o, ws, (const float *)acc, gate, pos0, blocks);
    else if (epi == 2) launch(kq_qsp_fold<2, kQ>, gf, 128, 0, st, o, ws, (const float *)acc, gate, pos0, blocks);
    else launch(kq_qsp_fold<0, kQ>, gf, 128, 0, st, o, ws, (const float *)acc, gate, pos0, blocks);
}
// run_q at the query heads qh (24 or 16, KQ_QH's instances; another count throws). lc / lp: a leaf (core/leaf.h; the last column, at a
// position of the drafts'; -1: none).
inline void run(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc, const int *sel, const int *nsel, int pos0, int n,
                int qh, int epi, int form, int pfb, const Ws &ws0, float *acc, cudaStream_t st, int lc = -1, int lp = 0) {
    Ws ws = ws0;
    ws.lc = lc, ws.lp = lp;
    if (qh == 24) run_q<24>(o, q, gate, kc, vc, sel, nsel, pos0, n, epi, form, pfb, ws, acc, st);
    else if (qh == 16) run_q<16>(o, q, gate, kc, vc, sel, nsel, pos0, n, epi, form, pfb, ws, acc, st);
    else throw std::runtime_error("stbl_qw_qsa_sdpa_par: QSA query heads " + std::to_string(qh) + " has no instance");
}

// Forms 2, 3: acc (*buf, *cap floats) holds a call of n positions from pos0; grown (freed and allocated anew, 1.25 times the need)
// when short, outside a stream capture only. 0: it holds the call; 1: short, inside a capture (not grown); 2: the allocation failed.
inline int acc_fit(float **buf, size_t *cap, int pos0, int n, cudaStream_t st) {
    const size_t need = acc_floats(n, blocks_of(pos0, n));
    if (need <= *cap) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return 1;
    if (*buf) cudaFree(*buf);  // waits for the launches that read it
    *buf = nullptr, *cap = 0;
    const size_t c = need + need / 4;
    if (cudaMalloc(buf, c * sizeof(float)) != cudaSuccess) return *buf = nullptr, (void)cudaGetLastError(), 2;
    *cap = c;
    return 0;
}

}  // namespace qspar
