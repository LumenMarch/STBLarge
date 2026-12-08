// Qwen4Exp (qwen3.8-flash-next): the forward's BF16 matrices of at most kMaxPos columns (the Gated Residual's low-rank down and inject,
// its up, the shared expert's gate) with the weights streamed into shared memory (STBL_QW_BF_PIPE, default off; kq_bf16.h
// stbl_qw_bf16_pipe). The arithmetic and the order are the core's BF16 GEMVs' (kq_bf16.h): output (r, c) is lane l's sum of
// x[c][i] * w[r][i] over i = l, l + 32, ... by FMA from 0, then warp_sum's xor butterfly (16, 8, 4, 2, 1), rounded to BF16 when
// round_out, so the outputs are ops/gemv_bf16.cuh gemv_bf16's, ops/gemv_n.cu k_gemv_wide_n's and gemv_wv's bit for bit. Only the reads
// differ: the rows are split evenly over the CTAs, a warp owns one row's 32 sums at a time (the CTA's rows in rounds of 8), the row's
// bytes come through a ring of NS stages of P values in shared memory (kq_stream.cuh cp.async), and x is staged in shared memory:
// whole once (XW, short x) or P values a stage with the row bytes, the CTA's warps walking K together. A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_bf16.h"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_stream.cuh"

#include <string.h>

#include <algorithm>
#include <mutex>
#include <vector>

namespace {

constexpr int kBpWarps = 8, kBpM = 3, kBpCols = 8, kBpMaxP = 1024, kBpXwMax = 16 * 1024;

struct BpRun {
    float *y[kBpM];
    const uint8_t *w[kBpM];
    int rows[kBpM], r0[kBpM + 1];  // r0: the first global row of each matrix
    int nm, round_out;
    const float *x;
    size_t xs;
    int k, p, ns, ctas;
    int roll;  // STBL_QW_L2_ROLL bit kQwRollBf: the stages a warp prefetches its row's bytes ahead into L2 (0: none)
    int ef;    // stbl_qw_bf16_pipe_read bit 1: the row bytes' copies with an L2 evict-first policy
};

// STBL_QW_BF_READ (stbl_qw_bf16_pipe_read): kBpReadEf, kBpReadReg
constexpr int kBpReadEf = 1, kBpReadReg = 2;
int bp_read = 0;

// An L2 evict-first policy (createpolicy, PTX 7.4, sm_80+) and a 16-byte asynchronous copy with it (cp.async .L2::cache_hint, PTX 7.4)
__device__ __forceinline__ uint64_t bp_policy_ef() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void bp_cp16_ef(void *dst, const void *src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src), "l"(pol));
}
// A 2-byte streaming load (ld.global.cs: evict-first in L2, as the core GEMVs' __ldcs)
__device__ __forceinline__ uint16_t bp_ldw(const uint16_t *p) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float bp_bf(uint16_t u) {
    __nv_bfloat16 b;
    memcpy(&b, &u, 2);
    return __bfloat162float(b);
}

__device__ __forceinline__ void bp_wait(int n) {  // cp.async.wait_group n (an immediate): NS - 1 for NS = 2 .. 8
    switch (n) {
    case 1: ks_wait<1>(); break;
    case 2: ks_wait<2>(); break;
    case 3: ks_wait<3>(); break;
    case 4: ks_wait<4>(); break;
    case 5: ks_wait<5>(); break;
    case 6: ks_wait<6>(); break;
    default: ks_wait<7>(); break;
    }
}

// XW: x [NC][k] at the front of shared memory, then each warp's ring [NS][P] BF16; else the CTA's ring [NS] of ([8][P] BF16, [NC][P] f32).
template <int NC, bool XW>
__global__ void __launch_bounds__(256) kq_bfpipe(BpRun a) {
    extern __shared__ __align__(16) uint8_t bp_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = a.k, P = a.p, NS = a.ns;
    const int ra = (int)((long long)(a.r0[a.nm]) * blockIdx.x / a.ctas), rb = (int)((long long)(a.r0[a.nm]) * (blockIdx.x + 1) / a.ctas);
    const int nch = (k + P - 1) / P, nst = (rb - ra + kBpWarps - 1) / kBpWarps * nch;
    const size_t SB = XW ? (size_t)P * 2 : (size_t)kBpWarps * P * 2 + (size_t)NC * P * 4;  // a stage's bytes (XW: a warp's)
    uint8_t *ring = XW ? bp_sm + (size_t)NC * k * 4 + (size_t)warp * NS * SB : bp_sm;
    auto row_of = [&](int s) { return ra + s / nch * kBpWarps + warp; };
    auto wrow = [&](int r) {  // row r's bytes
        int i = 0;
        while (i + 1 < a.nm && r >= a.r0[i + 1]) i++;
        return a.w[i] + (size_t)(r - a.r0[i]) * k * 2;
    };
    const uint64_t pol = a.ef ? bp_policy_ef() : 0;
    auto issue = [&](int s) {
        const int k0 = s % nch * P, len = k - k0 < P ? k - k0 : P, r = row_of(s);
        uint8_t *st = ring + s % NS * SB;
        if (r < rb) {
            uint8_t *dst = st + (XW ? 0 : (size_t)warp * P * 2);
            const uint8_t *src = wrow(r) + (size_t)k0 * 2;
            if (a.ef)
                for (int c = lane; c < len / 8; c += 32) bp_cp16_ef(dst + c * 16, src + c * 16, pol);
            else
                ks_rows(dst, 0, src, 0, 1, len * 2, lane);
        }
        if (!XW) {  // the stage's x: NC columns of len values, by the CTA's 256 threads
            float *xd = (float *)(st + (size_t)kBpWarps * P * 2);
            const int ch = len / 4;
            for (int i = threadIdx.x; i < NC * ch; i += 256) ks_cp16(xd + (size_t)(i / ch) * P + i % ch * 4, a.x + (size_t)(i / ch) * a.xs + k0 + i % ch * 4);
        }
    };
    auto ahead = [&](int s) {  // a.roll > 0: stage s's row bytes into L2 (each stage from NS - 1 on, a.roll stages before its copy)
        const int k0 = s % nch * P, len = k - k0 < P ? k - k0 : P, r = row_of(s);
        if (s < nst && r < rb) ks_pf_rows(wrow(r) + (size_t)k0 * 2, 0, 1, len * 2, lane);
    };
    if (XW) {
        for (int s = 0; s < NS - 1; s++) {  // weights only: before the previous kernel completes
            if (s < nst) issue(s);
            ks_commit();
        }
        pdl_wait();
        float *xw = (float *)bp_sm;
        for (int i = threadIdx.x; i < NC * k; i += 256) xw[i] = a.x[(size_t)(i / k) * a.xs + i % k];
        __syncthreads();
    } else {
        for (int s = 0; s < NS - 1 && s < nst; s++) {  // L2 prefetch of the warp's first stages' row bytes
            const int k0 = s % nch * P, r = row_of(s);
            if (r < rb)
                for (int i = lane; i < ((k - k0 < P ? k - k0 : P) * 2 + 127) / 128; i += 32) pdl_prefetch(wrow(r) + (size_t)k0 * 2 + i * 128);
        }
        pdl_wait();
        for (int s = 0; s < NS - 1; s++) {
            if (s < nst) issue(s);
            ks_commit();
        }
    }
    for (int s = NS - 1; s < NS - 1 + a.roll; s++) ahead(s);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.f;
    for (int s = 0; s < nst; s++) {
        if (s + NS - 1 < nst) issue(s + NS - 1);
        if (a.roll) ahead(s + NS - 1 + a.roll);
        ks_commit();
        bp_wait(NS - 1);
        if (XW) __syncwarp();
        else __syncthreads();
        const int k0 = s % nch * P, len = k - k0 < P ? k - k0 : P, r = row_of(s);
        if (r < rb) {
            const uint8_t *st = ring + s % NS * SB;
            const __nv_bfloat16 *ws = (const __nv_bfloat16 *)(st + (XW ? 0 : (size_t)warp * P * 2));
            const float *xs = XW ? (const float *)bp_sm + k0 : (const float *)(st + (size_t)kBpWarps * P * 2);
            const int xp = XW ? k : P;
#pragma unroll 4
            for (int i = lane; i < len; i += 32) {
                const float wv = __bfloat162float(ws[i]);
#pragma unroll
                for (int c = 0; c < NC; c++) acc[c] = fmaf(xs[c * xp + i], wv, acc[c]);
            }
            if (s % nch == nch - 1) {  // the row's last chunk: the butterfly and the outputs
                int i = 0;
                while (i + 1 < a.nm && r >= a.r0[i + 1]) i++;
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float v = warp_sum(acc[c]);
                    if (lane == 0) a.y[i][(size_t)c * a.rows[i] + (r - a.r0[i])] = a.round_out ? bf16r(v) : v;
                    acc[c] = 0.f;
                }
            }
        }
        if (XW) __syncwarp();  // the stage is read before a later issue refills it
        else __syncthreads();
    }
}

// The register form (kBpReadReg, x whole): x [NC][k] in shared memory as XW; a warp's row in chunks of 32 kBrC values, lane l loading
// values l, l + 32, ..., l + 32 (kBrC - 1) of the chunk (its own sums' values, in their order), kBrD chunks in registers, kBrD - 1 in
// flight; the sums, the butterfly and the outputs as kq_bfpipe's.
constexpr int kBrC = 10, kBrD = 4;
template <int NC>
__global__ void __launch_bounds__(256) kq_bfreg(BpRun a) {
    extern __shared__ __align__(16) uint8_t br_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = a.k;
    const int ra = (int)((long long)(a.r0[a.nm]) * blockIdx.x / a.ctas), rb = (int)((long long)(a.r0[a.nm]) * (blockIdx.x + 1) / a.ctas);
    const int nch = (k + 32 * kBrC - 1) / (32 * kBrC), nst = (rb - ra + kBpWarps - 1) / kBpWarps * nch;
    auto row_of = [&](int s) { return ra + s / nch * kBpWarps + warp; };
    auto wrow = [&](int r) {
        int i = 0;
        while (i + 1 < a.nm && r >= a.r0[i + 1]) i++;
        return (const uint16_t *)(a.w[i] + (size_t)(r - a.r0[i]) * k * 2);
    };
    auto load = [&](int s, uint16_t (&w)[kBrC]) {
        const int r = row_of(s), k0 = s % nch * 32 * kBrC;
        if (s >= nst || r >= rb) return;
        const uint16_t *p = wrow(r) + k0 + lane;
#pragma unroll
        for (int j = 0; j < kBrC; j++)
            if (k0 + lane + 32 * j < k) w[j] = bp_ldw(p + 32 * j);
    };
    uint16_t ring[kBrD][kBrC];
#pragma unroll
    for (int q = 0; q < kBrD - 1; q++) load(q, ring[q]);  // weights only: before the previous kernel completes
    pdl_wait();
    float *xw = (float *)br_sm;
    for (int i = threadIdx.x; i < NC * k; i += 256) xw[i] = a.x[(size_t)(i / k) * a.xs + i % k];
    __syncthreads();
    float racc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) racc[c] = 0.f;
    for (int s0 = 0; s0 < nst; s0 += kBrD) {
#pragma unroll
        for (int q = 0; q < kBrD; q++) {
            const int s = s0 + q;
            load(s + kBrD - 1, ring[(q + kBrD - 1) % kBrD]);
            const int r = row_of(s), k0 = s % nch * 32 * kBrC;
            if (s >= nst || r >= rb) continue;
            const uint16_t *wr = ring[q];
#pragma unroll
            for (int j = 0; j < kBrC; j++) {
                const int i = k0 + lane + 32 * j;
                if (i < k) {
                    const float wv = bp_bf(wr[j]);
#pragma unroll
                    for (int c = 0; c < NC; c++) racc[c] = fmaf(xw[c * k + i], wv, racc[c]);
                }
            }
            if (s % nch == nch - 1) {  // the row's last chunk: the butterfly and the outputs
                int i = 0;
                while (i + 1 < a.nm && r >= a.r0[i + 1]) i++;
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float v = warp_sum(racc[c]);
                    if (lane == 0) a.y[i][(size_t)c * a.rows[i] + (r - a.r0[i])] = a.round_out ? bf16r(v) : v;
                    racc[c] = 0.f;
                }
            }
        }
    }
}

struct BpDev {
    int sms, budget;  // SM count; shared memory a block can take (the opt-in limit, at most a SM's less 1 KiB)
};
const BpDev &bp_dev() {
    static const BpDev d = [] {
        BpDev v{0, 0};
        int dev = 0, optin = 0;
        cudaDeviceProp p{};
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&v.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaGetDeviceProperties(&p, dev);
        v.budget = std::min(optin, (int)p.sharedMemPerMultiprocessor - 1024);
        return v;
    }();
    return d;
}

// The dynamic shared memory limit of both forms, once, at the budget (the kernel has no static shared memory): it is a cap on every
// later launch, so a cap set to one shape's bytes would refuse a later shape's larger launch.
template <int NC>
bool bp_cap() {
    static const bool ok = [] {
        const int b = bp_dev().budget;
        const bool r = cudaFuncSetAttribute(kq_bfpipe<NC, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess &&
                       cudaFuncSetAttribute(kq_bfpipe<NC, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess;
        if (!r) (void)cudaGetLastError();
        return r;
    }();
    return ok;
}

// form: 0 x by stage, 1 x whole, 2 the register form (x whole, at most kBpXwMax bytes: under the default 48 KiB, no cap to raise)
template <int NC>
void bp_launch(int form, const BpRun &a, int smem, cudaStream_t st) {
    if (form == 2) return launch(kq_bfreg<NC>, a.ctas, 256, smem, st, a);
    bp_cap<NC>();
    if (form == 1)
        launch(kq_bfpipe<NC, true>, a.ctas, 256, smem, st, a);
    else
        launch(kq_bfpipe<NC, false>, a.ctas, 256, smem, st, a);
}

template <int NC>
int bp_occ(int form, int smem) {
    int o = 0;
    if (form == 2) return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, kq_bfreg<NC>, 256, smem) == cudaSuccess ? o : 0;
    if (!bp_cap<NC>()) return 0;
    if (form == 1)
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, kq_bfpipe<NC, true>, 256, smem);
    else
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, kq_bfpipe<NC, false>, 256, smem);
    return o;
}

// calls a class (0 the Gated Residual's down + inject, 1 its up, 2 the others) and column count; the first call of each shape prints
// its configuration
long bp_calls[3][kBpCols + 1];
std::mutex bp_mu;
std::once_flag bp_once;
void bp_exit() {
    static const char *nm[3] = {"gr_down_inject", "gr_up", "other"};
    for (int c = 0; c < 3; c++) {
        fprintf(stderr, "stbl: STBL_QW_BF_PIPE: calls %s", nm[c]);
        for (int n = 1; n <= kBpCols; n++) fprintf(stderr, " n%d %ld", n, bp_calls[c][n]);
        fprintf(stderr, "\n");
    }
}
struct BpSeen {
    int rows, k, n;
};
std::vector<BpSeen> bp_seen;

// cls 0 .. 2: the call counted, and its shape's form printed the first time (P and stages 0: the register form)
void bp_count(int cls, int rtot, int k, int n, const char *x, int p, int ns, int ctas, int smem) {
    if (cls < 0 || cls >= 3) return;
    std::lock_guard<std::mutex> g(bp_mu);
    std::call_once(bp_once, [] {
        atexit(bp_exit);
        fprintf(stderr, "stbl: STBL_QW_BF_PIPE: on (BF16 matrices, the weights streamed; the outputs of the core's BF16 GEMVs)\n");
    });
    bp_calls[cls][n]++;
    bool seen = false;
    for (const BpSeen &q : bp_seen) seen = seen || (q.rows == rtot && q.k == k && q.n == n);
    if (seen) return;
    bp_seen.push_back({rtot, k, n});
    if (p)
        fprintf(stderr, "stbl: STBL_QW_BF_PIPE: rows %d k %d n %d: x %s, P %d, %d stages, %d CTAs of 8 warps, %d B shared memory\n", rtot, k, n, x, p,
                ns, ctas, smem);
    else
        fprintf(stderr, "stbl: STBL_QW_BF_PIPE: rows %d k %d n %d: x %s, %d values a lane a chunk, %d chunks ahead, %d CTAs of 8 warps, %d B shared memory\n",
                rtot, k, n, x, kBrC, kBrD - 1, ctas, smem);
}

}  // namespace

void stbl_qw_bf16_pipe_read(int bits) { bp_read = bits & (kBpReadEf | kBpReadReg); }

extern "C" int stbl_qw_bf16_pipe(float *const *y, const void *const *w, const int *rows, int nm, const float *x, size_t xs, int k, int n,
                                 int round_out, int cls, const int *cfg, cudaStream_t st) {
    if (nm < 1 || nm > kBpM || n < 1 || n > kBpCols || k < 32 || k % 32 || xs % 4 || ((uintptr_t)x & 15)) return 0;
    BpRun a = {};
    a.nm = nm, a.round_out = round_out, a.x = x, a.xs = xs, a.k = k;
    for (int i = 0; i < nm; i++) {
        if (rows[i] <= 0 || ((uintptr_t)w[i] & 15)) return 0;
        a.y[i] = y[i], a.w[i] = (const uint8_t *)w[i], a.rows[i] = rows[i], a.r0[i + 1] = a.r0[i] + rows[i];
    }
    const int rtot = a.r0[nm];
    const BpDev &dv = bp_dev();
    // cfg (the probe's; null: derived): {xw 0 derived / 1 / 2 no, NS, P, CTAs a SM (or -CTAs in all)}
    const int c0 = cfg ? cfg[0] : 0, c1 = cfg ? cfg[1] : 0, c2 = cfg ? cfg[2] : 0, c3 = cfg ? cfg[3] : 0;
    const bool xw = c0 ? c0 == 1 : (size_t)n * k * 4 <= kBpXwMax;
    const int rd = bp_read;
    if (rd & kBpReadReg && xw && (size_t)n * k * 4 <= kBpXwMax) {  // the register form: no stages, x whole
        // cfg's P (the probe's): its shared memory padded to that many bytes, unused (the residency of a larger block, the reads the same)
        const int sm = std::max(n * k * 4, c2 > 0 ? c2 : 0);
        if (sm > 48 * 1024) return 0;
        int ctas = 0, o = 0;
        switch (n) {
#define BO(c) case c: o = bp_occ<c>(2, sm); break;
            BO(1) BO(2) BO(3) BO(4) BO(5) BO(6) BO(7) BO(8)
#undef BO
        }
        if (o < 1) return 0;
        ctas = c3 < 0 ? -c3 : c3 > 0 ? c3 * dv.sms : o * dv.sms;
        a.ctas = std::max(1, std::min(ctas, rtot));
        bp_count(cls, rtot, k, n, "x whole, registers", 0, 0, a.ctas, sm);
        switch (n) {
#define BL(c) case c: bp_launch<c>(2, a, sm, st); break;
            BL(1) BL(2) BL(3) BL(4) BL(5) BL(6) BL(7) BL(8)
#undef BL
        }
        return 1;
    }
    a.ef = rd & kBpReadEf;
    a.ns = c1 >= 2 && c1 <= 8 ? c1 : 4;
    const size_t xb = xw ? (size_t)n * k * 4 : 0, per = xw ? (size_t)kBpWarps * a.ns * 2 : (size_t)a.ns * (kBpWarps * 2 + n * 4);
    if (xb + per * 32 > (size_t)dv.budget) return 0;
    int p = c2 > 0 ? c2 : std::min(kBpMaxP, (int)((dv.budget - xb) / per / 32 * 32));
    p = std::min(p, k);
    if (p < 32 || p % 32 || xb + per * p > (size_t)dv.budget) return 0;
    a.p = p;
    const int smem = (int)(xb + per * p);
    int ctas = 0;
    if (c3 < 0) ctas = -c3;
    else if (c3 > 0) ctas = c3 * dv.sms;
    else {
        int o = 1;
        if (xw) {
            switch (n) {
#define BO(c) case c: o = bp_occ<c>(true, smem); break;
                BO(1) BO(2) BO(3) BO(4) BO(5) BO(6) BO(7) BO(8)
#undef BO
            }
        }
        ctas = std::max(1, o) * dv.sms;  // XW: every CTA the SMs keep; else one a SM (the CTAs share x by stages)
    }
    a.ctas = std::max(1, std::min(ctas, rtot));
    a.roll = kq_l2_roll & kQwRollBf ? ks_roll_d(p * 2, (long)a.ctas * kBpWarps) : 0;
    bp_count(cls, rtot, k, n, xw ? (a.ef ? "whole, the rows evict-first" : "whole") : (a.ef ? "by stage, the rows evict-first" : "by stage"), p,
             a.ns, a.ctas, smem);
    switch (n) {
#define BL(c) case c: bp_launch<c>(xw, a, smem, st); break;
        BL(1) BL(2) BL(3) BL(4) BL(5) BL(6) BL(7) BL(8)
#undef BL
    }
    return 1;
}
