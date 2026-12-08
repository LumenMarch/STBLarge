// Qwen4Exp (qwen3.8-flash-next): the draft head's 4-bit screening copy of the output head (core/head.cu dh.q4 / dh.q4_s: MXFP4 codes
// [rows][k / 2], E8M0 scale bytes [rows][k / 32]) times one input column with the weights streamed (STBL_QW_HEAD_PIPE, default off):
// once opened (stbl_qw_q4_open), the core's one-matrix one-column calls on that copy (core/spec.cu screen1 -> ops/expert_cols.cu
// stbl_gemv_mxfp4_cols_split) come here (stbl_qw_q4_take). Every output is that call's bit for bit: per row, k_gemv_mxfp4_cv<G, R,
// true, false, true, SM>'s arithmetic and order (any G, R, SM: the same per-row steps) -- a block of 32 values p[i] = fma(x[i + 16],
// w[i + 16], x[i] w[i]) (i < 16), the tree p[i] += p[i + h] for h = 8, 4, 2, 1, times the block's scale; the row's blocks added in
// block order from 0; one BF16 rounding (STBL_MX_FMA=0, the unfused first level, is declined). Only the reads differ: lane l of a
// warp owns row 32 q + l of the warp's row groups q; a stage is a group's 32 rows x P blocks (16 P code bytes and P scale bytes a
// row) copied by cp.async into the warp's ring of NS stages (the first ones before pdl_wait: resident weights), the input whole in
// shared memory. A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_stream.cuh"

#include <stdio.h>

#include <algorithm>
#include <mutex>

namespace {

constexpr int kQ4Warps = 8;

struct Q4Run {
    const uint8_t *w, *s;
    const float *x;
    float *y;
    int rows, k, p, ns, groups;
};

__device__ __forceinline__ void q4_cp4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void q4_wait(int n) {  // cp.async.wait_group n (an immediate): NS - 1 for NS = 2 .. 6
    switch (n) {
    case 1: ks_wait<1>(); break;
    case 2: ks_wait<2>(); break;
    case 3: ks_wait<3>(); break;
    case 4: ks_wait<4>(); break;
    default: ks_wait<5>(); break;
    }
}

// shared memory: the input [k] f32, then each warp's ring [NS] of (codes [32][16 P + 16], scale bytes [32][P])
__global__ void __launch_bounds__(256) kq_q4pipe(Q4Run a) {
    extern __shared__ __align__(16) uint8_t q4_sm[];
    __shared__ float fp4[16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = a.k, P = a.p, NS = a.ns, nb = k / 32, nch = nb / P;
    const int CP = 16 * P + 16, SB = 32 * CP + 32 * P;
    float *xs = (float *)q4_sm;
    uint8_t *ring = q4_sm + (size_t)k * 4 + (size_t)warp * NS * SB;
    const int gw = (int)blockIdx.x * kQ4Warps + warp, W = (int)gridDim.x * kQ4Warps;
    const int ng = gw < a.groups ? (a.groups - 1 - gw) / W + 1 : 0, nst = ng * nch;
    auto issue = [&](int s) {  // stage s: group gw + (s / nch) W, blocks P (s % nch) ..
        const int r0 = (gw + s / nch * W) * 32, c = s % nch, nr = a.rows - r0 < 32 ? a.rows - r0 : 32;
        uint8_t *st = ring + s % NS * SB;
        ks_rows(st, CP, a.w + (size_t)r0 * (k / 2) + (size_t)c * P * 16, k / 2, nr, P * 16, lane);
        if (lane < nr) {
            const uint8_t *src = a.s + (size_t)(r0 + lane) * nb + c * P;
            if (P == 8) ks_cp8(st + 32 * CP + lane * P, src);
            else q4_cp4(st + 32 * CP + lane * P, src);
        }
    };
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    for (int s = 0; s < NS - 1; s++) {  // weights only: before the previous kernel completes
        if (s < nst) issue(s);
        ks_commit();
    }
    pdl_wait();
    for (int i = threadIdx.x; i < k; i += 256) xs[i] = a.x[i];
    __syncthreads();
    float acc = 0.f;
    for (int s = 0; s < nst; s++) {
        if (s + NS - 1 < nst) issue(s + NS - 1);
        ks_commit();
        q4_wait(NS - 1);
        __syncwarp();
        const int c = s % nch, r = (gw + s / nch * W) * 32 + lane;
        const uint8_t *st = ring + s % NS * SB;
        if (r < a.rows) {
            for (int j = 0; j < P; j++) {
                const uint4 cv = *(const uint4 *)(st + lane * CP + j * 16);
                const uint32_t cw[4] = {cv.x, cv.y, cv.z, cv.w};
                const float sc = e8m0(st[32 * CP + lane * P + j]);
                const float *xb = xs + (c * P + j) * 32;
                float wf[32], p[16];
#pragma unroll
                for (int t = 0; t < 4; t++)
#pragma unroll
                    for (int b = 0; b < 4; b++) {  // code byte 4t + b: values 8t + 2b, 8t + 2b + 1
                        const uint32_t q = (cw[t] >> (8 * b)) & 0xff;
                        wf[8 * t + 2 * b] = fp4[q & 15], wf[8 * t + 2 * b + 1] = fp4[q >> 4];
                    }
#pragma unroll
                for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xb[i + 16], wf[i + 16], __fmul_rn(xb[i], wf[i]));
#pragma unroll
                for (int h = 8; h > 0; h >>= 1)
#pragma unroll
                    for (int i = 0; i < h; i++) p[i] = __fadd_rn(p[i], p[i + h]);
                acc = __fadd_rn(acc, __fmul_rn(p[0], sc));
            }
            if (c == nch - 1) a.y[r] = bf16r(acc);
        }
        if (c == nch - 1) acc = 0.f;
        __syncwarp();  // the stage is read before a later issue refills it
    }
}

struct Q4Open {
    const void *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};
Q4Open q4_open;
std::mutex q4_mu;
std::once_flag q4_once;
long q4_calls;
void q4_exit() { fprintf(stderr, "stbl: STBL_QW_HEAD_PIPE: calls %ld\n", q4_calls); }

bool q4_fma() {  // ops/expert_cols.cu mx_fma: STBL_MX_FMA (default 1)
    static const bool v = [] {
        const char *e = getenv("STBL_MX_FMA");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return v;
}

}  // namespace

extern "C" {

int stbl_qw_q4_pipe(const void *w, const void *s, const float *x, float *y, int rows, int k, const int *cfg, cudaStream_t st) {
    if (rows < 1 || k < 256 || k % 256 || !q4_fma() || ((uintptr_t)w & 15) || ((uintptr_t)s & 7) || !x || !y) return 0;
    // {SM count, dynamic shared memory a CTA can take: the opt-in limit, at most a SM's less 1 KiB, both less the kernel's static bytes
    // (fp4[16]): the limit raised past opt-in - static is refused, and the launch then holds to 48 KiB}
    static const int2 dv = [] {
        int dev = 0, sms = 0, optin = 0;
        cudaDeviceProp pr{};
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cudaGetDeviceProperties(&pr, dev);
        const int b = std::min(optin, (int)pr.sharedMemPerMultiprocessor - 1024) - (int)(16 * sizeof(float));
        if (cudaFuncSetAttribute(kq_q4pipe, cudaFuncAttributeMaxDynamicSharedMemorySize, b) != cudaSuccess) return (void)cudaGetLastError(), make_int2(sms, 0);
        return make_int2(sms, b);
    }();
    const int sms = dv.x, budget = dv.y;
    const int P = cfg && (cfg[0] == 4 || cfg[0] == 8) ? cfg[0] : 4;
    if ((k / 32) % P) return 0;
    const int SB = 32 * (16 * P + 16) + 32 * P;
    int ns = cfg && cfg[1] >= 2 && cfg[1] <= 6 ? cfg[1] : 0;
    if (!ns)  // derived: the deepest ring of 2 .. 6 stages a CTA of 8 warps fits in the budget
        for (int q = 6; q >= 2 && !ns; q--) ns = k * 4 + kQ4Warps * q * SB <= budget ? q : 0;
    const int smem = k * 4 + kQ4Warps * ns * SB;
    if (!ns || smem > budget) return 0;
    Q4Run a = {(const uint8_t *)w, (const uint8_t *)s, x, y, rows, k, P, ns, (rows + 31) / 32};
    static int occ_smem = -1, occ = 0;  // the resident CTAs a SM at the last smem asked
    if (occ_smem != smem) occ_smem = smem, cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kq_q4pipe, 256, smem);
    const int c2 = cfg ? cfg[2] : 0;
    int ctas = c2 < 0 ? -c2 : (c2 > 0 ? c2 : std::max(1, occ)) * std::max(1, sms);
    ctas = std::max(1, std::min(ctas, (a.groups + kQ4Warps - 1) / kQ4Warps));
    launch(kq_q4pipe, ctas, 256, smem, st, a);
    return 1;
}

void stbl_qw_q4_open(const void *w, const void *s, int rows, int k) {
    std::lock_guard<std::mutex> g(q4_mu);
    if (q4_open.w == w && q4_open.s == s && q4_open.rows == rows && q4_open.k == k) return;
    q4_open = {w, s, rows, k};
    std::call_once(q4_once, [] {
        atexit(q4_exit);
        fprintf(stderr, "stbl: STBL_QW_HEAD_PIPE: on (the draft head's 4-bit screening copy streamed; the same outputs)\n");
    });
}

int stbl_qw_q4_take(const void *w, const void *s, const float *x, float *y, int rows, int k, cudaStream_t st) {
    if (!q4_open.w || w != q4_open.w || s != q4_open.s || rows != q4_open.rows || k != q4_open.k) return 0;
    if (!stbl_qw_q4_pipe(w, s, x, y, rows, k, nullptr, st)) return 0;
    q4_calls++;
    return 1;
}

}  // extern "C"
