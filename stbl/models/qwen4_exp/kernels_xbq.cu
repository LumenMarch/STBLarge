// STBL_QW_PF_XBATCH=1 (default off) for Qwen3.8-Flash-Next's BF16 checkpoint: the layer-wise prefill's routed-expert products
// (experts_bf16_pf.cu qw_bf16_batch) by a batched kernel, k_qw_xb, that reads a matrix's weights once for up to 32 or 64
// columns (pairs) where the decode kernels (kernels_f12q.cu kq_f12q, kernels_bf16x.cu / ops/expert_bf16.cu) read them once for
// 8. The method is Hy4-flash's batched prefill kernel's (stbl/hy4_xbatch.cu); this is its own compile unit for this checkpoint's
// three forms: f12 blocks (core/f12_format.h format 2, k % 512 == 0 or 128: down's 640 is a segment and a tail of 128), F11 blocks
// (core/f11_format.h K layout, the same k; STBL_F11's experts, the exception bytes one list) and BF16 rows.
//
// Every output is bit for bit the decode kernels' (kq_bf16.h): output (row r, column c) of a k-long dot product is
//   1. 32 chains: chain L (0..31) starts at +0 and takes fmaf(x[32b + L], w[r][32b + L], acc) for b = 0, 1, .., k / 32 - 1 in order;
//   2. the 8 threads of a row group hold chains 4j .. 4j + 3, add v + shfl_xor(v, 4 / 2 / 1), then (v0 + v2) + (v1 + v3);
//   3. bf16r when round_out.
// k_qw_xb computes exactly this: the same decoded value (f12: kq_f12q's fq_decode, the same escape cursor of thread j of the row,
// in value order over the segments and then the tail; F11: f11::dec4 as ops/gemv_f11.cu's kernels, thread j's cursor likewise; BF16
// the value as it is), the same x value, fmaf in block order from +0,
// the same shuffles and additions, the same rounding. Nothing depends on the launch; the tile table only says which thread
// computes which output.
//
// Columns: matrix e's columns are the pairs q = q0[e] .. q0[e] + cnt[e] - 1; column q reads x row (xi ? xi[q] : q - xoff) (ldx
// floats a row) and writes y row q - yoff (ldy floats a row). Shapes it does not take (rows % the tile's rows, k % 128, k < 128,
// ldx % 4, 16-byte alignment, f12 / F11 k % 512 not 0 or 128, F11's exception list not 4-byte aligned) are refused before anything
// is queued (return 0).
#include <stdint.h>
#include <string.h>

#include <vector>

#include "core/f11_format.h"
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_bf16.h"

#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <mutex>

namespace {

constexpr int kQxK = 128;                    // values of k per stage (4 blocks of 32)
constexpr int kQxMats = 64, kQxTiles = 256;  // a launch's matrices and column tiles (the table: 2,816 bytes of parameters)

struct QxTab {
    const uint8_t *w[kQxMats];
    int q0[kQxTiles];
    uint8_t mi[kQxTiles], n[kQxTiles];
};

__device__ __forceinline__ uint32_t qx_u4(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ void qx_cp16(void *s, const void *g) {  // 16 bytes global -> shared, asynchronously
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void qx_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void qx_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }

// kq_f12q's fq_decode (kernels_f12q.cu), the same operations: a thread's 4 values of one block from their 4 raw bytes and 4 index
// nibbles, an index of 15 the thread's next escape (cursor), in the values' order.
__device__ __forceinline__ void qx_decode(uint32_t raw, uint32_t nib, uint32_t base_lo, uint32_t base_hi, const uint16_t *esc,
                                          uint32_t &cursor, uint32_t bits[4]) {
    const uint32_t ids = __byte_perm(nib, nib >> 4, 0x5140) & 0x0f0f0f0fu;
    const uint32_t exp4 = (base_lo + ids) ^ base_hi;
    const uint32_t lo = (raw & 0x7f7f7f7fu) | ((exp4 << 7) & 0x80808080u);
    const uint32_t hi = (raw & 0x80808080u) | ((exp4 >> 1) & 0x7f7f7f7fu);
    const uint32_t ab = __byte_perm(lo, hi, 0x5140), cd = __byte_perm(lo, hi, 0x7362);
    bits[0] = ab << 16, bits[1] = ab & 0xffff0000u, bits[2] = cd << 16, bits[3] = cd & 0xffff0000u;
    const uint32_t pairs = nib & (nib >> 1);
    const uint32_t mask = pairs & (pairs >> 2) & 0x1111u;
    if (mask) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t bit = 1u << (4 * m);
            if (mask & bit) bits[m] = uint32_t(esc[cursor + __popc(mask & (bit - 1))]) << 16;
        }
        cursor += __popc(mask);
    }
}

// One block: RB = 8 TR rows x CB = 4 TC columns of one matrix (a column tile of the table). 256 threads = 32 groups of 8; group gi
// takes rows tr * 8 + gi / 4 (tr < TR) and columns tc * 4 + gi % 4 (tc < TC), its thread j the chains 4j .. 4j + 3 of each. Per
// stage of 128 values the rows' weights (BF16, [row][128]) and the columns' inputs ([column][128]) in shared memory, two buffers:
// the next stage's global reads go out before this stage's products. DEC 0: f12 blocks, decoded by thread (row tid / 8, j = tid % 8)
// for tid < RB * 8; DEC 1: F11 blocks (K layout), decoded by the same threads; DEC 2: BF16 rows, copied as they are.
template <int DEC, int TR, int TC>
__global__ void __launch_bounds__(256, 1) k_qw_xb(const __grid_constant__ QxTab tab, const uint16_t *esc, const float *x, const int *xi,
                                                  int ldx, int xoff, float *y, int ldy, int yoff, int rows, int k, int ro) {
    constexpr int RB = 8 * TR, CB = 4 * TC, NX = CB / 8, WSB = RB * kQxK * 2, XSB = CB * kQxK * 4;
    extern __shared__ __align__(16) uint8_t qx_sm[];
    const int tid = threadIdx.x, j = tid & 7, gi = tid >> 3, rg = gi >> 2, cg = gi & 3;
    const int tile = blockIdx.y, r0 = blockIdx.x * RB;
    const int nc = tab.n[tile], q0 = tab.q0[tile];
    const uint8_t *W = tab.w[tab.mi[tile]];
    const int ns = k / kQxK, segs = k / 512;
    const float *xs[NX];
    const bool own = DEC != 2 && tid < RB * 8;
    // a row's bytes: f12 768 a segment, a tail of 128 values 192; F11 704 a segment, a tail of 128 raw + 8 x 8 code bytes
    constexpr int kSegB = DEC == 1 ? f11::kSegBytesK : 768;
    const size_t rowb = DEC == 1 ? (size_t)segs * kSegB + (k % 512 ? 192 : 0) : (size_t)k / 2 * 3;
    uint32_t base_lo = 0, base_hi = 0, cursor = 0;  // F11: base_lo the base in every byte
    const uint8_t *rp = nullptr;
    if (own) {
        const int r = r0 + tid / 8;
        rp = W + (size_t)r * rowb;
        const uint4 rec = *((const uint4 *)(W + (size_t)rows * rowb) + r);  // x escape start, y base | counts 0..2 << 8.., z counts 3..6
        if (DEC == 1) base_lo = (rec.y & 255u) * 0x01010101u;
        else base_lo = (rec.y & 127u) * 0x01010101u, base_hi = (rec.y & 128u) * 0x01010101u;
        cursor = rec.x;
        for (int i = 0; i < j; ++i) cursor += (i < 3 ? rec.y >> (8 * (i + 1)) : rec.z >> (8 * (i - 3))) & 255u;
    }
    uint4 raw = {};  // the next stage's 16 raw bytes and 8 index bytes (f12) / 48 code bits (F11: nib.x bits 0..31, nib.y 32..47)
    uint2 nib = {};
    auto fetch = [&](int st) {
        if (!own) return;
        const int seg = st / 4, qq = st % 4;
        const uint4 *q = (const uint4 *)(rp + (size_t)seg * kSegB);
        if (DEC == 1) {
            if (seg < segs) {  // thread j's 24 code bytes at 512 + 24 j, this stage's blocks 4 qq .. 4 qq + 3 at bit 48 qq
                raw = __ldcs(q + qq * 8 + j);
                const uint2 *cp = (const uint2 *)((const uint8_t *)q + 512 + 24 * j);
                const int ua = (3 * qq) >> 2;
                const uint2 a = __ldcs(cp + ua), b = __ldcs(cp + min(ua + 1, 2));
                if (qq == 0) nib = make_uint2(a.x, a.y & 0xffffu);
                else if (qq == 1) nib = make_uint2(f11::fsr(a.y, b.x, 16), b.x >> 16);
                else if (qq == 2) nib = make_uint2(a.y, b.x & 0xffffu);
                else nib = make_uint2(f11::fsr(a.x, a.y, 16), a.y >> 16);
            } else {  // the tail of 128 values: 8 uint4 of raw bytes, then thread j's 8 code bytes at 128 + 8 j
                raw = __ldcs(q + j);
                const uint2 a = __ldcs((const uint2 *)(q + 8) + j);
                nib = make_uint2(a.x, a.y & 0xffffu);
            }
        } else if (seg < segs) {
            raw = __ldcs(q + qq * 8 + j);
            nib = __ldcs((const uint2 *)(q + 32 + (qq / 2) * 8 + j) + (qq & 1));
        } else {  // the tail of 128 values: 8 uint4 of raw bytes, then 8 uint2 of index bytes
            raw = __ldcs(q + j);
            nib = __ldcs((const uint2 *)(q + 8) + j);
        }
    };
    auto decode = [&](uint8_t *ws) {  // the fetched words as BF16 into ws ([row][4 blocks][32])
        if (!own) return;
        uint16_t *row = (uint16_t *)ws + (size_t)(tid / 8) * kQxK;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            if (DEC == 1) {  // block b's 12 code bits; the two exception words at the cursor only when a code is 7
                const uint32_t c12 = (b == 0 ? nib.x : b == 1 ? nib.x >> 12 : b == 2 ? f11::fsr(nib.x, nib.y, 24) : nib.y >> 4) & 0xfffu;
                uint32_t e0 = 0, e1 = 0, ab, cd;
                if (c12 & (c12 >> 1) & (c12 >> 2) & 0x249u) {
                    const uint32_t *ew = (const uint32_t *)esc + (cursor >> 2);
                    e0 = ew[0], e1 = ew[1];
                }
                f11::dec4(qx_u4(raw, b), c12, base_lo, e0, e1, cursor, ab, cd);
                *(uint2 *)(row + b * 32 + 4 * j) = make_uint2(ab, cd);
                continue;
            }
            uint32_t bits[4];
            qx_decode(qx_u4(raw, b), (b < 2 ? nib.x : nib.y) >> (16 * (b & 1)), base_lo, base_hi, esc, cursor, bits);
            *(uint2 *)(row + b * 32 + 4 * j) = make_uint2((bits[0] >> 16) | bits[1], (bits[2] >> 16) | bits[3]);
        }
    };
    auto stage = [&](int st, uint8_t *buf) {  // cp.async: (BF16) the rows' 128 values, the columns' 128 inputs
        if constexpr (DEC == 2) {
#pragma unroll
            for (int i = 0; i < (RB * 16 + 255) / 256; i++) {
                const int u = tid + 256 * i;
                if (u < RB * 16) qx_cp16(buf + (size_t)(u / 16) * kQxK * 2 + (u % 16) * 16, W + ((size_t)(r0 + u / 16) * k + (size_t)st * kQxK) * 2 + (u % 16) * 16);
            }
        }
#pragma unroll
        for (int i = 0; i < NX; i++)
            if (xs[i]) qx_cp16(buf + WSB + (size_t)(tid + 256 * i) * 16, xs[i] + (size_t)st * kQxK);
        qx_commit();
    };
    float acc[TR][TC][4] = {};
    fetch(0);  // weights only: before the kernel before it completes (STBL_PDL)
    pdl_wait();
#pragma unroll
    for (int i = 0; i < NX; i++) {  // uint4 u = tid + 256 i of the stage's CB x 32: column u / 32, part u % 32
        const int u = tid + 256 * i, col = u / 32;
        xs[i] = col < nc ? x + (size_t)(xi ? xi[q0 + col] : q0 + col - xoff) * ldx + (u % 32) * 4 : nullptr;
    }
    stage(0, qx_sm);
    decode(qx_sm);
    qx_wait();
    __syncthreads();
    for (int st = 0; st < ns; st++) {
        uint8_t *cb = qx_sm + (size_t)(st & 1) * (WSB + XSB), *nb = qx_sm + (size_t)((st + 1) & 1) * (WSB + XSB);
        if (st + 1 < ns) stage(st + 1, nb), fetch(st + 1);
        const uint16_t *ws = (const uint16_t *)cb;
        const float *xsm = (const float *)(cb + WSB);
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float wf[TR][4];
#pragma unroll
            for (int tr = 0; tr < TR; tr++) {
                const uint2 w2 = *(const uint2 *)(ws + (size_t)(tr * 8 + rg) * kQxK + b * 32 + 4 * j);
                wf[tr][0] = __uint_as_float(w2.x << 16), wf[tr][1] = __uint_as_float(w2.x & 0xffff0000u);
                wf[tr][2] = __uint_as_float(w2.y << 16), wf[tr][3] = __uint_as_float(w2.y & 0xffff0000u);
            }
#pragma unroll
            for (int tc = 0; tc < TC; tc++) {
                const float4 xv = *(const float4 *)(xsm + (size_t)(tc * 4 + cg) * kQxK + b * 32 + 4 * j);
#pragma unroll
                for (int tr = 0; tr < TR; tr++) {
                    acc[tr][tc][0] = __fmaf_rn(xv.x, wf[tr][0], acc[tr][tc][0]);
                    acc[tr][tc][1] = __fmaf_rn(xv.y, wf[tr][1], acc[tr][tc][1]);
                    acc[tr][tc][2] = __fmaf_rn(xv.z, wf[tr][2], acc[tr][tc][2]);
                    acc[tr][tc][3] = __fmaf_rn(xv.w, wf[tr][3], acc[tr][tc][3]);
                }
            }
        }
        if (st + 1 < ns) decode(nb);
        qx_wait();
        __syncthreads();
    }
#pragma unroll
    for (int tr = 0; tr < TR; tr++)
#pragma unroll
        for (int tc = 0; tc < TC; tc++) {
            float v[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                v[m] = acc[tr][tc][m];
#pragma unroll
                for (int d = 4; d; d /= 2) v[m] = __fadd_rn(v[m], __shfl_xor_sync(0xffffffffu, v[m], d));
            }
            const float a = __fadd_rn(__fadd_rn(v[0], v[2]), __fadd_rn(v[1], v[3]));
            const int col = tc * 4 + cg;
            if (j == 0 && col < nc) y[(size_t)(q0 + col - yoff) * ldy + r0 + tr * 8 + rg] = ro ? bf16r(a) : a;
        }
}

template <int DEC, int TR, int TC>
constexpr int qx_smem() { return 2 * (8 * TR * kQxK * 2 + 4 * TC * kQxK * 4); }

int g_qx_wide = -1;  // the 16 x 64 tile can be launched (its 72 KiB of shared memory), -1 not asked yet
bool qx_wide() {
    if (g_qx_wide < 0) {
        int dev = 0, optin = 0;
        g_qx_wide = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    optin >= qx_smem<0, 2, 16>() && cudaFuncSetAttribute(k_qw_xb<0, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, qx_smem<0, 2, 16>()) == cudaSuccess &&
                    cudaFuncSetAttribute(k_qw_xb<1, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, qx_smem<1, 2, 16>()) == cudaSuccess &&
                    cudaFuncSetAttribute(k_qw_xb<2, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, qx_smem<2, 2, 16>()) == cudaSuccess;
        cudaGetLastError();
    }
    return g_qx_wide > 0;
}

std::mutex g_qx_mu;
long long g_qx_calls = 0, g_qx_mats = 0, g_qx_cols = 0, g_qx_declined = 0;
int g_qx_mode = 0;
int g_qx_def = 0;  // stbl_qw_pf_xbatch_default

void qx_exit() {
    fprintf(stderr, "stbl: STBL_QW_PF_XBATCH: batched launches %lld, matrices %lld, columns %lld; declined %lld\n", g_qx_calls, g_qx_mats, g_qx_cols,
            g_qx_declined);
}

}  // namespace

extern "C" {

void stbl_qw_pf_xbatch_default(int on) { g_qx_def = on; }

int stbl_qw_pf_xbatch(void) {
    static const int v = [] {
        const char *e = getenv("STBL_QW_PF_XBATCH");
        const int c = e && e[0] ? atoi(e) : g_qx_def;
        if (c != 1) return 0;
        g_qx_mode = c;
        fprintf(stderr, "stbl: STBL_QW_PF_XBATCH: on (the layer-wise prefill's expert products of %d or more pairs by the batched kernel)\n",
                kQwXbMin);
        atexit(qx_exit);
        return c;
    }();
    return v;
}

int stbl_qw_xb_gemm(int form, int nm, const void *const *w, const int *q0, const int *cnt, const uint16_t *esc, const float *x, const int *xi,
                    int ldx, int xoff, float *y, int ldy, int yoff, int rows, int k, int round_out, cudaStream_t st) {
    const int tile = qx_wide() ? 2 : 1, RB = tile == 1 ? 32 : 16, CB = tile == 1 ? 32 : 64;
    bool ok = nm >= 1 && nm <= kQxMats && rows >= RB && rows % RB == 0 && k >= kQxK && k % kQxK == 0 && ldx % 4 == 0 && !((uintptr_t)x & 15) &&
              form >= 0 && form <= 2 && (!form || (esc && k >= 512 && (k % 512 == 0 || k % 512 == 128))) && (form != 2 || !((uintptr_t)esc & 3));
    for (int e = 0; ok && e < nm; e++) ok = w[e] && !((uintptr_t)w[e] & 15) && cnt[e] >= 0;
    if (!ok) {
        std::lock_guard<std::mutex> lk(g_qx_mu);
        g_qx_declined++;
        return 0;
    }
    QxTab t;
    memset(&t, 0, sizeof t);
    for (int e = 0; e < nm; e++) t.w[e] = (const uint8_t *)w[e];
    int nt = 0;
    long long cols = 0;
    auto go = [&] {
        if (!nt) return;
        const dim3 grid(rows / RB, nt);
#define QXL(D, A, B) launch(k_qw_xb<D, A, B>, grid, 256, qx_smem<D, A, B>(), st, t, esc, x, xi, ldx, xoff, y, ldy, yoff, rows, k, round_out)
        if (form == 1) {
            if (tile == 1) QXL(0, 4, 8);
            else QXL(0, 2, 16);
        } else if (form == 2) {
            if (tile == 1) QXL(1, 4, 8);
            else QXL(1, 2, 16);
        } else {
            if (tile == 1) QXL(2, 4, 8);
            else QXL(2, 2, 16);
        }
#undef QXL
        nt = 0;
    };
    for (int e = 0; e < nm; e++)
        for (int a = 0; a < cnt[e]; a += CB) {
            t.mi[nt] = (uint8_t)e, t.q0[nt] = q0[e] + a, t.n[nt] = (uint8_t)std::min(CB, cnt[e] - a);
            cols += t.n[nt];
            if (++nt == kQxTiles) go();
        }
    go();
    std::lock_guard<std::mutex> lk(g_qx_mu);
    g_qx_calls++, g_qx_mats += nm, g_qx_cols += cols;
    return 1;
}

}  // extern "C"
