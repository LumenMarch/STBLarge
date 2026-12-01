// STBL_PF_XBATCH (off unless set; Hy4-flash's recipe sets 1) for Hy4-flash's layer-wise prefill: the routed experts' F12 products (models/hy_v4_flash/prefill.cu
// hy_expert_batch) and the wv12 resident matrices' products of hy_res2_pf (models/hy_v4_flash/res2_copy_pf.cu: the shared expert,
// routed_expert_down / up_proj, layer 0's dense gate / up), and the attention's resident products of HyResRecipe::pf_front
// (models/hy_v4_flash/res_copy_pf.cu: linear_gate, q_b_proj, o_proj in their wv12 form, q_a_proj and kv_a_proj BF16) by one
// batched kernel, k_hy4_xb, that reads a matrix's weights once for up to 32 or 64 columns (positions) where the decode kernels
// read them once for 8. A compile unit of its own, linked last.
//
// Every output is bit for bit the decode kernels' (kc5_f12 / k_gemv_f12_cols for the experts, k_gemv_wv_f12 = gemv_wv =
// stbl_gemv_bf16_n = k_gemv_wv_m (STBL_GEMV_MERGE's q_a + kv_a) for the resident matrices; the same arithmetic, ops/expert_f12.cu and ops/gemv_n.cu say so): output (row r,
// column c) of a k-long dot product is
//   1. 32 chains: chain L (0..31) starts at +0 and takes fmaf(x[32b + L], w[r][32b + L], acc) for b = 0, 1, .., k / 32 - 1 in order;
//   2. the warp's xor butterfly over the chains (16, 8, 4, then 2, 1), lane 0's value: here as there the 8 threads of a group hold
//      chains 4j .. 4j + 3, add v + shfl_xor(v, 4 / 2 / 1) and then (v0 + v2) + (v1 + v3);
//   3. bf16r when round_out.
// k_hy4_xb computes exactly this: the same decoded BF16 weight (the same bit operations and the same escape cursor order as the
// decode kernel: F12 (segment, block, value), wv12 (stage, half, value) per lane of the row; BF16 the value as it is, widened by
// the same shift as gemv_wv), the same x value, fmaf in block
// order from +0, the same shuffles and additions, the same rounding. Nothing depends on the launch: no per-launch scale, maximum
// or norm; the tile table and the column counts only say which thread computes which output. Shapes it does not take (k % 512,
// rows % the tile's rows, ldx % 4, 16-byte alignment) are left to the current path (the entry points return 0, nothing queued).
//
// STBL_PF_XBATCH: 0 / unset / any other value: the current path; 1: the batched kernel; 2: check (the current path computes and
// its outputs are used; then the batched kernel computes the same products into a scratch buffer, compared bit for bit, the
// first differences said on stderr). STBL_PF_XBATCH_MASK (default 3): bit 1 the experts, bit 2 hy_res2_pf's wv12 matrices, bit 4
// the attention's resident products (HyResRecipe::pf_front; off unless the mask has it). Read once a process, at the first call
// (in the layer-wise prefill); on, one line on stderr; at exit one line of counts, the expert items' histogram, the products left
// to the decode kernels by the shape bound, and with bit 4 a line of the attention's.
// Hy4-flash's recipe default (stbl_pf_hy4_defaults, from hy_config at LoadStep::kConfig, before any prefill): STBL_PF_XBATCH 1 and
// STBL_PF_XBATCH_MASK 7, each only when not set (or empty), with one line on stderr each; a value set is used as is.
// Shape bound: a resident or attention product of at most kXbGroup (8) columns goes to the decode kernels (=1 and =2 alike: =2
// compares what =1 gives the batched kernel). The decode path reads the weights once for those columns too, so the batched
// kernel saves no read and only adds its full column tile's work (an expert item below kXbMin pairs stays there the same way).
#include "ops/common.cuh"
#include "models/hy_v4_flash/kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int kXbK = 128;                     // values of k per stage (4 blocks of 32)
constexpr int kXbMats = 64, kXbTiles = 480;   // a launch's matrices and column tiles (the table: 3,392 bytes of parameters)
constexpr int kXbMin = 16;                    // an expert item of fewer pairs stays with the decode kernel (8 columns a launch)
constexpr int kXbGroup = 8;                   // kMaxPos (core/engine_types.h): the decode path's columns a product

struct XbTab {
    const uint8_t *w[kXbMats];
    int q0[kXbTiles];
    uint8_t mi[kXbTiles], n[kXbTiles];
};

__device__ __forceinline__ uint32_t xb_u4(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ void xb_cp16(void *s, const void *g) {  // 16 bytes global -> shared, asynchronously
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned)__cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void xb_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void xb_cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::); }

// One block: RB = 8 TR rows x CB = 4 TC columns of one matrix (a column tile of the table). 256 threads = 32 groups of 8; group gi
// takes rows tr * 8 + gi / 4 (tr < TR) and columns tc * 4 + gi % 4 (tc < TC), its thread j the chains 4j .. 4j + 3 of each. Per
// stage of 128 values the rows' weights decoded into shared memory as BF16 ([row][block][32]) and the columns' inputs copied as
// they are ([column][128]), two buffers: the next stage's global reads go out before this stage's products.
// DEC 0: F12 blocks (core/f12_format.h; tab.w[] each block, its row records after the rows; esc the escape list);
// DEC 1: wv12 (core/wv12_format.h; tab.w[0] the dense part, wrec the records, esc the matrix's escapes);
// DEC 2: BF16 rows (tab.w[0] [rows][k]; copied into shared memory as they are, with the inputs).
template <int DEC, int TR, int TC>
__global__ void __launch_bounds__(256, 1) k_hy4_xb(const __grid_constant__ XbTab tab, const uint8_t *wrec, const uint16_t *esc,
                                                   const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int ro) {
    constexpr int RB = 8 * TR, CB = 4 * TC, NX = CB / 8, WSB = RB * kXbK * 2, XSB = CB * kXbK * 4;
    constexpr int NOWN = DEC == 0 ? RB * 8 : DEC == 1 ? RB * 16 : 0, RPT = DEC == 0 ? 1 : (RB + 15) / 16;  // decode owners, rows a thread
    extern __shared__ __align__(16) uint8_t xb_sm[];
    const int tid = threadIdx.x, j = tid & 7, gi = tid >> 3, rg = gi >> 2, cg = gi & 3;
    const int tile = blockIdx.y, r0 = blockIdx.x * RB;
    const int nc = tab.n[tile], q0 = tab.q0[tile];
    const uint8_t *W = tab.w[tab.mi[tile]];
    const int ns = k / kXbK;
    const float *xs[NX];
    // the decode owners: DEC 0 thread t < RB * 8 takes (row t / 8, thread j of the decode kernel); DEC 1 thread t takes 8-value
    // pieces u = t % 16 of rows t / 16 + 16 s (s < RPT), lane 16 (stage % 2) + u, half stage / 2 of a 512-value wv12 stage
    const bool own = tid < NOWN;
    const size_t rowb = (size_t)k / 2 * 3;
    uint32_t base[RPT], cur[RPT][2];
    const uint8_t *rp[RPT];
#pragma unroll
    for (int s = 0; s < RPT; s++) {
        base[s] = 0, cur[s][0] = cur[s][1] = 0, rp[s] = nullptr;
        if (!own) continue;
        if constexpr (DEC == 0) {
            const int r = r0 + tid / 8;
            rp[s] = W + (size_t)r * rowb;
            const uint4 rec = *((const uint4 *)(W + (size_t)rows * rowb) + r);  // x start, y base | cnt 0..2 << 8.., z cnt 3..6
            base[s] = rec.y & 0xffu;
            uint32_t c = rec.x;
            for (int t = 0; t < j; t++) c += t < 3 ? (rec.y >> (8 * (t + 1))) & 0xffu : (rec.z >> (8 * (t - 3))) & 0xffu;
            cur[s][0] = c;
        } else {
            const int dr = tid / 16 + 16 * s, u = tid % 16;
            if (dr >= RB) continue;
            const int r = r0 + dr;
            rp[s] = W + (size_t)r * (k / 512) * 768;
            const uint8_t *R = wrec + (size_t)r * 48;  // Wv12Rec: start, base, pad[11], cnt[32]
            base[s] = R[4];
            for (int h = 0; h < 2; h++) {
                uint32_t c = *(const uint32_t *)R;
                for (int l = 0; l < 16 * h + u; l++) c += R[16 + l];
                cur[s][h] = c;
            }
        }
    }
    uint4 raw0 = {};  // the next stage's raw words (DEC 0: 16 raw bytes, 8 index bytes; DEC 1: per row 8 raw bytes, 4 index bytes)
    uint2 nib0 = {};
    uint2 raw1[RPT];
    uint32_t nib1[RPT];
    auto fetch = [&](int st) {
        const int seg = st / 4, qq = st % 4;
        if (!own) return;
        if constexpr (DEC == 0) {
            const uint4 *q = (const uint4 *)(rp[0] + (size_t)seg * 768);
            raw0 = __ldcs(q + qq * 8 + j);
            nib0 = __ldcs((const uint2 *)(q + 32 + (qq / 2) * 8 + j) + (qq & 1));
        } else {
            const int u = tid % 16, l = 16 * (qq & 1) + u, i = qq >> 1;
#pragma unroll
            for (int s = 0; s < RPT; s++) {
                if (!rp[s]) continue;
                const uint8_t *p = rp[s] + (size_t)seg * 768;
                raw1[s] = __ldcs((const uint2 *)(p + l * 16 + i * 8));
                nib1[s] = __ldcs((const uint32_t *)(p + 512 + l * 8 + i * 4));
            }
        }
    };
    auto decode = [&](int st, uint8_t *ws) {  // the fetched words of stage st as BF16 into ws ([row][block][32] values)
        if (!own) return;
        const int qq = st % 4;
        if constexpr (DEC == 0) {
            uint16_t *row = (uint16_t *)ws + (size_t)(tid / 8) * kXbK;
#pragma unroll
            for (int b = 0; b < 4; b++) {  // block 4 qq + b of the segment: raw word b, index half-word b of nib0
                const uint32_t rw = xb_u4(raw0, b), nv = (b < 2 ? nib0.x : nib0.y) >> (16 * (b & 1));
                uint32_t v[4];
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const uint32_t r8 = (rw >> (8 * m)) & 0xffu, id = (nv >> (4 * m)) & 15u;
                    v[m] = ((r8 & 0x80u) << 8) | ((base[0] + id) << 7) | (r8 & 0x7fu);
                    if (id == 15u) v[m] = esc[cur[0][0]++];
                }
                *(uint2 *)(row + b * 32 + 4 * j) = make_uint2(v[0] | (v[1] << 16), v[2] | (v[3] << 16));
            }
        } else {
            const int u = tid % 16, h = qq & 1;
#pragma unroll
            for (int s = 0; s < RPT; s++) {
                if (!rp[s]) continue;
                uint32_t v[8];
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const uint32_t r8 = ((e < 4 ? raw1[s].x : raw1[s].y) >> (8 * (e & 3))) & 0xffu, id = (nib1[s] >> (4 * e)) & 15u;
                    v[e] = ((r8 & 0x80u) << 8) | ((base[s] + id) << 7) | (r8 & 0x7fu);
                    if (id == 15u) v[e] = esc[cur[s][h]++];
                }
                uint16_t *row = (uint16_t *)ws + (size_t)(tid / 16 + 16 * s) * kXbK;
                *(uint4 *)(row + (u / 4) * 32 + (u % 4) * 8) =
                    make_uint4(v[0] | (v[1] << 16), v[2] | (v[3] << 16), v[4] | (v[5] << 16), v[6] | (v[7] << 16));
            }
        }
    };
    auto stage_x = [&](int st, uint8_t *xsm) {
        if constexpr (DEC == 2) {  // BF16: the stage's RB rows x 128 values (256 bytes a row) into the buffer's weight part
#pragma unroll
            for (int i = 0; i < (RB * 16 + 255) / 256; i++) {
                const int u = tid + 256 * i;
                if (u < RB * 16) xb_cp16(xsm - WSB + (size_t)(u / 16) * kXbK * 2 + (u % 16) * 16, W + ((size_t)(r0 + u / 16) * k + (size_t)st * kXbK) * 2 + (u % 16) * 16);
            }
        }
#pragma unroll
        for (int i = 0; i < NX; i++)
            if (xs[i]) xb_cp16(xsm + (size_t)(tid + 256 * i) * 16, xs[i] + (size_t)st * kXbK);
        xb_cp_commit();
    };
    float acc[TR][TC][4] = {};
    fetch(0);  // weights only: before the kernel before it completes (STBL_PDL; launch() in ops/common.cuh)
    pdl_wait();
#pragma unroll
    for (int i = 0; i < NX; i++) {  // uint4 u = tid + 256 i of the stage's CB x 32: column u / 32, part u % 32
        const int u = tid + 256 * i, col = u / 32;
        xs[i] = col < nc ? x + (size_t)(xi ? xi[q0 + col] : q0 + col) * ldx + (u % 32) * 4 : nullptr;
    }
    stage_x(0, xb_sm + WSB);
    decode(0, xb_sm);
    xb_cp_wait();
    __syncthreads();
    for (int st = 0; st < ns; st++) {
        uint8_t *cb = xb_sm + (size_t)(st & 1) * (WSB + XSB), *nb = xb_sm + (size_t)((st + 1) & 1) * (WSB + XSB);
        if (st + 1 < ns) stage_x(st + 1, nb + WSB), fetch(st + 1);
        const uint16_t *ws = (const uint16_t *)cb;
        const float *xsm = (const float *)(cb + WSB);
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float wf[TR][4];
#pragma unroll
            for (int tr = 0; tr < TR; tr++) {
                const uint2 w2 = *(const uint2 *)(ws + (size_t)(tr * 8 + rg) * kXbK + b * 32 + 4 * j);
                wf[tr][0] = __uint_as_float(w2.x << 16), wf[tr][1] = __uint_as_float(w2.x & 0xffff0000u);
                wf[tr][2] = __uint_as_float(w2.y << 16), wf[tr][3] = __uint_as_float(w2.y & 0xffff0000u);
            }
#pragma unroll
            for (int tc = 0; tc < TC; tc++) {
                const float4 xv = *(const float4 *)(xsm + (size_t)(tc * 4 + cg) * kXbK + b * 32 + 4 * j);
#pragma unroll
                for (int tr = 0; tr < TR; tr++) {
                    acc[tr][tc][0] = fmaf(xv.x, wf[tr][0], acc[tr][tc][0]);
                    acc[tr][tc][1] = fmaf(xv.y, wf[tr][1], acc[tr][tc][1]);
                    acc[tr][tc][2] = fmaf(xv.z, wf[tr][2], acc[tr][tc][2]);
                    acc[tr][tc][3] = fmaf(xv.w, wf[tr][3], acc[tr][tc][3]);
                }
            }
        }
        if (st + 1 < ns) decode(st + 1, nb);
        xb_cp_wait();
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
            if (j == 0 && col < nc) y[(size_t)(q0 + col) * ldy + r0 + tr * 8 + rg] = ro ? bf16r(a) : a;
        }
}

// Bit-for-bit comparison of n floats: the count of differing words, the first 5 indexes.
__global__ void k_xb_cmp(const float *a, const float *b, size_t n, unsigned long long *cnt) {
    pdl_wait();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (__float_as_uint(a[i]) != __float_as_uint(b[i])) {
            const unsigned long long c = atomicAdd(cnt, 1ull);
            if (c < 5) cnt[1 + c] = i;
        }
}

// ---- host side ---------------------------------------------------------------------------------------------------------------
struct XbStat {
    long long eb = 0, items = 0, items_b = 0, pairs = 0, rcalls = 0, rcalls_b = 0, declined = 0, outs = 0, differ = 0, unchecked = 0;
    long long af = 0, af_dec = 0, ap = 0, ap_b = 0;  // bit 4: attention fronts (sub-chunks of a layer), declined, products, by the batched kernel
    long long r_nar = 0, a_nar = 0;  // resident / attention products of at most kXbGroup columns, left to the decode kernels (the shape bound)
};
XbStat g_xb;
long long g_xb_hist[129];  // expert items by pairs: bin (cnt - 1) / 16 for cnt 1..2048, bin 128 above (the real distribution for the kernel-level step)
std::mutex g_xb_mu;
int g_xb_mode = 0, g_xb_mask = 3, g_xb_wide = -1;  // g_xb_wide: the 16 x 64 tile can be launched (shared memory), -1 not asked yet

void xb_exit() {
    const XbStat &s = g_xb;
    fprintf(stderr, "stbl: STBL_PF_XBATCH=%d: mask %d, expert batches %lld, items %lld (batched kernel %lld), pairs %lld; resident products %lld "
            "(batched kernel %lld); declined %lld; check: outputs %lld, differ %lld, unchecked %lld\n", g_xb_mode, g_xb_mask, s.eb, s.items,
            s.items_b, s.pairs, s.rcalls, s.rcalls_b, s.declined, s.outs, s.differ, s.unchecked);
    fprintf(stderr, "stbl: STBL_PF_XBATCH: expert items by pairs (bins of 16 from 1, the last above 2048):");
    for (int i = 0; i < 129; i++) fprintf(stderr, " %lld", g_xb_hist[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "stbl: STBL_PF_XBATCH: products of at most %d columns left to the decode kernels: resident %lld, attention %lld\n", kXbGroup,
            s.r_nar, s.a_nar);
    if (g_xb_mask & 4)
        fprintf(stderr, "stbl: STBL_PF_XBATCH: attention fronts %lld (declined %lld), products %lld (batched kernel %lld)\n", s.af, s.af_dec, s.ap, s.ap_b);
}

int xb_mode() {
    static const int v = [] {
        const char *e = getenv("STBL_PF_XBATCH"), *k = getenv("STBL_PF_XBATCH_MASK");
        const int c = e && e[0] ? atoi(e) : 0;
        if (c != 1 && c != 2) return 0;
        g_xb_mode = c, g_xb_mask = k && k[0] ? atoi(k) & 7 : 3;
        std::string parts = std::string(g_xb_mask & 1 ? " experts" : "") + (g_xb_mask & 2 ? " resident wv12" : "") + (g_xb_mask & 4 ? " attention" : "");
        fprintf(stderr, "stbl: STBL_PF_XBATCH: on, %d (%s; mask %d:%s)\n", c, c == 1 ? "the batched kernel" : "check against the current path", g_xb_mask,
                parts.c_str());
        atexit(xb_exit);
        return c;
    }();
    return v;
}

template <int DEC, int TR, int TC>
constexpr int xb_smem() { return 2 * (8 * TR * kXbK * 2 + 4 * TC * kXbK * 4); }

bool xb_wide() {  // the 16 x 64 tile: its 72 KiB of shared memory within the device's opt-in limit (asked once)
    if (g_xb_wide < 0) {
        int dev = 0, optin = 0;
        g_xb_wide = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                    optin >= xb_smem<0, 2, 16>() && cudaFuncSetAttribute(k_hy4_xb<0, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, xb_smem<0, 2, 16>()) == cudaSuccess &&
                    cudaFuncSetAttribute(k_hy4_xb<1, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, xb_smem<1, 2, 16>()) == cudaSuccess &&
                    cudaFuncSetAttribute(k_hy4_xb<2, 2, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, xb_smem<2, 2, 16>()) == cudaSuccess;
        cudaGetLastError();
    }
    return g_xb_wide > 0;
}

// The batched products of nm matrices (w[e], columns q0[e] .. q0[e] + cnt[e] - 1; column q reads x + (xi ? xi[q] : q) * ldx, writes
// y + q * ldy; dec 0 F12 expert blocks, 1 wv12 (one matrix), 2 BF16 rows (one matrix)): tile 1 = 32 x 32, 2 = 16 x 64, 0 = 16 x 64
// when the device takes it, else 32 x 32. Checks everything before the first launch: 0 (nothing queued) for what it does not take.
int xb_gemm(int dec, int tile, int nm, const uint8_t *const *w, const int *q0, const int *cnt, const uint8_t *wrec, const uint16_t *esc,
            const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int ro, cudaStream_t st) {
    if (tile == 0) tile = xb_wide() ? 2 : 1;
    if (tile == 2 && !xb_wide()) return 0;
    const int RB = tile == 1 ? 32 : 16, CB = tile == 1 ? 32 : 64;
    if (tile < 1 || tile > 2 || nm < 1 || nm > kXbMats || rows < RB || rows % RB || k < 512 || k % 512 || ldx % 4 || ((uintptr_t)x & 15) ||
        dec < 0 || dec > 2 || (dec != 2 && !esc))
        return 0;
    if ((dec == 1 && (nm != 1 || !wrec)) || (dec == 2 && nm != 1)) return 0;
    for (int e = 0; e < nm; e++)
        if (!w[e] || ((uintptr_t)w[e] & 15) || cnt[e] < 0) return 0;
    XbTab t;
    memset(&t, 0, sizeof t);
    for (int e = 0; e < nm; e++) t.w[e] = w[e];
    int nt = 0;
    auto go = [&] {
        if (!nt) return;
        const dim3 grid(rows / RB, nt);
#define XBL(D, A, B) launch(k_hy4_xb<D, A, B>, grid, 256, xb_smem<D, A, B>(), st, t, wrec, esc, x, xi, ldx, y, ldy, rows, k, ro)
        if (dec == 0) {
            if (tile == 1) XBL(0, 4, 8);
            else XBL(0, 2, 16);
        } else if (dec == 1) {
            if (tile == 1) XBL(1, 4, 8);
            else XBL(1, 2, 16);
        } else {
            if (tile == 1) XBL(2, 4, 8);
            else XBL(2, 2, 16);
        }
#undef XBL
        nt = 0;
    };
    for (int e = 0; e < nm; e++)
        for (int a = 0; a < cnt[e]; a += CB) {
            t.mi[nt] = (uint8_t)e, t.q0[nt] = q0[e] + a, t.n[nt] = (uint8_t)std::min(CB, cnt[e] - a);
            if (++nt == kXbTiles) go();
        }
    go();
    return 1;
}

// The decode path's products of an expert batch's small items (hy_expert_batch's cols, prefill.cu: per item 8 columns a matrix
// entry from its first pair, kMxBatch entries a launch), for the items `take` says.
template <class Take>
bool xb_cur(const StblXbHy4 *a, uint64_t at, int rows, int k, const float *x, int ldx, bool gather, float *y, int ldy, int ro, Take take) {
    std::vector<const void *> w;
    std::vector<int> nc;
    std::vector<const float *> xx;
    std::vector<float *> yy;
    bool ok = true;
    auto flush = [&] {
        if (!w.empty()) ok = ok && stbl_gemv_f12_cols(w.data(), nc.data(), xx.data(), yy.data(), (int)w.size(), rows, k, a->esc, ro, a->gst);
        w.clear(), nc.clear(), xx.clear(), yy.clear();
    };
    for (int g = 0; g < a->ne; g++) {
        if (!take(g)) continue;
        for (int a0 = 0; a0 < a->cnt[g]; a0 += 8) {
            const int cn = std::min(8, a->cnt[g] - a0);
            w.push_back(a->slot[g] + at), nc.push_back(cn);
            for (int cc = 0; cc < 8; cc++) {
                const int q = a->q0[g] + a0 + std::min(cc, cn - 1);
                xx.push_back(x + (size_t)(gather ? a->xi_h[q] : q) * ldx), yy.push_back(y + (size_t)q * ldy);
            }
            if ((int)w.size() == kMxBatch) flush();
        }
    }
    flush();
    return ok;
}

// The batched products of an expert batch's items with min_cnt or more pairs: gate_up (into gu) or down (into dout).
int xb_expert(const StblXbHy4 *a, int mat, int min_cnt, int tile, float *gu, float *dout) {
    std::vector<const uint8_t *> w;
    std::vector<int> q0, cnt;
    for (int g = 0; g < a->ne; g++)
        if (a->cnt[g] >= min_cnt) w.push_back(a->slot[g] + (mat ? a->at1 : a->at0)), q0.push_back(a->q0[g]), cnt.push_back(a->cnt[g]);
    if (w.empty()) return 1;
    const int XW = a->xw, I = a->inter;
    return mat == 0 ? xb_gemm(0, tile, (int)w.size(), w.data(), q0.data(), cnt.data(), nullptr, a->esc, a->xq, a->xi, XW, gu, 2 * I, 2 * I, XW, 1, a->gst)
                    : xb_gemm(0, tile, (int)w.size(), w.data(), q0.data(), cnt.data(), nullptr, a->esc, a->mid, nullptr, I, dout, XW, XW, I, 1, a->gst);
}

bool xb_expert_covered(const StblXbHy4 *a, int tile) {  // xb_gemm's checks, before anything is queued
    const int t = tile ? tile : xb_wide() ? 2 : 1, RB = t == 1 ? 32 : 16;
    if (!a->esc || a->ne < 1 || a->ne > kXbMats || 2 * a->inter % RB || a->xw % RB || a->xw % 512 || a->inter % 512 || ((uintptr_t)a->xq & 15) ||
        ((uintptr_t)a->mid & 15))
        return false;
    for (int g = 0; g < a->ne; g++)
        if (((uintptr_t)(a->slot[g] + a->at0) & 15) || ((uintptr_t)(a->slot[g] + a->at1) & 15)) return false;
    return true;
}

float *g_xb_tmp = nullptr;
size_t g_xb_tmp_n = 0;
unsigned long long *g_xb_cnt = nullptr;

// Compares n floats of a and b (stream st, synchronously); the differences said with their place.
void xb_compare(const char *what, const float *a, const float *b, size_t n, int width, cudaStream_t st) {
    if (!g_xb_cnt && cudaMalloc(&g_xb_cnt, 6 * sizeof(unsigned long long)) != cudaSuccess) g_xb_cnt = nullptr;
    unsigned long long h[6] = {};
    if (!g_xb_cnt || cudaMemsetAsync(g_xb_cnt, 0, sizeof h, st) != cudaSuccess) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)n;
        return;
    }
    launch(k_xb_cmp, 256, 256, 0, st, a, b, n, g_xb_cnt);
    if (cudaMemcpyAsync(h, g_xb_cnt, sizeof h, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)n;
        return;
    }
    std::lock_guard<std::mutex> lk(g_xb_mu);
    g_xb.outs += (long long)n, g_xb.differ += (long long)h[0];
    for (unsigned long long i = 0; i < h[0] && i < 5; i++)
        fprintf(stderr, "stbl: STBL_PF_XBATCH=2: differ: %s column %llu row %llu\n", what, h[1 + i] / (unsigned long long)width, h[1 + i] % (unsigned long long)width);
}

float *xb_scratch(size_t n) {  // check mode's scratch buffer (its own allocation, kept to the process's end)
    if (n > g_xb_tmp_n) {
        if (g_xb_tmp) cudaFree(g_xb_tmp);
        g_xb_tmp = nullptr, g_xb_tmp_n = 0;
        if (cudaMalloc(&g_xb_tmp, n * 4) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        g_xb_tmp_n = n;
    }
    return g_xb_tmp;
}

// The decode path's products of n columns, kXbGroup a launch: dec 1 hy_gemv's stbl_gemv_wv_f12, dec 2 gemv_n's stbl_gemv_bf16_n (their
// outputs' row stride is rows: false for another ldy).
bool xb_dense_cur(int dec, float *y, const void *w, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k, int n,
                  int round_out, cudaStream_t st) {
    if (ldy != rows) return false;
    for (int g = 0; g < n; g += kXbGroup) {
        const int cn = std::min(kXbGroup, n - g);
        if (dec == 1) {
            if (!stbl_gemv_wv_f12(y + (size_t)g * ldy, w, rec, esc, x + (size_t)g * ldx, (size_t)ldx, rows, k, round_out, cn, st)) return false;
        } else {
            stbl_gemv_bf16_n(y + (size_t)g * ldy, w, x + (size_t)g * ldx, (size_t)ldx, rows, k, round_out, 0, cn, st);
        }
    }
    return true;
}

}  // namespace

extern "C" {

int stbl_pf_xbatch_hy4x(const StblXbHy4 *a) {
    const int mode = xb_mode();
    if (!mode || !(g_xb_mask & 1)) return 0;
    if (!xb_expert_covered(a, 0)) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.declined++;
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.eb++, g_xb.items += a->ne, g_xb.pairs += a->q;
        for (int g = 0; g < a->ne; g++) {
            g_xb.items_b += a->cnt[g] >= (mode == 2 ? 1 : kXbMin);
            if (a->cnt[g] >= 1) g_xb_hist[std::min(128, (a->cnt[g] - 1) / 16)]++;
        }
    }
    if (mode == 2) return 2;
    const int XW = a->xw, I = a->inter, GI = 2 * I;
    auto small = [&](int g) { return a->cnt[g] < kXbMin; };
    // as hy_expert_batch: gate_up (the products on gst), SwiGLU, down, the scatter (on st)
    if (!xb_cur(a, a->at0, GI, XW, a->xq, XW, true, a->gu, GI, 1, small) || !xb_expert(a, 0, kXbMin, 0, a->gu, a->dout))
        throw std::runtime_error("STBL_PF_XBATCH: an expert product not covered");
    stbl_swiglu2_bf16(a->mid, a->gu, a->q, I, a->limit, a->st);
    if (!xb_cur(a, a->at1, XW, I, a->mid, I, false, a->dout, XW, 1, small) || !xb_expert(a, 1, kXbMin, 0, a->gu, a->dout))
        throw std::runtime_error("STBL_PF_XBATCH: an expert product not covered");
    stbl_hy_scatter_bf16(a->eo, a->dout, a->yi, a->q, XW, a->st);
    return 1;
}

// =2, after the current path: every item's gate_up and down (the latter on the current path's SwiGLU output) by the batched
// kernel into a scratch buffer, compared with the current path's.
void stbl_pf_xbatch_hy4x_check(const StblXbHy4 *a) {
    const int XW = a->xw, GI = 2 * a->inter;
    float *t = xb_scratch((size_t)a->q * GI);
    if (!t || !xb_expert(a, 0, 1, 0, t, nullptr)) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)a->q * (GI + XW);
        return;
    }
    xb_compare("expert gate_up", t, a->gu, (size_t)a->q * GI, GI, a->gst);
    if (!xb_expert(a, 1, 1, 0, nullptr, t)) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)a->q * XW;
        return;
    }
    xb_compare("expert down", t, a->dout, (size_t)a->q * XW, XW, a->gst);
}

int stbl_pf_xbatch_wv12(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k,
                        int n, int round_out, cudaStream_t st) {
    const int mode = xb_mode();
    if (!mode || !(g_xb_mask & 2)) return 0;
    const int t = xb_wide() ? 2 : 1, RB = t == 1 ? 32 : 16;
    const bool ok = n >= 1 && rows % RB == 0 && k % 512 == 0 && ldx % 4 == 0 && !((uintptr_t)x & 15) && !((uintptr_t)dense & 15) && rec && esc;
    std::lock_guard<std::mutex> lk(g_xb_mu);
    g_xb.rcalls++;
    if (!ok) {
        g_xb.declined++;
        return 0;
    }
    if (n <= kXbGroup) {  // the shape bound (file head): the decode path's one launch
        g_xb.r_nar++;
        return 0;
    }
    g_xb.rcalls_b++;
    if (mode == 2) return 2;
    const uint8_t *w = (const uint8_t *)dense;
    const int q0 = 0;
    return xb_gemm(1, t, 1, &w, &q0, &n, (const uint8_t *)rec, esc, x, nullptr, ldx, y, ldy, rows, k, round_out, st);
}

void stbl_pf_xbatch_wv12_check(float *y, const void *dense, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows,
                               int k, int n, int round_out, cudaStream_t st) {
    float *t = xb_scratch((size_t)n * ldy);
    const uint8_t *w = (const uint8_t *)dense;
    const int q0 = 0;
    if (!t || !xb_gemm(1, 0, 1, &w, &q0, &n, (const uint8_t *)rec, esc, x, nullptr, ldx, t, ldy, rows, k, round_out, st)) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)n * rows;
        return;
    }
    xb_compare("resident", t, y, (size_t)n * ldy, ldy, st);
}

// Bit 4: the mode when HyResRecipe::pf_front batches the attention's resident products (0: it does not), counted a front.
int stbl_pf_xbatch_attn(void) {
    const int mode = xb_mode();
    if (!mode || !(g_xb_mask & 4)) return 0;
    std::lock_guard<std::mutex> lk(g_xb_mu);
    g_xb.af++;
    return mode;
}
void stbl_pf_xbatch_attn_declined(void) {
    std::lock_guard<std::mutex> lk(g_xb_mu);
    g_xb.af_dec++;
}

// Bit 4: y[c] = W x[c] (c < n; column c reads x + c * ldx, writes y + c * ldy) for one of the attention's resident matrices, dec 1
// wv12 (w the dense part, rec, esc) or 2 BF16 rows (w): =1 the batched kernel (a shape it does not take: the decode path's
// products), =2 the decode path's products, then the batched kernel into a scratch buffer, compared. 1 done; 0 the decode path's
// product refused the shape (the caller throws, as hy_gemv does).
int stbl_pf_xbatch_dense(int dec, float *y, const void *w, const void *rec, const uint16_t *esc, const float *x, int ldx, int ldy, int rows, int k,
                         int n, int round_out, cudaStream_t st) {
    const int mode = xb_mode();
    const uint8_t *wb = (const uint8_t *)w;
    const int q0 = 0;
    if (ldy != rows) return 0;  // the engine's products: y [n][rows]
    {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.ap++;
        g_xb.a_nar += n <= kXbGroup;
    }
    if (n <= kXbGroup) return xb_dense_cur(dec, y, w, rec, esc, x, ldx, ldy, rows, k, n, round_out, st) ? 1 : 0;  // the shape bound (file head)
    if (mode == 1) {
        if (xb_gemm(dec, 0, 1, &wb, &q0, &n, (const uint8_t *)rec, esc, x, nullptr, ldx, y, ldy, rows, k, round_out, st)) {
            std::lock_guard<std::mutex> lk(g_xb_mu);
            g_xb.ap_b++;
            return 1;
        }
        return xb_dense_cur(dec, y, w, rec, esc, x, ldx, ldy, rows, k, n, round_out, st) ? 1 : 0;
    }
    if (!xb_dense_cur(dec, y, w, rec, esc, x, ldx, ldy, rows, k, n, round_out, st)) return 0;
    float *t = xb_scratch((size_t)n * ldy);
    if (!t || !xb_gemm(dec, 0, 1, &wb, &q0, &n, (const uint8_t *)rec, esc, x, nullptr, ldx, t, ldy, rows, k, round_out, st)) {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.unchecked += (long long)n * rows;
        return 1;
    }
    {
        std::lock_guard<std::mutex> lk(g_xb_mu);
        g_xb.ap_b++;
    }
    xb_compare(dec == 1 ? "attention wv12" : "attention bf16", t, y, (size_t)n * ldy, ldy, st);
    return 1;
}

// Measurement entries (the kernel-level step; not called by the engine): the batched kernel with a chosen tile (0 auto, 1 32 x 32,
// 2 16 x 64) on nm matrices, and the decode path's products of the same columns (F12: stbl_gemv_f12_cols 8 columns a matrix entry
// as hy_expert_batch; wv12: stbl_gemv_wv_f12 8 columns a launch as hy_res2_pf / hy_gemv; BF16: stbl_gemv_bf16_n 8 columns a launch
// as gemv_n). Return 0 when not covered.
int stbl_hy4xb_gemm(int dec, int tile, int nm, const void *const *w, const int *q0, const int *cnt, const void *rec, const uint16_t *esc,
                    const float *x, const int *xi, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st) {
    return xb_gemm(dec, tile, nm, (const uint8_t *const *)w, q0, cnt, (const uint8_t *)rec, esc, x, xi, ldx, y, ldy, rows, k, round_out, st);
}
int stbl_hy4xb_cur(int dec, int nm, const void *const *w, const int *q0, const int *cnt, const int *xi_h, const void *rec, const uint16_t *esc,
                   const float *x, int ldx, float *y, int ldy, int rows, int k, int round_out, cudaStream_t st) {
    if (dec == 1 || dec == 2) {
        for (int e = 0; e < nm; e++)
            if (!xb_dense_cur(dec, y + (size_t)q0[e] * ldy, w[e], rec, esc, x + (size_t)q0[e] * ldx, ldx, ldy, rows, k, cnt[e], round_out, st)) return 0;
        return 1;
    }
    StblXbHy4 a = {};
    a.ne = nm, a.slot = (const uint8_t *const *)w, a.q0 = q0, a.cnt = cnt, a.xi_h = xi_h, a.esc = esc, a.gst = st;
    return xb_cur(&a, 0, rows, k, x, ldx, xi_h != nullptr, y, ldy, round_out, [](int) { return true; }) ? 1 : 0;
}

// Hy4-flash's recipe default (hy_config, models/hy_v4_flash/load.cu, LoadStep::kConfig): STBL_PF_XBATCH "1" and STBL_PF_XBATCH_MASK
// "7", each only when not set or empty, as the environment's value, with one line each; a value set is used as is (no line).
// Setting the environment is enough: xb_mode reads it at its first call, in the layer-wise prefill, after the load.
void stbl_pf_hy4_defaults(void) {
    static const char *const kv[2][2] = {{"STBL_PF_XBATCH", "1"}, {"STBL_PF_XBATCH_MASK", "7"}};
    for (const auto &p : kv) {
        const char *e = getenv(p[0]);
        if (e && e[0]) continue;
        setenv(p[0], p[1], 1);
        fprintf(stderr, "stbl: %s: %s (Hy4-flash's recipe default, not set; a value set is used as is)\n", p[0], p[1]);
    }
}

}  // extern "C"
