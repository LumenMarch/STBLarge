// stbl/p7c.cu: STBL_GDEC_P7's expert kernel (on by default with an x64 directory, STBL_GDEC_AUTO; notes scripts/glm/gdec-1127/设计-7位缓存-修订-2026-11-28.md): the decode
// expert GEMV on cache slots in the 7-bit form (core/p7c_core.h's matrix regions, core/p7_format.h format 1), and the state the
// load sets (the escape capacity of each matrix shape: where a region's companion scales lie). The kernel is glm-p7-kb 7741b97's
// k_fp8b_p7_cols<1, 0> (stbl/ops/gemv_fp8_b128_p7.cu; notes scripts/glm/p7/glm-p7-kb-*.patch) as is but its name: the staging step
// rebuilds the FP8 bytes k_fp8b_mmad_cols<1> (stbl/ops/gemv_fp8_b128.cu) stages, from the nibbles, the indices, the row's base and
// the escapes; everything after it is that kernel's, so the outputs are its bit for bit (p7-kbench: 9344 comparisons, 0 differ).
// A compile unit of its own, linked last (stbl/Makefile GDEC_LAST); the engine reaches it through the C functions below.

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include "core/p7c_api.h"
#include "core/p7c_core.h"
#include "ops/common.cuh"

namespace {

constexpr int kB = 128, kBlk = 112, kNib = 64, kDecWarps = 8;

__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return *(const uint32_t *)p; }

struct P7Mat {
    const uint8_t *codes, *base;
    const uint32_t *rowoff;
    const uint16_t *cur;
    const uint8_t *exc;
    const float *ws;
};
struct P7Cols {
    P7Mat m[16];
    const uint8_t *x[16][8];
    float *y[16][8];
    int nc[16];
};

// index i (0..31) of a chunk's 96-bit word w[3]
__device__ __forceinline__ uint32_t idx3(const uint32_t (&w)[3], int i) {
    const int p = 3 * i;
    uint32_t v = w[p >> 5] >> (p & 31);
    if ((p & 31) > 29) v |= w[(p >> 5) + 1] << (32 - (p & 31));
    return v & 7;
}

// The lane's 32 bytes (row g8 = lane / 4 of the block's 8, chunk c = lane % 4) of block kb, rebuilt into out[8] (as the
// original's two 16-byte loads give them). iw: the chunk's index words; e0: the row's escapes before block kb (all lanes of the row).
__device__ __forceinline__ void p7_lane(uint32_t (&out)[8], const uint4 nb, const uint32_t (&iw)[3], uint32_t bse, uint32_t e0,
                                        const uint8_t *exc, int lane) {
    uint32_t mask = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) mask |= (idx3(iw, i) == 7u ? 1u : 0u) << i;
    const uint32_t cnt = __popc(mask);
    uint32_t incl = cnt;
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {  // inclusive prefix over the row's 4 lanes (lanes 4 r .. 4 r + 3)
        const uint32_t v = __shfl_up_sync(0xffffffffu, incl, o, 4);
        if ((lane & 3) >= o) incl += v;
    }
    uint32_t e = e0 + incl - cnt;
    const uint32_t nw[4] = {nb.x, nb.y, nb.z, nb.w};
#pragma unroll
    for (int q = 0; q < 8; q++) {
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const int i = q * 4 + b;
            const uint32_t n = (nw[i >> 3] >> (4 * (i & 7))) & 15u, idx = idx3(iw, i);
            uint32_t byte = (n >> 3) << 7 | ((bse + idx) & 15u) << 3 | (n & 7u);
            if (idx == 7u) byte = exc[e++];
            word |= byte << (8 * b);
        }
        out[q] = word;
    }
}

template <int FMT, int SCL>
__device__ __forceinline__ void p7_dec(const P7Mat M, const uint8_t *const *xp, int ncol, float *const *yp, int rows, int k, int round_out) {
    extern __shared__ float T[];  // [nblk][8 columns][8 rows], then (format 1) idx [8][nblk][12] and the cursors [8][nblk], then (SCL) [nblk]
    __shared__ __align__(16) uint32_t wst[kDecWarps][8][36];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nblk = k / kB;
    const int n0 = blockIdx.x * 8;
    const uint8_t *xa = g < ncol ? xp[g] : nullptr;
    const size_t rowb = (size_t)nblk * kBlk;
    const int myrow = n0 + (lane >> 2), ch = lane & 3;
    const uint8_t *crow = M.codes + (size_t)myrow * rowb;
    const uint32_t bse = M.base[myrow], roff = M.rowoff[myrow];
    uint32_t *idxs = (uint32_t *)(T + (size_t)nblk * 64), *curs = idxs + (size_t)8 * nblk * 12;
    float *wss = (float *)(FMT == 1 ? curs + (size_t)8 * nblk : idxs);  // SCL: the block's row of scales
    if (SCL)
        for (int i = threadIdx.x; i < nblk; i += blockDim.x) wss[i] = M.ws[(size_t)(n0 / kB) * nblk + i];
    if (FMT == 1) {
        for (int i = threadIdx.x; i < 8 * nblk * 12; i += blockDim.x) {
            const int r = i / (nblk * 12), rem = i % (nblk * 12), kb = rem / 12, q = rem % 12;
            idxs[i] = ld32(M.codes + (size_t)(n0 + r) * rowb + (size_t)kb * kBlk + kNib + 4 * q);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 8 * nblk; i += blockDim.x) {
            uint32_t c = 0;
            for (int cc = 0; cc < 4; cc++) {
                const uint32_t w3[3] = {idxs[i * 12 + 3 * cc], idxs[i * 12 + 3 * cc + 1], idxs[i * 12 + 3 * cc + 2]};
#pragma unroll
                for (int j = 0; j < 32; j++) c += idx3(w3, j) == 7u;
            }
            curs[i] = c;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            uint32_t s = 0;
            for (int kb = 0; kb < nblk; kb++) {
                const uint32_t c = curs[threadIdx.x * nblk + kb];
                curs[threadIdx.x * nblk + kb] = s, s += c;
            }
        }
        __syncthreads();
    }
    for (int kb = warp; kb < nblk; kb += kDecWarps) {
        uint32_t b0[4], b1[4];
        {
            const uint8_t *blk = crow + (size_t)kb * kBlk;
            const uint4 nb = __ldcs((const uint4 *)(blk + 16 * ch));
            uint32_t iw[3];
            uint32_t e0;
            if (FMT == 1) {
                const uint32_t *s = idxs + ((size_t)(lane >> 2) * nblk + kb) * 12 + 3 * ch;
                iw[0] = s[0], iw[1] = s[1], iw[2] = s[2];
                e0 = roff + curs[(lane >> 2) * nblk + kb];
            } else {
                const uint32_t *s = (const uint32_t *)(blk + kNib + 12 * ch);
                iw[0] = __ldcs(s), iw[1] = __ldcs(s + 1), iw[2] = __ldcs(s + 2);
                e0 = roff + M.cur[(size_t)myrow * nblk + kb];
            }
            uint32_t v[8];
            p7_lane(v, nb, iw, bse, e0, M.exc, lane);
            uint4 *dst = (uint4 *)&wst[warp][lane >> 2][(lane & 3) * 8];
            dst[0] = make_uint4(v[0], v[1], v[2], v[3]), dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
            __syncwarp();
#pragma unroll
            for (int kk = 0; kk < 4; kk++) b0[kk] = wst[warp][g][kk * 8 + t], b1[kk] = wst[warp][g][kk * 8 + 4 + t];
            __syncwarp();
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
    const float *wsr = SCL ? wss : M.ws + (size_t)((n0 + r) / kB) * nblk;
    float acc = 0.f;
    for (int kb = 0; kb < nblk; kb++) acc = __fmaf_rn(T[((size_t)kb * 8 + c) * 8 + r], wsr[kb], acc);
    float *dst = yp[c] + n0 + r;
    *dst = round_out ? bf16r(acc) : acc;
}

template <int FMT, int SCL>
__global__ void __launch_bounds__(kDecWarps * 32) k_fp8b_p7c_cols(P7Cols a, int rows, int k, int round_out) {
    const int j = blockIdx.y;
    pdl_prefetch(a.m[j].codes + (size_t)(blockIdx.x * 8 + (threadIdx.x & 7)) * (k / kB) * kBlk);
    pdl_wait();
    p7_dec<FMT, SCL>(a.m[j], a.x[j], a.nc[j], a.y[j], rows, k, round_out);
}

}  // namespace

namespace {
struct Shape {
    int rows = 0, k = 0;
    uint64_t ecap = 0, cs = 0;
};
Shape g_shape[8];
int g_nshape = 0;
int g_on = 0;    // the loads open on 7-bit slots (stbl_p7c_set_on)
int g_layout10 = 0;
int g_ask = 0;   // the load's STBL_GDEC_P7 (stbl_p7c_decide): 0 not asked, 1 STBL_GDEC_P7 set, 2 STBL_GDEC_AUTO
int g_want = 0;  // the load takes the 7-bit slots (or fails)
int g_gdec = 0, g_xdec = 0;  // the load's STBL_GDEC and STBL_GDEC_XDEC (stbl_p7c_decide)
// STBL_GDEC_AUTO when it is not set: with an x64 directory, STBL_GDEC, STBL_GDEC_XDEC and STBL_GDEC_P7 are 1 unless set
constexpr int kAutoDefault = 1;
// the switch named k when it is set (its value in *v)
bool env(const char *k, int *v) {
    const char *s = getenv(k);
    if (!s || !s[0]) return false;
    *v = atoi(s);
    return true;
}
const Shape *shape_of(int rows, int k) {
    for (int i = 0; i < g_nshape; i++)
        if (g_shape[i].rows == rows && g_shape[i].k == k) return &g_shape[i];
    return nullptr;
}
}  // namespace

extern "C" {

// The load's: matrices rows x k hold at most ecap escapes and cs bytes of companion scales (a region: p7c::lay(rows, k, ecap, cs)).
// 0 when the table is full or the shape is there with other numbers.
int stbl_p7c_shape(int rows, int k, uint64_t ecap, uint64_t cs) {
    if (const Shape *s = shape_of(rows, k)) return s->ecap == ecap && s->cs == cs;
    if (g_nshape == 8) return 0;
    g_shape[g_nshape++] = {rows, k, ecap, cs};
    return 1;
}
// Keep these off the lengths that are a multiple of 8 when they end in ")\n" or lower: ld puts the library's "" (protected functions take
// its address) on the NUL of the 8-aligned string of 8k characters that sorts lowest read backwards, and the bytes after it are compared.
const char *stbl_p7c_str(int i) {
    static const char *const s[kP7Strs] = {
        "STBL_GDEC_P7",
        "stbl: STBL_GDEC_P7: off (needs STBL_GDEC_P7=1 with STBL_GDEC=1)",  // its "\n" is kP7Nl (see above)
        "STBL_GDEC_P7 needs an x64 directory (STBL_ENT=DIR with entx.manifest)",
        "STBL_NURSERY",
        "STBL_DIRECT_SLOT",
        "STBL_URING",
        "STBL_GDEC_P7 with STBL_NURSERY, STBL_DIRECT_SLOT or STBL_URING=0 is not supported",
        "STBL_GDEC_P7: %d segments, %u streams a sub-block: not supported",
        "STBL_GDEC_P7: no expert group in the cache",
        "STBL_GDEC_P7: segment %d is not one FP8 matrix of whole rows a piece with resident companion scales",
        "STBL_GDEC_P7: cannot count the escapes through %s piece %llu",
        "STBL_GDEC_P7: more than 64 pieces stored as is",
        "STBL_GDEC_P7_THREADS",
        "STBL_GDEC_P7: the scan failed at %s offset %llu",
        "opening the files",
        "STBL_GDEC_P7: segment %d's shape conflicts with another's",
        "STBL_GDEC_P7: %s has no 7-bit form of its experts' arithmetic (stbl_model::p7_xop, from the recipe's load)",
        "stbl: STBL_GDEC_P7: on: a slot %llu bytes (FP8 %llu: %.4f, slots x%.4f); %d matrices scanned in %.2f s, %d pieces stored as is, %.4f escapes a value on average",
        "; segment %d %u x %u at most %llu escapes",
        "\n",
        "stbl: STBL_GDEC_P7: landed gpu %llu transcoded %llu failed %llu as-is %llu of %d (slot %llu bytes, FP8 %llu; scan %.2f s)\n",
        "STBL_GDEC_P7: an expert matrix shape the load did not set",
        "stbl: STBL_GDEC_P7: off (the experts' directory is not an x64 one)",
        "stbl: STBL_GDEC_AUTO: an x64 directory: STBL_GDEC %d, STBL_GDEC_XDEC %d, STBL_GDEC_P7 %s (the ones set as they are)",
        "stbl: STBL_GDEC_P7: off (STBL_GDEC_AUTO: no 7-bit form of the recipe's experts' arithmetic)",
        "stbl: STBL_GDEC_P7: the GPU decode at %d threads a block (%d registers a thread)",
    };
    return i >= 0 && i < kP7Strs ? s[i] : "";
}
// A load on 7-bit slots opens (1) / closes (0). While none is open, a new one's shapes start from an empty table (stbl_p7c_begin).
void stbl_p7c_set_on(int on) { g_on += on ? 1 : g_on > 0 ? -1 : 0; }
void stbl_p7c_begin() {
    if (!g_on) g_nshape = 0;
}
void stbl_p7c_lay(uint64_t rows, uint64_t k, uint64_t ecap, uint64_t cs, uint64_t *out5) {
    const p7c::Lay L = p7c::lay(rows, k, ecap, cs);
    out5[0] = L.base, out5[1] = L.rowoff, out5[2] = L.exc, out5[3] = L.cs, out5[4] = L.end;
}
// The load's STBL_GDEC, STBL_GDEC_XDEC and STBL_GDEC_P7, before the recipe's weights (its 7-bit arithmetic and the draft head's follow
// stbl_p7c_want); x64: the load's experts' directory is an x64 one (core/gdec_store.cu gdec_xdir). STBL_GDEC_AUTO (default
// kAutoDefault; 0 off) with an x64 directory: the ones not set are 1 (STBL_GDEC=0 / STBL_GDEC_P7=0 keep theirs off). Not an x64
// one: STBL_GDEC_P7 not wanted (the old path; a line says off when it is set).
void stbl_p7c_decide(int x64) {
    const char *layout = getenv("STBL_P7C_LAYOUT");
    g_layout10 = layout && !strcmp(layout, "10");
    int au = kAutoDefault, gd = 0, xd = 0, p7 = 0;
    env("STBL_GDEC_AUTO", &au);
    const int on = au && x64;
    if (!env("STBL_GDEC", &gd)) gd = on;
    if (!env("STBL_GDEC_XDEC", &xd)) xd = on;
    const bool set = env("STBL_GDEC_P7", &p7);
    g_gdec = gd, g_xdec = xd > 0;
    if (set) g_ask = p7 ? 1 : 0, g_want = x64 && p7 == 1 && gd == 1;
    else g_ask = on ? 2 : 0, g_want = on && gd == 1;
    if (on) {
        fprintf(stderr, stbl_p7c_str(kP7Auto), g_gdec, g_xdec, set ? (p7 ? "set" : "0") : g_want ? "1" : "off");
        fputs(stbl_p7c_str(kP7Nl), stderr);
    }
}
int stbl_p7c_layout10() { return g_layout10; }
int stbl_p7c_ask() { return g_ask; }
int stbl_p7c_gdec() { return g_gdec; }
int stbl_p7c_xdec() { return g_xdec; }
int stbl_p7c_want() { return g_want; }
int stbl_p7c_on() { return g_on; }

// stbl_gemv_fp8b_cols (dot 1) on matrices in the 7-bit form: w[j] a matrix's region (codes at 0, its arrays and companion scales
// where p7c::lay puts them for the load's capacity of the shape), nc[j] <= 8 columns x[j * 8 + c] -> y[j * 8 + c]. 0 when the
// shape is not one the load set, or k / rows not multiples of 128.
int stbl_gemv_fp8b_cols_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int round_out,
                            cudaStream_t st) {
    const Shape *s = shape_of(rows, k);
    if (!s || k % kB || rows % kB) return 0;
    const p7c::Lay L = p7c::lay((uint64_t)rows, (uint64_t)k, s->ecap, s->cs);
    const int nblk = k / kB;
    const size_t sm = (size_t)nblk * 64 * sizeof(float) + (size_t)8 * nblk * 13 * sizeof(uint32_t);
    for (int j0 = 0; j0 < n; j0 += 16) {
        P7Cols a = {};
        const int cnt = n - j0 < 16 ? n - j0 : 16;
        for (int j = 0; j < cnt; j++) {
            const uint8_t *mb = (const uint8_t *)w[j0 + j];
            a.m[j] = {mb, mb + L.base, (const uint32_t *)(mb + L.rowoff), nullptr, mb + L.exc, (const float *)(mb + L.cs)};
            a.nc[j] = nc[j0 + j];
            for (int c = 0; c < 8; c++) {
                const int cc = c < nc[j0 + j] ? c : 0;
                a.x[j][c] = (const uint8_t *)x[(j0 + j) * 8 + cc], a.y[j][c] = y[(j0 + j) * 8 + cc];
            }
        }
        launch(k_fp8b_p7c_cols<1, 0>, dim3(rows / 8, cnt), kDecWarps * 32, sm, st, a, rows, k, round_out);
    }
    return 1;
}

}  // extern "C"

// Round 9 test entry only. Each producer warp owns a row. In one pass its 32 lanes
// consume eight consecutive 112-byte blocks, in exception-stream order.
namespace {
__device__ __forceinline__ uint2 kc9_unpack8(uint32_t nib, uint32_t ix, uint32_t base8) {
    // Four 6-bit index pairs -> four byte lanes. The nibble word already has
    // four even/odd pairs in exactly this order. No carry between bytes.
    uint32_t pairs = (ix & 0xfffu) | ((ix << 4) & 0x0fff0000u);
    pairs = (pairs & 0x003f003fu) | ((pairs << 2) & 0x3f003f00u);
    const uint32_t even = ((nib & 0x08080808u) << 4) | (nib & 0x07070707u)
                          | (base8 + ((pairs & 0x07070707u) << 3));
    const uint32_t odd = (nib & 0x80808080u) | ((nib >> 4) & 0x07070707u)
                         | (base8 + (pairs & 0x38383838u));
    return make_uint2(__byte_perm(even, odd, 0x5140), __byte_perm(even, odd, 0x7362));
}

__device__ __forceinline__ void kc9_patch(uint32_t bits, uint8_t *dst, const uint8_t *exc, uint32_t &e) {
    while (bits) {
        const unsigned bit = __ffs(bits) - 1;
        // bit = (3 * value_index) mod 32; 11 is the inverse of 3 mod 32.
        dst[(11 * bit) & 31] = exc[e++];
        bits &= bits - 1;
    }
}

template <int NC, bool Stage, int Tiles>
__global__ void __launch_bounds__(Tiles * 256) k_kc9_p7c(const __grid_constant__ P7Cols a, int k, int round_out) {
    constexpr int Rows = Tiles * 8, Slab = 8, Pitch = 8 * 36 + 4;
    __shared__ __align__(16) uint32_t weights[Tiles][Slab][Pitch];
    __shared__ uint32_t row_exc[Rows][64];
    __shared__ uint32_t act[Stage ? NC * Slab * 33 : 1];  // 32 FP8 words + one scale per block
    extern __shared__ float partial[];
    const int j = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int tile = warp / 8, local = warp % 8, g = lane / 4, t = lane % 4;
    const int n0 = blockIdx.x * Rows, row = n0 + warp, nblk = k / kB;
    const P7Mat &m = a.m[j];
    const uint8_t *crow = m.codes + (size_t)row * nblk * kBlk;
    pdl_prefetch(crow);
    pdl_wait();
    const int nc = a.nc[j];
    if (!nc) return;

    const uint32_t base8 = m.base[row] * 0x08080808u;
    uint32_t cursor = m.rowoff[row];
    const uint32_t aligned = cursor & ~3u, end = m.rowoff[row + 1];
    const bool cached = end - aligned <= sizeof(row_exc[0]);
    const uint8_t *exc = m.exc;
    if (cached) {
        for (int i = lane; 4 * i < end - aligned; i += 32)
            row_exc[warp][i] = ld32(m.exc + aligned + 4 * i);  // format has 16 slack bytes
        __syncwarp();
        exc = (const uint8_t *)row_exc[warp];
        cursor -= aligned;
    }

    const uint8_t *xa = g < NC && g < nc ? a.x[j][g] : nullptr;
    for (int first = 0; first < nblk; first += Slab) {
        if constexpr (Stage) {
            if (warp < NC && warp < nc) {
                const uint8_t *src = a.x[j][warp];
                for (int b = 0; b < Slab && first + b < nblk; b++)
                    act[(warp * Slab + b) * 33 + lane] = ld32(src + (size_t)(first + b) * kB + lane * 4);
                if (lane < Slab && first + lane < nblk)
                    act[(warp * Slab + lane) * 33 + 32] = ld32(src + k + (first + lane) * 4);
            }
        }
        uint32_t lo = 0, mid = 0, hi = 0;
        uint4 nib = {};
        if (first + g < nblk) {
            const uint8_t *blk = crow + (size_t)(first + g) * kBlk;
            nib = __ldcs((const uint4 *)(blk + 16 * t));
            const uint32_t *idx = (const uint32_t *)(blk + kNib + 12 * t);
            lo = __ldcs(idx), mid = __ldcs(idx + 1), hi = __ldcs(idx + 2);
        }
        // The three word masks occupy DISJOINT bit positions modulo 32.
        // Include the two triplets crossing word boundaries (starts 30, 63).
        const uint32_t m0 = lo & (lo >> 1) & __funnelshift_r(lo, mid, 2) & 0x49249249u;
        const uint32_t m1 = mid & __funnelshift_r(mid, hi, 1) & __funnelshift_r(mid, hi, 2) & 0x92492492u;
        const uint32_t m2 = hi & (hi >> 1) & (hi >> 2) & 0x24924924u;
        const uint32_t count = __popc(m0 | m1 | m2);
        uint32_t incl = count;
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, incl, delta);
            if (lane >= delta) incl += v;
        }
        uint32_t e = cursor + incl - count;
        cursor += __shfl_sync(0xffffffffu, incl, 31);

        uint32_t *dst = weights[tile][g] + local * 36 + t * 8;
        const uint2 v0 = kc9_unpack8(nib.x, lo, base8);
        const uint2 v1 = kc9_unpack8(nib.y, __funnelshift_r(lo, mid, 24), base8);
        const uint2 v2 = kc9_unpack8(nib.z, __funnelshift_r(mid, hi, 16), base8);
        const uint2 v3 = kc9_unpack8(nib.w, hi >> 8, base8);
        ((uint4 *)dst)[0] = make_uint4(v0.x, v0.y, v1.x, v1.y);
        ((uint4 *)dst)[1] = make_uint4(v2.x, v2.y, v3.x, v3.y);
        kc9_patch(m0, (uint8_t *)dst, exc, e);
        kc9_patch(m1, (uint8_t *)dst, exc, e);
        kc9_patch(m2, (uint8_t *)dst, exc, e);
        __syncthreads();

        // The very same warps now own K blocks. Each lane reads its native MMA
        // fragment, including the B fragments supplied by lanes with no active A.
        const int kb = first + local;
        if (kb < nblk) {
            const uint32_t *b = weights[tile][local] + g * 36 + t;
            float d[4] = {};
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                const int w = kk * 8 + t;
                uint32_t a0 = 0, a2 = 0;
                if (xa) {
                    if constexpr (Stage) {
                        const uint32_t *x = act + (g * Slab + local) * 33;
                        a0 = x[w], a2 = x[w + 4];
                    } else {
                        const uint8_t *x = xa + (size_t)kb * kB + 4 * w;
                        a0 = ld32(x), a2 = ld32(x + 16);
                    }
                }
                mma_e4m3(d, a0, 0u, a2, 0u, b[kk * 8], b[kk * 8 + 4]);
            }
            if (xa) {
                float as;
                if constexpr (Stage) as = __uint_as_float(act[(g * Slab + local) * 33 + 32]);
                else as = ((const float *)(xa + k))[kb];
                float *p = partial + (kb * NC + g) * Rows + tile * 8 + 2 * t;
                p[0] = __fmul_rn(d[0], as);
                p[1] = __fmul_rn(d[1], as);
            }
        }
        __syncthreads();  // also publishes the last slab's partials
    }
    const int c = threadIdx.x / Rows, r = threadIdx.x % Rows;
    if (c >= NC || c >= nc) return;
    const float *ws = m.ws + (size_t)((n0 + r) / kB) * nblk;
    float acc = 0.f;
    for (int kb = 0; kb < nblk; kb++)
        acc = __fmaf_rn(partial[(kb * NC + c) * Rows + r], ws[kb], acc);
    a.y[j][c][n0 + r] = round_out ? bf16r(acc) : acc;
}

template <int NC, bool Stage>
void kc9_launch(const P7Cols &a, int cnt, int rows, int k, int round_out, cudaStream_t st) {
    constexpr int tiles = Stage && NC <= 4 ? 2 : 1;
    const size_t sm = (size_t)(k / kB) * NC * tiles * 8 * sizeof(float);
    launch(k_kc9_p7c<NC, Stage, tiles>, dim3(rows / (tiles * 8), cnt), tiles * 256, sm, st, a, k, round_out);
}
}  // namespace

extern "C" int stbl_kc9_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y,
                            int n, int rows, int k, int round_out, cudaStream_t st, int variant) {
    const Shape *s = shape_of(rows, k);
    if (!s || rows % kB || k % kB || variant < 0 || variant > 1) return 0;
    for (int j = 0; j < n; j++) if (nc[j] < 0 || nc[j] > 8) return 0;
    const p7c::Lay l = p7c::lay(rows, k, s->ecap, s->cs);
    for (int first = 0; first < n; first += 16) {
        P7Cols a = {};
        const int cnt = n - first < 16 ? n - first : 16;
        int width = 0;
        for (int j = 0; j < cnt; j++) {
            const uint8_t *mb = (const uint8_t *)w[first + j];
            a.m[j] = {mb, mb + l.base, (const uint32_t *)(mb + l.rowoff), nullptr, mb + l.exc, (const float *)(mb + l.cs)};
            a.nc[j] = nc[first + j];
            if (width < a.nc[j]) width = a.nc[j];
            for (int c = 0; c < a.nc[j]; c++) {
                a.x[j][c] = (const uint8_t *)x[(first + j) * 8 + c];
                a.y[j][c] = y[(first + j) * 8 + c];
            }
        }
        if (width <= 1) (variant ? kc9_launch<1, true> : kc9_launch<1, false>)(a, cnt, rows, k, round_out, st);
        else if (width == 2) (variant ? kc9_launch<2, true> : kc9_launch<2, false>)(a, cnt, rows, k, round_out, st);
        else if (width <= 4) (variant ? kc9_launch<4, true> : kc9_launch<4, false>)(a, cnt, rows, k, round_out, st);
        else (variant ? kc9_launch<8, true> : kc9_launch<8, false>)(a, cnt, rows, k, round_out, st);
    }
    return 1;
}

#include "core/kc10_layout.h"

namespace {
// Seven aligned carrier words reconstruct eight native B registers. fix's four
// bytes correspond to the four byte lanes, each with one toggle per B register.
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

template <bool Raw, int Blocks>
__global__ void __launch_bounds__(256) k_kc10_cols(const __grid_constant__ P7Cols a, int k, int ro) {
    extern __shared__ float part[];
    const int expert = blockIdx.y, n0 = blockIdx.x * 8, nblk = Blocks ? Blocks : k / 128;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const P7Mat &m = a.m[expert];
    const size_t first = (size_t)blockIdx.x * nblk;
    pdl_prefetch(m.codes + (first + (warp < nblk ? warp : 0)) * (Raw ? 1024 : 896));
    pdl_wait();
    const int nc = a.nc[expert];
    if (!nc) return;
    const uint8_t *x = g < nc ? a.x[expert][g] : nullptr;
    const uint32_t base = Raw ? 0 : m.base[n0 + g] * 0x01010101u;
    for (int kb = warp; kb < nblk; kb += 8) {
        uint32_t w[8];
        if constexpr (Raw) {
            const uint4 *p = (const uint4 *)m.codes + (first + kb) * 64 + lane;
            const uint4 lo = __ldcs(p), hi = __ldcs(p + 32);
            w[0]=lo.x; w[1]=lo.y; w[2]=lo.z; w[3]=lo.w;
            w[4]=hi.x; w[5]=hi.y; w[6]=hi.z; w[7]=hi.w;
        } else kc10_words(w, m, first + kb, lane, base);
        float d[4] = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const size_t off = size_t(kb)*128 + kk*32 + 4*t;
            mma_e4m3(d, x ? ld32(x+off) : 0u, 0u, x ? ld32(x+off+16) : 0u, 0u, w[2*kk], w[2*kk+1]);
        }
        if (x) {
            const float as = ((const float *)(x + k))[kb];
            float *dst = part + (kb * 8 + g) * 8 + 2*t;
            dst[0] = __fmul_rn(d[0], as);
            dst[1] = __fmul_rn(d[1], as);
        }
    }
    __syncthreads();
    const int c = threadIdx.x / 8, r = threadIdx.x % 8;
    if (c >= nc) return;
    const float *ws = m.ws + size_t(n0 / 128) * nblk;
    float acc = 0.f;
    for (int kb = 0; kb < nblk; ++kb)
        acc = __fmaf_rn(part[(kb*8+c)*8+r], ws[kb], acc);
    a.y[expert][c][n0+r] = ro ? bf16r(acc) : acc;
}

template <bool Raw>
void kc10_launch(const P7Cols &a, int count, int rows, int k, int ro, cudaStream_t st) {
    auto fn = k == 4096 ? k_kc10_cols<Raw,32> : k == 2048 ? k_kc10_cols<Raw,16> : k_kc10_cols<Raw,0>;
    launch(fn, dim3(rows / 8, count), 256, size_t(k / 128)*64*sizeof(float), st, a, k, ro);
}
}

template <bool raw>
static int kc10_dispatch(const void *const *w, const int *nc, const float *const *x, float *const *y,
                         int n, int rows, int k, int ro, cudaStream_t st) {
    if (rows <= 0 || k <= 0 || rows % 128 || k % 128) return 0;
    for (int i = 0; i < n; ++i) if (nc[i] < 0 || nc[i] > 8) return 0;
    const auto l = kc10::layout(rows, k, raw);
    for (int first = 0; first < n; first += 16) {
        P7Cols a{};
        const int count = n-first < 16 ? n-first : 16;
        for (int j = 0; j < count; ++j) {
            const int i = first+j;
            const auto mb = (const uint8_t *)w[i];
            a.m[j] = {mb+l.codes, mb+l.base, (const uint32_t *)(mb+l.directory), nullptr, mb+l.side, (const float *)mb};
            a.nc[j] = nc[i];
            for (int c = 0; c < nc[i]; ++c) {
                a.x[j][c] = (const uint8_t *)x[i*8+c]; a.y[j][c] = y[i*8+c];
            }
        }
        kc10_launch<raw>(a, count, rows, k, ro, st);
    }
    return 1;
}

// Round 10 test ABI: 2 = packed slot, 3 = native-order uncompressed control.
extern "C" int stbl_kc10_p7c(const void *const *w, const int *nc, const float *const *x, float *const *y,
                             int n, int rows, int k, int ro, cudaStream_t st, int variant) {
    if (variant == 2) return kc10_dispatch<false>(w,nc,x,y,n,rows,k,ro,st);
    if (variant == 3) return kc10_dispatch<true>(w,nc,x,y,n,rows,k,ro,st);
    return 0;
}

#include "core/kc11_meta.h"
extern "C" uint64_t stbl_kc11_index(const uint8_t *w, int rows, int k, uint8_t *dst) {
    if (rows <= 0 || k <= 0 || rows % 128 || k % 128 || uint64_t(rows)*k > UINT32_MAX) return 0;
    if (dst && w) kc11::index_matrix(w, rows, k, dst);
    return kc11::record_bytes(rows, k);
}

extern "C" int stbl_gemv_fp8b_cols_kc10(const void *const *w, const int *nc, const float *const *x, float *const *y,
                                         int n, int rows, int k, int ro, cudaStream_t st) {
    return kc10_dispatch<false>(w,nc,x,y,n,rows,k,ro,st);
}

namespace {
__device__ __forceinline__ void kc11_group(const uint8_t *src, uint8_t *slot, const uint8_t *meta, kc10::Layout l,
                                          int rows, int k, unsigned first, unsigned cap, unsigned group, unsigned *sizes) {
    unsigned warp = threadIdx.x/32, lane = threadIdx.x%32;
    unsigned tile = 8*group + warp;
    unsigned r = tile/(k/128)*8 + lane/4, c = tile%(k/128)*128 + 4*(lane%4);
    const unsigned b = meta[r], base = b*0x01010101u;
    const uint32_t *v = (const uint32_t *)(src + (uint64_t(r)*k - first) + c);
    uint32_t w[8], fix = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        unsigned x = v[4*q];
        w[q] = (x & 0x80808080u) | (((x | 0x80808080u)-base) & 0x3f3f3f3fu);
        fix |= (((x ^ (w[q]+base)) >> 6) & 0x01010101u) << q;
    }
    unsigned n = __popc(fix);
    unsigned a = __ballot_sync(~0u, n == 1 || n >= 3), d = __ballot_sync(~0u, n >= 2);
    if (!lane) sizes[warp] = __popc(a) + 2*__popc(d) + __popc(a&d);
    __syncthreads();
    const uint32_t *prefix = (const uint32_t *)(meta+rows);
    unsigned start = prefix[group];
    if (start > cap || prefix[group+1] > cap) asm volatile("trap;");
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < warp) start += sizes[i];
    if (warp == 7 && start + sizes[7] != prefix[group+1]) asm volatile("trap;");
    __syncthreads();
    if (!lane) {
        uint32_t *dir = (uint32_t *)(slot+l.directory)+3*tile;
        dir[0] = start; dir[1] = a; dir[2] = d;
    }
    if (tile%(k/128) == 0 && lane%4 == 0) slot[l.base+r] = b;
    if (!tile) for (unsigned i = l.base+rows+lane; i < l.codes; i+=32) slot[i] = 0;
    if (tile+1 == l.tiles && lane < 8) slot[l.side+prefix[group+1]+lane] = 0;
#pragma unroll
    for (int q = 0; q < 7; ++q) w[q] |= ((w[7] >> (q == 6 ? 7 : q)) & 0x01010101u) << 6;
    uint32_t *p = (uint32_t *)(slot+l.codes)+224*tile;
    ((uint4 *)p)[lane] = make_uint4(w[0],w[1],w[2],w[3]);
    ((uint2 *)(p+128))[lane] = make_uint2(w[4],w[5]);
    p[192+lane] = w[6];
    unsigned below = (1u<<lane)-1;
    uint8_t *out = slot+l.side+start+__popc(a&below)+2*__popc(d&below)+__popc(a&d&below);
    if (n >= 3) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = uint8_t(fix >> (8*j));
    } else if (n) {
        out[0] = __ffs(fix)-1;
        if (n == 2) out[1] = __ffs(fix & (fix-1))-1;
    }
}

__global__ void k_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, kc10::Layout l,
                            int rows, int k, unsigned first, unsigned bytes, unsigned cap) {
    __shared__ unsigned sizes[8];
    for (unsigned g = blockIdx.x; g < bytes/8192; g += gridDim.x)
        kc11_group(src,slot,meta,l,rows,k,first,cap,first/8192+g,sizes);
}

__global__ void k_kc11_back(P7Mat m, uint8_t *dst, int k, unsigned first, unsigned bytes) {
    unsigned local = blockIdx.x*8 + threadIdx.x/32, lane = threadIdx.x%32;
    if (local >= bytes/1024) return;
    unsigned tile = first/1024+local, r = tile/(k/128)*8+lane/4, c = tile%(k/128)*128+4*(lane%4);
    uint32_t w[8];
    kc10_words(w, m, tile, lane, m.base[r]*0x01010101u);
    for (int q = 0; q < 8; ++q) *(uint32_t *)(dst + (uint64_t(r)*k-first) + c+16*q) = w[q];
}
}

extern "C" int stbl_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, int rows, int k,
                              unsigned first, unsigned bytes, unsigned cap, int max_blocks, cudaStream_t st) {
    if (!src || !slot || !meta || rows<=0 || k<=0 || rows%128 || k%128 || !bytes ||
        first%(8ull*k) || bytes%(8ull*k) || first%8192 || bytes%8192 ||
        uint64_t(first)+bytes > uint64_t(rows)*k) return cudaErrorInvalidValue;
    (void)cudaGetLastError();  // the reader may have polled a pending event
    unsigned blocks = bytes/8192;
    if (max_blocks > 0 && unsigned(max_blocks) < blocks) blocks = max_blocks;
    k_kc11_pack<<<blocks,256,0,st>>>(src,slot,meta,kc10::layout(rows,k,false),rows,k,first,bytes,cap);
    return cudaGetLastError();
}

// Synchronous, used only by STBL_CACHE_CHECK after the landing event.
extern "C" int stbl_kc11_back(const uint8_t *slot, uint8_t *host, int rows, int k, unsigned first, unsigned bytes) {
    const auto l = kc10::layout(rows,k,false);
    P7Mat m{slot+l.codes,slot+l.base,(const uint32_t *)(slot+l.directory),nullptr,slot+l.side,(const float *)slot};
    uint8_t *tmp = nullptr;
    // A slot read may fetch the aligned word on the next piece boundary.
    cudaError_t e = cudaDeviceSynchronize();
    if (!e) e = cudaMalloc(&tmp, bytes);
    if (!e) {
        k_kc11_back<<<(bytes+8191)/8192,256>>>(m,tmp,k,first,bytes);
        e = cudaGetLastError();
        if (!e) e = cudaMemcpy(host,tmp,bytes,cudaMemcpyDeviceToHost);
        cudaFree(tmp);
    }
    return int(e);
}
