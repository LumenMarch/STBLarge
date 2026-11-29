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

struct Shape {
    int rows = 0, k = 0;
    uint64_t ecap = 0, cs = 0;
};
Shape g_shape[8];
int g_nshape = 0;
const Shape *shape_of(int rows, int k) {
    for (int i = 0; i < g_nshape; i++)
        if (g_shape[i].rows == rows && g_shape[i].k == k) return &g_shape[i];
    return nullptr;
}
}  // namespace

// khot registers the same three shapes in both libraries before launching either kernel.
extern "C" int kh9_shape(int rows, int k, uint64_t ecap, uint64_t cs) {
    if (auto *s = shape_of(rows,k)) return s->ecap == ecap && s->cs == cs;
    if (g_nshape == 8) return 0;
    g_shape[g_nshape++] = {rows,k,ecap,cs};
    return 1;
}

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

