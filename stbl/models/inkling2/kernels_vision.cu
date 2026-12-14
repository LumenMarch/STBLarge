// Inkling 2 Small's own steps of its vision tower (vision.h), in the official BF16 rounding points (an op's output BF16, its arithmetic
// fp32): the cells into patch rows, the class token and the interpolated position grid, the LayerNorm, the patch rows for the
// projector, and the GEMM (iv_gemm: the GLM tower's tiled BF16 form, models/glm5_next/vision_kernels.cu kg_gemm_tiled on BF16 inputs,
// copied) with this tower's epilogues, so that what follows a GEMM costs no pass of its own: the RoPE into the attention's pack (q /
// k / v), the erf GELU into BF16 bits (fc1, proj_in), the layer scale's residual into the stream (out_proj, fc2). The attention is
// the GLM tower's (stbl_gv_attn_v). A compile unit.
#include "models/inkling2/vision.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

__device__ __forceinline__ float iv_bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t iv_bits(float v) { return (uint16_t)(__float_as_uint(v) >> 16); }  // v a BF16 value already

__global__ void iv_cells(uint16_t *x, const uint16_t *cells, int tokens, int P, int M) {
    pdl_wait();
    const int K = 3 * P * P, side = M * P;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, total = (size_t)tokens * M * M * K;
    if (i >= total) return;
    const int f = (int)(i % K);
    const size_t row = i / K;
    const int tok = (int)(row / (M * M)), q = (int)(row % (M * M)), my = q / M, mx = q % M;
    const int py = f / (3 * P), px = (f / 3) % P, ch = f % 3;
    x[i] = cells[(((size_t)tok * side + my * P + py) * side + mx * P + px) * 3 + ch];
}

__global__ void iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos,
                         const uint16_t *cls, const uint16_t *cls_pos, int S, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)S * dim) return;
    const int s = (int)(i / dim), d = (int)(i % dim), j = src[s];
    if (j < 0) {
        h[i] = bf16r(__fadd_rn(iv_bf(cls[d]), iv_bf(cls_pos[d])));
        return;
    }
    float acc = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) acc = __fadd_rn(acc, __fmul_rn(iv_bf(pos[(size_t)taps[4 * j + t] * dim + d]), wts[4 * j + t]));
    h[i] = bf16r(__fadd_rn(pe[(size_t)j * dim + d], bf16r(acc)));
}

// a block of 256 a row: the sum over the block (every thread gets it)
__device__ float iv_sum(float *red, float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16), v += __shfl_xor_sync(0xffffffffu, v, 8), v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2), v += __shfl_xor_sync(0xffffffffu, v, 1);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int w = 0; w < 8; w++) r += red[w];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(256) iv_layernorm(float *y, uint16_t *yb, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
    pdl_wait();
    __shared__ float red[8];
    const float *xr = x + (size_t)blockIdx.x * dim;
    float s = 0.f;
    for (int d = threadIdx.x; d < dim; d += 256) s += xr[d];
    const float mean = iv_sum(red, s) / (float)dim;
    float v = 0.f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float t = xr[d] - mean;
        v += t * t;
    }
    const float rstd = rsqrtf(iv_sum(red, v) / (float)dim + eps);
    const size_t o = (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float v = bf16r(__fadd_rn(__fmul_rn(__fmul_rn(__fsub_rn(xr[d], mean), rstd), iv_bf(w[d])), iv_bf(b[d])));
        if (y) y[o + d] = v;
        if (yb) yb[o + d] = iv_bits(v);
    }
}



__global__ void iv_patch_rows(uint16_t *p, const float *h, const int *src, int S, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)S * dim) return;
    const int s = (int)(i / dim), j = src[s];
    if (j >= 0) p[(size_t)j * dim + i % dim] = iv_bits(h[i]);
}


// ---------------------------------------------------------------------------------------------------- the GEMM
// kg_gemm_tiled<kind, kXb = true> (models/glm5_next/vision_kernels.cu 149-318): a block 128 positions (M) x 128 output rows (N), 8 warps
// as 4 (M) x 2 (N), a warp 32 positions x 64 rows = 2 x 8 MMA tiles; k in steps of 32 through two shared buffers (the next step's
// tiles read into registers while this step's MMAs run), each step two chunks of 16 in order; the grouped raster (group M tiles take
// the N tiles in turn). The epilogue, per output v = bf16(acc + bias) (bf16(acc) without a bias), by kind:
//   kIvF32   y = v (fp32)                          kIvBits  yb = v's bits
//   kIvGelu  g = bf16(erf GELU of v): yb = g's bits, y = g when y is given (the dump)
//   kIvRes   y (the stream, fp32, in place) = bf16(y + bf16(gamma v))
//   kIvQkv   columns [q | k | v] of heads x hd: q and k rotated (the pairwise axial RoPE at pos, inv), all into the pack
//            yb [3][heads][n][hd] as bits
struct IvG {
    float *y;
    uint16_t *yb;
    const uint16_t *xb, *w, *bias, *gamma;
    const int *pos;
    const float *inv;
    int rows, k, n, group, heads, hd;
};
constexpr int kTM = 128, kTN = 128, kTK = 32, kTS = kTK + 8;

__device__ __forceinline__ uint32_t iv_pack(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }
__device__ __forceinline__ void iv_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void iv_ldm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ float iv_gelu1(float v) {
    return bf16r(__fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.f, erff(__fmul_rn(v, 0.70710678118654752f)))));
}

// the outputs (m, r) and (m, r + 1), r even: the pair of values v0, v1
template <int kKind>
__device__ __forceinline__ void iv_epi(const IvG &g, int m, int r, float a0, float a1) {
    const float v0 = g.bias ? bf16r(__fadd_rn(a0, iv_bf(g.bias[r]))) : bf16r(a0);
    const float v1 = g.bias ? bf16r(__fadd_rn(a1, iv_bf(g.bias[r + 1]))) : bf16r(a1);
    const size_t o = (size_t)m * g.rows + r;
    if (kKind == kIvF32) {
        g.y[o] = v0, g.y[o + 1] = v1;
    } else if (kKind == kIvBits) {
        *(uint32_t *)(g.yb + o) = iv_pack(v0, v1);
    } else if (kKind == kIvGelu) {
        const float e0 = iv_gelu1(v0), e1 = iv_gelu1(v1);
        *(uint32_t *)(g.yb + o) = iv_pack(e0, e1);
        if (g.y) g.y[o] = e0, g.y[o + 1] = e1;
    } else if (kKind == kIvRes) {
        g.y[o] = bf16r(__fadd_rn(g.y[o], bf16r(__fmul_rn(iv_bf(g.gamma[r]), v0))));
        g.y[o + 1] = bf16r(__fadd_rn(g.y[o + 1], bf16r(__fmul_rn(iv_bf(g.gamma[r + 1]), v1))));
    } else {  // kIvQkv
        const int D = g.heads * g.hd, part = r / D, head = (r % D) / g.hd, d = r % g.hd, p = d / 2, quarter = g.hd / 4;
        float x0 = v0, x1 = v1;
        if (part < 2) {
            const int s = m;
            const float ang = p < quarter ? __fmul_rn((float)g.pos[2 * s + 1], g.inv[p]) : __fmul_rn((float)g.pos[2 * s], g.inv[p - quarter]);
            const float c = cosf(ang), sn = sinf(ang);
            const float y0 = bf16r(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, sn))), y1 = bf16r(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, sn)));
            x0 = y0, x1 = y1;
        }
        *(uint32_t *)(g.yb + (((size_t)part * g.heads + head) * g.n + m) * g.hd + d) = iv_pack(x0, x1);
    }
}

template <int kKind>
__global__ void __launch_bounds__(256) iv_gemm(IvG g) {
    pdl_wait();
    __shared__ __align__(16) uint16_t As[2][kTM][kTS];
    __shared__ __align__(16) uint16_t Bs[2][kTN][kTS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int nN = gridDim.x, nM = gridDim.y, L = blockIdx.y * nN + blockIdx.x, G = g.group > 1 ? g.group : 1;
    const int first = L / (G * nN) * G, gs = min(nM - first, G), rr = L % (G * nN);
    const int m0 = (first + rr % gs) * kTM, n0 = (rr / gs) * kTN;
    float c[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    uint4 rab[2], rb[2];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, m = m0 + row, r = n0 + row, kk = k0 + kc;
            rab[i] = (m < g.n && kk < g.k) ? *(const uint4 *)(g.xb + (size_t)m * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
            rb[i] = (r < g.rows && kk < g.k) ? *(const uint4 *)(g.w + (size_t)r * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
            *(uint4 *)&As[buf][row][kc] = rab[i];
            *(uint4 *)&Bs[buf][row][kc] = rb[i];
        }
    };
    const int steps = (g.k + kTK - 1) / kTK;
    fetch(0);
    stash(0);
    __syncthreads();
    for (int s = 0; s < steps; s++) {
        const int cur = s & 1;
        if (s + 1 < steps) fetch((s + 1) * kTK);
#pragma unroll
        for (int kk = 0; kk < kTK; kk += 16) {
            if (s * kTK + kk >= g.k) break;
            uint32_t a[2][4], b[8][2];
            const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
            for (int i = 0; i < 2; i++)
                iv_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], &As[cur][wm * 32 + i * 16 + (mi & 1) * 8 + mr][kk + (mi >> 1) * 8]);
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                iv_ldm4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1], &Bs[cur][wn * 64 + (j + (mi >> 1)) * 8 + mr][kk + (mi & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) iv_mma(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
        }
        if (s + 1 < steps) stash(cur ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int ma = m0 + wm * 32 + i * 16 + gr, mb = ma + 8;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const int r = n0 + wn * 64 + j * 8 + 2 * t;
            if (r >= g.rows) continue;
            if (ma < g.n) iv_epi<kKind>(g, ma, r, c[i][j][0], c[i][j][1]);
            if (mb < g.n) iv_epi<kKind>(g, mb, r, c[i][j][2], c[i][j][3]);
        }
    }
}

}  // namespace

extern "C" {

void stbl_iv_cells(uint16_t *x, const uint16_t *cells, int tokens, int P, int M, cudaStream_t st) {
    launch(iv_cells, dim3((unsigned)GRID((size_t)tokens * M * M * 3 * P * P, 256)), 256, 0, st, x, cells, tokens, P, M);
}

void stbl_iv_embed(float *h, const float *pe, const int *src, const int *taps, const float *wts, const uint16_t *pos, const uint16_t *cls,
                   const uint16_t *cls_pos, int S, int dim, cudaStream_t st) {
    launch(iv_embed, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, h, pe, src, taps, wts, pos, cls, cls_pos, S, dim);
}

void stbl_iv_layernorm(float *y, uint16_t *yb, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, cudaStream_t st) {
    if (n > 0) launch(iv_layernorm, dim3((unsigned)n), 256, 0, st, y, yb, x, w, b, dim, eps);
}



void stbl_iv_patch_rows(uint16_t *p, const float *h, const int *src, int S, int dim, cudaStream_t st) {
    launch(iv_patch_rows, dim3((unsigned)GRID((size_t)S * dim, 256)), 256, 0, st, p, h, src, S, dim);
}

void stbl_iv_linear(int kind, float *y, uint16_t *yb, const uint16_t *xb, const uint16_t *w, const uint16_t *bias, int rows, int k, int n,
                    const uint16_t *gamma, const int *pos, const float *inv, int heads, int hd, cudaStream_t st) {
    if (rows <= 0 || rows % 8 || k <= 0 || k % 8 || kind < kIvF32 || kind > kIvQkv || (kind == kIvQkv && (hd % 4 || rows != 3 * heads * hd)))
        throw std::runtime_error("stbl_iv_linear: shape " + std::to_string(rows) + " x " + std::to_string(k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    IvG g = {y, yb, xb, w, bias, gamma, pos, inv, rows, k, n, 4, heads, hd};
    const dim3 grid((unsigned)GRID(rows, kTN), (unsigned)GRID(n, kTM));
    switch (kind) {
        case kIvF32: launch(iv_gemm<kIvF32>, grid, 256, 0, st, g); break;
        case kIvBits: launch(iv_gemm<kIvBits>, grid, 256, 0, st, g); break;
        case kIvGelu: launch(iv_gemm<kIvGelu>, grid, 256, 0, st, g); break;
        case kIvRes: launch(iv_gemm<kIvRes>, grid, 256, 0, st, g); break;
        default: launch(iv_gemm<kIvQkv>, grid, 256, 0, st, g); break;
    }
}

}  // extern "C"
