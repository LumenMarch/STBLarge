// Hy4-flash vision tower: the device steps the Qwen tower's kernels do not have (vision.h). A compile unit linked last
// (stbl/Makefile HY_VISION_LAST); nothing here runs for a text-only request.
//   LayerNorm   nn.LayerNorm(dim, eps = rms_norm_eps): torch's vectorized Welford form, the Qwen tower's kernel text with eps a
//               parameter (its own kernel there keeps 1e-6 as a constant: that kernel is not changed)
//   positions   embeddings + interpolate_pos_encoding(...).to(BF16): one BF16 add of the host's table (stbl_hv_pos_table)
//   merger      the 2 x 2 Conv2d as a GEMM over each merged block's (channel, kh, kw) values (the weight's own order); the newline
//               vector after each merged row (modeling 961-983)
//   linear      (tiled, STBL_HV_GEMM) the Qwen tower's BF16 GEMM (models/qwen4_exp/kernels_vision.cu kv_gemm: the MMA chain over k
//               in chunks of 16 in order, one fp32 accumulator an output, its epilogue) by tiles of 128 x 128 through shared memory:
//               the GLM tower's kg_gemm_tiled text (models/glm5_next/vision_kernels.cu on the glm-images branch, kinds 0 .. 2, fp32
//               input), with kv_gemm's epilogue; every output the same operands into the same accumulator in the same order
#include <string>

#include "ops/common.cuh"
#include "models/hy_v4_flash/vision.h"

namespace {

__device__ __forceinline__ float hv_bfw(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// torch's WelfordDataLN (layer_norm_kernel.cu 140-203, v2.14.0), as kernels_vision.cu's KvW / kv_w_add / kv_w_comb
struct HvW {
    float mean, m2, count;
};
template <int kFma>
__device__ __forceinline__ HvW hv_w_add(float v, HvW a) {
    const float delta = __fsub_rn(v, a.mean), nc = __fadd_rn(a.count, 1.f), inv = __fdiv_rn(1.f, nc);
    const float nm = kFma ? __fmaf_rn(delta, inv, a.mean) : __fadd_rn(a.mean, __fmul_rn(delta, inv));
    const float dd = __fsub_rn(v, nm);
    return {nm, kFma ? __fmaf_rn(delta, dd, a.m2) : __fadd_rn(a.m2, __fmul_rn(delta, dd)), nc};
}
template <int kFma>
__device__ __forceinline__ HvW hv_w_comb(HvW a, HvW b) {
    const float delta = __fsub_rn(b.mean, a.mean), cnt = __fadd_rn(a.count, b.count);
    if (cnt == 0.f) return {0.f, 0.f, 0.f};
    const float coef = __fdiv_rn(1.f, cnt), na = __fmul_rn(a.count, coef), nb = __fmul_rn(b.count, coef);
    const float mean = kFma == 1   ? __fmaf_rn(na, a.mean, __fmul_rn(nb, b.mean))
                       : kFma == 2 ? __fmaf_rn(nb, b.mean, __fmul_rn(na, a.mean))
                                   : __fadd_rn(__fmul_rn(na, a.mean), __fmul_rn(nb, b.mean));
    const float t = __fmul_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb), s = __fadd_rn(a.m2, b.m2);
    return {mean, kFma ? __fmaf_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb, s) : __fadd_rn(s, t), cnt};
}
__device__ __forceinline__ float hv_shfl_down(float v, int o) { return __shfl_down_sync(0xffffffffu, v, o); }

// two BF16 values (exact in fp32) into a bf16x2 register, the lower k first
__device__ __forceinline__ uint32_t hv_pack(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

__device__ __forceinline__ void hv_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldmatrix (m8n8, b16, from shared memory): x4 four 8 x 8 matrices, each lane giving one row's address (lane l: matrix l / 8, its row
// l % 8); a lane (g, t) = (lane / 4, lane % 4) gets of matrix j the pair at row g, columns 2 t, 2 t + 1 in register j
__device__ __forceinline__ void hv_ldm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *row) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

struct HvG {
    float *y;
    const float *x, *res;
    const uint16_t *w, *bias;
    float ws2;
    int rows, k, n;
    int group;  // the raster: 1 the N tiles of an M tile one after another; g > 1 g M tiles over every N tile in turn
};

// kv_gemm's epilogue: kind 0 bf16(bf16(acc) + bias); 1 bf16(acc ws2 + bias); 2 bf16(bf16(acc ws2 + bias) + res)
template <int kKind>
__device__ __forceinline__ float hv_epi(const HvG &g, float acc, int m, int r) {
    const float bias = hv_bfw(g.bias[r]);
    if (kKind == 0) return bf16r(__fadd_rn(bf16r(acc), bias));
    const float t = bf16r(__fadd_rn(__fmul_rn(acc, g.ws2), bias));
    return kKind == 1 ? t : bf16r(__fadd_rn(t, g.res[(size_t)m * g.rows + r]));
}

// A block: 128 positions (M) x 128 output rows (N), 8 warps as 4 (M) x 2 (N), a warp 32 positions x 64 rows = 2 x 8 MMA tiles; k in
// steps of 32 through shared memory (two buffers: the next step's tiles read into registers while this step's MMAs run), each step
// two chunks of 16 in order. Shared rows of 32 + 8 BF16. x [n][k] fp32 (BF16 values), w [rows][k] BF16; k % 16 == 0 (kv_gemm's).
constexpr int kHM = 128, kHN = 128, kHK = 32, kHS = kHK + 8;

__device__ __forceinline__ void hv_tile(const HvG &g, int &m0, int &n0) {
    const int nN = gridDim.x, nM = gridDim.y, L = blockIdx.y * nN + blockIdx.x, G = g.group > 1 ? g.group : 1;
    const int first = L / (G * nN) * G, gs = min(nM - first, G), r = L % (G * nN);
    m0 = (first + r % gs) * kHM, n0 = (r / gs) * kHN;
}

template <int kKind>
__global__ void __launch_bounds__(256) hv_gemm_tiled(HvG g) {
    pdl_wait();
    __shared__ __align__(16) uint16_t As[2][kHM][kHS];
    __shared__ __align__(16) uint16_t Bs[2][kHN][kHS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    int m0, n0;
    hv_tile(g, m0, n0);
    float c[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) c[i][j][0] = c[i][j][1] = c[i][j][2] = c[i][j][3] = 0.f;
    float4 ra[4];  // A: 128 rows x 32 k fp32 = 1024 float4, 4 a thread
    uint4 rb[2];   // B: 128 rows x 32 k BF16 = 512 chunks of 8, 2 a thread
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4, m = m0 + row, kk = k0 + kc;
            ra[i] = (m < g.n && kk < g.k) ? *(const float4 *)(g.x + (size_t)m * g.k + kk) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8, r = n0 + row, kk = k0 + kc;
            rb[i] = (r < g.rows && kk < g.k) ? *(const uint4 *)(g.w + (size_t)r * g.k + kk) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto stash = [&](int buf) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int idx = tid + i * 256, row = idx >> 3, kc = (idx & 7) * 4;
            uint32_t *d = (uint32_t *)&As[buf][row][kc];
            d[0] = hv_pack(ra[i].x, ra[i].y), d[1] = hv_pack(ra[i].z, ra[i].w);
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int idx = tid + i * 256, row = idx >> 2, kc = (idx & 3) * 8;
            uint32_t *d = (uint32_t *)&Bs[buf][row][kc];
            d[0] = rb[i].x, d[1] = rb[i].y, d[2] = rb[i].z, d[3] = rb[i].w;
        }
    };
    const int steps = (g.k + kHK - 1) / kHK;
    fetch(0);
    stash(0);
    __syncthreads();
    for (int s = 0; s < steps; s++) {
        const int cur = s & 1;
        if (s + 1 < steps) fetch((s + 1) * kHK);
#pragma unroll
        for (int kk = 0; kk < kHK; kk += 16) {
            if (s * kHK + kk >= g.k) break;  // past the end (k % 32 == 16): no chunk of zeros runs (kv_gemm stops there too)
            uint32_t a[2][4], b[8][2];
            const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
            for (int i = 0; i < 2; i++)
                hv_ldm4(a[i][0], a[i][1], a[i][2], a[i][3], &As[cur][wm * 32 + i * 16 + (mi & 1) * 8 + mr][kk + (mi >> 1) * 8]);
#pragma unroll
            for (int j = 0; j < 8; j += 2)
                hv_ldm4(b[j][0], b[j][1], b[j + 1][0], b[j + 1][1], &Bs[cur][wn * 64 + (j + (mi >> 1)) * 8 + mr][kk + (mi & 1) * 8]);
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int j = 0; j < 8; j++) hv_mma(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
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
            if (ma < g.n) {
                float *o = g.y + (size_t)ma * g.rows + r;
                o[0] = hv_epi<kKind>(g, c[i][j][0], ma, r), o[1] = hv_epi<kKind>(g, c[i][j][1], ma, r + 1);
            }
            if (mb < g.n) {
                float *o = g.y + (size_t)mb * g.rows + r;
                o[0] = hv_epi<kKind>(g, c[i][j][2], mb, r), o[1] = hv_epi<kKind>(g, c[i][j][3], mb, r + 1);
            }
        }
    }
}

constexpr int kVec = 4;
template <int kFma, int kSwap>
__device__ __forceinline__ HvW hv_ln_comb(HvW self, HvW other) {
    return kSwap ? hv_w_comb<kFma>(other, self) : hv_w_comb<kFma>(self, other);
}
// one row a block of kThreads; the reduction as kernels_vision.cu kv_layernorm; rstd = rsqrt(var + eps)
template <int kFma, int kThreads, int kSwap>
__global__ void __launch_bounds__(kThreads) hv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int dim, float eps) {
    pdl_wait();
    __shared__ float buf[3 * (kThreads / 32)];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const int t = threadIdx.x, lane = t & 31, wy = t >> 5, nwarp = kThreads / 32, nvec = dim / kVec;
    HvW wd = {0.f, 0.f, 0.f};
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kVec; ii++) wd = hv_w_add<kFma>(xr[i * kVec + ii], wd);
    for (int o = 16; o > 0; o >>= 1) {
        const HvW o2 = {hv_shfl_down(wd.mean, o), hv_shfl_down(wd.m2, o), hv_shfl_down(wd.count, o)};
        wd = hv_ln_comb<kFma, kSwap>(wd, o2);
    }
    for (int off = nwarp / 2; off > 0; off /= 2) {
        if (lane == 0 && wy >= off && wy < 2 * off) {
            const int k = wy - off;
            buf[2 * k] = wd.mean, buf[2 * k + 1] = wd.m2, buf[2 * nwarp + k] = wd.count;
        }
        __syncthreads();
        if (lane == 0 && wy < off) wd = hv_ln_comb<kFma, kSwap>(wd, HvW{buf[2 * wy], buf[2 * wy + 1], buf[2 * nwarp + wy]});
        __syncthreads();
    }
    if (t == 0) buf[0] = wd.mean, buf[1] = __fdiv_rn(wd.m2, (float)dim);
    __syncthreads();
    const float mean = buf[0], rstd = rsqrtf(__fadd_rn(buf[1], eps));
    float *yr = y + (size_t)blockIdx.x * dim;
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kVec; ii++) {
            const int c = i * kVec + ii;
            const float g = hv_bfw(w[c]), z = __fmul_rn(rstd, __fsub_rn(xr[c], mean));
            yr[c] = bf16r(kFma ? __fmaf_rn(g, z, hv_bfw(b[c])) : __fadd_rn(__fmul_rn(g, z), hv_bfw(b[c])));
        }
}

// h = bf16(h + pos): the embeddings (BF16 values) plus the BF16 position grid
__global__ void hv_pos_add(float *h, const uint16_t *pos, size_t count) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) h[i] = bf16r(__fadd_rn(h[i], hv_bfw(pos[i])));
}

// m [nm][dim mg2]: merged block r's value (c, s) = x[rows[r mg2 + s]][c] (s = kh merge + kw: Conv2d's [out][c][kh][kw] order)
__global__ void hv_im2col(float *m, const float *x, const int *rows, int nm, int dim, int mg2) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, per = (size_t)dim * mg2;
    if (i >= (size_t)nm * per) return;
    const int r = (int)(i / per), j = (int)(i % per), c = j / mg2, s = j % mg2;
    m[i] = x[(size_t)rows[r * mg2 + s] * dim + c];
}

// out token t: the merged row src[t] of o (BF16 values), or the newline vector (src -1)
__global__ void hv_newline(uint16_t *out, const float *o, const uint16_t *nl, const int *src, int tokens, int dim) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)tokens * dim) return;
    const int t = (int)(i / dim), c = (int)(i % dim), s = src[t];
    out[i] = s < 0 ? nl[c] : (uint16_t)(__float_as_uint(o[(size_t)s * dim + c]) >> 16);
}

template <int kFma, int kThreads>
void hv_ln(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int swap, cudaStream_t st) {
    if (swap) launch(hv_layernorm<kFma, kThreads, 1>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
    else launch(hv_layernorm<kFma, kThreads, 0>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim, eps);
}
template <int kFma>
void hv_ln_t(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int threads, int swap, cudaStream_t st) {
    if (threads == 128) hv_ln<kFma, 128>(y, x, w, b, n, dim, eps, swap, st);
    else if (threads == 256) hv_ln<kFma, 256>(y, x, w, b, n, dim, eps, swap, st);
    else if (threads == 512) hv_ln<kFma, 512>(y, x, w, b, n, dim, eps, swap, st);
    else throw std::runtime_error("stbl_hv_layernorm: threads " + std::to_string(threads));
}

}  // namespace

extern "C" void stbl_hv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, float eps, int fma, int threads,
                                  int swap, cudaStream_t st) {
    if (dim % kVec) throw std::runtime_error("stbl_hv_layernorm: dim " + std::to_string(dim));
    if (n <= 0) return;
    if (fma == 1) hv_ln_t<1>(y, x, w, b, n, dim, eps, threads, swap, st);
    else if (fma == 2) hv_ln_t<2>(y, x, w, b, n, dim, eps, threads, swap, st);
    else if (fma == 0) hv_ln_t<0>(y, x, w, b, n, dim, eps, threads, swap, st);
    else throw std::runtime_error("stbl_hv_layernorm: fma " + std::to_string(fma));
}

extern "C" void stbl_hv_pos_add(float *h, const uint16_t *pos, size_t count, cudaStream_t st) {
    if (count) launch(hv_pos_add, dim3((unsigned)GRID(count, 256)), 256, 0, st, h, pos, count);
}

extern "C" void stbl_hv_im2col(float *m, const float *x, const int *rows, int nm, int dim, int merge, cudaStream_t st) {
    const int mg2 = merge * merge;
    if (nm > 0) launch(hv_im2col, dim3((unsigned)GRID((size_t)nm * dim * mg2, 256)), 256, 0, st, m, x, rows, nm, dim, mg2);
}

extern "C" void stbl_hv_newline(uint16_t *out, const float *o, const uint16_t *nl, const int *src, int tokens, int dim, cudaStream_t st) {
    if (tokens > 0) launch(hv_newline, dim3((unsigned)GRID((size_t)tokens * dim, 256)), 256, 0, st, out, o, nl, src, tokens, dim);
}

extern "C" void stbl_hv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, int group, cudaStream_t st) {
    if (l->mx || !l->wd || !l->bias || l->rows <= 0 || l->rows % 8 || l->k <= 0 || l->k % 16 || kind < 0 || kind > 2 || (kind == 2) != (res != nullptr) ||
        group < 1)
        throw std::runtime_error("stbl_hv_linear: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    HvG g = {};
    g.y = y, g.x = x, g.res = res, g.w = l->wd, g.bias = l->bias, g.ws2 = l->ws2, g.rows = l->rows, g.k = l->k, g.n = n, g.group = group;
    const dim3 grid((unsigned)GRID(g.rows, kHN), (unsigned)GRID(g.n, kHM));
    if (kind == 0) launch(hv_gemm_tiled<0>, grid, 256, 0, st, g);
    else if (kind == 1) launch(hv_gemm_tiled<1>, grid, 256, 0, st, g);
    else launch(hv_gemm_tiled<2>, grid, 256, 0, st, g);
}
