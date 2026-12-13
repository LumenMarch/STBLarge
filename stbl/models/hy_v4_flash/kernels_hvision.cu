// Hy4-flash vision tower: the device steps the Qwen tower's kernels do not have (vision.h). A compile unit linked last
// (stbl/Makefile HY_VISION_LAST); nothing here runs for a text-only request.
//   LayerNorm   nn.LayerNorm(dim, eps = rms_norm_eps): torch's vectorized Welford form, the Qwen tower's kernel text with eps a
//               parameter (its own kernel there keeps 1e-6 as a constant: that kernel is not changed)
//   positions   embeddings + interpolate_pos_encoding(...).to(BF16): one BF16 add of the host's table (stbl_hv_pos_table)
//   merger      the 2 x 2 Conv2d as a GEMM over each merged block's (channel, kh, kw) values (the weight's own order); the newline
//               vector after each merged row (modeling 961-983)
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
