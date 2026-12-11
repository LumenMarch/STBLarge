// Qwen4Exp (qwen3.8-flash-next) vision tower: model.visual.* of the checkpoint, the official forward (Transformers 5.26.0.dev0
// modeling_qwen4_exp.py:1805-2125 = modeling_qwen3_5.py's vision classes, which the 4-bit checkpoint's vision_config model_type
// qwen3_5_vision builds; vision_utils.py:42-297) in the checkpoint's arithmetic (quantization_config: qkv / proj / fc1 and the
// merger's two layers MXFP8 weights with dynamic MXFP8 activations per 32, fc2 NVFP4 weights with BF16 activations; the rest BF16).
// Every step's rounding points as the official eager ops (each op rounds to BF16 / fp32 where torch does); where the official
// order is not fixed by its source (the GEMMs' and the attention's sums: cuDNN / cuBLAS / sdpa pick them), the kernels keep one
// order and the checks compare within the official forms' own differences (design §5.1).
//   patch embedding  Conv3d as a GEMM over the C x T x P x P values of a patch, fp32 sum, bf16; then + bias, bf16 (torch adds a
//                    convolution's bias after it, a separate op: design table M3)
//   position grid    4 taps of the 48 x 48 table, bilinear, align_corners (vision_utils.py:191-228, 271-297): taps and fp32 weights on
//                    the host; per value bf16(sum over taps of fp32(row value x weight)) in tap order, then bf16(h + that)
//   LayerNorm        torch's vectorized Welford form (layer_norm_kernel.cu, written from its text: STBL_QV_LN_FMA picks the fused
//                    multiply-adds; to check against the source and on the machine)
//   linear (R2)      MXFP8: activations quantized per 32 (as kernels_mxfp8.cu kq_mxfp8_quant), block-scaled FP8 MMA, fp32 sum, + bias,
//                    bf16 once; NVFP4 W4A16: weights code x E4M3 scale in BF16 (exact) from the load, BF16 MMA, fp32 sum, x ws2,
//                    + bias, bf16 once; BF16 checkpoints: the BF16 MMA, + bias, bf16 once
//   RoPE             axial: cos / sin fp32 per patch (the host table: fp32 position x inv_freq, cos / sin rounded once), q and k in fp32,
//                    q c and rotate_half(q) s each rounded, added, bf16 (modeling 1914-1925)
//   attention        non-causal within each image's segment (cu_seqlens): one warp a (query, head), fp32 scores x hd^-0.5,
//                    online softmax, bf16 out
//   GELU             tanh form in the blocks (gelu_pytorch_tanh), erf form in the merger (nn.GELU)
// The block-scaled FP8 MMA needs sm_120a / sm_121a (KV_ARCH_HW). A compile unit; nothing here runs for a text-only request.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <map>
#include <string>
#include <vector>

#include "ops/common.cuh"
#include "models/qwen4_exp/vision.h"

// the family-specific instructions' test (as nvfp4_quant.cuh's KQ_E2M1_HW)
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define KV_ARCH_HW 1
#else
#define KV_ARCH_HW 0
#endif

__device__ int kv_vision_hw = KV_ARCH_HW;

namespace {

__device__ __forceinline__ float kv_bfw(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint32_t kv_bf16x2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

__device__ __forceinline__ void kv_mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void kv_mma_mxf8(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
#if KV_ARCH_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

// ---------------------------------------------------------------------------------------------------- elementwise

__global__ void kv_bf16_in(float *y, const uint16_t *x, size_t count) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) y[i] = kv_bfw(x[i]);
}

__global__ void kv_bf16_out(uint16_t *y, const float *x, size_t count) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) y[i] = (uint16_t)(__float_as_uint(bf16r(x[i])) >> 16);
}

// (self.pos_embed(idx) * w[:, :, None]).sum(1), .to(BF16), hidden + that (modeling 2104-2105): the product an fp32 op; the sum
// over the 4 taps as torch's reduction (Reduce.cuh thread_reduce_impl 561-629, vt0 = 4: four accumulators from ident 0, one
// input each, combined from the first: (((0 + p0) + (0 + p1)) + (0 + p2)) + (0 + p3); mode 0); mode 1 as two pairs. Each add
// rounded. Which reduce configuration torch picks for this shape: the V0 kernel reference.
__global__ void kv_pos_add(float *h, const uint16_t *pos, const int *taps, const float *wts, int n, int dim, int mode) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * dim) return;
    const int r = (int)(i / dim), c = (int)(i % dim);
    float p[4];
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = __fmul_rn(kv_bfw(pos[(size_t)taps[4 * r + j] * dim + c]), wts[4 * r + j]);
    const float s = mode ? __fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3]))
                         : __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(0.f, p[0]), __fadd_rn(0.f, p[1])), __fadd_rn(0.f, p[2])), __fadd_rn(0.f, p[3]));
    h[i] = bf16r(__fadd_rn(h[i], bf16r(s)));
}

// The axial RoPE's cos / sin per patch on the device, as the official module computes them on the GPU (modeling_qwen3_5.py
// 112-128): freqs = fp32(position) x inv_freq (an fp32 product), cos / sin by the device's cosf / sinf; [row freqs, col freqs]
// twice. rc: (row, col) per patch; inv: hd / 4 values.
__global__ void kv_rope_table(float *cosv, float *sinv, const int *rc, const float *inv, int n, int hd) {
    pdl_wait();
    const int nf = hd / 4;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * 2 * nf) return;
    const int r = (int)(i / (2 * nf)), j = (int)(i % (2 * nf)), axis = j / nf, f = j % nf;
    const float a = __fmul_rn((float)rc[2 * r + axis], inv[f]);
    const float c = cosf(a), s = sinf(a);
    for (int rep = 0; rep < 2; rep++) {
        cosv[(size_t)r * hd + rep * 2 * nf + j] = c;
        sinv[(size_t)r * hd + rep * 2 * nf + j] = s;
    }
}

// The language model's RoPE rows for positions with a 3-D position (vision_mm.cpp): the interleaved M-RoPE of the text rotary
// (modeling_qwen4_exp.py 128-150, recomposition_frequencies): frequency j takes axis H when j % 3 == 1 and j < lh (= 3 x
// mrope_section[1]), axis W when j % 3 == 2 and j < lw (= 3 x mrope_section[2]), else T. Each value is the text table's at that
// axis's position (cs [pos][cos rot/2 | sin rot/2]: the same fp32 p x inv_freq and cos / sin the text path reads), so a row of
// three equal positions p is the table's row p. dst [rows][rot]; pos3 [rows][3] (t, h, w).
__global__ void kv_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rot, int lh, int lw) {
    pdl_wait();
    const int half = rot / 2;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)rows * half) return;
    const int r = (int)(i / half), j = (int)(i % half);
    const int ax = (j % 3 == 1 && j < lh) ? 1 : (j % 3 == 2 && j < lw) ? 2 : 0;
    const size_t p = (size_t)pos3[3 * r + ax];
    dst[(size_t)r * rot + j] = cs[p * rot + j];
    dst[(size_t)r * rot + half + j] = cs[p * rot + half + j];
}

// An image's rows of the language model's streams: X [n][hc][dim] from the vision tower's output src BF16 [n][dim], into every
// copy of the stream (the official model puts the image features in place of the placeholders' embeddings, then the streams
// repeat them as they repeat an embedding).
__global__ void kv_embed_rows(float *X, const uint16_t *src, int n, int dim, int hc) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)n * dim) return;
    const size_t r = i / dim, c = i % dim;
    const float v = kv_bfw(src[i]);
    for (int k = 0; k < hc; k++) X[(r * hc + k) * dim + c] = v;
}

// GELU in place. tanh form (torch GeluKernel.cu): x3 = x x x; inner = kBeta (x + kKappa x3) (fma: the inner sum fused);
// 0.5 x (1 + tanh(inner)). erf form: x 0.5 (1 + erf(x / sqrt 2)). bf16 out.
template <int kErf, int kFma>
__global__ void kv_gelu(float *x, size_t count) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float v = x[i];
    float r;
    if (kErf) {
        r = __fmul_rn(__fmul_rn(v, 0.5f), __fadd_rn(1.f, erff(__fmul_rn(v, 0.70710678118654752440f))));
    } else {
        const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
        const float x3 = __fmul_rn(__fmul_rn(v, v), v);
        const float in = kFma ? __fmaf_rn(kKappa, x3, v) : __fadd_rn(v, __fmul_rn(kKappa, x3));
        r = __fmul_rn(__fmul_rn(0.5f, v), __fadd_rn(1.f, tanhf(__fmul_rn(kBeta, in))));
    }
    x[i] = bf16r(r);
}

// The axial RoPE in place on q (columns [0, heads hd)) and k ([heads hd, 2 heads hd)) of qkv rows of 3 heads hd: per pair
// (d, d + hd / 2) of a head, x_d c_d + (-x_{d+hd/2}) s_d and x_{d+hd/2} c + x_d s, each product and the sum fp32, then bf16.
__global__ void kv_rope(float *qkv, const float *cosv, const float *sinv, int n, int heads, int hd) {
    pdl_wait();
    const int half = hd / 2;
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, per = (size_t)2 * heads * half;
    if (i >= (size_t)n * per) return;
    const int r = (int)(i / per), rest = (int)(i % per), qk = rest / (heads * half), h = rest / half % heads, d = rest % half;
    float *x = qkv + (size_t)r * 3 * heads * hd + (size_t)qk * heads * hd + (size_t)h * hd;
    const float *cr = cosv + (size_t)r * hd, *sr = sinv + (size_t)r * hd;
    const float lo = x[d], hi = x[d + half];
    x[d] = bf16r(__fadd_rn(__fmul_rn(lo, cr[d]), __fmul_rn(-hi, sr[d])));
    x[d + half] = bf16r(__fadd_rn(__fmul_rn(hi, cr[d + half]), __fmul_rn(lo, sr[d + half])));
}

// ---------------------------------------------------------------------------------------------------- LayerNorm

// torch's WelfordDataLN and its two steps (layer_norm_kernel.cu 140-203, v2.14.0): mean + delta * (1 / count), m2 + delta (v - mean');
// combine(a, b): delta = b.mean - a.mean, coef = 1 / count, mean = na a.mean + nb b.mean, m2 = a.m2 + b.m2 + delta delta a.count nb;
// the divisions IEEE (no fast math). kFma: nvcc's default contraction of those expressions (--fmad=true) — 0 none; 1 every
// a + b c fused, the combine's mean as fma(na, a.mean, nb b.mean) (LLVM folds the first product of a sum of two); 2 the same with
// the mean as fma(nb, b.mean, na a.mean). Which one the torch build compiled to: the V0 kernel reference.
struct KvW {
    float mean, m2, count;
};
template <int kFma>
__device__ __forceinline__ KvW kv_w_add(float v, KvW a) {
    const float delta = __fsub_rn(v, a.mean), nc = __fadd_rn(a.count, 1.f), inv = __fdiv_rn(1.f, nc);
    const float nm = kFma ? __fmaf_rn(delta, inv, a.mean) : __fadd_rn(a.mean, __fmul_rn(delta, inv));
    const float dd = __fsub_rn(v, nm);
    return {nm, kFma ? __fmaf_rn(delta, dd, a.m2) : __fadd_rn(a.m2, __fmul_rn(delta, dd)), nc};
}
template <int kFma>
__device__ __forceinline__ KvW kv_w_comb(KvW a, KvW b) {
    const float delta = __fsub_rn(b.mean, a.mean), cnt = __fadd_rn(a.count, b.count);
    if (cnt == 0.f) return {0.f, 0.f, 0.f};
    const float coef = __fdiv_rn(1.f, cnt), na = __fmul_rn(a.count, coef), nb = __fmul_rn(b.count, coef);
    const float mean = kFma == 1   ? __fmaf_rn(na, a.mean, __fmul_rn(nb, b.mean))
                       : kFma == 2 ? __fmaf_rn(nb, b.mean, __fmul_rn(na, a.mean))
                                   : __fadd_rn(__fmul_rn(na, a.mean), __fmul_rn(nb, b.mean));
    const float t = __fmul_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb), s = __fadd_rn(a.m2, b.m2);
    return {mean, kFma ? __fmaf_rn(__fmul_rn(__fmul_rn(delta, delta), a.count), nb, s) : __fadd_rn(s, t), cnt};
}
__device__ __forceinline__ float kv_shfl_down(float v, int o) { return __shfl_down_sync(0xffffffffu, v, o); }

// One row a block of kThreads (as torch's vectorized kernel: warp_size x kThreads / 32, thread x + 32 y; torch's kThreads is
// num_threads() of thread_constants.h, to read from the source or record on the machine: STBL_QV_LN_THREADS): thread t reads the
// vectors of 4 at t, t + kThreads, ... (Welford over its values in order), the warp combines by shfl_down 16 .. 1, the warps by
// halving in shared memory; kSwap 1: each combine as cuWelfordCombine(wd, other) with the signature (dataB, dataA), i.e. the
// other side in the first role (STBL_QV_LN_SWAP); var = m2 / N; rstd = rsqrt(var + 1e-6); y = gamma (rstd (x - mean)) + beta
// (kFma: one fused multiply-add), bf16.
constexpr int kLnVec = 4;
template <int kFma, int kThreads, int kSwap>
__device__ __forceinline__ KvW kv_ln_comb(KvW self, KvW other) {
    return kSwap ? kv_w_comb<kFma>(other, self) : kv_w_comb<kFma>(self, other);
}
template <int kFma, int kThreads, int kSwap>
__global__ void __launch_bounds__(kThreads) kv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int dim) {
    pdl_wait();
    __shared__ float buf[3 * (kThreads / 32)];
    const float *xr = x + (size_t)blockIdx.x * dim;
    const int t = threadIdx.x, lane = t & 31, wy = t >> 5, nwarp = kThreads / 32, nvec = dim / kLnVec;
    KvW wd = {0.f, 0.f, 0.f};
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kLnVec; ii++) wd = kv_w_add<kFma>(xr[i * kLnVec + ii], wd);
    for (int o = 16; o > 0; o >>= 1) {
        const KvW o2 = {kv_shfl_down(wd.mean, o), kv_shfl_down(wd.m2, o), kv_shfl_down(wd.count, o)};
        wd = kv_ln_comb<kFma, kThreads, kSwap>(wd, o2);
    }
    for (int off = nwarp / 2; off > 0; off /= 2) {
        if (lane == 0 && wy >= off && wy < 2 * off) {
            const int k = wy - off;
            buf[2 * k] = wd.mean, buf[2 * k + 1] = wd.m2, buf[2 * nwarp + k] = wd.count;
        }
        __syncthreads();
        if (lane == 0 && wy < off) wd = kv_ln_comb<kFma, kThreads, kSwap>(wd, KvW{buf[2 * wy], buf[2 * wy + 1], buf[2 * nwarp + wy]});
        __syncthreads();
    }
    if (t == 0) buf[0] = wd.mean, buf[1] = __fdiv_rn(wd.m2, (float)dim);
    __syncthreads();
    const float mean = buf[0], rstd = rsqrtf(__fadd_rn(buf[1], 1e-6f));
    float *yr = y + (size_t)blockIdx.x * dim;
    for (int i = t; i < nvec; i += kThreads)
        for (int ii = 0; ii < kLnVec; ii++) {
            const int c = i * kLnVec + ii;
            const float g = kv_bfw(w[c]), z = __fmul_rn(rstd, __fsub_rn(xr[c], mean));
            yr[c] = bf16r(kFma ? __fmaf_rn(g, z, kv_bfw(b[c])) : __fadd_rn(__fmul_rn(g, z), kv_bfw(b[c])));
        }
}

// ---------------------------------------------------------------------------------------------------- linear layers

// kernels_mxfp8.cu kq_mxfp8_quant's text (the official MXFP8 activation quantization per 32: scale byte pow2-ceil of amax / 448
// by the exponent bits, codes cvt.rn.satfinite e4m3 of x times the inverse power of two): one thread a block of 32 of a row.
__global__ void kv_mxfp8_quant(uint8_t *xq, uint8_t *sc, const float *x, int k, int n) {
    pdl_wait();
    const int ks = k / 32, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * ks) return;
    const int r = i / ks, b = i % ks;
    const float *v = x + (size_t)r * k + b * 32;
    float amax = fabsf(v[0]);
    for (int j = 1; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
    uint32_t bits = __float_as_uint(__fmul_rn(amax, 0x1.24924ap-9f));  // fp32(1 / 448)
    if (bits & 0x7fffffu) bits = (bits + 0x800000u) & 0x7f800000u;
    const uint32_t byte = amax == 0.f ? 127u : (bits >> 23) & 0xffu;
    float inv;
    asm("{\n\t.reg .s32 e;\n\t.reg .f32 ef;\n\tsub.s32 e, 127, %1;\n\tcvt.rn.f32.s32 ef, e;\n\tex2.approx.f32 %0, ef;\n\t}" : "=f"(inv) : "r"(byte));
    if (byte == 0) inv = 0.f;
    uint8_t *o = xq + (size_t)r * k + b * 32;
    for (int j = 0; j < 32; j += 2) {
        uint16_t pr;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pr) : "f"(__fmul_rn(v[j], inv)), "f"(__fmul_rn(v[j + 1], inv)));
        *(uint16_t *)(o + j) = pr;
    }
    sc[i] = (uint8_t)byte;
}

struct KvG {
    float *y;
    const float *x, *res;
    const uint8_t *w, *s, *xq, *xsc;
    const uint16_t *wd, *bias;
    float ws2;
    int rows, k, n;
};

// The epilogue: kind 0 bf16(bf16(acc) + bias); 1 bf16(acc ws2 + bias); 2 bf16(bf16(acc ws2 + bias) + res).
template <int kKind>
__device__ __forceinline__ float kv_epi(const KvG &g, float acc, int m, int r) {
    const float bias = kv_bfw(g.bias[r]);
    if (kKind == 0) return bf16r(__fadd_rn(bf16r(acc), bias));
    const float t = bf16r(__fadd_rn(__fmul_rn(acc, g.ws2), bias));
    return kKind == 1 ? t : bf16r(__fadd_rn(t, g.res[(size_t)m * g.rows + r]));
}

// y [n][rows] from x [n][k]: block (64 output rows on x, 16 positions on y), a warp 8 rows x 16 positions (MMA N = 8 rows, M =
// 16 positions; as kernels_mxfp8.cu kq_mxfp8_w8a8). kMx: block-scaled FP8 MMA over K blocks of 32 in order; else BF16 MMA over
// K blocks of 16 in order (wd BF16 [rows][k]).
template <bool kMx, int kKind>
__global__ void __launch_bounds__(256) kv_gemm(KvG g) {
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gr = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8, m0 = blockIdx.y * 16;
    if (n0 >= g.rows) return;
    const bool l0 = m0 + gr < g.n, l1 = m0 + gr + 8 < g.n;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if (kMx) {
        const int ks = g.k / 32;
        const uint8_t *a_lo = g.xq + (size_t)(l0 ? m0 + gr : 0) * g.k, *a_hi = g.xq + (size_t)(l1 ? m0 + gr + 8 : 0) * g.k;
        const uint8_t *wrow = g.w + (size_t)(n0 + gr) * g.k, *srow = g.s + (size_t)(n0 + gr) * ks;
        const int sfa_m = m0 + gr + 8 * (t & 1);
        const uint8_t *sfa_row = g.xsc + (size_t)(sfa_m < g.n ? sfa_m : 0) * ks;
        for (int kb = 0; kb < ks; kb++) {
            const int k0 = kb * 32;
            const uint32_t a0 = l0 ? *(const uint32_t *)(a_lo + k0 + 4 * t) : 0u, a1 = l1 ? *(const uint32_t *)(a_hi + k0 + 4 * t) : 0u;
            const uint32_t a2 = l0 ? *(const uint32_t *)(a_lo + k0 + 16 + 4 * t) : 0u, a3 = l1 ? *(const uint32_t *)(a_hi + k0 + 16 + 4 * t) : 0u;
            const uint32_t b0 = *(const uint32_t *)(wrow + k0 + 4 * t), b1 = *(const uint32_t *)(wrow + k0 + 16 + 4 * t);
            const uint32_t sfa = sfa_m < g.n ? sfa_row[kb] : 127u, sfb = srow[kb];
            kv_mma_mxf8(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
    } else {
        const float *x_lo = g.x + (size_t)(l0 ? m0 + gr : 0) * g.k, *x_hi = g.x + (size_t)(l1 ? m0 + gr + 8 : 0) * g.k;
        const uint16_t *wrow = g.wd + (size_t)(n0 + gr) * g.k;
        for (int k0 = 0; k0 < g.k; k0 += 16) {
            const int ka = k0 + 2 * t, kb = k0 + 8 + 2 * t;
            const uint32_t a0 = l0 ? kv_bf16x2(x_lo[ka], x_lo[ka + 1]) : 0u, a1 = l1 ? kv_bf16x2(x_hi[ka], x_hi[ka + 1]) : 0u;
            const uint32_t a2 = l0 ? kv_bf16x2(x_lo[kb], x_lo[kb + 1]) : 0u, a3 = l1 ? kv_bf16x2(x_hi[kb], x_hi[kb + 1]) : 0u;
            const uint32_t b0 = *(const uint32_t *)(wrow + ka), b1 = *(const uint32_t *)(wrow + kb);
            kv_mma_bf16(c, a0, a1, a2, a3, b0, b1);
        }
    }
    const int r = n0 + 2 * t;
    if (l0) {
        float *o = g.y + (size_t)(m0 + gr) * g.rows + r;
        o[0] = kv_epi<kKind>(g, c[0], m0 + gr, r), o[1] = kv_epi<kKind>(g, c[1], m0 + gr, r + 1);
    }
    if (l1) {
        float *o = g.y + (size_t)(m0 + gr + 8) * g.rows + r;
        o[0] = kv_epi<kKind>(g, c[2], m0 + gr + 8, r), o[1] = kv_epi<kKind>(g, c[3], m0 + gr + 8, r + 1);
    }
}

// ---------------------------------------------------------------------------------------------------- attention

// One warp a (query position i, head h): the keys of i's segment in order; lane l holds dims l, l + 32, l + 64 (hd <= 96).
// kPbf 1: each softmax weight rounded to BF16 before it multiplies V (the row sum keeps the fp32 weight), as the official forms
// feed P to the P V product in BF16 (STBL_QV_ATTN_PBF); 0: fp32 throughout.
template <int kPbf>
__global__ void __launch_bounds__(32) kv_attention(float *o, const float *qkv, const int *cu, int segs, int heads, int hd, float scale) {
    pdl_wait();
    const int i = blockIdx.x / heads, h = blockIdx.x % heads, lane = threadIdx.x;
    int s = 0;
    while (s + 1 < segs && cu[s + 1] <= i) s++;
    const int j0 = cu[s], j1 = cu[s + 1];
    const size_t row = (size_t)3 * heads * hd;
    float q[3], acc[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int d = lane + 32 * r;
        q[r] = d < hd ? qkv[(size_t)i * row + (size_t)h * hd + d] : 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int j = j0; j < j1; j++) {
        const float *kr = qkv + (size_t)j * row + (size_t)(heads + h) * hd, *vr = qkv + (size_t)j * row + (size_t)(2 * heads + h) * hd;
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const int d = lane + 32 * r;
            if (d < hd) dot = __fadd_rn(dot, __fmul_rn(q[r], kr[d]));
        }
        dot = warp_sum(dot);
        const float sc = __fmul_rn(dot, scale), mn = fmaxf(m, sc);
        const float cf = m == -INFINITY ? 0.f : expf(__fsub_rn(m, mn)), p = expf(__fsub_rn(sc, mn));
        l = __fadd_rn(__fmul_rn(l, cf), p);
        const float pv = kPbf ? bf16r(p) : p;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const int d = lane + 32 * r;
            if (d < hd) acc[r] = __fadd_rn(__fmul_rn(acc[r], cf), __fmul_rn(pv, vr[d]));
        }
        m = mn;
    }
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int d = lane + 32 * r;
        if (d < hd) o[(size_t)i * heads * hd + (size_t)h * hd + d] = bf16r(__fdiv_rn(acc[r], l));
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- host: tables

extern "C" void stbl_qv_inv_freq(const QvCfg *c, float *inv) {
    const int sd = c->hd / 2;  // spatial_dim
    for (int i = 0; 2 * i < sd; i++) inv[i] = 1.0f / powf((float)c->theta, (float)(2 * i) / (float)sd);
}

// vision_utils.py get_vision_interpolation_indices_and_weights (bilinear, align_corners, merge order) and get_vision_position_ids
// (rc: row, col per patch); the host arm of the RoPE table (STBL_QV_ROPE_HOST=1): freqs = fp32(position) x inv_freq (fp32),
// cos / sin by the double functions rounded once (as qw_rope_table); [h freqs, w freqs] twice. The default arm is the device's
// (stbl_qv_rope_table: cosf / sinf as the official module on the GPU).
extern "C" void stbl_qv_tables(const QvCfg *c, const int *grid, int images, int *taps, float *wts, int *rc, float *cosv, float *sinv) {
    float inv[64];
    stbl_qv_inv_freq(c, inv);
    const int side = c->side, mg = c->merge, nf = c->hd / 4, hd = c->hd;
    size_t at = 0;
    for (int im = 0; im < images; im++) {
        const int T = grid[3 * im], H = grid[3 * im + 1], W = grid[3 * im + 2];
        for (int f = 0; f < T; f++)
            for (int within = 0; within < H * W; within++, at++) {
                const int bw = W / mg, in_col = within % mg, in_row = within / mg % mg, bcol = within / (mg * mg) % bw, brow = within / (mg * mg * bw);
                const int row = brow * mg + in_row, col = bcol * mg + in_col;
                rc[2 * at] = row, rc[2 * at + 1] = col;
                int tp[2][2];
                float wt[2][2];
                const int idx[2] = {row, col}, size[2] = {H, W};
                for (int a = 0; a < 2; a++) {
                    // src = index * (side - 1) / clamp(size - 1, min=1), fp32; floor; taps floor, floor + 1 clamped to [0, side - 1];
                    // distance |src - floor - offset|; weight max(1 - distance, 0)
                    const float src = ((float)idx[a] * (float)(side - 1)) / (float)(size[a] - 1 > 1 ? size[a] - 1 : 1);
                    const float fl = floorf(src);
                    for (int o = 0; o < 2; o++) {
                        const long raw = (long)fl + o;
                        tp[a][o] = (int)(raw < 0 ? 0 : raw > side - 1 ? side - 1 : raw);
                        const float dist = fabsf((src - fl) - (float)o), w1 = 1.f - dist;
                        wt[a][o] = w1 > 0.f ? w1 : 0.f;
                    }
                }
                for (int a = 0; a < 2; a++)
                    for (int b = 0; b < 2; b++) {
                        taps[4 * at + 2 * a + b] = tp[0][a] * side + tp[1][b];
                        wts[4 * at + 2 * a + b] = wt[0][a] * wt[1][b];
                    }
                for (int i = 0; i < nf; i++) {
                    const float fh = (float)row * inv[i], fw = (float)col * inv[i];
                    const float ch = (float)cos((double)fh), sh = (float)sin((double)fh), cw = (float)cos((double)fw), sw = (float)sin((double)fw);
                    for (int rep = 0; rep < 2; rep++) {
                        cosv[at * hd + rep * 2 * nf + i] = ch, cosv[at * hd + rep * 2 * nf + nf + i] = cw;
                        sinv[at * hd + rep * 2 * nf + i] = sh, sinv[at * hd + rep * 2 * nf + nf + i] = sw;
                    }
                }
            }
    }
}

// ---------------------------------------------------------------------------------------------------- host: device steps

extern "C" void stbl_qv_bf16_in(float *y, const uint16_t *x, size_t count, cudaStream_t st) {
    launch(kv_bf16_in, dim3((unsigned)GRID(count, 256)), 256, 0, st, y, x, count);
}
extern "C" void stbl_qv_bf16_out(uint16_t *y, const float *x, size_t count, cudaStream_t st) {
    launch(kv_bf16_out, dim3((unsigned)GRID(count, 256)), 256, 0, st, y, x, count);
}
extern "C" size_t stbl_qv_xq_bytes(int n, int k) { return (size_t)n * k + (size_t)n * (k / 32); }

static int qv_mx_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kv_vision_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

template <bool kMx>
static void qv_gemm(const KvG &g, int kind, cudaStream_t st) {
    const dim3 grid((unsigned)GRID(g.rows, 64), (unsigned)GRID(g.n, 16));
    if (kind == 0) launch(kv_gemm<kMx, 0>, grid, 256, 0, st, g);
    else if (kind == 1) launch(kv_gemm<kMx, 1>, grid, 256, 0, st, g);
    else launch(kv_gemm<kMx, 2>, grid, 256, 0, st, g);
}

extern "C" void stbl_qv_linear(float *y, const QvLinear *l, const float *x, const float *res, int n, int kind, uint8_t *xq, cudaStream_t st) {
    if (l->rows <= 0 || l->rows % 8 || l->k <= 0 || kind < 0 || kind > 2 || (kind == 2) != (res != nullptr))
        throw std::runtime_error("stbl_qv_linear: shape " + std::to_string(l->rows) + " x " + std::to_string(l->k) + " / kind " + std::to_string(kind));
    if (n <= 0) return;
    KvG g = {};
    g.y = y, g.x = x, g.res = res, g.bias = l->bias, g.ws2 = l->ws2, g.rows = l->rows, g.k = l->k, g.n = n;
    if (l->mx) {
        if (l->k % 32) throw std::runtime_error("stbl_qv_linear: MXFP8 with k " + std::to_string(l->k));
        if (qv_mx_hw() != 1) throw std::runtime_error("stbl_qv_linear: built without the MXFP8 instructions (needs -arch=sm_120a / sm_121a)");
        uint8_t *xsc = xq + (size_t)n * l->k;
        launch(kv_mxfp8_quant, dim3((unsigned)GRID(n * (l->k / 32), 256)), 256, 0, st, xq, xsc, x, l->k, n);
        g.w = l->w, g.s = l->s, g.xq = xq, g.xsc = xsc;
        qv_gemm<true>(g, kind, st);
    } else {
        if (l->k % 16) throw std::runtime_error("stbl_qv_linear: BF16 with k " + std::to_string(l->k));
        g.wd = l->wd;
        qv_gemm<false>(g, kind, st);
    }
}

extern "C" void stbl_qv_patch(float *y, const uint16_t *w, const uint16_t *bias, const float *x, int n, int rows, int k, cudaStream_t st) {
    QvLinear l;
    l.rows = rows, l.k = k, l.wd = w, l.bias = bias;
    stbl_qv_linear(y, &l, x, nullptr, n, 0, nullptr, st);
}

extern "C" void stbl_qv_pos_add(float *h, const uint16_t *pos, const int *taps, const float *wts, int n, int dim, int sum_mode, cudaStream_t st) {
    launch(kv_pos_add, dim3((unsigned)GRID((size_t)n * dim, 256)), 256, 0, st, h, pos, taps, wts, n, dim, sum_mode);
}

template <int kFma, int kThreads>
static void qv_ln(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, int swap, cudaStream_t st) {
    if (swap) launch(kv_layernorm<kFma, kThreads, 1>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim);
    else launch(kv_layernorm<kFma, kThreads, 0>, dim3((unsigned)n), kThreads, 0, st, y, x, w, b, dim);
}
template <int kFma>
static void qv_ln_t(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, int threads, int swap, cudaStream_t st) {
    if (threads == 128) qv_ln<kFma, 128>(y, x, w, b, n, dim, swap, st);
    else if (threads == 256) qv_ln<kFma, 256>(y, x, w, b, n, dim, swap, st);
    else if (threads == 512) qv_ln<kFma, 512>(y, x, w, b, n, dim, swap, st);
    else throw std::runtime_error("stbl_qv_layernorm: threads " + std::to_string(threads) + " (128, 256 or 512)");
}
extern "C" void stbl_qv_layernorm(float *y, const float *x, const uint16_t *w, const uint16_t *b, int n, int dim, int fma, int threads, int swap,
                                  cudaStream_t st) {
    if (dim % kLnVec) throw std::runtime_error("stbl_qv_layernorm: dim " + std::to_string(dim));
    if (fma == 1) qv_ln_t<1>(y, x, w, b, n, dim, threads, swap, st);
    else if (fma == 2) qv_ln_t<2>(y, x, w, b, n, dim, threads, swap, st);
    else if (fma == 0) qv_ln_t<0>(y, x, w, b, n, dim, threads, swap, st);
    else throw std::runtime_error("stbl_qv_layernorm: fma " + std::to_string(fma) + " (0, 1 or 2)");
}

extern "C" void stbl_qv_rope_table(float *cosv, float *sinv, const int *rc, const float *inv, int n, int hd, cudaStream_t st) {
    launch(kv_rope_table, dim3((unsigned)GRID((size_t)n * (hd / 2), 256)), 256, 0, st, cosv, sinv, rc, inv, n, hd);
}

extern "C" void stbl_qv_mrope_rows(float *dst, const float *cs, const int *pos3, int rows, int rot, int lh, int lw, cudaStream_t st) {
    if (rows <= 0) return;
    launch(kv_mrope_rows, dim3((unsigned)GRID((size_t)rows * (rot / 2), 256)), 256, 0, st, dst, cs, pos3, rows, rot, lh, lw);
}

extern "C" void stbl_qv_embed_rows(float *X, const uint16_t *src, int n, int dim, int hc, cudaStream_t st) {
    if (n <= 0) return;
    launch(kv_embed_rows, dim3((unsigned)GRID((size_t)n * dim, 256)), 256, 0, st, X, src, n, dim, hc);
}

extern "C" void stbl_qv_gelu(float *x, size_t count, int erf_form, int fma, cudaStream_t st) {
    const dim3 grid((unsigned)GRID(count, 256));
    if (erf_form) launch(kv_gelu<1, 0>, grid, 256, 0, st, x, count);
    else if (fma) launch(kv_gelu<0, 1>, grid, 256, 0, st, x, count);
    else launch(kv_gelu<0, 0>, grid, 256, 0, st, x, count);
}

extern "C" void stbl_qv_rope(float *qkv, const float *cosv, const float *sinv, int n, int heads, int hd, cudaStream_t st) {
    launch(kv_rope, dim3((unsigned)GRID((size_t)n * heads * hd, 256)), 256, 0, st, qkv, cosv, sinv, n, heads, hd);
}

extern "C" void stbl_qv_attention(float *o, const float *qkv, const int *cu, int segs, int n, int heads, int hd, int pbf, cudaStream_t st) {
    if (hd > 96 || hd <= 0) throw std::runtime_error("stbl_qv_attention: head dim " + std::to_string(hd));
    const float scale = (float)(1.0 / sqrt((double)hd));
    if (pbf) launch(kv_attention<1>, dim3((unsigned)(n * heads)), 32, 0, st, o, qkv, cu, segs, heads, hd, scale);
    else launch(kv_attention<0>, dim3((unsigned)(n * heads)), 32, 0, st, o, qkv, cu, segs, heads, hd, scale);
}
