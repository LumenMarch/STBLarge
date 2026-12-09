// Qwen3.8-Flash-Next: QSA, the full-attention layers' sparse GQA (24 query heads on 2 KV heads of 256, partial RoPE on the first
// 64 dims, a sigmoid output gate) and its indexer (4 heads of 128; the mean of every 4 raw keys normed and rotated at the group's
// start; the top 512 groups by sum over heads of relu(q . K) / sqrt(128), plus the partial tail). Two forms
// (models/qwen4_exp/kq_dense_dev.cuh): kVllm as the 4-bit checkpoint is served (vLLM models/qwen3_8_flash_next/nvidia/qsa.py and
// indexer_qsa.py; Inductor's fused q / k norm and RoPE of the compile cache; reshape_and_cache_flash's FP8 write; b12x
// attention/qsa/_kernels.py's indexer, _score_cute.py's scores and the selection's order), kHf as Transformers runs it
// (modeling_qwen4_exp.py 724-1010). The indexer's arithmetic is the same in both (b12x mirrors the eager rounding points). The
// attention's own sums (b12x's split tiles, online softmax and merge; torch's matmuls) are not reproduced by kq_qsa_attn: it
// runs over the selected tokens in ascending order with each form's rounding points. With a split count (kVllm, FP8 caches)
// kq_qsa_split / kq_qsa_merge run b12x's tiles, MMAs, online softmax and merge instead (models/qwen4_exp/kq_qsa_split.cuh),
// and the selection keeps b12x's column order (the chosen groups by score, then the tail). The BF16 checkpoint's default
// attention is Transformers' sdpa: kq_qsa_sdpa runs torch's memory-efficient kernel's key blocks, MMAs and online softmax
// (models/qwen4_exp/kq_qsa_sdpa.cuh); kq_qsa_attn's kHf instance is the eager attention. A compile unit.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"
#include "models/qwen4_exp/kq_qsa_split.cuh"
#include "models/qwen4_exp/kq_qsa_sdpa.cuh"

#include <stdexcept>

namespace {

// The query heads kQh are the Transformers forms' template parameter (KQ_QH: 24 for Qwen3.8-Flash-Next, 16 for Qwen4-35B-A3B); the
// 4-bit checkpoint's forms (kVllm, the split tiles and merge) are built for its 24 (kQhVllm).
constexpr int kQhVllm = 24, kKvh = 2, kHd = 256, kRot = 64, kHalf = kRot / 2;  // the table cs holds [pos][cos 32 | sin 32]
constexpr int kIh = 4, kId = 128, kIdxRow = kIh * kId + kId;               // index_qk_proj: q [4][128] | k 128
constexpr int kTopG = 512, kSelCap = KQ_SEL_CAP;                          // groups chosen; QwState's sel row (kQwSelCap)
constexpr float kIdxScale = 0.0883883461356163f;                          // fp32(1 / sqrt(128)) (_score_cute.py:58, 169)
// the split form's tiles cover every count a row can hold: 2,051 and the draft head's 6 appended positions
static_assert(qsa::kTiles * qsa::kTile >= kTopG * 4 + 3 + 6 && kSelCap >= kTopG * 4 + 3 + 6, "a QSA selection row outgrows its tiles");
// The attention's forms past kVllm / kHf (QwRound::rope 2 and the kernel test's 3, 4): Transformers' default sdpa with the
// output update's multiply-add as kq_qsa_sdpa.cuh's kEpi 0 (2), 1 (3) or 2 (4); the q / k RoPE as kHf.
constexpr int kHfSdpa = 2, kHfSdpaB = 3, kHfSdpaC = 4;

__device__ __forceinline__ float cs_cos(const float *cs, int p, int i) { return bf16r(cs[(size_t)p * kRot + i]); }
__device__ __forceinline__ float cs_sin(const float *cs, int p, int i) { return bf16r(cs[(size_t)p * kRot + kHalf + i]); }

// The eager BF16 RoPE (modeling 724-728, 754-756; b12x _kernels.py:492-495 rounds the same three times): x the normed BF16
// head, element i of the first 64 at position p.
__device__ __forceinline__ float rope_bf16(const float *x, int i, const float *cs, int p) {
    const int k = i % kHalf;
    const float c = cs_cos(cs, p, k), s = cs_sin(cs, p, k);
    if (i < kHalf) return bf16r(__fadd_rn(bf16r(__fmul_rn(x[i], c)), bf16r(__fmul_rn(-x[i + kHalf], s))));
    return bf16r(__fadd_rn(bf16r(__fmul_rn(x[i], c)), bf16r(__fmul_rn(x[i - kHalf], s))));
}

// Block (head: 0..23 query, 24..25 key; position j), 256 threads (dim d). The (1 + w) RMSNorm of the head (rsqrt(sum / 256 +
// 1e-6), / 256 exact), then RoPE on the first 64 dims at pos0 + j. kVllm (Inductor's fused kernel, the compile cache's e2/
// ce2ln5...py:43-241): the normed value stays fp32, out_i = fma(n_i, c, -(n_{i+32} s)), out_{i+32} = fma(n_{i+32}, c, n_i s)
// (fp fusion; cos / sin BF16), one rounding; kHf: the norm rounded to BF16, then the eager BF16 RoPE. The gate (the second half
// of each query head's 512) is copied.
template <int M, int kQh>
__global__ void __launch_bounds__(256) kq_qk_post(float *q, float *gate, float *k, const float *qraw, const float *kraw,
                                                  const uint16_t *qn_w, const uint16_t *kn_w, const float *cs, int pos0, int lc, int lp) {
    pdl_wait();
    __shared__ float sh[8], nv[kHd];
    const int h = blockIdx.x, j = blockIdx.y, d = threadIdx.x, p = j == lc ? lp : pos0 + j;
    const bool isq = h < kQh;
    const float x = isq ? qraw[((size_t)j * kQh + h) * 2 * kHd + d] : kraw[((size_t)j * kKvh + h - kQh) * kHd + d];
    if (isq) gate[((size_t)j * kQh + h) * kHd + d] = qraw[((size_t)j * kQh + h) * 2 * kHd + kHd + d];
    const float ss = block_sum256(__fmul_rn(x, x), sh);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kHd), 1e-6f));
    const float n0 = __fmul_rn(__fmul_rn(x, r), __fadd_rn(1.f, bfw((isq ? qn_w : kn_w)[d])));
    nv[d] = M == kVllm ? n0 : bf16r(n0);
    __syncthreads();
    float out = nv[d];
    if (d < kRot) {
        if (M == kVllm) {
            const int i = d % kHalf;
            const float c = cs_cos(cs, p, i), s = cs_sin(cs, p, i);
            out = d < kHalf ? __fmaf_rn(nv[d], c, -__fmul_rn(nv[d + kHalf], s)) : __fmaf_rn(nv[d], c, __fmul_rn(nv[d - kHalf], s));
        } else {
            out = rope_bf16(nv, d, cs, p);
        }
    }
    float *dst = isq ? q + ((size_t)j * kQh + h) * kHd : k + ((size_t)j * kKvh + h - kQh) * kHd;
    dst[d] = bf16r(out);
}

// k (normed, rotated) and v of n positions into the caches [ctx][2][256]: FP8 E4M3 by float / scale 1.0 with
// __NV_SATFINITE (vLLM's reshape_and_cache_flash "fp8"), else BF16.
template <bool kFp8>
__global__ void kq_kv_write(void *kc, void *vc, const float *k, const float *v, int pos0, int cnt) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    const size_t at = (size_t)pos0 * kKvh * kHd + i;
    if (kFp8) {
        ((uint8_t *)kc)[at] = (uint8_t)__nv_cvt_float_to_fp8(k[i], __NV_SATFINITE, __NV_E4M3);
        ((uint8_t *)vc)[at] = (uint8_t)__nv_cvt_float_to_fp8(v[i], __NV_SATFINITE, __NV_E4M3);
    } else {
        ((uint16_t *)kc)[at] = bf16bits(k[i]);
        ((uint16_t *)vc)[at] = bf16bits(v[i]);
    }
}

// The (1 + w) RMSNorm of a 128-value row into BF16 (rsqrt(sum / 128 + 1e-6), exact / 128; b12x _kernels.py:430-439, 727-734;
// modeling 805-812, 856-858), then the eager BF16 RoPE at p. Block of 128 threads (dim d); the result for d.
__device__ __forceinline__ float idx_norm_rope(float x, const uint16_t *w, const float *cs, int p, float *sh, float *nv) {
    const float ss = block_sum<4>(__fmul_rn(x, x), sh);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kId), 1e-6f));
    const int d = threadIdx.x;
    nv[d] = bf16r(__fmul_rn(__fmul_rn(x, r), __fadd_rn(1.f, bfw(w[d]))));
    __syncthreads();
    const float o = d < kRot ? rope_bf16(nv, d, cs, p) : nv[d];
    __syncthreads();
    return o;
}

// Block (head 0..3, or 4: the raw key; position j), 128 threads.
__global__ void __launch_bounds__(128) kq_idx_post(float *iq, uint16_t *ik, const float *qkraw, const uint16_t *qn_w,
                                                   const float *cs, int pos0, int lc, int lp) {
    pdl_wait();
    __shared__ float sh[4], nv[kId];
    const int h = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
    const float x = qkraw[(size_t)j * kIdxRow + h * kId + d];
    if (h == kIh) {
        ik[(size_t)(pos0 + j) * kId + d] = bf16bits(x);
        return;
    }
    iq[((size_t)j * kIh + h) * kId + d] = idx_norm_rope(x, qn_w, cs, j == lc ? lp : pos0 + j, sh, nv);
}

// Group g0 + blockIdx.x: bf16((0 + k0 + k1 + k2 + k3) / 4) per dim (fp32, token order; b12x _kernels.py:694-725; torch's
// .float().mean(1)), normed, rotated at 4 g, into gk[blockIdx.x].
__global__ void __launch_bounds__(128) kq_idx_pool(float *gk, const uint16_t *ik, const uint16_t *norm_w, const float *cs, int g0) {
    pdl_wait();
    __shared__ float sh[4], nv[kId];
    const int g = g0 + blockIdx.x, d = threadIdx.x;
    float tot = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) tot = __fadd_rn(tot, bfw(ik[(size_t)(4 * g + t) * kId + d]));
    gk[(size_t)blockIdx.x * kId + d] = idx_norm_rope(bf16r(__fmul_rn(tot, 0.25f)), norm_w, cs, 4 * g, sh, nv);
}

// The scores of position pos0 + j's visible groups g < (pos0 + j + 1) / 4: per head the dot of iq and gk (lane l sums dims
// l, l + 32, l + 64, l + 96 in order, then the butterfly), relu, the heads added in order from 0, times fp32(1 / sqrt(128))
// (_score_cute.py:158-169; modeling 863-866). A warp a group, 8 a block; score [n][gcap].
__global__ void __launch_bounds__(256) kq_idx_score(float *score, const float *iq, const float *gk, int pos0, int gcap, int lc, int lp) {
    pdl_wait();
    __shared__ float qs[kIh * kId];
    const int j = blockIdx.y, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < kIh * kId; i += 256) qs[i] = iq[(size_t)j * kIh * kId + i];
    __syncthreads();
    const int g = blockIdx.x * 8 + (threadIdx.x >> 5), G = ((j == lc ? lp : pos0 + j) + 1) / 4;
    if (g >= G) return;
    const float *kr = gk + (size_t)g * kId;
    float kv[4];
#pragma unroll
    for (int e = 0; e < 4; e++) kv[e] = kr[lane + 32 * e];
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIh; h++) {
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) a = __fadd_rn(a, __fmul_rn(qs[h * kId + lane + 32 * e], kv[e]));
        sc = __fadd_rn(sc, fmaxf(bfly_sum(a), 0.f));
    }
    if (lane == 0) score[(size_t)j * gcap + g] = __fmul_rn(sc, kIdxScale);
}

// Inclusive count of the flags before and at each thread of a 1024-thread block; the block's total into *tot.
__device__ __forceinline__ int block_scan(bool f, int *wsum, int *tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const unsigned b = __ballot_sync(0xffffffffu, f);
    const int in = __popc(b & (0xffffffffu >> (31 - lane)));
    if (lane == 31) wsum[w] = in;
    __syncthreads();
    if (w == 0) {
        int v = wsum[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += u;
        }
        wsum[lane] = v;  // inclusive over warps
    }
    __syncthreads();
    const int r = in + (w ? wsum[w - 1] : 0);
    if (threadIdx.x == 0) *tot = wsum[31];
    __syncthreads();
    return r;
}

// Position pos0 + j (block, 1024 threads): its G visible groups, the top min(512, G) by score (ties: the smaller group, as
// b12x's stabilized order keeps them, _kernels.py:1077-1263), expanded in ascending order, then the tail 4 G .. p, into sel[j],
// the count into nsel[j]. Radix select over the score bits (scores are >= 0, so the bits order them), most significant byte
// first: the 512th largest score T and how many equal to T are taken (the smallest groups first). kOrder: the chosen groups
// in b12x's column order instead (score descending, then the smaller group: _copy_stable_topk_kernel's sort, every visible
// group scored), the tail after them.
template <bool kOrder>
__global__ void __launch_bounds__(1024) kq_idx_select(int *sel, int *nsel, const float *score, int pos0, int gcap, int lc, int lp) {
    pdl_wait();
    __shared__ int hist[256], wsum[32], tot, cut;
    __shared__ unsigned pref;
    __shared__ uint32_t ou[kOrder ? kTopG : 1];
    __shared__ int og[kOrder ? kTopG : 1];
    const int j = blockIdx.x, p = j == lc ? lp : pos0 + j, G = (p + 1) / 4, t = threadIdx.x;
    const float *sc = score + (size_t)j * gcap;
    int *out = sel + (size_t)j * kSelCap;
    unsigned prefix = 0, mask = 0;
    int need = kTopG;
    if (G > kTopG) {
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            for (int g = t; g < G; g += 1024) {
                const unsigned u = __float_as_uint(sc[g]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255], 1);
            }
            __syncthreads();
            if (t == 0) {
                int above = 0, dg = 255;
                for (; dg > 0 && above + hist[dg] < need; dg--) above += hist[dg];
                cut = need - above;
                pref = prefix | ((unsigned)dg << shift);
            }
            __syncthreads();
            need = cut, prefix = pref, mask |= 255u << shift;
            __syncthreads();
        }
    }
    int base = 0, eq0 = 0;
    for (int g0 = 0; g0 < G; g0 += 1024) {
        const int g = g0 + t;
        bool take = g < G;
        if (G > kTopG) {
            const unsigned u = g < G ? __float_as_uint(sc[g]) : 0u;
            const bool eq = g < G && u == prefix;
            const int er = block_scan(eq, wsum, &tot) - 1 + eq0;  // equals before this one
            eq0 += tot;
            take = g < G && (u > prefix || (eq && er < need));
        }
        const int at = block_scan(take, wsum, &tot) - 1 + base;
        if (take && kOrder) ou[at] = __float_as_uint(sc[g]), og[at] = g;
        else if (take)
#pragma unroll
            for (int e = 0; e < 4; e++) out[4 * at + e] = 4 * g + e;
        base += tot;
    }
    if (kOrder) {
        __syncthreads();
        for (int i = t; i < base; i += 1024) {
            const int at = qsa::rank(ou, og, base, i);
#pragma unroll
            for (int e = 0; e < 4; e++) out[4 * at + e] = 4 * og[i] + e;
        }
    }
    for (int e = 4 * G + t; e <= p; e += 1024) out[4 * base + e - 4 * G] = e;
    if (t == 0) nsel[j] = 4 * base + p + 1 - 4 * G;
}

// Block (query head h, position j), 256 threads. Scores over the selected tokens (ascending; a warp a token, lane l the dims
// l + 32 i in order, then the butterfly), the softmax, the values, the gate. kVllm (b12x's sparse GQA: FP8 K / V decoded
// exactly, the scale 1/16 log2e on the scores, ex2.approx, P rounded to BF16 before P V with the sum over the unrounded P,
// O times rcp.approx(sum), BF16; Inductor's gate bf16(o sigmoid(gate)), the compile cache's 7j/c7jf6h...py:20-27); kHf (eager:
// BF16 logits times 1/16, fp32 softmax, P BF16, P V BF16; the gate bf16(o bf16(sigmoid(gate))), modeling 914-920, 1007).
template <int M, bool kFp8, int kQh>
__global__ void __launch_bounds__(256) kq_qsa_attn(float *o, const float *q, const float *gate, const void *kc, const void *vc,
                                                   const int *sel, const int *nsel, int pos0) {
    pdl_wait();
    __shared__ float qs[kHd], pr[kSelCap], sh[8];
    const int h = blockIdx.x, j = blockIdx.y, kv = h / (kQh / kKvh), t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int ns = nsel[j];
    const int *sl = sel + (size_t)j * kSelCap;
    qs[t] = q[((size_t)j * kQh + h) * kHd + t];
    __syncthreads();
    auto kvv = [&](const void *c, int tok, int d) {
        const size_t at = ((size_t)tok * kKvh + kv) * kHd + d;
        return kFp8 ? e4m3_value(((const uint8_t *)c)[at]) : bfw(((const uint16_t *)c)[at]);
    };
    for (int i = w; i < ns; i += 8) {
        const int tok = sl[i];
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < kHd / 32; e++) a = __fadd_rn(a, __fmul_rn(qs[lane + 32 * e], kvv(kc, tok, lane + 32 * e)));
        a = bfly_sum(a);
        if (lane == 0) pr[i] = M == kVllm ? a : __fmul_rn(bf16r(a), 0.0625f);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = t; i < ns; i += 256) mx = fmaxf(mx, pr[i]);
    mx = warp_max(mx);
    if (lane == 0) sh[w] = mx;
    __syncthreads();
    mx = sh[0];
    for (int i = 1; i < 8; i++) mx = fmaxf(mx, sh[i]);
    __syncthreads();
    constexpr float kSl2 = 1.4426950408889634f * 0.0625f;  // fp32(log2e) / 16
    float ps = 0.f;
    for (int i = t; i < ns; i += 256) {
        const float e = M == kVllm ? ex2_approx(__fsub_rn(__fmul_rn(pr[i], kSl2), __fmul_rn(mx, kSl2))) : expf(__fsub_rn(pr[i], mx));
        pr[i] = e;
        ps = __fadd_rn(ps, e);
    }
    const float l = block_sum256(ps, sh);
    float acc = 0.f;
    for (int i = 0; i < ns; i++) {
        const float P = bf16r(M == kVllm ? pr[i] : __fdiv_rn(pr[i], l));
        acc = __fadd_rn(acc, __fmul_rn(P, kvv(vc, sl[i], t)));
    }
    const float ov = bf16r(M == kVllm ? __fmul_rn(acc, rcp_approx(l)) : acc);
    const size_t at = ((size_t)j * kQh + h) * kHd + t;
    o[at] = M == kVllm ? bf16r(__fmul_rn(ov, sig_triton(gate[at]))) : bf16r(__fmul_rn(ov, bf16r(sig_torch(gate[at]))));
}

// One mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 onto c (lane g = lane / 4, t = lane % 4: a0 (row g, k 2t..2t+1),
// a1 (row g + 8), a2 (row g, k 2t + 8..), a3 (row g + 8, k 2t + 8..); b0 (k 2t.., column g), b1 (k 2t + 8..); c0 / c1 (row g,
// columns 2t, 2t + 1), c2 / c3 (row g + 8)); the lower k in the low half of a register.
__device__ __forceinline__ void mma16816(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pair16(uint16_t lo, uint16_t hi) { return (uint32_t)lo | (uint32_t)hi << 16; }
__device__ __forceinline__ uint32_t ld32(const uint16_t *p) { return *(const uint32_t *)p; }

constexpr int kSs = kHd + 8;  // shared rows of 256 BF16 values, padded

// b12x's sparse GQA for one (position j, head block, split): kG query heads (1: head blockIdx.y; 12: the q heads of kv head
// blockIdx.y, which share its K / V reads) over the split's tiles of the selection (models/qwen4_exp/kq_qsa_split.cuh). 128
// threads: warp 0 the scores and the online softmax (MMA rows = the block's heads, the others zero and -inf), all four warps
// P V (warp w the dims 64 w ..). Tiles at or past nsel are skipped; when a split has some, their only effect in the reference
// (O = MMA(0, 0, O), the row scale and sum unchanged) is applied once. splits > 1: the fp32 partial O / sum and the log-sum-exp
// into part [n][splits][24][256] and lse [n][splits][24]; 1: o = bf16(bf16(O / sum) sigmoid(gate)) (Inductor's gate).
template <bool kFma, int kG>
__global__ void __launch_bounds__(128) kq_qsa_split(float *part, float *lse, float *o, const float *q, const float *gate,
                                                    const uint8_t *kc, const uint8_t *vc, const int *sel, const int *nsel, int splits) {
    pdl_wait();
    constexpr int kQh = kQhVllm;
    __shared__ __align__(16) uint16_t qs[qsa::kRows * kSs], ks[qsa::kTile * kSs], vs[qsa::kTile * kSs], ps[qsa::kRows * 40];
    __shared__ float rs[qsa::kRows];
    __shared__ int tok[qsa::kTile];
    const int j = blockIdx.x, split = blockIdx.z, t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, qd = lane & 3;
    const int h0 = blockIdx.y * kG, kv = h0 / (kQh / kKvh), ns = nsel[j];
    const int *sl = sel + (size_t)j * kSelCap;
    for (int i = t; i < qsa::kRows * kHd; i += 128) {
        const int r = i / kHd, d = i % kHd;
        qs[r * kSs + d] = r < kG ? bf16bits(q[((size_t)j * kQh + h0 + r) * kHd + d]) : 0;
    }
    float acc[32], mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    const int nt = qsa::tiles_of(split, splits);
    int done = 0;
    for (; done < nt; done++) {
        const int c0 = qsa::tile_at(split, splits, done) * qsa::kTile;
        if (c0 >= ns) break;
        const bool first = done == 0;
        if (t < qsa::kTile) tok[t] = c0 + t < ns ? sl[c0 + t] : -1;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; it++) {  // K and V rows as BF16 (FP8 E4M3 decodes exactly); 16 bytes a read, zeros past nsel
            const int lin = t + 128 * it, r = lin >> 4, ch = lin & 15, tk = tok[r];
            uint4 kx = {0, 0, 0, 0}, vx = {0, 0, 0, 0};
            if (tk >= 0) {
                kx = *(const uint4 *)(kc + ((size_t)tk * kKvh + kv) * kHd + ch * 16);
                vx = *(const uint4 *)(vc + ((size_t)tk * kKvh + kv) * kHd + ch * 16);
            }
            const uint32_t kw[4] = {kx.x, kx.y, kx.z, kx.w}, vw[4] = {vx.x, vx.y, vx.z, vx.w};
#pragma unroll
            for (int b = 0; b < 16; b++) {
                ks[r * kSs + ch * 16 + b] = bf16bits(e4m3_value((uint8_t)(kw[b >> 2] >> (8 * (b & 3)))));
                vs[r * kSs + ch * 16 + b] = bf16bits(e4m3_value((uint8_t)(vw[b >> 2] >> (8 * (b & 3)))));
            }
        }
        __syncthreads();
        if (w == 0) {
            float c[4][4] = {};
#pragma unroll
            for (int kk = 0; kk < kHd / 16; kk++) {
                const int k0 = kk * 16 + 2 * qd;
                const uint32_t a0 = ld32(qs + g * kSs + k0), a1 = ld32(qs + (g + 8) * kSs + k0);
                const uint32_t a2 = ld32(qs + g * kSs + k0 + 8), a3 = ld32(qs + (g + 8) * kSs + k0 + 8);
#pragma unroll
                for (int nb = 0; nb < 4; nb++)
                    mma16816(c[nb], a0, a1, a2, a3, ld32(ks + (8 * nb + g) * kSs + k0), ld32(ks + (8 * nb + g) * kSs + k0 + 8));
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float v[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    v[i] = c[i >> 1][2 * r + (i & 1)];
                    if (g + 8 * r >= kG || c0 + qsa::col(qd, i) >= ns) v[i] = -INFINITY;
                }
                float m = qsa::tmax(v, mx[r], first);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                const float prev = mx[r];
                mx[r] = m;
                const float sc = qsa::texp<kFma>(v, m, prev, sum[r], first);
#pragma unroll
                for (int i = 0; i < 8; i++) ps[(g + 8 * r) * 40 + qsa::col(qd, i)] = bf16bits(v[i]);
                if (qd == 0) rs[g + 8 * r] = sc;
            }
        }
        __syncthreads();
        if (!first)
#pragma unroll
            for (int i = 0; i < 32; i++) acc[i] = __fmul_rn(acc[i], rs[g + 8 * ((i >> 1) & 1)]);
#pragma unroll
        for (int kk = 0; kk < qsa::kTile / 16; kk++) {
            const int k0 = kk * 16 + 2 * qd;
            const uint32_t a0 = ld32(ps + g * 40 + k0), a1 = ld32(ps + (g + 8) * 40 + k0);
            const uint32_t a2 = ld32(ps + g * 40 + k0 + 8), a3 = ld32(ps + (g + 8) * 40 + k0 + 8);
#pragma unroll
            for (int nb = 0; nb < 8; nb++) {
                const int d = 64 * w + 8 * nb + g;
                mma16816(acc + 4 * nb, a0, a1, a2, a3, pair16(vs[k0 * kSs + d], vs[(k0 + 1) * kSs + d]),
                         pair16(vs[(k0 + 8) * kSs + d], vs[(k0 + 9) * kSs + d]));
            }
        }
        __syncthreads();
    }
    if (done > 0 && done < nt)
#pragma unroll
        for (int nb = 0; nb < 8; nb++) mma16816(acc + 4 * nb, 0u, 0u, 0u, 0u, 0u, 0u);
    if (w == 0) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            float s = __fadd_rn(sum[r], __shfl_xor_sync(0xffffffffu, sum[r], 1));
            s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
            float scale, l;
            qsa::finish<kFma>(s, mx[r], scale, l);
            const int hr = g + 8 * r;
            if (qd == 0) rs[hr] = scale;
            if (qd == 0 && hr < kG && splits > 1) lse[((size_t)j * splits + split) * kQh + h0 + hr] = l;
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const int hr = g + 8 * ((i >> 1) & 1), d = 64 * w + 8 * (i >> 2) + 2 * qd + (i & 1);
        if (hr >= kG) continue;
        const float x = __fmul_rn(acc[i], rs[hr]);
        if (splits > 1) {
            part[(((size_t)j * splits + split) * kQh + h0 + hr) * kHd + d] = x;
        } else {
            const size_t at = ((size_t)j * kQh + h0 + hr) * kHd + d;
            o[at] = bf16r(__fmul_rn(bf16r(x), sig_triton(gate[at])));
        }
    }
}

// b12x's _SparseGqaMergeKernel for (head blockIdx.x, position blockIdx.y), then Inductor's gate: o = bf16(bf16(sum_s w_s
// part_s / sum_s w_s) sigmoid(gate)) in the reference's order (models/qwen4_exp/kq_qsa_split.cuh). 128 threads, dims t, t + 128.
template <bool kFma>
__global__ void __launch_bounds__(128) kq_qsa_merge(float *o, const float *part, const float *lse, const float *gate, int splits) {
    pdl_wait();
    constexpr int kQh = kQhVllm;
    __shared__ float w[64], inv;
    const int h = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    if (t == 0) {
        float l[64];
        for (int s = 0; s < splits; s++) l[s] = lse[((size_t)j * splits + s) * kQh + h];
        inv = qsa::merge_weights(l, splits, w);
    }
    __syncthreads();
    for (int d = t; d < kHd; d += 128) {
        float tp[32];
        const float *p = part + ((size_t)j * splits * kQh + h) * kHd + d;
#pragma unroll
        for (int l = 0; l < 32; l++) tp[l] = qsa::merge_pair<kFma>(l, splits, p, (size_t)kQh * kHd, w);
        const float x = qsa::merge_tree(tp, inv);
        const size_t at = ((size_t)j * kQh + h) * kHd + d;
        o[at] = bf16r(__fmul_rn(x, sig_triton(gate[at])));
    }
}

// One mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 onto c (CUTLASS's Sm80 BF16 instruction shape 16 x 8 x 8; lane g =
// lane / 4, t = lane % 4: a0 (row g, k 2t..2t+1), a1 (row g + 8); b0 (k 2t.., column g); c as mma16816).
__device__ __forceinline__ void mma1688(float *c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// The Transformers sdpa form of the BF16 checkpoint (models/qwen4_exp/kq_qsa_sdpa.cuh): block (position j, kv head blockIdx.y),
// 128 threads; MMA rows = the kv head's 12 query heads (rows 12..15 zero), as one query position's call packs them. The
// selection (ascending) is taken a key block (128 keys of the cache) at a time; the call's last key is the position itself
// (one position a call, as the reference decodes). Per block: its selected tokens' K rows into shared memory 32 keys a piece
// (zeros elsewhere), warp w the scores of the piece's 8 columns 8 w.. (32 chained MMAs); the softmax step with 8 threads a
// row (each 16 columns: lane q's of 2 warp column blocks); P V with warp w the dims 64 w .. 64 w + 63; the fp32 output in
// registers between blocks. Then o = bf16(bf16(D) bf16(sigmoid(gate))) (modeling 1007).
template <int kEpi, int kQh>
__global__ void __launch_bounds__(128) kq_qsa_sdpa(float *o, const float *q, const float *gate, const uint16_t *kc, const uint16_t *vc,
                                                   const int *sel, const int *nsel, int pos0, int lc, int lp) {
    pdl_wait();
    constexpr int kS = kHd + 8, kP = qsdpa::kBlock + 8, kX = qsdpa::kBlock + 4;
    static_assert(kQh % kKvh == 0 && kQh / kKvh <= 16, "a kv head's query heads in the 16 MMA rows");
    __shared__ __align__(16) uint16_t qs[16 * kS], kv[32 * kS], ps[16 * kP];
    __shared__ float xs[16 * kX], rsc[16], ssum[16];
    __shared__ int tok[qsdpa::kBlock];
    const int j = blockIdx.x, kvh = blockIdx.y, t = threadIdx.x, lane = t & 31, w = t >> 5, g = lane >> 2, qd = lane & 3;
    const int p = j == lc ? lp : pos0 + j, ns = nsel[j], last = p / qsdpa::kBlock, own = j == lc ? pos0 + j : p;  // own: p's cache row
    const int *sl = sel + (size_t)j * kSelCap;
    for (int i = t; i < 16 * kHd; i += 128) {
        const int r = i / kHd, d = i % kHd;
        qs[r * kS + d] = r < kQh / kKvh ? bf16bits(q[((size_t)j * kQh + kvh * (kQh / kKvh) + r) * kHd + d]) : 0;
    }
    const int rr = t >> 3, u = t & 7;  // the softmax step: row rr, lane u of its 8
    float m = -INFINITY, s = 0.f;      // the row's running max and sum (the 8 lanes of a row keep the same)
    float D[32];
#pragma unroll
    for (int i = 0; i < 32; i++) D[i] = 0.f;
    if (t < 16) ssum[t] = 0.f;
    int i0 = 0, done = -1;
    auto load_rows = [&](const uint16_t *c, int pc) {  // the piece's 32 rows of the cache, zeros for keys not selected
        for (int lin = t; lin < 32 * 32; lin += 128) {
            const int r = lin >> 5, ch = lin & 31, tk = tok[32 * pc + r];
            uint4 x = {0, 0, 0, 0};
            if (tk >= 0) x = *(const uint4 *)(c + ((size_t)(tk == p ? own : tk) * kKvh + kvh) * kHd + ch * 8);
            *(uint4 *)(kv + r * kS + ch * 8) = x;
        }
    };
    while (i0 < ns) {
        const int T = sl[i0] / qsdpa::kBlock;
        int i1 = i0;
        while (i1 < ns && sl[i1] / qsdpa::kBlock == T) i1++;
        __syncthreads();
        tok[t] = -1;
        __syncthreads();
        for (int i = i0 + t; i < i1; i += 128) tok[sl[i] - T * qsdpa::kBlock] = sl[i];
        __syncthreads();
        for (int pc = 0; pc < 4; pc++) {  // the scores
            if (!__syncthreads_or(tok[32 * pc + lane] >= 0)) {
                for (int i = t; i < 16 * 32; i += 128) xs[(i >> 5) * kX + 32 * pc + (i & 31)] = -INFINITY;
                continue;
            }
            load_rows(kc, pc);
            __syncthreads();
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            const int col0 = 32 * pc + 8 * w;
            const bool any = __any_sync(0xffffffffu, tok[col0 + (lane & 7)] >= 0);
            if (any)
#pragma unroll 8
                for (int kk = 0; kk < kHd / qsdpa::kStep; kk++) {
                    const int k0 = kk * qsdpa::kStep + 2 * qd;
                    mma1688(c, ld32(qs + g * kS + k0), ld32(qs + (g + 8) * kS + k0), ld32(kv + (8 * w + g) * kS + k0));
                }
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int col = col0 + 2 * qd + (e & 1);
                xs[(g + 8 * (e >> 1)) * kX + col] = tok[col] >= 0 ? qsdpa::logit(c[e]) : -INFINITY;
            }
            __syncthreads();
        }
        __syncthreads();
        {  // the softmax step: lane u holds the columns of quad lanes 2 (u % 2) and 2 (u % 2) + 1 in warp block u / 2
            float *x = xs + rr * kX + 32 * (u >> 1);
            float bm = -INFINITY;
#pragma unroll
            for (int c = 0; c < 32; c++)
                if ((c >> 2 & 1) == (u & 1)) x[c] = qsdpa::ylog2(x[c]), bm = fmaxf(bm, x[c]);
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
            float r, mu;
            qsdpa::rise(m, s, r, mu, bm);
#pragma unroll
            for (int c = 0; c < 32; c++)
                if ((c >> 2 & 1) == (u & 1)) x[c] = qsdpa::pexp(x[c], mu), ps[rr * kP + 32 * (u >> 1) + c] = bf16bits(x[c]);
            const float pair = qsdpa::add(qsdpa::lane_sum(x, 2 * (u & 1)), qsdpa::lane_sum(x, 2 * (u & 1) + 1));
            const float wsum = qsdpa::add(pair, __shfl_xor_sync(0xffffffffu, pair, 1));  // (t0 + t1) + (t2 + t3), either order
            float wb[4];
#pragma unroll
            for (int b = 0; b < 4; b++) wb[b] = __shfl_sync(0xffffffffu, wsum, (lane & ~7) + 2 * b);
            s = qsdpa::block_total(s, wb);
            if (u == 0) rsc[rr] = r, ssum[rr] = s;
        }
        __syncthreads();
        float acc[32];
#pragma unroll
        for (int i = 0; i < 32; i++) acc[i] = 0.f;
        const int keys = min(qsdpa::kBlock, p + 1 - T * qsdpa::kBlock), pieces = (keys + 31) / 32;
        bool skipped = false;
        for (int pc = 0; pc < pieces; pc++) {  // P V
            if (!__syncthreads_or(tok[32 * pc + lane] >= 0)) {
                skipped = true;
                continue;
            }
            load_rows(vc, pc);
            __syncthreads();
            for (int ck = 0; ck < 4; ck++) {
                const int c0 = 32 * pc + 8 * ck;
                if (!__any_sync(0xffffffffu, tok[c0 + (lane & 7)] >= 0)) {
                    skipped = true;
                    continue;
                }
                const uint32_t a0 = ld32(ps + g * kP + c0 + 2 * qd), a1 = ld32(ps + (g + 8) * kP + c0 + 2 * qd);
                const uint16_t *vr = kv + (8 * ck + 2 * qd) * kS;
#pragma unroll
                for (int nb = 0; nb < 8; nb++) {
                    const int d = 64 * w + 8 * nb + g;
                    mma1688(acc + 4 * nb, a0, a1, pair16(vr[d], vr[kS + d]));
                }
            }
            __syncthreads();
        }
        if (skipped)
#pragma unroll
            for (int nb = 0; nb < 8; nb++) mma1688(acc + 4 * nb, 0u, 0u, 0u);
#pragma unroll
        for (int i = 0; i < 32; i++) {
            const int hr = g + 8 * ((i >> 1) & 1);
            D[i] = qsdpa::out_update<kEpi>(acc[i], D[i], rsc[hr], ssum[hr], T == 0, T == last);
        }
        done = T;
        i0 = i1;
    }
    __syncthreads();
    if (done < last)  // the last block had no selected key (or there were none): it only scales (ssum: the sum since)
#pragma unroll
        for (int i = 0; i < 32; i++) D[i] = qsdpa::out_tail<kEpi>(D[i], ssum[g + 8 * ((i >> 1) & 1)]);
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const int hr = g + 8 * ((i >> 1) & 1), d = 64 * w + 8 * (i >> 2) + 2 * qd + (i & 1);
        if (hr >= kQh / kKvh) continue;
        const size_t at = ((size_t)j * kQh + kvh * (kQh / kKvh) + hr) * kHd + d;
        o[at] = bf16r(__fmul_rn(bf16r(D[i]), bf16r(sig_torch(gate[at]))));
    }
}

// _score_cute.py's MMA scores of position pos0 + j's visible groups (lines 81-171): a warp 16 groups (A rows: the pooled keys),
// B the 4 index heads (columns; 4..7 zero), 8 chained m16n8k16 MMAs over the 128 dims from zero, then relu, the heads added
// in order and the scale (qsa::idx_score). A block of 4 warps 64 groups; score [n][gcap].
__global__ void __launch_bounds__(128) kq_idx_score_mma(float *score, const float *iq, const float *gk, int pos0, int gcap) {
    pdl_wait();
    constexpr int kQs = kId + 8;
    __shared__ __align__(16) uint16_t qb[kIh * kQs];
    const int j = blockIdx.y, t = threadIdx.x, lane = t & 31, g = lane >> 2, qd = lane & 3;
    for (int i = t; i < kIh * kId; i += 128) qb[(i / kId) * kQs + i % kId] = bf16bits(iq[(size_t)j * kIh * kId + i]);
    __syncthreads();
    const int G = (pos0 + j + 1) / 4, base = blockIdx.x * 64 + (t >> 5) * 16;
    if (base >= G) return;
    const int r0 = base + g, r1 = r0 + 8;
    auto key = [&](int r, int c) { return r < G ? pair16(bf16bits(gk[(size_t)r * kId + c]), bf16bits(gk[(size_t)r * kId + c + 1])) : 0u; };
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < kId / 16; kk++) {
        const int c = kk * 16 + 2 * qd;
        const uint32_t b0 = g < kIh ? ld32(qb + g * kQs + c) : 0u, b1 = g < kIh ? ld32(qb + g * kQs + c + 8) : 0u;
        mma16816(d, key(r0, c), key(r1, c), key(r0, c + 8), key(r1, c + 8), b0, b1);
    }
#pragma unroll
    for (int part = 0; part < 2; part++) {
        float hv[kIh];
#pragma unroll
        for (int h = 0; h < kIh; h++) hv[h] = __shfl_sync(0xffffffffu, d[2 * part + (h & 1)], (lane & ~3) + h / 2);
        const int r = part ? r1 : r0;
        if (qd == 0 && r < G) score[(size_t)j * gcap + r] = qsa::idx_score(hv);
    }
}

}  // namespace

extern "C" {

void stbl_qw_qk_post(float *q, float *gate, float *k, const float *qraw, const float *kraw, const uint16_t *qn_w, const uint16_t *kn_w,
                     const float *cs, int pos0, int n, int qh, int mode, cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    const dim3 g(qh + kKvh, n);
    if (mode != kVllm) KQ_QH(qh, launch(kq_qk_post<kHf, Q>, g, kHd, 0, st, q, gate, k, qraw, kraw, qn_w, kn_w, cs, pos0, lc, lp));  // both Transformers forms
    else if (qh == kQhVllm) launch(kq_qk_post<kVllm, kQhVllm>, g, kHd, 0, st, q, gate, k, qraw, kraw, qn_w, kn_w, cs, pos0, lc, lp);
    else throw std::runtime_error("stbl_qw_qk_post: the 4-bit checkpoint's form is built for 24 query heads");
}

void stbl_qw_kv_write(void *kc, void *vc, const float *k, const float *v, int pos0, int n, int kv_fp8, int mode, cudaStream_t st) {
    (void)mode;  // kv_fp8 is QwRound::kv_fp8 itself
    const int cnt = n * kKvh * kHd;
    if (n <= 0) return;
    if (kv_fp8) launch(kq_kv_write<true>, GRID(cnt, 256), 256, 0, st, kc, vc, k, v, pos0, cnt);
    else launch(kq_kv_write<false>, GRID(cnt, 256), 256, 0, st, kc, vc, k, v, pos0, cnt);
}

void stbl_qw_idx_post(float *iq, void *ik, const float *qkraw, const uint16_t *qn_w, const float *cs, int pos0, int n, int mode,
                      cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (mode != 0) throw std::runtime_error("stbl_qw_idx_post: the indexer's raw keys are BF16 in both forms (QwRound::idx_key 0)");
    launch(kq_idx_post, dim3(kIh + 1, n), kId, 0, st, iq, (uint16_t *)ik, qkraw, qn_w, cs, pos0, lc, lp);
}

void stbl_qw_idx_pool(float *gk, const void *ik, const uint16_t *norm_w, const float *cs, int g0, int count, int mode, cudaStream_t st) {
    if (count <= 0) return;
    if (mode != 0) throw std::runtime_error("stbl_qw_idx_pool: the indexer's raw keys are BF16 in both forms (QwRound::idx_key 0)");
    launch(kq_idx_pool, count, kId, 0, st, gk, (const uint16_t *)ik, norm_w, cs, g0);
}

void stbl_qw_idx_select(int *sel, int *nsel, float *score, int gcap, const float *iq, const float *gk, int pos0, int n, int ctx_cap,
                        int form, cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (lc >= 0 && (form || lc != n - 1 || lp <= pos0 || lp >= pos0 + lc))
        throw std::runtime_error("stbl_qw_idx_select: a leaf takes form 0, as the last column, at a position of the drafts' after the first");
    if (ctx_cap < kSelCap) throw std::runtime_error("stbl_qw_idx_select: sel rows hold fewer than KQ_SEL_CAP tokens");
    if (form & ~3) throw std::runtime_error("stbl_qw_idx_select: unknown form");
    if (form == 0 && stbl_qw_idx2_on() && stbl_qw_idx2(sel, nsel, score, gcap, iq, gk, pos0, n, st, lc, lp)) return;  // STBL_QW_IDX2 (kernels_idx2.cu)
    const bool order = form & 1;
    const int gmax = (pos0 + n) / 4;  // the last position's visible groups
    if (gmax > kTopG || (order && gmax > 0)) {
        if (!score || gcap < gmax) throw std::runtime_error("stbl_qw_idx_select: the score scratch holds fewer groups than are visible");
        if (form & 2) launch(kq_idx_score_mma, dim3(GRID(gmax, 64), n), 128, 0, st, score, iq, gk, pos0, gcap);
        else launch(kq_idx_score, dim3(GRID(gmax, 8), n), 256, 0, st, score, iq, gk, pos0, gcap, lc, lp);
    }
    if (order) launch(kq_idx_select<true>, n, 1024, 0, st, sel, nsel, (const float *)score, pos0, gcap, lc, lp);
    else launch(kq_idx_select<false>, n, 1024, 0, st, sel, nsel, (const float *)score, pos0, gcap, lc, lp);
}

// STBL_QW_QSA_FMA: the split form's multiply-adds contracted into fma (kFma) by themselves, apart from the other CuTe ports'
// switches; unset or empty, it follows STBL_QW_FMA (the switch of them all; unset 0); "0" or "1", any other value refused.
static int qw_qsa_fma() {
    static const int v = [] {
        const char *e = getenv("STBL_QW_QSA_FMA");
        if (!e || !e[0]) {
            const char *all = getenv("STBL_QW_FMA");
            return all && all[0] ? atoi(all) : 0;
        }
        if (strcmp(e, "0") && strcmp(e, "1")) throw std::runtime_error(std::string("STBL_QW_QSA_FMA=") + e + " is not 0 or 1");
        return e[0] - '0';
    }();
    return v;
}

void stbl_qw_qsa_attn(float *o, const float *q, const float *gate, const void *kc, const void *vc, const int *sel, const int *nsel,
                      int pos0, int n, int qh, int kv_fp8, int mode, int splits, int group, float *ws, cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (lc >= 0 && (splits || (mode != kHfSdpa && mode != kHfSdpaB && mode != kHfSdpaC) || lc != n - 1 || lp <= pos0 || lp >= pos0 + lc))
        throw std::runtime_error("stbl_qw_qsa_attn: a leaf takes the sdpa form, as the last column, at a position of the drafts' after the first");
    if (splits) {
        if (mode != kVllm || !kv_fp8) throw std::runtime_error("stbl_qw_qsa_attn: the split form is the 4-bit checkpoint's (vLLM form, FP8 caches)");
        if (qh != kQhVllm) throw std::runtime_error("stbl_qw_qsa_attn: the split form is built for 24 query heads");
        constexpr int kQh = kQhVllm;
        if (splits != 1 && splits != 16 && splits != 32 && splits != 64) throw std::runtime_error("stbl_qw_qsa_attn: splits must be 1, 16, 32 or 64");
        if (group != 1 && group != kQh / kKvh) throw std::runtime_error("stbl_qw_qsa_attn: group must be 1 or 12");
        if (splits > 1 && !ws) throw std::runtime_error("stbl_qw_qsa_attn: the split form needs its scratch");
        float *part = ws, *lse = ws ? ws + (size_t)n * splits * kQh * kHd : nullptr;
        const dim3 g(n, kQh / group, splits);
        const uint8_t *k8 = (const uint8_t *)kc, *v8 = (const uint8_t *)vc;
        const bool fm = qw_qsa_fma();
        if (group == 1 && fm) launch(kq_qsa_split<true, 1>, g, 128, 0, st, part, lse, o, q, gate, k8, v8, sel, nsel, splits);
        else if (group == 1) launch(kq_qsa_split<false, 1>, g, 128, 0, st, part, lse, o, q, gate, k8, v8, sel, nsel, splits);
        else if (fm) launch(kq_qsa_split<true, 12>, g, 128, 0, st, part, lse, o, q, gate, k8, v8, sel, nsel, splits);
        else launch(kq_qsa_split<false, 12>, g, 128, 0, st, part, lse, o, q, gate, k8, v8, sel, nsel, splits);
        if (splits == 1) return;
        if (fm) launch(kq_qsa_merge<true>, dim3(kQh, n), 128, 0, st, o, (const float *)part, (const float *)lse, gate, splits);
        else launch(kq_qsa_merge<false>, dim3(kQh, n), 128, 0, st, o, (const float *)part, (const float *)lse, gate, splits);
        return;
    }
    if (mode == kHfSdpa || mode == kHfSdpaB || mode == kHfSdpaC) {
        if (kv_fp8) throw std::runtime_error("stbl_qw_qsa_attn: the sdpa form reads BF16 caches");
        const dim3 g(n, kKvh);
        const uint16_t *k16 = (const uint16_t *)kc, *v16 = (const uint16_t *)vc;
        if (stbl_qw_qsa_par_on()) return stbl_qw_qsa_sdpa_par(o, q, gate, k16, v16, sel, nsel, pos0, n, qh, mode - kHfSdpa, st, lc, lp);
        if (mode == kHfSdpa) KQ_QH(qh, launch(kq_qsa_sdpa<0, Q>, g, 128, 0, st, o, q, gate, k16, v16, sel, nsel, pos0, lc, lp));
        else if (mode == kHfSdpaB) KQ_QH(qh, launch(kq_qsa_sdpa<1, Q>, g, 128, 0, st, o, q, gate, k16, v16, sel, nsel, pos0, lc, lp));
        else KQ_QH(qh, launch(kq_qsa_sdpa<2, Q>, g, 128, 0, st, o, q, gate, k16, v16, sel, nsel, pos0, lc, lp));
        return;
    }
    if (mode != kVllm && mode != kHf) throw std::runtime_error("stbl_qw_qsa_attn: unknown form");
    const dim3 g(qh, n);
    if (mode == kHf && kv_fp8) KQ_QH(qh, launch(kq_qsa_attn<kHf, true, Q>, g, kHd, 0, st, o, q, gate, kc, vc, sel, nsel, pos0));
    else if (mode == kHf) KQ_QH(qh, launch(kq_qsa_attn<kHf, false, Q>, g, kHd, 0, st, o, q, gate, kc, vc, sel, nsel, pos0));
    else if (qh != kQhVllm) throw std::runtime_error("stbl_qw_qsa_attn: the 4-bit checkpoint's form is built for 24 query heads");
    else if (kv_fp8) launch(kq_qsa_attn<kVllm, true, kQhVllm>, g, kHd, 0, st, o, q, gate, kc, vc, sel, nsel, pos0);
    else launch(kq_qsa_attn<kVllm, false, kQhVllm>, g, kHd, 0, st, o, q, gate, kc, vc, sel, nsel, pos0);
}

}  // extern "C"
