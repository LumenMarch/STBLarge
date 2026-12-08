// The arithmetic of torch's scaled_dot_product_attention as Transformers' default ("sdpa") runs the BF16 checkpoint's QSA
// attention on this GPU, as functions a host build can run too: models/qwen4_exp/kernels_qsa.cu's kq_qsa_sdpa calls them per
// thread, and a host driver calls the same code to check it against a transcription of the reference.
//
// The call (Transformers integrations/sdpa_attention.py): a boolean mask (the causal mask AND the indexer's selection) and
// scale 1/16; one query position packs the 12 query heads of a kv head as 12 query rows (pack_gqa), more positions repeat the
// kv heads. With a mask, BF16, head_dim 256, sm_121 and no gradient, torch 2.14 picks the memory-efficient backend
// (sdp_utils.cpp select_sdp_backend: flash refuses a mask, cuDNN is not preferred below sm_90 / sm_100's majors and comes after
// math in the default order), whose CUTLASS kernel for head_dim 256 is fmha_cutlassF_bf16_aligned_32x128_gmem_sm80
// (mem_eff_attention/kernel_forward.h: 32 queries and 128 keys a block, 4 warps, m16n8k8 BF16 MMAs, the output kept in fp32
// between key blocks). The boolean mask becomes a BF16 bias of 0 / -inf (attention.cpp convert_boolean_attn_mask).
//
// Per query row and key block T (keys 128 T .. 128 T + 127 of the whole cache, up to the call's last key p):
//   S = Q K^T by 32 chained m16n8k8 BF16 MMAs over dims 8 k .. 8 k + 7 from zero; x = S * (1/16) + bias (masked keys -inf);
//   y = x * fp32(log2e); the block max joins the running max m (a first max past -inf rescales by exp2f(-inf) = 0); a rise
//   rescales the running sum, s *= r = exp2f(m_old - m); p = exp2f(y - m) (exp2f: ex2.approx.f32, no ftz); the block's sum in
//   the accumulator layout's order (a lane's 8 values of a row, columns 2 q, 2 q + 1, 2 q + 8, ... in turn from 0; the quad's
//   4 lanes ((t0 + t1) + (t2 + t3)); then s + W0 + W1 + W2 + W3 over the 4 warps' 32-column blocks); P = bf16(p);
//   O_T = P V by m16n8k8 MMAs over the block's keys 8 at a time from zero (the keys up to 32 ceil(keys in the block / 32));
//   the fp32 output D: block 0 D = O_T, later D = fma(r, D, O_T) (MemoryEfficientAttentionNormalize with alpha 1), the last
//   block alpha = 1 / s (IEEE), D = fma(alpha, O_T, (alpha r) D), rounded to BF16. Which product the compiler fused into the
//   fma is not in the source (`alpha * acc + beta * src` after inlining, alpha a literal 1 before the last block): kEpi 0 as
//   above; 1 the last block fma(alpha r, D, alpha O_T); 2 an explicit fma (a packed multiply-add) that keeps the 1: before the
//   last block D = fma(1, O_T, r D), the last as 0.
// Blocks with no selected key change nothing but a -0 (their p are 0); the kernel visits only the blocks with selected keys and
// the last block, and within a block only the 8-key MMA steps with selected keys (one MMA of zeros stands for the skipped ones,
// as the reference's zero products would turn a -0 sum into +0).
#pragma once
#include "models/qwen4_exp/kq_qsa_split.cuh"

namespace qsdpa {

using qsa::add;
using qsa::bf;
using qsa::div_;
using qsa::fma_;
using qsa::fmx;
using qsa::mul;
using qsa::sub;

constexpr int kBlock = 128, kStep = 8;            // keys a block; keys (and dims) an MMA step
constexpr float kScale = 0.0625f;                  // 1 / sqrt(256)
constexpr float kL2e = 1.4426950408889634074f;     // kernel_forward.h's kLog2e as fp32

// exp2f without fast math: the instruction ex2.approx.f32 (subnormals kept). The host stand-in rounds the exact value once.
#ifdef __CUDA_ARCH__
QSA_HD float ex2f(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
#else
QSA_HD float ex2f(float x) { return (float)exp2((double)x); }
#endif

// The host's stand-in for one m16n8k8 BF16 MMA element: c + sum of 8 exact products, in double, rounded once.
QSA_HD float mma8_host(float c, const float *a, const float *b) {
    double s = 0.0;
    for (int k = 0; k < kStep; k++) s += (double)a[k] * (double)b[k];
    return (float)(s + (double)c);
}

// A key's logit from its score: x = S * (1/16) + bias (0 for a selected key; a masked key is -inf whatever its score).
QSA_HD float logit(float s) { return add(mul(s, kScale), 0.f); }
// y = x * log2e (iterative_softmax's frag *= 1.0 * kLog2e).
QSA_HD float ylog2(float x) { return mul(x, kL2e); }

// The running max after a block whose max is bm: the new max (kept -inf when still -inf), the scale r of the running sum and
// output (1 when the max did not rise), the sum rescaled, and mu, the max the block's exponents subtract (0 while -inf).
QSA_HD void rise(float &m, float &s, float &r, float &mu, float bm) {
    const float mi = fmx(m, bm);
    r = 1.f;
    if (m < mi) r = ex2f(sub(m, mi)), s = mul(s, r);
    mu = mi == -INFINITY ? 0.f : mi;
    m = mi;
}
QSA_HD float pexp(float y, float mu) { return ex2f(sub(y, mu)); }

// One lane's partial sum of a row in a warp's 32 columns (lane q of the quad: columns 8 nb + 2 q + c, nb 0..3, c 0..1, in that
// order from 0), p the 32 values.
QSA_HD float lane_sum(const float *p, int q) {
    float t = 0.f;
    for (int nb = 0; nb < 4; nb++)
        for (int c = 0; c < 2; c++) t = add(t, p[8 * nb + 2 * q + c]);
    return t;
}
// The quad's reduction (shfl xor 1, then xor 2) and the running sum plus the 4 warps' blocks in warp order.
QSA_HD float quad(float t0, float t1, float t2, float t3) { return add(add(t0, t1), add(t2, t3)); }
QSA_HD float block_total(float s, const float *w) { return add(add(add(add(s, w[0]), w[1]), w[2]), w[3]); }

// The fp32 output of one element after a key block (MemoryEfficientAttentionNormalize; the accumulator buffer is exact fp32):
// acc the block's P V, src the output so far, r the block's scale, s the running sum after it.
template <int kEpi>
QSA_HD float out_update(float acc, float src, float r, float s, bool first, bool last) {
    if (!last) return first ? acc : kEpi == 2 ? fma_(1.f, acc, mul(r, src)) : fma_(r, src, acc);
    const float a = div_(1.f, s == 0.f ? 1.f : s);
    if (first) return mul(a, acc);
    const float b = mul(a, r);
    return kEpi == 1 ? fma_(b, src, mul(a, acc)) : fma_(a, acc, mul(b, src));
}
// After the last block with a selected key, when the call's last block comes later: its P V is zero and r is 1.
template <int kEpi>
QSA_HD float out_tail(float src, float s) { return out_update<kEpi>(0.f, src, 1.f, s, false, true); }

}  // namespace qsdpa
