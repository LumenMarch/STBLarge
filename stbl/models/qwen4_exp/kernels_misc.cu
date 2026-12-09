// Qwen3.8-Flash-Next: the plain (1 + w) RMSNorm, the shared expert's activation and gate, and the routed experts' sum with the
// shared expert (ExpertOp::sum / pf_sum, SumOrder::kRecipe). Two forms (models/qwen4_exp/kq_dense_dev.cuh): kVllm as the 4-bit
// checkpoint is served (Inductor's fused kernels of the vLLM build's compile cache; b12x's MoE output; moe_runner.py:806-809),
// kHf as Transformers runs it (modeling_qwen4_exp.py 154-174, 1020-1109). A compile unit.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

// out = bf16(x r (1 + w)) per row of dim, r = rsqrt(var + 1e-6): kVllm var = sum / dim as Inductor's and b12x's Triton norms
// write it (`/`: div.full.f32); kHf var = sum times fp32(1 / dim) (torch's mean). Block a row, 256 threads, columns thread +
// 256 i; the sum in b12x's CuTe block order.
template <int M>
__global__ void __launch_bounds__(256) kq_rms1p(float *out, const float *x, const uint16_t *w, int dim) {
    pdl_wait();
    __shared__ float sh[8];
    const float *xr = x + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int c = threadIdx.x; c < dim; c += 256) ss = __fadd_rn(ss, __fmul_rn(xr[c], xr[c]));
    const float tot = block_sum256(ss, sh);
    const float var = M == kVllm ? div_full(tot, (float)dim) : __fmul_rn(tot, __fdiv_rn(1.f, (float)dim));
    const float r = rsqrtf(__fadd_rn(var, 1e-6f));
    float *o = out + (size_t)blockIdx.x * dim;
    for (int c = threadIdx.x; c < dim; c += 256) o[c] = bf16r(__fmul_rn(__fmul_rn(xr[c], r), __fadd_rn(1.f, bfw(w[c]))));
}

// mid = SiLU(g) u (shared_act_val, models/qwen4_exp/kq_dense_dev.cuh).
template <int M>
__global__ void kq_shared_act(float *mid, const float *g, const float *u, int cnt) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt) return;
    mid[i] = shared_act_val<M>(g[i], u[i]);
}

// out = bf16(bf16(sigmoid(sg)) * sh): the gate's sigmoid on its BF16 output, then the BF16 product, in both (vLLM runs the
// shared expert and its gate eagerly inside the MoE op: models/qwen3_next.py's gate, torch.sigmoid; modeling 1105).
template <int kDim>
__global__ void kq_shared_gate(float *out, const float *sh, const float *sg, int n) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * kDim) return;
    out[i] = shared_gate_val(sg[i / kDim], sh[i]);
}

constexpr int kSumPairs = 256;  // pairs a launch takes (kMaxPos 8 x top-k up to 32)
struct SumTerms {
    float w[kSumPairs];  // the term's weight, as the form multiplies it
    int r[kSumPairs];    // the term's row of eo (rank)
};

// out = bf16(shared + routed), routed = 0 then for each term in order bf16(routed + bf16(e w)) (BF16 accumulation). kVllm
// (moe_sum 0): the terms in rank order, w fp32 (b12x: each expert's bf16(alpha2 acc) times its fp32 weight, rounded, added by
// red.global.add.bf16x2 into the zeroed output: b12x moe/_shared/kernels/dynamic.py:8190-8290; the atomic order is not fixed,
// the rank order is this kernel's); then Inductor's fp32 shared + routed, one rounding (moe_runner.py:806-809). kHf
// (moe_sum 1): w rounded to BF16 (router_top_value.to(dtype)), the terms by expert id ascending (index_add_ per expert,
// modeling 1048-1064), then expert_output + shared in BF16 (modeling 1107).
template <int kDim>
__global__ void kq_moe_sum(float *out, const float *eo, const uint16_t *eo16, const float *shared, SumTerms s, int n, int K) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * kDim) return;
    const int j = i / kDim, d = i % kDim;
    float r = 0.f;
    for (int t = 0; t < K; t++) {
        const size_t at = ((size_t)j * K + s.r[j * K + t]) * kDim + d;
        const float e = eo16 ? bfw(eo16[at]) : eo[at];
        r = bf16r(__fadd_rn(r, bf16r(__fmul_rn(e, s.w[j * K + t]))));
    }
    out[i] = bf16r(__fadd_rn(shared[i], r));
}

struct EmbRows {
    int r[8];
};

// Block (256 columns, position j): row r[j]'s value into each stream (ops/embed.cu k_embed's copy).
template <int kDim>
__global__ void kq_embed(float *h, const uint16_t *table, EmbRows e) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
    if (i >= kDim) return;
    const float v = bfw(table[(size_t)e.r[j] * kDim + i]);
#pragma unroll
    for (int s = 0; s < kHc; s++) h[((size_t)j * kHc + s) * kDim + i] = v;
}

}  // namespace

extern "C" {

void stbl_qw_embed(float *h, const void *table, const int *rows, int n, int dim, cudaStream_t st) {
    if (n <= 0) return;
    if (n > 8) throw std::runtime_error("stbl_qw_embed: " + std::to_string(n) + " positions");
    EmbRows e = {};
    for (int j = 0; j < n; j++) e.r[j] = rows[j];
    KQ_DIM(dim, launch(kq_embed<D>, dim3(GRID(D, 256), n), 256, 0, st, h, (const uint16_t *)table, e));
}

void stbl_qw_rms1p(float *out, const float *x, const uint16_t *w, int rows, int dim, int mode, cudaStream_t st) {
    if (rows <= 0) return;
    if (mode == kHf) launch(kq_rms1p<kHf>, rows, 256, 0, st, out, x, w, dim);
    else launch(kq_rms1p<kVllm>, rows, 256, 0, st, out, x, w, dim);
}

void stbl_qw_shared_act(float *mid, const float *g, const float *u, int n, int inter, int mode, cudaStream_t st) {
    const int cnt = n * inter;  // QwCfg::shared_inter
    if (n <= 0) return;
    if (mode == kHf) launch(kq_shared_act<kHf>, GRID(cnt, 256), 256, 0, st, mid, g, u, cnt);
    else launch(kq_shared_act<kVllm>, GRID(cnt, 256), 256, 0, st, mid, g, u, cnt);
}

void stbl_qw_shared_gate(float *out, const float *sh, const float *sg, int n, int dim, int mode, cudaStream_t st) {
    (void)mode;  // the same arithmetic in both forms
    if (n > 0) KQ_DIM(dim, launch(kq_shared_gate<D>, GRID(n * D, 256), 256, 0, st, out, sh, sg, n));
}

// The instances are asked through the entries' own macros (kq_dense_dev.cuh), so the answer cannot drift from what they run.
int stbl_qw_shape_ok(int dim, int lk_heads, int lv_heads, int lhd, int heads, int kv_heads, int hd) {
    if (lk_heads != 16 || lhd != 128 || kv_heads != 2 || hd != 256) return 0;
    try {
        KQ_DIM(dim, (void)D);
        KQ_VH(lv_heads, (void)V);
        KQ_QH(heads, (void)Q);
    } catch (const std::exception &) {
        return 0;
    }
    return 1;
}

void stbl_qw_moe_sum(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *ids, int n,
                     int K, int dim, int mode, cudaStream_t st) {
    if (n <= 0) return;
    if (K <= 0 || K > kSumPairs) throw std::runtime_error("stbl_qw_moe_sum: " + std::to_string(K) + " routed experts a position");
    if (mode == kHf && !ids) throw std::runtime_error("stbl_qw_moe_sum: the Transformers order needs the expert ids");
    const int per = std::max(1, kSumPairs / K);
    int ord[kSumPairs];
    for (int j0 = 0; j0 < n; j0 += per) {
        const int cnt = std::min(per, n - j0);
        SumTerms s;
        for (int j = 0; j < cnt; j++) {
            const size_t b = (size_t)(j0 + j) * K;
            for (int t = 0; t < K; t++) ord[t] = t;
            if (mode == kHf) std::sort(ord, ord + K, [&](int a, int c) { return ids[b + a] < ids[b + c]; });
            for (int t = 0; t < K; t++) {
                const float wv = w[b + ord[t]];
                s.r[j * K + t] = ord[t];
                s.w[j * K + t] = mode == kHf ? __bfloat162float(__float2bfloat16_rn(wv)) : wv;
            }
        }
        const size_t off = (size_t)j0 * K * dim;
        KQ_DIM(dim, launch(kq_moe_sum<D>, GRID(cnt * D, 256), 256, 0, st, out + (size_t)j0 * D, eo ? eo + off : nullptr,
                           eo16 ? eo16 + off : nullptr, shared + (size_t)j0 * D, s, cnt, K));
    }
}

}  // extern "C"
