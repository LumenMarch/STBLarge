// The routed experts' sum with the routing weights on the outputs (core/router.h WeightAt::kOnOutput), in the order and
// precision of Transformers' grouped_mm experts (Hy4-flash's reference: transformers/integrations/moe.py
// grouped_mm_experts_forward @ PR #50903 c2ec850: `weighted_out = proj_out * sample_weights_g` with proj_out BF16 and the
// weights fp32, so each product is fp32; `weighted_out.view(num_tokens, num_top_k, hidden_dim).sum(dim=1)` in fp32, then one
// rounding `.to(hidden_states.dtype)`). A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

#include <algorithm>

namespace {

constexpr int kSumPairs = 256;  // n * K (kMaxPos 8 x top-k up to 32)

// Position j's terms in the order the caller gives: term t takes the output row eo[j][r[t]] times w[t].
struct SumW {
    float w[kSumPairs];
    int r[kSumPairs];
};

// lanes (1..8) accumulators as torch's reduce kernel keeps them for a sum over a strided dimension (Reduce.cuh thread_reduce,
// vt0): term t into accumulator t % lanes, each from 0, then accumulator 0 plus 1, plus 2, ... (lanes 1: in t order).
// flags (stbl_moe_sum_wx): 1, BF16 terms: each term bf16(eo * bf16(w)) (GLM-5.3-Flash's fp8_grouped_mm_experts_forward:
// `proj_out * sample_weights_g.to(proj_out.dtype)` is a BF16 product); 2, the sum rounded to BF16 before shared is added in
// BF16 (`final.to(bf16)` then `+ shared_experts(...)`); else one rounding of sum + shared. eo16: the outputs in BF16 storage.
__device__ __forceinline__ float bfv(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__global__ void k_moe_sum_w(float *out, const float *eo, const uint16_t *eo16, const float *shared, SumW s, int n, int K, int dim,
                            int lanes, int flags) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < K; t++) {
        const size_t at = ((size_t)j * K + s.r[j * K + t]) * dim + d;
        const float e = eo16 ? bfv(eo16[at]) : eo[at];
        const float term = flags & 1 ? bf16r(__fmul_rn(e, bf16r(s.w[j * K + t]))) : __fmul_rn(e, s.w[j * K + t]);
        a[t % lanes] = __fadd_rn(a[t % lanes], term);
    }
    float v = a[0];
    for (int l = 1; l < lanes; l++) v = __fadd_rn(v, a[l]);
    if (flags & 2) v = bf16r(v);
    out[i] = bf16r(shared ? __fadd_rn(v, shared[i]) : v);
}

}  // namespace

extern "C" {

// out[j] = bf16(sum over t of eo[j][r[j][t]] * w[j][t] in `lanes` accumulators (k_moe_sum_w; 1: in t order) (+ shared[j] last
// when given)); w, r: host [n][K], any n. The caller orders the terms (Hy4-flash: as torch.topk(sorted=False) hands
// them over, 4 lanes: torch's sum(dim=1) on the GPU, test_hy4_ops.py).
void stbl_moe_sum_w(float *out, const float *eo, const float *shared, const float *w, const int *r, int n, int K, int dim,
                    int lanes, cudaStream_t st) {
    stbl_moe_sum_wx(out, eo, nullptr, shared, w, r, n, K, dim, lanes, 0, st);
}

// stbl_moe_sum_w with eo16 (BF16 storage, else eo) and flags (k_moe_sum_w); any n (kSumPairs pairs a launch), K <= kSumPairs.
void stbl_moe_sum_wx(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, const int *r, int n,
                     int K, int dim, int lanes, int flags, cudaStream_t st) {
    if (K > kSumPairs) throw std::runtime_error("stbl_moe_sum_wx: " + std::to_string(K) + " routed experts a position, over the " +
                                                std::to_string(kSumPairs) + " a launch takes");
    const int per = std::max(1, kSumPairs / K);
    for (int j0 = 0; j0 < n; j0 += per) {
        const int cnt = std::min(per, n - j0);
        SumW s;
        for (int t = 0; t < cnt * K; t++) s.w[t] = w[(size_t)j0 * K + t], s.r[t] = r[(size_t)j0 * K + t];
        const size_t off = (size_t)j0 * K * dim;
        launch(k_moe_sum_w, GRID(cnt * dim, 256), 256, 0, st, out + (size_t)j0 * dim, eo ? eo + off : nullptr, eo16 ? eo16 + off : nullptr,
               shared ? shared + (size_t)j0 * dim : nullptr, s, cnt, K, dim, std::max(1, std::min(8, lanes)), flags);
    }
}

}  // extern "C"
