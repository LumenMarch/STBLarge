// Groups of 4 tokens' index keys pooled into one key, and the indexer's scores of the groups (Hy4-flash's IndexPool; the
// k-pool of GLM-5.3's DSA has the same form). Reference: Transformers PR #50903 c2ec850 modeling_hy_v4_flash.py
// HYV4FlashCompressedIndexer (pool_groups, forward). A compile unit (S10): its kernels and the C entry points that launch
// them (kernels.h).
#include "ops/common.cuh"

namespace {

constexpr int kPoolD = 128;  // compressed_indexer_head_dim
constexpr int kRatio = 4;    // compressed_indexer_compress_ratio

// Group g = g0 + blockIdx.x from its 4 token keys tk (BF16 [4 g + s][128]); thread d of 128. pool_groups: the keys widened to
// fp32, values = key_value_projection(grouped) and gates = key_gate_projection(grouped) + intra_group_ape (fp32 linears,
// each a dot product over 128 added in order), softmax over the 4 slots per channel (exp(x - max) / sum), pooled = sum over
// the slots of values * softmax (in slot order); key_norm (HYV4FlashRMSNorm on fp32: x * rsqrt(mean(x^2) + eps), times its
// weight, kw: the checkpoint's F32 weight as the BF16 parameter holds it), `.to(token_keys.dtype)`: BF16; then the forward's
// RoPE at the group's first position (rope dims at the end: _apply_partial_rotary_pos_emb) with BF16 results. out [g][128].
// dpos (device; a CUDA graph's replay): the groups completed by positions *dpos .. *dpos + npos - 1, block x the x-th of them
// (blocks past their count return), instead of g0 + blockIdx.x.
__global__ void k_pool4(float *out, const uint16_t *tk, int g0, const float *wkv, const float *wg, const float *ape,
                        const float *kw, float eps, const float *table, int rope, const int *dpos, int npos) {
    pdl_wait();
    __shared__ float x[kRatio][kPoolD];
    __shared__ float part[4];
    if (dpos) {
        g0 = *dpos / kRatio;
        if ((int)blockIdx.x >= (*dpos + npos) / kRatio - g0) return;
    }
    const int g = g0 + blockIdx.x, d = threadIdx.x;
    for (int s = 0; s < kRatio; s++) {
        const uint32_t b = (uint32_t)tk[((size_t)g * kRatio + s) * kPoolD + d] << 16;
        x[s][d] = __uint_as_float(b);
    }
    __syncthreads();
    float v[kRatio], gt[kRatio];
    for (int s = 0; s < kRatio; s++) {
        float a = 0.f, b = 0.f;
        for (int i = 0; i < kPoolD; i++) {
            a = __fadd_rn(a, __fmul_rn(x[s][i], wkv[(size_t)d * kPoolD + i]));
            b = __fadd_rn(b, __fmul_rn(x[s][i], wg[(size_t)d * kPoolD + i]));
        }
        v[s] = a, gt[s] = __fadd_rn(b, ape[s * kPoolD + d]);
    }
    float mx = gt[0];
    for (int s = 1; s < kRatio; s++) mx = fmaxf(mx, gt[s]);
    float e[kRatio], sum = 0.f;
    for (int s = 0; s < kRatio; s++) e[s] = expf(__fadd_rn(gt[s], -mx)), sum = __fadd_rn(sum, e[s]);
    float pooled = 0.f;
    for (int s = 0; s < kRatio; s++) pooled = __fadd_rn(pooled, __fmul_rn(v[s], __fdiv_rn(e[s], sum)));
    // key_norm: mean of squares (fp32 sum times 1 / 128), rsqrt, scaled, weighted
    float sq = warp_sum(__fmul_rn(pooled, pooled));
    if ((d & 31) == 0) part[d / 32] = sq;
    __syncthreads();
    const float ms = __fmul_rn(((part[0] + part[1]) + part[2]) + part[3], 1.f / kPoolD);
    const float y = bf16r(__fmul_rn(kw[d], __fmul_rn(pooled, rsqrtf(__fadd_rn(ms, eps)))));
    __syncthreads();
    x[0][d] = y;
    __syncthreads();
    float r = y;
    const int lo = kPoolD - rope;
    if (d >= lo) {
        const int f = (d - lo) / 2;
        const float *cs = table + ((size_t)g * kRatio * (rope / 2) + f) * 2;
        const float c = cs[0], sn = cs[1];
        if ((d - lo) % 2 == 0) r = bf16r(__fadd_rn(__fmul_rn(y, c), __fmul_rn(-x[0][d + 1], sn)));
        else r = bf16r(__fadd_rn(__fmul_rn(y, c), __fmul_rn(x[0][d - 1], sn)));
    }
    out[(size_t)g * kPoolD + d] = r;
}

// Query y's scores of groups 0 .. n[y] - 1 (host counts, by value): score[y][g] = sum over heads h of w[y][h] * relu(q[y][h] .
// key[g]) (the forward's `F.relu(torch.matmul(query.float(), keys.float()...))` then `torch.matmul(head_weights, scores)`;
// fp32, each dot product over 128 in order, the heads added in order). One warp per group: lane l holds the key's floats
// 4l .. 4l + 3, the dot product's lane parts added by the warp's xor butterfly.
struct GroupQ {
    int n[8];
};
// dpos (device; a CUDA graph's replay): query y's count from its position q = *dpos + y: q / ratio from q >= dense_max on,
// else 0 (as the recipe's host counts), instead of gq.n[y].
// qk_scale > 0 (GLM-5.3-Flash's DSA k-pool indexer: F.relu(scores * softmax_scale) before the head weights): each dot product
// is multiplied by qk_scale (fp32) before the relu; 0 (Hy4-flash): as it is.
__global__ void k_group_score(float *score, size_t lds, const float *q, const float *w, const float *key, GroupQ gq, int heads,
                              const int *dpos, int dense_max, float qk_scale) {
    pdl_wait();
    const int y = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int g = blockIdx.x * 8 + warp;
    int ny = gq.n[y];
    if (dpos) {
        const int qy = *dpos + y;
        ny = qy >= dense_max ? qy / kRatio : 0;
    }
    if (g >= ny) return;
    const float4 k4 = *(const float4 *)(key + (size_t)g * kPoolD + 4 * lane);
    const float *qy = q + (size_t)y * heads * kPoolD, *wy = w + (size_t)y * heads;
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        const float4 q4 = *(const float4 *)(qy + (size_t)h * kPoolD + 4 * lane);
        float p = __fadd_rn(__fadd_rn(__fmul_rn(q4.x, k4.x), __fmul_rn(q4.y, k4.y)), __fadd_rn(__fmul_rn(q4.z, k4.z), __fmul_rn(q4.w, k4.w)));
        p = warp_sum(p);
        if (qk_scale > 0.f) p = __fmul_rn(p, qk_scale);
        acc = __fadd_rn(acc, __fmul_rn(wy[h], fmaxf(p, 0.f)));
    }
    if (lane == 0) score[(size_t)y * lds + g] = acc;
}

}  // namespace

extern "C" {

// Groups g0 .. g0 + count - 1 (count >= 0) pooled into out [g][128] from the token keys tk (BF16 [positions][128]); wkv, wg
// [128][128], ape [4][128], kw [128] (fp32, device); table: the RoPE table of stbl_rope_table_il, rope its dims at the end.
void stbl_pool4_keys(float *out, const void *tk, int g0, int count, const float *wkv, const float *wg, const float *ape,
                     const float *kw, float eps, const float *table, int rope, cudaStream_t st) {
    if (count > 0)
        launch(k_pool4, count, kPoolD, 0, st, out, (const uint16_t *)tk, g0, wkv, wg, ape, kw, eps, table, rope, (const int *)nullptr, 0);
}
// stbl_pool4_keys of the groups completed by the npos positions from *dpos (device): npos / 4 + 1 blocks, the unused return.
void stbl_pool4_keys_dev(float *out, const void *tk, const int *dpos, int npos, const float *wkv, const float *wg, const float *ape,
                         const float *kw, float eps, const float *table, int rope, cudaStream_t st) {
    if (npos > 0)
        launch(k_pool4, npos / kRatio + 1, kPoolD, 0, st, out, (const uint16_t *)tk, 0, wkv, wg, ape, kw, eps, table, rope, dpos, npos);
}

// nq <= 8 queries: q [nq][heads][128], w [nq][heads] (device fp32), keys [groups][128]; query y scores groups 0 .. n[y] - 1
// (host) into score + y * lds. max_n >= every n[y].
void stbl_group_score(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *n, int max_n, int nq,
                      int heads, cudaStream_t st) {
    if (nq < 1 || nq > 8 || max_n <= 0) return;
    GroupQ gq = {};
    for (int y = 0; y < nq; y++) gq.n[y] = n[y];
    launch(k_group_score, dim3(GRID(max_n, 8), nq), 256, 0, st, score, lds, q, w, keys, gq, heads, (const int *)nullptr, 0, 0.f);
}
// stbl_group_score with query y's count from its position *dpos + y (device; dense_max as the recipe's); max_n bounds them all.
void stbl_group_score_dev(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *dpos, int dense_max,
                          int max_n, int nq, int heads, cudaStream_t st) {
    if (nq < 1 || nq > 8 || max_n <= 0) return;
    GroupQ gq = {};
    launch(k_group_score, dim3(GRID(max_n, 8), nq), 256, 0, st, score, lds, q, w, keys, gq, heads, dpos, dense_max, 0.f);
}
// stbl_group_score with every dot product times qk_scale before the relu (GLM-5.3-Flash).
void stbl_group_score_s(float *score, size_t lds, const float *q, const float *w, const float *keys, const int *n, int max_n,
                        int nq, int heads, float qk_scale, cudaStream_t st) {
    if (nq < 1 || nq > 8 || max_n <= 0) return;
    GroupQ gq = {};
    for (int y = 0; y < nq; y++) gq.n[y] = n[y];
    launch(k_group_score, dim3(GRID(max_n, 8), nq), 256, 0, st, score, lds, q, w, keys, gq, heads, (const int *)nullptr, 0, qk_scale);
}

}  // extern "C"
