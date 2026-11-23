// MLA in its absorbed form over the latent KV rows (kernels.h), first for Hy4-flash, also GLM-5.3-Flash's. The reference
// (HYV4FlashAttention.forward + eager_attention_forward) expands every key and value with kv_b_proj into BF16 tensors and
// attends per head in BF16 GEMMs; here the query is taken into the latent space (W_UK^T q_nope) and the value up-projection
// comes after the weighted sum (W_UV), so the products differ in rounding (design R3), while the rounding points the
// reference has on the scores and probabilities are kept: scores BF16 then times scaling, softmax in fp32 with the sink, the
// probabilities BF16, the output BF16, times the BF16 sigmoid of the output gate. GLM-5.3-Flash: no sink, no gate (sinks /
// gate null), no rope columns. A compile unit (S10).
#include "ops/common.cuh"

namespace {

constexpr int kKeyTile = 32;   // keys a score block stages
constexpr int kRowMax = 576;   // rank + rope (512 + 64)

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }

// Position j's keys (hy_keys): count, first key, the forward's first position, recalled groups and own group start — from K,
// or with K.dpos (a CUDA graph's replay) from the position q = *K.dpos + j on the device (kernels.h HyKeys).
struct KeySpan {
    int nk, lo, pos0, ng, own;
    const int *grp;
};
__device__ __forceinline__ KeySpan key_span(const HyKeys &K, int j, int pos0) {
    if (!K.dpos) return {K.nk[j], K.lo[j], pos0, K.ng[j], K.own[j], K.grp[j]};
    const int p0 = *K.dpos, q = p0 + j;
    if (K.dense_max > 0) {  // an indexed layer
        if (q < K.dense_max) return {q + 1, 0, p0, 0, 0, nullptr};
        const int own = q / 4 * 4;
        return {4 * K.gng + (q - own + 1), 0, p0, K.gng, own, K.picks + (size_t)j * K.gng};
    }
    const int lo = max(0, q - K.win + 1);
    return {q - lo + 1, lo, p0, 0, 0, nullptr};
}
// Token of position j's key i, and its latent row.
__device__ __forceinline__ int key_token(const HyKeys &K, const KeySpan &sp, int j, int i) {
    if (sp.ng == 0) return sp.lo + i;
    if (i < 4 * sp.ng) return sp.grp[i >> 2] * 4 + (i & 3);
    return sp.own + (i - 4 * sp.ng);
}
__device__ __forceinline__ const uint16_t *key_row(const HyKeys &K, const KeySpan &sp, int j, int i, const uint16_t *cache, int ring,
                                                   const uint16_t *kvs, int len) {
    const int t = key_token(K, sp, j, i);
    if (t >= sp.pos0) return kvs + (size_t)(t - sp.pos0) * len;
    return cache + (size_t)(ring ? t % ring : t) * len;
}

// qa[j][h][c] = sum over d < nope of q[j][h][d] * kv_b[h (nope + vdim) + d][c] (c < rank), then q_rot.
__global__ void k_q_absorb(float *qa, const float *q, const __nv_bfloat16 *kvb, int n, int heads, int nope, int rope, int vdim,
                           int rank) {
    pdl_wait();
    const int h = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x, qk = nope + rope, la = rank + rope;
    if (c < rank) {
        float acc[8] = {};
        const __nv_bfloat16 *w = kvb + (size_t)h * (nope + vdim) * rank + c;
        for (int d = 0; d < nope; d++) {
            const float wv = __bfloat162float(w[(size_t)d * rank]);
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (j < n) acc[j] = fmaf(q[((size_t)j * heads + h) * qk + d], wv, acc[j]);
        }
        for (int j = 0; j < n; j++) qa[((size_t)j * heads + h) * la + c] = acc[j];
    }
    if (blockIdx.y == 0 && threadIdx.x < rope)
        for (int j = 0; j < n; j++) qa[((size_t)j * heads + h) * la + rank + threadIdx.x] = q[((size_t)j * heads + h) * qk + nope + threadIdx.x];
}

// Keys kKeyTile * blockIdx.x .. of position blockIdx.y: staged in shared memory (BF16), thread (key kk, lane g of 8) takes heads
// g, g + 8, ...: S = bf16(qa . key) * scaling (the reference: torch.matmul(query, key^T) in BF16, then * scaling).
__global__ void k_attn_scores(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                              HyKeys K, int heads, int rank, int rope, float scaling) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.y, pos0);
    __shared__ uint16_t ks[kKeyTile][kRowMax];
    const int j = blockIdx.y, i0 = blockIdx.x * kKeyTile, nk = sp.nk, la = rank + rope;
    if (i0 >= nk) return;
    const int cnt = min(kKeyTile, nk - i0);
    for (int t = threadIdx.x; t < cnt * la; t += blockDim.x) {
        const int kk = t / la, d = t % la;
        ks[kk][d] = key_row(K, sp, j, i0 + kk, cache, ring, kvs, la)[d];
    }
    __syncthreads();
    const int kk = threadIdx.x / 8, g = threadIdx.x % 8;
    if (kk >= cnt) return;
    for (int h = g; h < heads; h += 8) {
        const float *qh = qa + ((size_t)j * heads + h) * la;
        float acc = 0.f;
        for (int d = 0; d < la; d++) acc = fmaf(qh[d], bf(ks[kk][d]), acc);
        S[((size_t)j * heads + h) * lds + i0 + kk] = __fmul_rn(bf16r(acc), scaling);
    }
}

// eager_attention_forward with sinks: cat([scores, sink]) is fp32; minus its max; softmax (exp(x) / sum); the sink's column
// dropped; .to(value dtype): BF16.
__global__ void k_attn_softmax(float *S, size_t lds, const float *sinks, HyKeys K, int heads) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.y, 0);
    __shared__ float part[32];
    const int h = blockIdx.x, j = blockIdx.y, nk = sp.nk;
    float *s = S + ((size_t)j * heads + h) * lds;
    const float sink = sinks ? sinks[h] : -INFINITY;  // no sinks (GLM-5.3-Flash): the plain softmax
    float m = sink;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) m = fmaxf(m, s[i]);
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = m;
    __syncthreads();
    m = part[0];
    for (int q = 1; q < (int)blockDim.x / 32; q++) m = fmaxf(m, part[q]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < nk; i += blockDim.x) sum = __fadd_rn(sum, expf(__fadd_rn(s[i], -m)));
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = sum;
    __syncthreads();
    float tot = sinks ? expf(__fadd_rn(sink, -m)) : 0.f;
    for (int q = 0; q < (int)blockDim.x / 32; q++) tot = __fadd_rn(tot, part[q]);
    for (int i = threadIdx.x; i < nk; i += blockDim.x) s[i] = bf16r(__fdiv_rn(expf(__fadd_rn(s[i], -m)), tot));
}

// olat[j][h][c] = sum over the keys, in order, of S[j][h][i] * latent_i[c]: block (32 latent columns, position), lane = column,
// warp w takes heads w, w + 8, ...
__global__ void k_attn_value(float *olat, const float *S, size_t lds, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                             HyKeys K, int heads, int rank, int rope) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.y, pos0);
    const int j = blockIdx.y, c = blockIdx.x * 32 + (threadIdx.x & 31), w = threadIdx.x / 32, nk = sp.nk, la = rank + rope;
    float acc[8] = {};
    for (int i = 0; i < nk; i++) {
        const float v = bf(key_row(K, sp, j, i, cache, ring, kvs, la)[c]);
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int h = w + 8 * k;
            if (h < heads) acc[k] = fmaf(S[((size_t)j * heads + h) * lds + i], v, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const int h = w + 8 * k;
        if (h < heads) olat[((size_t)j * heads + h) * rank + c] = acc[k];
    }
}

// out[j][h][v] = bf16(bf16(kv_b[h (nope + vdim) + nope + v] . olat[j][h]) * bf16(sigmoid(gate[j][h vdim + v]))): warp per row v,
// lanes over the latent columns, every position's column read with the row.
__global__ void k_attn_vup_gate(float *out, const float *olat, const __nv_bfloat16 *kvb, const float *gate, int n, int heads, int nope,
                                int vdim, int rank) {
    pdl_wait();
    const int h = blockIdx.x, v = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (v >= vdim) return;
    const __nv_bfloat16 *w = kvb + ((size_t)h * (nope + vdim) + nope + v) * rank;
    float acc[8] = {};
    for (int c = lane; c < rank; c += 32) {
        const float wv = __bfloat162float(w[c]);
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (j < n) acc[j] = fmaf(olat[((size_t)j * heads + h) * rank + c], wv, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (j >= n) break;
        const float a = warp_sum(acc[j]);
        if (lane == 0) {
            const size_t at = (size_t)j * heads * vdim + (size_t)h * vdim + v;
            if (!gate) {  // no output gate (GLM-5.3-Flash): the attention output as it is
                out[at] = bf16r(a);
                continue;
            }
            const float g = bf16r(1.f / (1.f + expf(-gate[at])));
            out[at] = bf16r(__fmul_rn(bf16r(a), g));
        }
    }
}

// ---- the same four kernels laid out for GB10's read bandwidth (STBL_KOLD=1: the ones above). Each output value is the same
// chain of operations in the same order as there, only which thread computes it and how its operands reach it differ.

// k_q_absorb: thread = 2 adjacent latent columns (a 4-byte read of the kv_b row per d), kQaT threads a block; kQaU rows of
// weights in flight per thread, the first ones read before pdl_wait (weights only); q of the NP positions staged in shared
// memory. qa[j][h][c] = the fma chain over d = 0 .. nope - 1, as k_q_absorb.
constexpr int kQaT = 64, kQaU = 16, kQaNope = 256;
template <int NP>
__global__ void __launch_bounds__(kQaT) k_q_absorb_v(float *qa, const float *q, const __nv_bfloat16 *kvb, int heads, int nope, int rope,
                                                     int vdim, int rank) {
    __shared__ float qs[NP][kQaNope];
    const int h = blockIdx.x, c = (blockIdx.y * kQaT + threadIdx.x) * 2, qk = nope + rope, la = rank + rope;
    const unsigned *w = reinterpret_cast<const unsigned *>(kvb + (size_t)h * (nope + vdim) * rank + c);
    const size_t ws = (size_t)rank / 2;
    unsigned buf[kQaU];
#pragma unroll
    for (int u = 0; u < kQaU; u++) buf[u] = __ldcs(w + u * ws);
    pdl_wait();
    for (int t = threadIdx.x; t < NP * nope; t += kQaT) qs[t / nope][t % nope] = q[((size_t)(t / nope) * heads + h) * qk + t % nope];
    __syncthreads();
    float a0[NP], a1[NP];
#pragma unroll
    for (int j = 0; j < NP; j++) a0[j] = a1[j] = 0.f;
    for (int d0 = 0; d0 < nope; d0 += kQaU) {
#pragma unroll
        for (int u = 0; u < kQaU; u++) {
            const float w0 = __uint_as_float(buf[u] << 16), w1 = __uint_as_float(buf[u] & 0xffff0000u);
            if (d0 + kQaU + u < nope) buf[u] = __ldcs(w + (size_t)(d0 + kQaU + u) * ws);
#pragma unroll
            for (int j = 0; j < NP; j++) {
                const float qv = qs[j][d0 + u];
                a0[j] = fmaf(qv, w0, a0[j]);
                a1[j] = fmaf(qv, w1, a1[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NP; j++) {
        float *o = qa + ((size_t)j * heads + h) * la + c;
        o[0] = a0[j], o[1] = a1[j];
    }
    if (blockIdx.y == 0 && threadIdx.x < rope)
        for (int j = 0; j < NP; j++) qa[((size_t)j * heads + h) * la + rank + threadIdx.x] = q[((size_t)j * heads + h) * qk + nope + threadIdx.x];
    for (int r = threadIdx.x + kQaT; blockIdx.y == 0 && r < rope; r += kQaT)
        for (int j = 0; j < NP; j++) qa[((size_t)j * heads + h) * la + rank + r] = q[((size_t)j * heads + h) * qk + nope + r];
}

// k_attn_scores: block = 32 keys (lane = key) x 8 heads (warp = head) of one position; the keys' rows staged with 16-byte
// reads into rows 1168 bytes apart (no bank conflicts for 16-byte shared reads), the head's query read as float4 (the same
// address in every lane). S = bf16(the fma chain over d = 0 .. la - 1) * scaling, as k_attn_scores.
constexpr int kScK = 32, kScH = 8, kScRow = 584;
__global__ void __launch_bounds__(256) k_attn_scores_t(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring,
                                                       const uint16_t *kvs, int pos0, HyKeys K, int heads, int rank, int rope, float scaling) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.z, pos0);
    __shared__ __align__(16) uint16_t ks[kScK][kScRow];
    const int j = blockIdx.z, i0 = blockIdx.x * kScK, nk = sp.nk, la = rank + rope, c16 = la / 8;
    if (i0 >= nk) return;
    const int cnt = min(kScK, nk - i0);
    for (int t = threadIdx.x; t < cnt * c16; t += blockDim.x) {
        const int kk = t / c16, q = t % c16;
        *reinterpret_cast<uint4 *>(&ks[kk][q * 8]) = *reinterpret_cast<const uint4 *>(key_row(K, sp, j, i0 + kk, cache, ring, kvs, la) + q * 8);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, h = blockIdx.y * kScH + threadIdx.x / 32;
    if (lane >= cnt || h >= heads) return;
    const float4 *qh = reinterpret_cast<const float4 *>(qa + ((size_t)j * heads + h) * la);
    const uint4 *kr = reinterpret_cast<const uint4 *>(ks[lane]);
    float acc = 0.f;
    for (int q = 0; q < c16; q++) {
        const uint4 kv = kr[q];
        const float4 x0 = __ldg(qh + 2 * q), x1 = __ldg(qh + 2 * q + 1);
        acc = fmaf(x0.x, __uint_as_float(kv.x << 16), acc);
        acc = fmaf(x0.y, __uint_as_float(kv.x & 0xffff0000u), acc);
        acc = fmaf(x0.z, __uint_as_float(kv.y << 16), acc);
        acc = fmaf(x0.w, __uint_as_float(kv.y & 0xffff0000u), acc);
        acc = fmaf(x1.x, __uint_as_float(kv.z << 16), acc);
        acc = fmaf(x1.y, __uint_as_float(kv.z & 0xffff0000u), acc);
        acc = fmaf(x1.z, __uint_as_float(kv.w << 16), acc);
        acc = fmaf(x1.w, __uint_as_float(kv.w & 0xffff0000u), acc);
    }
    S[((size_t)j * heads + h) * lds + i0 + lane] = __fmul_rn(bf16r(acc), scaling);
}

// k_attn_value: block = 32 latent columns (lane = column) x 8 heads (warp = head) of one position; the keys in chunks of kVaK:
// their 64-byte column slices (16-byte reads) and the 8 heads' probabilities staged in shared memory, the next chunk read into
// registers while this one is summed. olat = the fma chain over the keys in order, as k_attn_value.
constexpr int kVaK = 128, kVaH = 8;
__global__ void __launch_bounds__(256) k_attn_value_t(float *olat, const float *S, size_t lds, const uint16_t *cache, int ring,
                                                      const uint16_t *kvs, int pos0, HyKeys K, int heads, int rank, int rope) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.z, pos0);
    __shared__ __align__(16) uint16_t vs[kVaK][32];
    __shared__ __align__(16) float ps[kVaH][kVaK];
    const int j = blockIdx.z, c0 = blockIdx.x * 32, h0 = blockIdx.y * kVaH, nk = sp.nk, la = rank + rope;
    const int lane = threadIdx.x & 31, w = threadIdx.x / 32, h = h0 + w;
    uint4 kreg[2];
    float preg[4];
    auto load = [&](int i0) {  // thread t: slices t, t + 256 (row t / 4, quarter t % 4); probabilities t + 256 r (head, key)
        const int cnt = min(kVaK, nk - i0);
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int t = threadIdx.x + 256 * r, kk = t >> 2;
            if (kk < cnt) kreg[r] = *reinterpret_cast<const uint4 *>(key_row(K, sp, j, i0 + kk, cache, ring, kvs, la) + c0 + (t & 3) * 8);
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int t = threadIdx.x + 256 * r, hh = t / kVaK, kk = t % kVaK;
            preg[r] = kk < cnt && h0 + hh < heads ? S[((size_t)j * heads + h0 + hh) * lds + i0 + kk] : 0.f;
        }
    };
    float acc = 0.f;
    if (nk > 0) load(0);
    for (int i0 = 0; i0 < nk; i0 += kVaK) {
        const int cnt = min(kVaK, nk - i0);
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int t = threadIdx.x + 256 * r;
            if ((t >> 2) < cnt) *reinterpret_cast<uint4 *>(&vs[t >> 2][(t & 3) * 8]) = kreg[r];
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int t = threadIdx.x + 256 * r;
            ps[t / kVaK][t % kVaK] = preg[r];
        }
        __syncthreads();
        if (i0 + kVaK < nk) load(i0 + kVaK);
        if (h < heads)
            for (int kk = 0; kk < cnt; kk++) acc = fmaf(ps[w][kk], bf(vs[kk][lane]), acc);
    }
    if (h < heads) olat[((size_t)j * heads + h) * rank + c0 + lane] = acc;
}

// k_attn_scores_t for NP >= 2 positions whose keys are each one contiguous token range (sliding layers, indexed layers below
// dense_max): a block stages a tile of the tokens of the union lo_0 .. q_{NP-1} once and every position takes the tokens of
// its own range from it, each score still the same chain as k_attn_scores. (The weighted sum stays per position, k_attn_value_t:
// staging every position's probabilities per key chunk made it slower, 31 -> 57 us at 2 positions and 512 keys.)
template <int NP>
__device__ __forceinline__ void key_spans(KeySpan (&sp)[NP], const HyKeys &K, int pos0) {
#pragma unroll
    for (int j = 0; j < NP; j++) sp[j] = key_span(K, j, pos0);
}
__device__ __forceinline__ const uint16_t *tok_row(int t, int pos0, const uint16_t *cache, int ring, const uint16_t *kvs, int len) {
    return t >= pos0 ? kvs + (size_t)(t - pos0) * len : cache + (size_t)(ring ? t % ring : t) * len;
}
template <int NP>
__global__ void __launch_bounds__(256) k_attn_scores_sh(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring,
                                                        const uint16_t *kvs, int pos0, HyKeys K, int heads, int rank, int rope, float scaling) {
    pdl_wait();
    __shared__ __align__(16) uint16_t ks[kScK][kScRow];
    KeySpan sp[NP];
    key_spans<NP>(sp, K, pos0);
    const int u1 = sp[NP - 1].lo + sp[NP - 1].nk, t0 = sp[0].lo + blockIdx.x * kScK, la = rank + rope, c16 = la / 8;
    if (t0 >= u1) return;
    const int cnt = min(kScK, u1 - t0);
    for (int t = threadIdx.x; t < cnt * c16; t += blockDim.x) {
        const int kk = t / c16, q = t % c16;
        *reinterpret_cast<uint4 *>(&ks[kk][q * 8]) = *reinterpret_cast<const uint4 *>(tok_row(t0 + kk, sp[0].pos0, cache, ring, kvs, la) + q * 8);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, h = blockIdx.y * kScH + threadIdx.x / 32;
    if (lane >= cnt || h >= heads) return;
    const uint4 *kr = reinterpret_cast<const uint4 *>(ks[lane]);
    float acc[NP];
#pragma unroll
    for (int j = 0; j < NP; j++) acc[j] = 0.f;
    for (int q = 0; q < c16; q++) {
        const uint4 kv = kr[q];
        const float k0 = __uint_as_float(kv.x << 16), k1 = __uint_as_float(kv.x & 0xffff0000u), k2 = __uint_as_float(kv.y << 16),
                    k3 = __uint_as_float(kv.y & 0xffff0000u), k4 = __uint_as_float(kv.z << 16), k5 = __uint_as_float(kv.z & 0xffff0000u),
                    k6 = __uint_as_float(kv.w << 16), k7 = __uint_as_float(kv.w & 0xffff0000u);
#pragma unroll
        for (int j = 0; j < NP; j++) {
            const float4 *qh = reinterpret_cast<const float4 *>(qa + ((size_t)j * heads + h) * la);
            const float4 x0 = __ldg(qh + 2 * q), x1 = __ldg(qh + 2 * q + 1);
            float a = acc[j];
            a = fmaf(x0.x, k0, a);
            a = fmaf(x0.y, k1, a);
            a = fmaf(x0.z, k2, a);
            a = fmaf(x0.w, k3, a);
            a = fmaf(x1.x, k4, a);
            a = fmaf(x1.y, k5, a);
            a = fmaf(x1.z, k6, a);
            a = fmaf(x1.w, k7, a);
            acc[j] = a;
        }
    }
    const int t = t0 + lane;
#pragma unroll
    for (int j = 0; j < NP; j++)
        if (t >= sp[j].lo && t < sp[j].lo + sp[j].nk) S[((size_t)j * heads + h) * lds + t - sp[j].lo] = __fmul_rn(bf16r(acc[j]), scaling);
}
// Register-blocked forms (each load feeds several chains; the chains and their order as above):
// k_attn_scores_r<HPT, NP>: a block stages 32 keys (lane = key) for 8 HPT heads (warp w: heads HPT w ..), each thread HPT
// heads' chains of its key; NP == 1 one position (grid z), NP > 1 the token tiles of the NP positions' union (as
// k_attn_scores_sh), NP HPT chains a thread. The d loop is unrolled by 2 so the next key and query values are read ahead.
template <int HPT, int NP>
__global__ void __launch_bounds__(256) k_attn_scores_r(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring,
                                                       const uint16_t *kvs, int pos0, HyKeys K, int heads, int rank, int rope, float scaling) {
    pdl_wait();
    __shared__ __align__(16) uint16_t ks[kScK][kScRow];
    const int jz = NP == 1 ? blockIdx.z : 0, la = rank + rope, c16 = la / 8;
    KeySpan sp[NP];
#pragma unroll
    for (int j = 0; j < NP; j++) sp[j] = key_span(K, jz + j, pos0);
    const int i0 = (NP == 1 ? 0 : sp[0].lo) + blockIdx.x * kScK, end = NP == 1 ? sp[0].nk : sp[NP - 1].lo + sp[NP - 1].nk;
    if (i0 >= end) return;
    const int cnt = min(kScK, end - i0);
    for (int t = threadIdx.x; t < cnt * c16; t += blockDim.x) {
        const int kk = t / c16, q = t % c16;
        const uint16_t *row = NP == 1 ? key_row(K, sp[0], jz, i0 + kk, cache, ring, kvs, la) : tok_row(i0 + kk, sp[0].pos0, cache, ring, kvs, la);
        *reinterpret_cast<uint4 *>(&ks[kk][q * 8]) = *reinterpret_cast<const uint4 *>(row + q * 8);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, hb = (blockIdx.y * 8 + threadIdx.x / 32) * HPT;
    if (lane >= cnt || hb >= heads) return;
    const uint4 *kr = reinterpret_cast<const uint4 *>(ks[lane]);
    const float4 *qb = reinterpret_cast<const float4 *>(qa + ((size_t)jz * heads + hb) * la);
    const size_t qh = (size_t)la / 4, qj = (size_t)heads * la / 4;  // float4 strides: a head, a position
    float acc[NP][HPT];
#pragma unroll
    for (int j = 0; j < NP; j++)
#pragma unroll
        for (int e = 0; e < HPT; e++) acc[j][e] = 0.f;
#pragma unroll 2
    for (int q = 0; q < c16; q++) {
        const uint4 kv = kr[q];
        const float k0 = __uint_as_float(kv.x << 16), k1 = __uint_as_float(kv.x & 0xffff0000u), k2 = __uint_as_float(kv.y << 16),
                    k3 = __uint_as_float(kv.y & 0xffff0000u), k4 = __uint_as_float(kv.z << 16), k5 = __uint_as_float(kv.z & 0xffff0000u),
                    k6 = __uint_as_float(kv.w << 16), k7 = __uint_as_float(kv.w & 0xffff0000u);
#pragma unroll
        for (int j = 0; j < NP; j++)
#pragma unroll
            for (int e = 0; e < HPT; e++) {
                const float4 *qe = qb + j * qj + e * qh + 2 * q;
                const float4 x0 = __ldg(qe), x1 = __ldg(qe + 1);
                float a = acc[j][e];
                a = fmaf(x0.x, k0, a);
                a = fmaf(x0.y, k1, a);
                a = fmaf(x0.z, k2, a);
                a = fmaf(x0.w, k3, a);
                a = fmaf(x1.x, k4, a);
                a = fmaf(x1.y, k5, a);
                a = fmaf(x1.z, k6, a);
                a = fmaf(x1.w, k7, a);
                acc[j][e] = a;
            }
    }
    const int t = i0 + lane;
#pragma unroll
    for (int j = 0; j < NP; j++) {
        if (NP > 1 && (t < sp[j].lo || t >= sp[j].lo + sp[j].nk)) continue;
        const int i = NP == 1 ? t : t - sp[j].lo;
#pragma unroll
        for (int e = 0; e < HPT; e++) S[((size_t)(jz + j) * heads + hb + e) * lds + i] = __fmul_rn(bf16r(acc[j][e]), scaling);
    }
}

// k_attn_value_r<HPT>: block = 64 latent columns (lane = 2 adjacent columns, one 4-byte read) x 8 HPT heads (warp w: heads
// HPT w ..), one position (grid z); keys in chunks of kVaK, their 128-byte column slices and the heads' probabilities (key-major,
// a warp's HPT heads adjacent) staged in shared memory; each thread HPT x 2 chains over the keys in order, as k_attn_value.
template <int HPT>
__global__ void __launch_bounds__(256) k_attn_value_r(float *olat, const float *S, size_t lds, const uint16_t *cache, int ring,
                                                      const uint16_t *kvs, int pos0, HyKeys K, int heads, int rank, int rope) {
    pdl_wait();
    constexpr int HB = 8 * HPT, PS = HB + 4;  // heads a block; a staged key's row of probabilities (padded)
    __shared__ __align__(16) uint16_t vs[kVaK][64];
    __shared__ __align__(16) float ps[kVaK][PS];
    const int j = blockIdx.z, c0 = blockIdx.x * 64, h0 = blockIdx.y * HB, la = rank + rope;
    const KeySpan sp = key_span(K, j, pos0);
    const int lane = threadIdx.x & 31, hw = threadIdx.x / 32 * HPT;
    float acc[HPT][2];
#pragma unroll
    for (int e = 0; e < HPT; e++) acc[e][0] = acc[e][1] = 0.f;
    for (int i0 = 0; i0 < sp.nk; i0 += kVaK) {
        const int cnt = min(kVaK, sp.nk - i0);
        __syncthreads();
        for (int t = threadIdx.x; t < cnt * 8; t += 256)
            *reinterpret_cast<uint4 *>(&vs[t >> 3][(t & 7) * 8]) =
                *reinterpret_cast<const uint4 *>(key_row(K, sp, j, i0 + (t >> 3), cache, ring, kvs, la) + c0 + (t & 7) * 8);
        for (int t = threadIdx.x; t < HB * kVaK; t += 256) {
            const int hh = t / kVaK, kk = t % kVaK;
            ps[kk][hh] = kk < cnt && h0 + hh < heads ? S[((size_t)j * heads + h0 + hh) * lds + i0 + kk] : 0.f;
        }
        __syncthreads();
#pragma unroll 4
        for (int kk = 0; kk < cnt; kk++) {
            const uint32_t v2 = *reinterpret_cast<const uint32_t *>(&vs[kk][2 * lane]);
            const float v0 = __uint_as_float(v2 << 16), v1 = __uint_as_float(v2 & 0xffff0000u);
            float pv[HPT];
            if constexpr (HPT % 4 == 0) {
#pragma unroll
                for (int e = 0; e < HPT; e += 4) *reinterpret_cast<float4 *>(pv + e) = *reinterpret_cast<const float4 *>(&ps[kk][hw + e]);
            } else {
#pragma unroll
                for (int e = 0; e < HPT; e++) pv[e] = ps[kk][hw + e];
            }
#pragma unroll
            for (int e = 0; e < HPT; e++) {
                acc[e][0] = fmaf(pv[e], v0, acc[e][0]);
                acc[e][1] = fmaf(pv[e], v1, acc[e][1]);
            }
        }
    }
#pragma unroll
    for (int e = 0; e < HPT; e++) {
        const int h = h0 + hw + e;
        if (h < heads) {
            float *o = olat + ((size_t)j * heads + h) * rank + c0 + 2 * lane;
            o[0] = acc[e][0], o[1] = acc[e][1];
        }
    }
}

// k_attn_vup_gate: warp = kVgR rows v of one head, each lane reads 16-byte pieces of the rows (before pdl_wait: weights only),
// they go through shared memory so that lane l still takes the columns c = l + 32 t in order; olat of the NP positions staged
// in shared memory. Same chains, same warp_sum, same gate and roundings as k_attn_vup_gate.
constexpr int kVgR = 2, kVgRank = 512;
template <int NP>
__global__ void __launch_bounds__(256) k_attn_vup_gate_v(float *out, const float *olat, const __nv_bfloat16 *kvb, const float *gate,
                                                         int heads, int nope, int vdim) {
    __shared__ __align__(16) float os[NP][kVgRank];
    __shared__ __align__(16) uint16_t wsm[8][kVgR][kVgRank];
    const int h = blockIdx.x, w = threadIdx.x / 32, lane = threadIdx.x & 31, v0 = (blockIdx.y * 8 + w) * kVgR;
    uint4 r[kVgR][2];
#pragma unroll
    for (int rr = 0; rr < kVgR; rr++) {
        const uint4 *src = reinterpret_cast<const uint4 *>(kvb + ((size_t)h * (nope + vdim) + nope + v0 + rr) * kVgRank);
        r[rr][0] = __ldcs(src + lane);
        r[rr][1] = __ldcs(src + 32 + lane);
    }
    pdl_wait();
    for (int t = threadIdx.x; t < NP * kVgRank; t += 256)
        os[t / kVgRank][t % kVgRank] = olat[((size_t)(t / kVgRank) * heads + h) * kVgRank + t % kVgRank];
#pragma unroll
    for (int rr = 0; rr < kVgR; rr++) {
        reinterpret_cast<uint4 *>(wsm[w][rr])[lane] = r[rr][0];
        reinterpret_cast<uint4 *>(wsm[w][rr])[32 + lane] = r[rr][1];
    }
    __syncthreads();
#pragma unroll
    for (int rr = 0; rr < kVgR; rr++) {
        const int v = v0 + rr;
        float acc[NP];
#pragma unroll
        for (int j = 0; j < NP; j++) acc[j] = 0.f;
        for (int c = lane; c < kVgRank; c += 32) {
            const float wv = bf(wsm[w][rr][c]);
#pragma unroll
            for (int j = 0; j < NP; j++) acc[j] = fmaf(os[j][c], wv, acc[j]);
        }
#pragma unroll
        for (int j = 0; j < NP; j++) {
            const float a = warp_sum(acc[j]);
            if (lane == 0) {
                const size_t at = (size_t)j * heads * vdim + (size_t)h * vdim + v;
                if (!gate) {  // no output gate (GLM-5.3-Flash): the attention output as it is
                    out[at] = bf16r(a);
                    continue;
                }
                const float g = bf16r(1.f / (1.f + expf(-gate[at])));
                out[at] = bf16r(__fmul_rn(bf16r(a), g));
            }
        }
    }
}

// hy_attn_rope in one launch: block x < heads rotates head x's rope columns of qa (k_rope_il on the absorbed query), block
// heads the latent row (k_rope_il on kv) and writes the whole row as BF16 (k_hy_to_bf16); y = position.
__global__ void k_hy_attn_rope(float *qa, float *kv, uint16_t *kvs, const float *table, const int *dpos, int pos0, int heads, int rank,
                               int rope) {
    pdl_wait();
    const int j = blockIdx.y, h = blockIdx.x, la = rank + rope, half = rope / 2;
    const int p = (dpos ? *dpos : pos0) + j;
    float *row = h < heads ? qa + ((size_t)j * heads + h) * la : kv + (size_t)j * la;
    for (int f = threadIdx.x; f < half; f += blockDim.x) {
        float *v = row + rank + 2 * f;
        const float *cs = table + ((size_t)p * half + f) * 2;
        const float c = cs[0], sn = cs[1], x0 = v[0], x1 = v[1];
        v[0] = bf16r(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, sn)));
        v[1] = bf16r(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, sn)));
    }
    if (h < heads) return;
    __syncthreads();
    for (int i = threadIdx.x; i < la; i += blockDim.x) kvs[(size_t)j * la + i] = (uint16_t)(__float_as_uint(row[i]) >> 16);
}

// STBL_HY_EAGER (a diagnostic, slow): the reference's unabsorbed eager attention instead of the absorbed form. Scores: each key's
// k_nope = bf16(kv_b[h (nope + vdim) + d] . latent) (expand_kv's BF16 kv_b_proj), S = bf16(q_nope . k_nope + q_rot . k_rot) *
// scaling (torch.matmul in BF16); warp per key, lanes over d. q: q_b's output [n][heads][nope + rope] (q_rot not rotated: the
// rotated one is in qa's last rope columns).
__global__ void k_eager_scores(float *S, size_t lds, const float *q, const float *qa, const __nv_bfloat16 *kvb, const uint16_t *cache,
                               int ring, const uint16_t *kvs, int pos0, HyKeys K, int heads, int nope, int rope, int vdim, int rank,
                               float scaling) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.y, pos0);
    const int h = blockIdx.x, j = blockIdx.y, nk = sp.nk, la = rank + rope, qk = nope + rope;
    const int w = threadIdx.x / 32, lane = threadIdx.x & 31;
    const float *qn = q + ((size_t)j * heads + h) * qk, *qr = qa + ((size_t)j * heads + h) * la + rank;
    for (int i = w; i < nk; i += blockDim.x / 32) {
        const uint16_t *row = key_row(K, sp, j, i, cache, ring, kvs, la);
        float acc = 0.f;
        for (int d = lane; d < nope; d += 32) {
            const __nv_bfloat16 *wr = kvb + ((size_t)h * (nope + vdim) + d) * rank;
            float kd = 0.f;
            for (int r = 0; r < rank; r++) kd = fmaf(__bfloat162float(wr[r]), bf(row[r]), kd);
            acc = fmaf(qn[d], bf16r(kd), acc);
        }
        for (int d = lane; d < rope; d += 32) acc = fmaf(qr[d], bf(row[rank + d]), acc);
        acc = warp_sum(acc);
        if (lane == 0) S[((size_t)j * heads + h) * lds + i] = __fmul_rn(bf16r(acc), scaling);
    }
}

// The eager value side: v_i = bf16(kv_b[h (nope + vdim) + nope + v] . latent_i), out = bf16(sum_i p_i v_i) (torch.matmul in BF16),
// then times bf16(sigmoid(gate)) as k_attn_vup_gate: out[j][h vdim + v]. Thread per v.
__global__ void k_eager_value_gate(float *out, const float *S, size_t lds, const __nv_bfloat16 *kvb, const float *gate,
                                   const uint16_t *cache, int ring, const uint16_t *kvs, int pos0, HyKeys K, int heads, int nope,
                                   int rope, int vdim, int rank) {
    pdl_wait();
    const KeySpan sp = key_span(K, blockIdx.y, pos0);
    const int h = blockIdx.x, j = blockIdx.y, nk = sp.nk, la = rank + rope;
    for (int v = threadIdx.x; v < vdim; v += blockDim.x) {
        const __nv_bfloat16 *wr = kvb + ((size_t)h * (nope + vdim) + nope + v) * rank;
        float acc = 0.f;
        for (int i = 0; i < nk; i++) {
            const uint16_t *row = key_row(K, sp, j, i, cache, ring, kvs, la);
            float vv = 0.f;
            for (int r = 0; r < rank; r++) vv = fmaf(__bfloat162float(wr[r]), bf(row[r]), vv);
            acc = fmaf(S[((size_t)j * heads + h) * lds + i], bf16r(vv), acc);
        }
        const size_t at = (size_t)j * heads * vdim + (size_t)h * vdim + v;
        const float g = gate ? bf16r(1.f / (1.f + expf(-gate[at]))) : 1.f;  // no gate: times 1 (exact)
        out[at] = bf16r(gate ? __fmul_rn(bf16r(acc), g) : bf16r(acc));
    }
}

}  // namespace

extern "C" {

void stbl_hy_eager_scores(float *S, size_t lds, const float *q, const float *qa, const void *kvb, const uint16_t *cache, int ring,
                          const uint16_t *kvs, int pos0, const HyKeys *keys, int n, int heads, int nope, int rope, int vdim, int rank,
                          float scaling, cudaStream_t st) {
    if (n >= 1 && n <= 8)
        launch(k_eager_scores, dim3(heads, n), 256, 0, st, S, lds, q, qa, (const __nv_bfloat16 *)kvb, cache, ring, kvs, pos0, *keys,
               heads, nope, rope, vdim, rank, scaling);
}

void stbl_hy_eager_value_gate(float *out, const float *S, size_t lds, const void *kvb, const float *gate, const uint16_t *cache,
                              int ring, const uint16_t *kvs, int pos0, const HyKeys *keys, int n, int heads, int nope, int rope,
                              int vdim, int rank, cudaStream_t st) {
    if (n >= 1 && n <= 8)
        launch(k_eager_value_gate, dim3(heads, n), 256, 0, st, out, S, lds, (const __nv_bfloat16 *)kvb, gate, cache, ring, kvs, pos0,
               *keys, heads, nope, rope, vdim, rank);
}

// The register-blocked scores / weighted-sum kernels' heads per thread (0: the one-chain kernels); -1 (default): by the key count,
// as bench_hy4.py measured the forms (v4a): scores 2 heads a thread from 384 keys on (512: 19.8 -> 15.9 us; 177: 7.8 -> 10.5),
// the weighted sum 2 heads a thread up to 640 keys (512 at 2 positions: 32.5 -> 19.2 us; 2041: 44.8 -> 65.1). stbl_hy_attn_tune
// fixes them (the bench's sweep).
static int g_sc_hpt = -1, g_va_hpt = -1;
void stbl_hy_attn_tune(int scores_hpt, int value_hpt) { g_sc_hpt = scores_hpt, g_va_hpt = value_hpt; }

// The token count of the union of n >= 2 positions' keys when each is one contiguous range nested in order (lo and the range's
// end non-decreasing; a graph replay's sliding windows always), else 0 (one position, or groups: the per-position kernels).
static int keys_union(const HyKeys *K, int n) {
    if (n < 2) return 0;
    if (K->dpos) return K->dense_max > 0 ? 0 : K->win + n - 1;  // an indexed layer's positions may have groups
    for (int j = 0; j < n; j++)
        if (K->ng[j] || (j && (K->lo[j] < K->lo[j - 1] || K->lo[j] + K->nk[j] < K->lo[j - 1] + K->nk[j - 1]))) return 0;
    return K->lo[n - 1] + K->nk[n - 1] - K->lo[0];
}

void stbl_hy_attn_rope(float *qa, float *kv, uint16_t *kvs, const float *table, const int *dpos, int pos0, int n, int heads, int rank,
                       int rope, cudaStream_t st) {
    if (n >= 1 && n <= 8) launch(k_hy_attn_rope, dim3(heads + 1, n), 64, 0, st, qa, kv, kvs, table, dpos, pos0, heads, rank, rope);
}
void stbl_hy_q_absorb(float *qa, const float *q, const void *kvb, int n, int heads, int nope, int rope, int vdim, int rank, cudaStream_t st) {
    if (n < 1 || n > 8) return;
    if (!kernels_old() && nope % kQaU == 0 && nope <= kQaNope && rank % (2 * kQaT) == 0 && !((uintptr_t)kvb & 3)) {
        const dim3 g(heads, rank / (2 * kQaT));
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)kvb;
        switch (n) {
#define QA(c) case c: launch(k_q_absorb_v<c>, g, kQaT, 0, st, qa, q, w, heads, nope, rope, vdim, rank); break;
            QA(1) QA(2) QA(3) QA(4) QA(5) QA(6) QA(7) QA(8)
#undef QA
        }
        return;
    }
    launch(k_q_absorb, dim3(heads, GRID(rank, 128)), 128, 0, st, qa, q, (const __nv_bfloat16 *)kvb, n, heads, nope, rope, vdim, rank);
}

void stbl_hy_attn_scores(float *S, size_t lds, const float *qa, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                    const HyKeys *keys, int n, int heads, int rank, int rope, float scaling, cudaStream_t st) {
    int most = 0;
    for (int j = 0; j < n; j++) most = keys->nk[j] > most ? keys->nk[j] : most;
    if (keys->dpos) most = keys->dense_max > 0 ? keys->dense_max : keys->win;  // a graph's replay: what bounds every position's keys
    if (n < 1 || n > 8 || most < 1 || rank + rope > kRowMax) return;
    if (!kernels_old() && (rank + rope) % 8 == 0 && rank + rope <= kScRow && !(((uintptr_t)cache | (uintptr_t)kvs | (uintptr_t)qa) & 15)) {
        // the form by the keys: a graph replay's from the host's hint in nk[0] (the recipe keeps it fixed per captured graph)
        const int hint = keys->dpos ? keys->nk[0] : most;
        const int u = keys_union(keys, n), hpt = g_sc_hpt >= 0 ? g_sc_hpt : hint >= 384 ? 2 : 0;
        if (hpt == 2 || hpt == 4) {  // register-blocked
            if (heads % hpt == 0 && u > 0) {
                const dim3 g(GRID(u, kScK), GRID(heads, 8 * hpt));
                switch (n * 8 + hpt) {
#define SR(c, h) case c * 8 + h: launch(k_attn_scores_r<h, c>, g, 256, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads, rank, rope, scaling); break;
                    SR(2, 2) SR(3, 2) SR(4, 2) SR(5, 2) SR(6, 2) SR(7, 2) SR(8, 2) SR(2, 4) SR(3, 4) SR(4, 4) SR(5, 4) SR(6, 4) SR(7, 4) SR(8, 4)
#undef SR
                }
                return;
            }
            if (heads % hpt == 0) {
                const dim3 g(GRID(most, kScK), GRID(heads, 8 * hpt), n);
                if (hpt == 2) launch(k_attn_scores_r<2, 1>, g, 256, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads, rank, rope, scaling);
                else launch(k_attn_scores_r<4, 1>, g, 256, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads, rank, rope, scaling);
                return;
            }
        }
        if (u > 0) {
            const dim3 g(GRID(u, kScK), GRID(heads, kScH));
            switch (n) {
#define SSH(c) case c: launch(k_attn_scores_sh<c>, g, 256, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads, rank, rope, scaling); break;
                SSH(2) SSH(3) SSH(4) SSH(5) SSH(6) SSH(7) SSH(8)
#undef SSH
            }
            return;
        }
        launch(k_attn_scores_t, dim3(GRID(most, kScK), GRID(heads, kScH), n), 256, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads,
               rank, rope, scaling);
        return;
    }
    launch(k_attn_scores, dim3(GRID(most, kKeyTile), n), kKeyTile * 8, 0, st, S, lds, qa, cache, ring, kvs, pos0, *keys, heads, rank,
           rope, scaling);
}

void stbl_hy_attn_softmax(float *S, size_t lds, const float *sinks, const HyKeys *keys, int n, int heads, cudaStream_t st) {
    if (n >= 1 && n <= 8) launch(k_attn_softmax, dim3(heads, n), 256, 0, st, S, lds, sinks, *keys, heads);
}

void stbl_hy_attn_value(float *olat, const float *S, size_t lds, const uint16_t *cache, int ring, const uint16_t *kvs, int pos0,
                   const HyKeys *keys, int n, int heads, int rank, int rope, cudaStream_t st) {
    if (n < 1 || n > 8) return;
    int most = 0;
    for (int j = 0; j < n; j++) most = keys->nk[j] > most ? keys->nk[j] : most;
    if (keys->dpos) most = keys->nk[1];  // a graph replay: the host's hint
    const int va = g_va_hpt >= 0 ? g_va_hpt : most <= 640 ? 2 : 0;
    if (!kernels_old() && rank % 64 == 0 && (rank + rope) % 8 == 0 && !(((uintptr_t)cache | (uintptr_t)kvs) & 15) &&
        (va == 2 || va == 4)) {  // register-blocked
        const dim3 g(rank / 64, GRID(heads, 8 * va), n);
        if (va == 2) launch(k_attn_value_r<2>, g, 256, 0, st, olat, S, lds, cache, ring, kvs, pos0, *keys, heads, rank, rope);
        else launch(k_attn_value_r<4>, g, 256, 0, st, olat, S, lds, cache, ring, kvs, pos0, *keys, heads, rank, rope);
        return;
    }
    if (!kernels_old() && rank % 32 == 0 && (rank + rope) % 8 == 0 && !(((uintptr_t)cache | (uintptr_t)kvs) & 15)) {
        launch(k_attn_value_t, dim3(rank / 32, GRID(heads, kVaH), n), 256, 0, st, olat, S, lds, cache, ring, kvs, pos0, *keys, heads, rank, rope);
        return;
    }
    if (heads <= 64 && rank % 32 == 0)
        launch(k_attn_value, dim3(rank / 32, n), 256, 0, st, olat, S, lds, cache, ring, kvs, pos0, *keys, heads, rank, rope);
}

void stbl_hy_attn_vup_gate(float *out, const float *olat, const void *kvb, const float *gate, int n, int heads, int nope, int vdim,
                      int rank, cudaStream_t st) {
    if (n < 1 || n > 8) return;
    if (!kernels_old() && rank == kVgRank && vdim % (8 * kVgR) == 0 && !((uintptr_t)kvb & 15)) {
        const dim3 g(heads, vdim / (8 * kVgR));
        const __nv_bfloat16 *w = (const __nv_bfloat16 *)kvb;
        switch (n) {
#define VG(c) case c: launch(k_attn_vup_gate_v<c>, g, 256, 0, st, out, olat, w, gate, heads, nope, vdim); break;
            VG(1) VG(2) VG(3) VG(4) VG(5) VG(6) VG(7) VG(8)
#undef VG
        }
        return;
    }
    launch(k_attn_vup_gate, dim3(heads, GRID(vdim, 8)), 256, 0, st, out, olat, (const __nv_bfloat16 *)kvb, gate, n, heads, nope,
               vdim, rank);
}

}  // extern "C"
