// split_engine.py: stbl/kernels.cu lines 1268-1581, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/attn_mqa.cuh"

namespace {

constexpr int kAttnHeads = 4;  // heads per k_attn_out block: each kv value loaded serves them all
__device__ float g_attn_sc[8 * kAttnMax];  // [query (blockIdx.z)][head][pick]

// The rows one query reads, in order (nullptr: none): the list idx into the window cache kv1 (idx < n1) or the
// compressed cache kv2 (row idx - n1), -1 = none. When Kv2Fp4=true, kv2 rows are 288 B packed NVFP4 (tagged bit 0).
template <bool Kv2Fp4 = false>
struct AttnList {
    const int *idx;
    int n_idx, n1, d;
    const float *kv1;
    const void *kv2;
    __device__ void at(int) {}
    __device__ int count() const { return n_idx; }
    __device__ const float *row(int t) const {
        const int r = idx[t];
        if (r < 0) return nullptr;
        if (r < n1) return kv1 + (size_t)r * d;
        if constexpr (Kv2Fp4)
            return kv_tag_fp4((const uint8_t *)kv2 + (size_t)(r - n1) * ((size_t)(d >> 1) + (size_t)(d >> 4)));
        else
            return (const float *)kv2 + (size_t)(r - n1) * d;
    }
    __device__ float *scores(int z) const { return g_attn_sc + (size_t)z * kAttnMax; }
};

// Query z of the positions first, first + 1, ... (first = *pos_dev when given, else pos0), each with the list that
// stbl_attn_idx builds for it: its nwin = min(w, pos + 1) window slots in slot order, then its npick = min(ktop,
// (pos + 1) / ratio) picks (none when ratio is 0; codes as AttnList with n1 = w). The window cache still holds the rows
// from before these positions: a slot that one of them at or before pos wrote last is read from its row of kvs.
template <bool Kv2Fp4 = false>
struct AttnBatch {
    const float *win;
    const void *kv2;
    const float *kvs;
    const int *picks, *pos_dev;
    int w, pos0, ktop, ratio, pstride, d;
    int z0;  // column offset from first (0 for normal batch; leaf depth d for stbl_sparse_attn_one)
    int first, pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        first = pos_dev ? *pos_dev : pos0;
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)z * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;  // the latest position <= pos in slot s
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        if (r < 0) return nullptr;
        if (r < w) return slot(r);
        if constexpr (Kv2Fp4)
            return kv_tag_fp4((const uint8_t *)kv2 + (size_t)(r - w) * ((size_t)(d >> 1) + (size_t)(d >> 4)));
        else
            return (const float *)kv2 + (size_t)(r - w) * d;
    }
    __device__ float *scores(int z) const { return g_attn_sc + (size_t)z * kAttnMax; }
};

// warp_sum of eight values at once: each xor step adds the pairs warp_sum adds, a lane keeping half of its values and
// handing the other half to its partner; at the end lane l holds the sum of a[l >> 2] in a[0].
__device__ __forceinline__ void warp_sum8(float (&a)[8], int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const bool hi = lane & 16;
        const float send = hi ? a[j] : a[4 + j], keep = hi ? a[4 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const bool hi = lane & 8;
        const float send = hi ? a[j] : a[2 + j], keep = hi ? a[2 + j] : a[j];
        a[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const bool hi = lane & 4;
    const float send = hi ? a[0] : a[1], keep = hi ? a[1] : a[0];
    a[0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 2);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 1);
}

// k_attn_scores for d == 512 with HB heads x PB picks per block: each lane's 16 q values of a head side by side in shared
// memory (four 16-byte reads; rows padded to kScQ floats, no bank conflicts), two picks per warp at a time and the trees
// of 8 heads by warp_sum8: every (head, pick) is the same chain of 16 products from 0 and the same tree as before.
constexpr int kScQ = 20, kScHB = 16, kScPB = 32, kScSmem = kScHB * 32 * kScQ * 4;
template <class R, int HB, int PB, bool Kv2Fp4 = false>
__global__ void __launch_bounds__(256) k_attn_scores_t(R rows, const float *q, size_t qstride, float scale, int l2_on) {
    pdl_wait();
    const uint64_t pol = l2_pol_el(l2_on);
    extern __shared__ __align__(16) float qt[];  // [HB][lane][kScQ]: q[h][lane + 32c] at c
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;
    q += blockIdx.z * qstride + (size_t)blockIdx.x * HB * 512;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * HB, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int i = threadIdx.x; i < HB * 128; i += 256) {  // (head h, lane l, quarter j): c = 4j .. 4j + 3
        const int l = i & 31, j = (i >> 5) & 3, h = i >> 7;
        const float *src = q + h * 512 + l + 128 * j;
        *(float4 *)(qt + (h * 32 + l) * kScQ + 4 * j) = make_float4(src[0], src[32], src[64], src[96]);
    }
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int t = blockIdx.y * PB + 2 * warp; t < t_end; t += 16) {
        const float *r0 = rows.row(t), *r1 = t + 1 < t_end ? rows.row(t + 1) : nullptr;
        float v0[16], v1[16];
#pragma unroll
        for (int c = 0; c < 16; c++)
            v0[c] = r0 ? kv_load1<Kv2Fp4>(r0, lane + 32 * c, 512, pol) : 0.f,
            v1[c] = r1 ? kv_load1<Kv2Fp4>(r1, lane + 32 * c, 512, pol) : 0.f;
#pragma unroll 1
        for (int hb = 0; hb < HB; hb += 8) {
            float a0[8], a1[8];
#pragma unroll
            for (int hh = 0; hh < 8; hh++) {
                const float4 *qp = (const float4 *)(qt + ((hb + hh) * 32 + lane) * kScQ);
                float x0 = 0.f, x1 = 0.f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 w = qp[j];
                    x0 += w.x * v0[4 * j], x1 += w.x * v1[4 * j];
                    x0 += w.y * v0[4 * j + 1], x1 += w.y * v1[4 * j + 1];
                    x0 += w.z * v0[4 * j + 2], x1 += w.z * v1[4 * j + 2];
                    x0 += w.w * v0[4 * j + 3], x1 += w.w * v1[4 * j + 3];
                }
                a0[hh] = x0, a1[hh] = x1;
            }
            warp_sum8(a0, lane);
            warp_sum8(a1, lane);
            if ((lane & 3) == 0) {
                const size_t h = h0 + hb + (lane >> 2);
                g_sc[h * n_idx + t] = r0 ? a0[0] * scale : -INFINITY;
                if (t + 1 < t_end) g_sc[h * n_idx + t + 1] = r1 ? a1[0] * scale : -INFINITY;
            }
        }
    }
}

__global__ void k_attn_out(float *out, const float *kv1, int n1, const float *kv2, const int *idx, int n_idx,
                           const float *sink, int d) {
    pdl_wait();
    extern __shared__ float sm[];
    float *sc = sm, *pr = sc + kAttnHeads * n_idx;  // [head][pick]: exps, bf16(exp)
    int *ids = (int *)(pr + kAttnHeads * n_idx);
    __shared__ float red[kAttnHeads][2];
    const int h0 = blockIdx.x * kAttnHeads;
    for (int t = threadIdx.x; t < n_idx; t += blockDim.x) ids[t] = idx[t];
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = g_attn_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    if (threadIdx.x < kAttnHeads) {
        const float *s = sc + threadIdx.x * n_idx;
        float mx = -1e30f;
        for (int t = 0; t < n_idx; t++) mx = fmaxf(mx, s[t]);
        red[threadIdx.x][1] = mx;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    if (threadIdx.x < kAttnHeads) {
        const float *s = sc + threadIdx.x * n_idx;
        float sum = 0.f;
        for (int t = 0; t < n_idx; t++) sum += s[t];
        red[threadIdx.x][0] = sum + expf(sink[h0 + threadIdx.x] - red[threadIdx.x][1]);
    }
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) pr[t] = bf16r(sc[t]);
    __syncthreads();
    const int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float a[kAttnHeads] = {};
    int t = 0;
    for (; t + 32 <= n_idx; t += 32) {
        float v[32];
#pragma unroll
        for (int u = 0; u < 32; u++) {
            const int r = ids[t + u];
            v[u] = r < 0 ? 0.f : (r < n1 ? kv1[(size_t)r * d + i] : kv2[(size_t)(r - n1) * d + i]);
        }
#pragma unroll
        for (int u = 0; u < 32; u++)
            if (ids[t + u] >= 0)
#pragma unroll
                for (int hh = 0; hh < kAttnHeads; hh++) a[hh] += pr[hh * n_idx + t + u] * v[u];
    }
    for (; t < n_idx; t++) {
        const int r = ids[t];
        if (r < 0) continue;
        const float v = r < n1 ? kv1[(size_t)r * d + i] : kv2[(size_t)(r - n1) * d + i];
#pragma unroll
        for (int hh = 0; hh < kAttnHeads; hh++) a[hh] += pr[hh * n_idx + t] * v;
    }
#pragma unroll
    for (int hh = 0; hh < kAttnHeads; hh++) out[(size_t)(h0 + hh) * d + i] = bf16r(a[hh] / red[hh][0]);
}

// Query blockIdx.z: out + z * ostride, rows and scores as k_attn_scores.
template <class R, bool Kv2Fp4 = false>
__global__ void __launch_bounds__(kAttnDims + 32) k_attn_out_list(float *out, size_t ostride, R rows, const float *sink,
                                                               int d, int l2_on) {
    pdl_wait();
    const uint64_t pol = l2_pol_el(l2_on);
    extern __shared__ __align__(16) float sm[];
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    out += blockIdx.z * ostride;
    const float *g_sc = rows.scores(blockIdx.z);
    float *sc = sm;                                         // [head][pick] scores, then exps
    float4 *pr = (float4 *)(sc + kAttnHeads * n_idx);       // [listed pick] bf16(exp) of the 4 heads
    const float **row = (const float **)(pr + n_idx);       // [listed pick] kv row
    int *tl = (int *)(row + n_idx);                         // [listed pick] its index t
    __shared__ float red[kAttnHeads][2];
    __shared__ int n_list;
    const int h0 = blockIdx.x * kAttnHeads, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = g_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    if (warp < kAttnHeads) {
        const float *s = sc + warp * n_idx;
        float mx = -1e30f;
        for (int t = lane; t < n_idx; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        if (lane == 0) red[warp][1] = mx;
    } else if (warp == kAttnHeads) {
        int base = 0;
        for (int t0 = 0; t0 < n_idx; t0 += 32) {
            const int t = t0 + lane;
            const float *rw = t < n_idx ? rows.row(t) : nullptr;
            const unsigned m = __ballot_sync(0xffffffffu, rw != nullptr);
            if (rw) {
                const int p = base + __popc(m & ((1u << lane) - 1));
                row[p] = rw;
                tl[p] = t;
            }
            base += __popc(m);
        }
        if (lane == 0) n_list = base;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < kAttnHeads * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    const int nl = n_list;
    for (int p = threadIdx.x; p < nl; p += blockDim.x) {
        const int t = tl[p];
        pr[p] = make_float4(bf16r(sc[t]), bf16r(sc[n_idx + t]), bf16r(sc[2 * n_idx + t]), bf16r(sc[3 * n_idx + t]));
    }
    __syncthreads();
    const int i = blockIdx.y * kAttnDims + threadIdx.x;
    float a[kAttnHeads] = {};
    if (threadIdx.x >= kAttnDims) {  // the extra warp: the sums of exps
        if (lane < kAttnHeads) {
            const float *s = sc + lane * n_idx;
            float sum = 0.f;
            for (int t = 0; t < n_idx; t++) sum += s[t];
            red[lane][0] = sum + expf(sink[h0 + lane] - red[lane][1]);
        }
    } else if (i < d) {
        int p = 0;
        for (; p + 32 <= nl; p += 32) {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; u++) v[u] = kv_load1<Kv2Fp4>(row[p + u], i, d, pol);
#pragma unroll
            for (int u = 0; u < 32; u++) {
                const float4 q = pr[p + u];
                a[0] += q.x * v[u], a[1] += q.y * v[u], a[2] += q.z * v[u], a[3] += q.w * v[u];
            }
        }
        for (; p < nl; p++) {
            const float v = kv_load1<Kv2Fp4>(row[p], i, d, pol);
            const float4 q = pr[p];
            a[0] += q.x * v, a[1] += q.y * v, a[2] += q.z * v, a[3] += q.w * v;
        }
    }
    __syncthreads();
    if (threadIdx.x < kAttnDims && i < d)
#pragma unroll
        for (int hh = 0; hh < kAttnHeads; hh++) out[(size_t)(h0 + hh) * d + i] = bf16r(a[hh] / red[hh][0]);
}

}  // namespace

extern "C" {

void stbl_sparse_attn(float *out, const float *q, const float *kv1, int n1, const float *kv2, const int *idx,
                      int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    // heads * n_idx <= kAttnMax (64 heads, at most window + index_topk + 8 picks)
    // heads % kScoreHeads == 0, d <= 512
    const AttnList<false> rows{idx, n_idx, n1, d, kv1, kv2};
    const int l2 = l2_policy_on();
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnList<false>, kScHB, kScPB, false>, dim3(heads / kScHB, GRID(n_idx, kScPB)), 256, kScSmem, st, rows, q, 0, scale, l2);
    else
        launch(k_attn_scores<AttnList<false>, 16, false>, dim3(heads / kScoreHeads, GRID(n_idx, 16)), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, 0, d, scale, l2);
    // heads % kAttnHeads == 0
    if (kernels_old())
        launch(k_attn_out, dim3(heads / kAttnHeads, GRID(d, 256)), 256, (size_t)(2 * kAttnHeads + 1) * n_idx * sizeof(float), st,
            out, kv1, n1, kv2, idx, n_idx, sink, d);
    else  // smem: scores [4][n_idx], then per listed pick 4 bf16(exp), a row pointer and its index
        launch(k_attn_out_list<AttnList<false>, false>, dim3(heads / kAttnHeads, GRID(d, kAttnDims)), kAttnDims + 32,
                      (size_t)n_idx * (kAttnHeads * 4 + 16 + 8 + 4), st, out, 0, rows, sink, d, l2);
}
void stbl_sparse_attn_fp4(float *out, const float *q, const float *kv1, int n1, const void *kv2_fp4, const int *idx,
                          int n_idx, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnList<true> rows{idx, n_idx, n1, d, kv1, kv2_fp4};
    const int l2 = l2_policy_on();
    if (d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnList<true>, kScHB, kScPB, true>, dim3(heads / kScHB, GRID(n_idx, kScPB)), 256, kScSmem, st, rows, q, 0, scale, l2);
    else
        launch(k_attn_scores<AttnList<true>, 16, true>, dim3(heads / kScoreHeads, GRID(n_idx, 16)), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, 0, d, scale, l2);
    launch(k_attn_out_list<AttnList<true>, true>, dim3(heads / kAttnHeads, GRID(d, kAttnDims)), kAttnDims + 32,
                  (size_t)n_idx * (kAttnHeads * 4 + 16 + 8 + 4), st, out, 0, rows, sink, d, l2);
}
void stbl_sparse_attn_n(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                        const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                        int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch<false> rows{win, kv2, kvs, picks, pos_dev, w, pos0, ktop, ratio, pstride, d, 0};
    const size_t qd = (size_t)heads * d;
    const int l2 = l2_policy_on();
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch<false>, kScHB, kScPB, false>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), n), 256, kScSmem, st,
            rows, q, qd, scale, l2);
    else
        launch(k_attn_scores<AttnBatch<false>, 16, false>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), n), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale, l2);
    launch(k_attn_out_list<AttnBatch<false>, false>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), n), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d, l2);
}
void stbl_sparse_attn_n_fp4(float *out, const float *q, const float *win, int w, const void *kv2_fp4, const float *kvs,
                            const int *picks, int pstride, int ktop, int ratio, const int *pos_dev, int pos0, int n,
                            int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch<true> rows{win, kv2_fp4, kvs, picks, pos_dev, w, pos0, ktop, ratio, pstride, d, 0};
    const size_t qd = (size_t)heads * d;
    const int l2 = l2_policy_on();
    if (d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch<true>, kScHB, kScPB, true>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), n), 256, kScSmem, st,
            rows, q, qd, scale, l2);
    else
        launch(k_attn_scores<AttnBatch<true>, 16, true>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), n), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale, l2);
    launch(k_attn_out_list<AttnBatch<true>, true>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), n), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d, l2);
}
void stbl_sparse_attn_one(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                          const int *picks, int ktop, int ratio, int pos0, int z0,
                          int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch<false> rows{win, kv2, kvs, picks, nullptr, w, pos0, ktop, ratio, ktop, d, z0};
    const size_t qd = (size_t)heads * d;
    const int l2 = l2_policy_on();
    if (!kernels_old() && d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch<false>, kScHB, kScPB, false>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), 1), 256, kScSmem, st,
            rows, q, qd, scale, l2);
    else
        launch(k_attn_scores<AttnBatch<false>, 16, false>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), 1), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale, l2);
    launch(k_attn_out_list<AttnBatch<false>, false>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), 1), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d, l2);
}
void stbl_sparse_attn_one_fp4(float *out, const float *q, const float *win, int w, const void *kv2_fp4, const float *kvs,
                              const int *picks, int ktop, int ratio, int pos0, int z0,
                              int n_idx_max, const float *sink, int heads, int d, float scale, cudaStream_t st) {
    const AttnBatch<true> rows{win, kv2_fp4, kvs, picks, nullptr, w, pos0, ktop, ratio, ktop, d, z0};
    const size_t qd = (size_t)heads * d;
    const int l2 = l2_policy_on();
    if (d == 512 && heads % kScHB == 0)
        launch(k_attn_scores_t<AttnBatch<true>, kScHB, kScPB, true>, dim3(heads / kScHB, GRID(n_idx_max, kScPB), 1), 256, kScSmem, st,
            rows, q, qd, scale, l2);
    else
        launch(k_attn_scores<AttnBatch<true>, 16, true>, dim3(heads / kScoreHeads, GRID(n_idx_max, 16), 1), 256, (size_t)kScoreHeads * d * sizeof(float), st,
            rows, q, qd, d, scale, l2);
    launch(k_attn_out_list<AttnBatch<true>, true>, dim3(heads / kAttnHeads, GRID(d, kAttnDims), 1), kAttnDims + 32,
                      (size_t)n_idx_max * (kAttnHeads * 4 + 16 + 8 + 4), st, out, qd, rows, sink, d, l2);
}

}  // extern "C"
