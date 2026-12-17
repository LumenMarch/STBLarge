// split_engine.py: stbl/prefill_kernels.cuh lines 919-1120, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"
#include "ops/attn_mqa.cuh"

namespace {

// Sparse attention rows of query z0 + z of a prefill chunk (positions first, first + 1, ...): AttnBatch with the whole
// chunk's window rows in kvs and the scores in sc [query][kAttnMax]. When Kv2Fp4=true, kv2 is packed NVFP4 (tagged bit 0).
template <bool Kv2Fp4 = false>
struct AttnPf {
    const float *win;
    const void *kv2;
    const float *kvs;
    const int *picks;
    float *sc;
    int w, first, z0, ktop, ratio, pstride, d, win_floor;
    int pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)(z0 + z) * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;
        if (p < win_floor) return nullptr;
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
    __device__ float *scores(int z) const { return sc + (size_t)z * kAttnMax; }
};

// k_rope for n rows, row y at position p0 + y * pstep of the table (x + y * xstride).
__global__ void k_pf_rope(float *x, size_t xstride, const float *table, int p0, int pstep, int heads, int width, int rope,
                          int inverse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = rope / 2;
    if (i >= heads * pairs) return;
    x += blockIdx.y * xstride;
    const float *cos_sin = table + ((size_t)p0 + (size_t)blockIdx.y * pstep) * rope;
    const int h = i / pairs, p = i % pairs;
    float *v = x + (size_t)h * width + (width - rope) + 2 * p;
    const float c = cos_sin[2 * p], s = inverse ? -cos_sin[2 * p + 1] : cos_sin[2 * p + 1];
    const float a = v[0], b = v[1];
    v[0] = bf16r(a * c - b * s);
    v[1] = bf16r(a * s + b * c);
}

// bf16 <-> fp32 copies of bf16 values (exact).
__global__ void k_pf_to_bf16(__nv_bfloat16 *out, const float *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
__global__ void k_pf_from_bf16(float *out, const __nv_bfloat16 *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

// k_attn_out_list with HB heads per block (each kv value loaded serves them all): the same products, exps and sums per head.
// k_attn_scores with each thread taking four neighbouring lanes' chains (STBL_PF_SCORES2): thread t of an 8-thread group
// holds values 4t .. 4t + 3 of each 32 of the pick's row (one 16-byte load each), runs lanes 4t .. 4t + 3's FMA chains
// over them in order for each head, then the warp butterfly's additions in its order (xor 16, 8, 4 across the group, xor
// 2, 1 within the thread). The block's 32 groups take its picks in turn. Needs d % 128 == 0, d <= 512.
template <class R, int PB, bool Kv2Fp4 = false>
__global__ void __launch_bounds__(256) k_pf_scores2(R rows, const float *q, size_t qstride, int d, float scale, int l2_on) {
    const uint64_t pol = l2_pol_el(l2_on);
    extern __shared__ __align__(16) float qs2[];  // [kScoreHeads][d]
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;
    q += blockIdx.z * qstride;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * kScoreHeads, g = threadIdx.x >> 3, t = threadIdx.x & 7, nc = d / 32;
    for (int i = threadIdx.x; i < kScoreHeads * d; i += blockDim.x) qs2[i] = q[(size_t)h0 * d + i];
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int p = blockIdx.y * PB + g; p < t_end; p += 32) {
        const float *row = rows.row(p);
        float4 v[16];
#pragma unroll
        for (int c = 0; c < 16; c++) v[c] = row && c < nc ? kv_load4<Kv2Fp4>(row, c * 32 + 4 * t, d, pol) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int hh = 0; hh < kScoreHeads; hh++) {
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int c = 0; c < 16; c++)
                if (c < nc) {
                    const float4 qv = *(const float4 *)&qs2[hh * d + c * 32 + 4 * t];
                    a[0] = fmaf(qv.x, v[c].x, a[0]), a[1] = fmaf(qv.y, v[c].y, a[1]);
                    a[2] = fmaf(qv.z, v[c].z, a[2]), a[3] = fmaf(qv.w, v[c].w, a[3]);
                }
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) a[u] += __shfl_xor_sync(0xffffffffu, a[u], o);
            const float s = (a[0] + a[2]) + (a[1] + a[3]);
            if (t == 0) g_sc[(size_t)(h0 + hh) * n_idx + p] = row ? s * scale : -INFINITY;
        }
    }
}

template <class R, int HB, int DPT = 1, bool Kv2Fp4 = false>  // DPT: output dims per thread (STBL_PF_ATTN2: 2, the same additions per dim)
__global__ void __launch_bounds__(kAttnDims + 32) k_pf_attn_out(float *out, size_t ostride, R rows, const float *sink, int d, int l2_on) {
    const uint64_t pol = l2_pol_el(l2_on);
    extern __shared__ __align__(16) float sm[];
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    out += blockIdx.z * ostride;
    const float *g_sc = rows.scores(blockIdx.z);
    float *sc = sm;                                      // [head][pick] scores, then exps
    float *pr = sc + HB * n_idx;                         // [listed pick][head] bf16(exp)
    const float **row = (const float **)(pr + HB * n_idx);  // [listed pick] kv row
    int *tl = (int *)(row + n_idx);                      // [listed pick] its index t
    __shared__ float red[HB][2];
    __shared__ int n_list;
    const int h0 = blockIdx.x * HB, lane = threadIdx.x & 31, warp = threadIdx.x / 32, nwarp = blockDim.x / 32;
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = g_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    for (int hh = warp; hh < HB; hh += nwarp - 1) {  // the last warp builds the list
        if (warp == nwarp - 1) break;
        const float *s = sc + hh * n_idx;
        float mx = -1e30f;
        for (int t = lane; t < n_idx; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        if (lane == 0) red[hh][1] = mx;
    }
    if (warp == nwarp - 1) {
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
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    const int nl = n_list;
    for (int e = threadIdx.x; e < nl * HB; e += blockDim.x) {
        const int p = e / HB, hh = e % HB;
        pr[e] = bf16r(sc[hh * n_idx + tl[p]]);
    }
    __syncthreads();
    const int i = (blockIdx.y * kAttnDims + threadIdx.x) * DPT;
    float a[HB][DPT] = {};
    if (threadIdx.x >= kAttnDims) {  // the extra warp: the sums of exps
        if (lane < HB) {
            const float *s = sc + lane * n_idx;
            float sum = 0.f;
            for (int t = 0; t < n_idx; t++) sum += s[t];
            red[lane][0] = sum + expf(sink[h0 + lane] - red[lane][1]);
        }
    } else if (i < d) {
        auto ld = [&](int p, float *v) {
            if constexpr (DPT == 2) {
                const float2 t2 = kv_load2<Kv2Fp4>(row[p], i, d, pol);
                v[0] = t2.x, v[1] = t2.y;
            } else {
                v[0] = kv_load1<Kv2Fp4>(row[p], i, d, pol);
            }
        };
        int p = 0;
        for (; p + 32 <= nl; p += 32) {
            float v[32][DPT];
#pragma unroll
            for (int u = 0; u < 32; u++) ld(p + u, v[u]);
#pragma unroll
            for (int u = 0; u < 32; u++) {
                const float *q = pr + (size_t)(p + u) * HB;
#pragma unroll
                for (int hh = 0; hh < HB; hh++)
#pragma unroll
                    for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[u][e];
            }
        }
        for (; p < nl; p++) {
            float v[DPT];
            ld(p, v);
            const float *q = pr + (size_t)p * HB;
#pragma unroll
            for (int hh = 0; hh < HB; hh++)
#pragma unroll
                for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[e];
        }
    }
    __syncthreads();
    if (threadIdx.x < kAttnDims && i < d)
#pragma unroll
        for (int hh = 0; hh < HB; hh++)
#pragma unroll
            for (int e = 0; e < DPT; e++) out[(size_t)(h0 + hh) * d + i + e] = bf16r(a[hh][e] / red[hh][0]);
}

// Embedding rows: h[j] = hc copies of row (tokens ? tokens[j] : j) of table (bf16).
__global__ void k_pf_embed(float *h, const __nv_bfloat16 *table, const int *tokens, int dim, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t row = tokens ? (size_t)tokens[blockIdx.y] : blockIdx.y;
    const float v = __bfloat162float(table[row * dim + i]);
    for (int j = 0; j < hc; j++) h[((size_t)blockIdx.y * hc + j) * dim + i] = v;
}

// k_pf_attn_out's dynamic shared memory: an instance is granted what a launch asks for once it asks for more than it was granted
// (cudaFuncSetAttribute, checked). The device grants up to its per-block opt-in limit less the kernel's static shared memory;
// beyond that the launch would fail and leave the output as it was, so it is an error.
template <class K>
void pf_attn_grant(K k, size_t smem, size_t &granted) {
    if (smem <= granted) return;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error("sparse attention prefill: " + std::to_string(smem) +
                                 " bytes of dynamic shared memory a block were not granted (more rows a query than the device holds)");
    }
    granted = smem;
}

// STBL_PF_SCORES2 (default 2; 0: k_attn_scores and k_pf_attn_out as decode has them): 1 the prefill's sparse-attention
// scores as k_pf_scores2, 2 also its output with 2 dims per thread (k_pf_attn_out<.., 2>), the same additions per value;
// stbl_pf_scores_mode sets it (benchmarks).
static int g_pf_scores2 = [] {
    const char *e = getenv("STBL_PF_SCORES2");
    return e && e[0] ? atoi(e) : 2;
}();

template <bool Kv2Fp4>
void pf_sparse_attn_impl(float *out, const float *q, const float *win, int w, const void *kv2, const float *kvs,
                         const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                         const float *sink, int heads, int d, float scale, float *sc, int win_floor, cudaStream_t st) {
    if constexpr (Kv2Fp4) {
        if (stbl_pf_sm121_sparse_attn_fp4(out, q, win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, nq, sink, heads, d, scale, win_floor, st))
            return;
    } else {
        if (stbl_pf_sm121_sparse_attn(out, q, win, w, (const float *)kv2, kvs, picks, pstride, ktop, ratio, first, z0, nq, sink, heads, d, scale, win_floor, st))
            return;
    }
    const AttnPf<Kv2Fp4> rows{win, kv2, kvs, picks, sc, w, first, z0, ktop, ratio, pstride, d, win_floor, 0, 0, 0, nullptr};
    const size_t qd = (size_t)heads * d;
    constexpr int PB = 64;  // picks per score block
    const int l2 = l2_policy_on();
    static const int hb = [] {  // STBL_PF_HB=16: 16 heads per output block (A/B only; default 8; pf9: its logits differ)
        const char *e = getenv("STBL_PF_HB");
        return e && e[0] && atoi(e) == 16 ? 16 : 8;
    }();
    if (g_pf_scores2 && d % 128 == 0 && d <= 512)  // STBL_PF_SCORES2
        k_pf_scores2<AttnPf<Kv2Fp4>, PB, Kv2Fp4><<<dim3(heads / kScoreHeads, GRID(n_idx_max, PB), nq), 256, (size_t)kScoreHeads * d * sizeof(float), st>>>(
            rows, q + z0 * qd, qd, d, scale, l2);
    else
        k_attn_scores<AttnPf<Kv2Fp4>, PB, Kv2Fp4><<<dim3(heads / kScoreHeads, GRID(n_idx_max, PB), nq), 256, (size_t)kScoreHeads * d * sizeof(float), st>>>(
            rows, q + z0 * qd, qd, d, scale, l2);
    const size_t smem = (size_t)n_idx_max * (hb * 4 * 2 + 8 + 4);
    static size_t granted[3] = {};  // k_pf_attn_out<AttnPf, 8, 2>, <AttnPf, 16>, <AttnPf, 8>
    if (g_pf_scores2 >= 2 && hb == 8 && d % (2 * kAttnDims) == 0) {  // STBL_PF_SCORES2=2: the output 2 dims per thread too
        pf_attn_grant(k_pf_attn_out<AttnPf<Kv2Fp4>, 8, 2, Kv2Fp4>, smem, granted[0]);
        k_pf_attn_out<AttnPf<Kv2Fp4>, 8, 2, Kv2Fp4><<<dim3(heads / 8, d / (2 * kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d, l2);
    } else if (hb == 16) {
        pf_attn_grant(k_pf_attn_out<AttnPf<Kv2Fp4>, 16, 1, Kv2Fp4>, smem, granted[1]);
        k_pf_attn_out<AttnPf<Kv2Fp4>, 16, 1, Kv2Fp4><<<dim3(heads / 16, GRID(d, kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d, l2);
    } else {
        pf_attn_grant(k_pf_attn_out<AttnPf<Kv2Fp4>, 8, 1, Kv2Fp4>, smem, granted[2]);
        k_pf_attn_out<AttnPf<Kv2Fp4>, 8, 1, Kv2Fp4><<<dim3(heads / 8, GRID(d, kAttnDims), nq), kAttnDims + 32, smem, st>>>(out + z0 * qd, qd, rows, sink, d, l2);
    }
}

}  // namespace

extern "C" {

void stbl_pf_scores_mode(int v) { g_pf_scores2 = v; }
void stbl_pf_sparse_attn_floor(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                               const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                               const float *sink, int heads, int d, float scale, float *sc, int win_floor, cudaStream_t st) {
    pf_sparse_attn_impl<false>(out, q, win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, nq, n_idx_max, sink, heads, d, scale, sc, win_floor, st);
}
void stbl_pf_sparse_attn_floor_fp4(float *out, const float *q, const float *win, int w, const void *kv2_fp4, const float *kvs,
                                   const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                                   const float *sink, int heads, int d, float scale, float *sc, int win_floor, cudaStream_t st) {
    pf_sparse_attn_impl<true>(out, q, win, w, kv2_fp4, kvs, picks, pstride, ktop, ratio, first, z0, nq, n_idx_max, sink, heads, d, scale, sc, win_floor, st);
}
void stbl_pf_sparse_attn(float *out, const float *q, const float *win, int w, const float *kv2, const float *kvs,
                         const int *picks, int pstride, int ktop, int ratio, int first, int z0, int nq, int n_idx_max,
                         const float *sink, int heads, int d, float scale, float *sc, cudaStream_t st) {
    stbl_pf_sparse_attn_floor(out, q, win, w, kv2, kvs, picks, pstride, ktop, ratio, first, z0, nq, n_idx_max, sink, heads, d, scale, sc, 0, st);
}
size_t stbl_pf_attn_scores_per_query(void) { return kAttnMax; }
void stbl_pf_rope(float *x, size_t xstride, const float *table, int p0, int pstep, int n, int heads, int width, int rope,
                  int inverse, cudaStream_t st) {
    k_pf_rope<<<dim3(GRID(heads * rope / 2, 256), n), 256, 0, st>>>(x, xstride, table, p0, pstep, heads, width, rope, inverse);
}
void stbl_f32_to_bf16_async(void *out, const float *in, size_t n, cudaStream_t st) {
    k_pf_to_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>((__nv_bfloat16 *)out, in, n);
}
void stbl_bf16_to_f32_async(float *out, const void *in, size_t n, cudaStream_t st) {
    k_pf_from_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(out, (const __nv_bfloat16 *)in, n);
}
void stbl_pf_embed(float *h, const void *table, const int *tokens, int dim, int hc, int n, cudaStream_t st) {
    k_pf_embed<<<dim3(GRID(dim, 256), n), 256, 0, st>>>(h, (const __nv_bfloat16 *)table, tokens, dim, hc);
}

}  // extern "C"
