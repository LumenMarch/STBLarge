// Sampling's candidates on the GPU (stbl_sample_gpu, core/sample_api.cu; serve.py Sampler). A compile unit of its own, linked last:
// none of its code or types is shared with stbl/model.cu, which calls it through core/sample.h only.
//
// serve.py's Sampler picks the token at position t as argmax_v (y_v / T + g_v) over the tokens top_k keeps (then top_p), y the
// output head's logits, g_v = -ln(-ln u_v), u_v = (w >> 11) 2^-53 and w the v % 4-th word of numpy's Philox4x64-10 block at counter
// (v / 4 + 1, t, 0, 0), key (seed, choice). This unit finds, for each position of the last verify forward, a small set of tokens
// that holds every token that pick can give, with each one's exact logit and exact u; the host then runs Sampler's own arithmetic
// on that set (Sampler.pick_from), so the token is the one Sampler.pick gives on the full logits, bit for bit.
// - temperature alone: a bound [lo, hi] of every token's score y / T + g (the noise in float, its error inside the bound),
//   tau = the greatest lo; the tokens with hi >= tau hold the argmax and every token tied with it.
// - top_k (k <= kSgWarps): a bound [lo, hi] of every token's logit, tau = the k-th greatest of the per-warp maxima of lo (k distinct
//   tokens have lo >= tau, so the k-th greatest logit is >= tau); the tokens with hi >= tau hold every token top_k keeps.
// The logits: from a forward that wrote the full head, y exactly (lo = hi = y); from a screened forward, z (the FP8 / MXFP6 copy's
// scores) and the screen's certificate |y - z| <= cb |x| (ops/head_screen.cu), the BF16 rounding of a head that rounds (Qwen4Exp's,
// ops/head_bf16.cu) applied to both ends (it is monotone); then the candidates' exact y from stbl_head_screen_fin's rows (bit for
// bit the full head's). When a position has more than cap candidates, the full head is computed for the forward and the
// candidates found again from it. Ties of the per-warp maxima and the bounds only add candidates: never one less. A head whose rows
// are on the drive (STBL_HEAD_ROWS, core/head_rows.cpp): the candidates' rows read from there, the same kernels on them.
#include "core/sample.h"
#include "core/head_rows.h"
#include "ops/common.cuh"

#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

constexpr int kSgParts = 64, kSgThreads = 256, kSgWarps = kSgParts * kSgThreads / 32;
constexpr int kSgModels = 8;  // models with a state at once

__host__ __device__ __forceinline__ uint64_t sg_mulhi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (uint64_t)(((unsigned __int128)a * b) >> 64);
#endif
}

// numpy's Philox4x64-10 (random/src/philox/philox.h): the block at counter (c0, c1, 0, 0), key (k0, k1)
__host__ __device__ __forceinline__ void sg_philox(uint64_t c0, uint64_t c1, uint64_t k0, uint64_t k1, uint64_t *out) {
    uint64_t c2 = 0, c3 = 0;
    for (int r = 0; r < 10; r++) {
        if (r) k0 += 0x9E3779B97F4A7C15ull, k1 += 0xBB67AE8584CAA73Bull;
        const uint64_t a = 0xD2E7470EE14C6C93ull, b = 0xCA5A826395121157ull;
        const uint64_t hi0 = sg_mulhi(a, c0), lo0 = a * c0, hi1 = sg_mulhi(b, c2), lo1 = b * c2;
        const uint64_t n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0, c1 = lo1, c2 = n2, c3 = lo0;
    }
    out[0] = c0, out[1] = c1, out[2] = c2, out[3] = c3;
}

// -ln(-ln u), u = (w >> 11) 2^-53, in float: within 2^-21 (1 + |g|) of the exact value (the integer conversions round to nearest;
// 1 - u is exact as an integer; logf and log1pf within 1 ulp). u = 0: -inf (numpy: -log(inf)).
__host__ __device__ __forceinline__ float sg_gumbel(uint64_t w) {
    const uint64_t q = w >> 11;
    if (!q) return -INFINITY;
    const float a = q > (1ull << 52) ? -log1pf(-(float)((1ull << 53) - q) * 0x1p-53f) : -logf((float)q * 0x1p-53f);
    return -logf(a);
}

// A float's bounds a little below / above it (2^-20 of it and 1e-30: more than the rounding of the operation that made it)
__device__ __forceinline__ float sg_dn(float x) { return x - fabsf(x) * 0x1p-20f - 1e-30f; }
__device__ __forceinline__ float sg_up(float x) { return x + fabsf(x) * 0x1p-20f + 1e-30f; }
// a computed score s = x + g (x = y * invT, g = sg_gumbel) is within this of y / T + numpy's g (2^-16: 2^5 times the error)
__device__ __forceinline__ float sg_err(float x, float g) { return 0x1p-16f * (1.f + fabsf(x) + fabsf(g)); }

__device__ __forceinline__ float sg_round(float v, int hb) { return hb ? bf16r(v) : v; }

struct SgK {  // the kernels' arguments
    const float *src;  // [n][V]: the full logits (full) or the screen's scores z
    const float *cb, *xn;
    const int64_t *pos;
    uint64_t k0, k1;
    float invT;
    int V, n, topk, full, hb, cap;
};

// Token v's bounds at row j: the logit's (topk) or the score's (temperature alone); g the noise (temperature alone)
__device__ __forceinline__ void sg_bounds(const SgK &a, int j, int v, uint64_t w, float &lo, float &hi, int *bad) {
    const float s = a.src[(size_t)j * a.V + v];
    float ly = s, hy = s;
    if (!a.full) {
        const float c = sg_up(a.cb[v] * a.xn[j]);
        ly = sg_round(sg_dn(s - c), a.hb), hy = sg_round(sg_up(s + c), a.hb);
    }
    if (isnan(ly) || isnan(hy)) *bad = 1;
    if (a.topk) {
        lo = ly, hi = hy;
        return;
    }
    const float g = sg_gumbel(w);
    if (g == -INFINITY) {
        lo = hi = -INFINITY;
        return;
    }
    const float xl = ly * a.invT, xh = hy * a.invT;
    lo = xl + g - sg_err(xl, g), hi = xh + g + sg_err(xh, g);
}

// Row blockIdx.y: each warp's greatest lo -> wmax[j][kSgWarps]
__global__ void k_sg_lo(SgK a, float *wmax, int *bad) {
    pdl_wait();
    const int j = blockIdx.y;
    const int64_t t = a.pos[j];
    float m = -INFINITY;
    for (int gi = blockIdx.x * blockDim.x + threadIdx.x; gi * 4 < a.V; gi += gridDim.x * blockDim.x) {
        uint64_t w[4] = {0, 0, 0, 0};
        if (!a.topk) sg_philox((uint64_t)gi + 1, (uint64_t)t, a.k0, a.k1, w);
        for (int e = 0; e < 4 && gi * 4 + e < a.V; e++) {
            float lo, hi;
            sg_bounds(a, j, gi * 4 + e, w[e], lo, hi, bad + j);
            m = fmaxf(m, lo);
        }
    }
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) wmax[(size_t)j * kSgWarps + blockIdx.x * (kSgThreads / 32) + threadIdx.x / 32] = m;
}

// Row blockIdx.x: tau[j] = the K-th greatest of the kSgWarps maxima (K = topk, or 1)
__global__ void k_sg_tau(float *tau, const float *wmax, int K) {
    pdl_wait();
    const int j = blockIdx.x;
    __shared__ float s[kSgWarps];
    for (int i = threadIdx.x; i < kSgWarps; i += blockDim.x) s[i] = wmax[(size_t)j * kSgWarps + i];
    __syncthreads();
    for (int i = threadIdx.x; i < kSgWarps; i += blockDim.x) {
        const float v = s[i];
        int gt = 0, ge = 0;
        for (int q = 0; q < kSgWarps; q++) gt += s[q] > v, ge += s[q] >= v;
        if (gt < K && K <= ge) tau[j] = v;
    }
}

// Row blockIdx.y: the tokens with hi >= tau[j] -> cand[j][< cap], cnt[j] (cnt > cap: too many)
__global__ void k_sg_select(SgK a, const float *tau, int *cand, int *cnt, int *bad) {
    pdl_wait();
    const int j = blockIdx.y;
    const int64_t t = a.pos[j];
    const float T0 = tau[j];
    for (int gi = blockIdx.x * blockDim.x + threadIdx.x; gi * 4 < a.V; gi += gridDim.x * blockDim.x) {
        uint64_t w[4] = {0, 0, 0, 0};
        if (!a.topk) sg_philox((uint64_t)gi + 1, (uint64_t)t, a.k0, a.k1, w);
        for (int e = 0; e < 4 && gi * 4 + e < a.V; e++) {
            float lo, hi;
            sg_bounds(a, j, gi * 4 + e, w[e], lo, hi, bad + j);
            if (hi >= T0) {
                const int i = atomicAdd(cnt + j, 1);
                if (i < a.cap) cand[(size_t)j * a.cap + i] = gi * 4 + e;
            }
        }
    }
}

// Row blockIdx.x: the candidates' exact logits (full: from src; else val, k_screen_rows's values, rounded as the head rounds) and
// their u. Temperature alone: only those whose score can still be the greatest (s + e >= the greatest s - e). -> out*[j][< cap],
// ocnt[j] (-1: the row had more than cap candidates).
__global__ void k_sg_final(SgK a, const int *cand, const int *cnt, const float *val, int *otok, float *oy, double *ou, int *ocnt) {
    pdl_wait();
    const int j = blockIdx.x, c = cnt[j];
    const int64_t t = a.pos[j];
    __shared__ float red[kSgThreads / 32];
    __shared__ int nout;
    if (c > a.cap) {
        if (threadIdx.x == 0) ocnt[j] = -1;
        return;
    }
    if (threadIdx.x == 0) nout = 0;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < c && !a.topk; i += blockDim.x) {
        const int v = cand[(size_t)j * a.cap + i];
        const float y = a.full ? a.src[(size_t)j * a.V + v] : sg_round(val[(size_t)j * a.cap + i], a.hb);
        uint64_t w[4];
        sg_philox((uint64_t)(v / 4) + 1, (uint64_t)t, a.k0, a.k1, w);
        const float g = sg_gumbel(w[v % 4]), x = y * a.invT;
        if (g != -INFINITY) m = fmaxf(m, x + g - sg_err(x, g));
    }
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    float M = -INFINITY;
    for (int q = 0; q < kSgThreads / 32; q++) M = fmaxf(M, red[q]);
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        const int v = cand[(size_t)j * a.cap + i];
        const float y = a.full ? a.src[(size_t)j * a.V + v] : sg_round(val[(size_t)j * a.cap + i], a.hb);
        uint64_t w[4];
        sg_philox((uint64_t)(v / 4) + 1, (uint64_t)t, a.k0, a.k1, w);
        if (!a.topk) {
            const float g = sg_gumbel(w[v % 4]), x = y * a.invT;
            if (g == -INFINITY || x + g + sg_err(x, g) < M) continue;
        }
        const int o = atomicAdd(&nout, 1);
        otok[(size_t)j * a.cap + o] = v, oy[(size_t)j * a.cap + o] = y, ou[(size_t)j * a.cap + o] = (double)(w[v % 4] >> 11) * 0x1p-53;
    }
    __syncthreads();
    if (threadIdx.x == 0) ocnt[j] = nout;
}

void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("sample: ") + what + ": " + cudaGetErrorString(e));
}

struct SgState {  // a model's buffers (kept till the process ends)
    const void *model = nullptr;
    int V = 0, cap = 0;
    uint64_t full_fwd = ~0ull;  // stbl_sgpu_mark: the forward whose full logits are in its buffer
    float *wmax = nullptr, *tau = nullptr, *val = nullptr, *oy = nullptr, *xn = nullptr;
    int *cand = nullptr, *cnt = nullptr, *bad = nullptr, *otok = nullptr, *ocnt = nullptr, *out4 = nullptr;
    double *ou = nullptr;
    int64_t *pos = nullptr;
    // pinned host copies
    int *h_ocnt = nullptr, *h_bad = nullptr, *h_tok = nullptr, *h_cnt = nullptr;
    float *h_y = nullptr;
    double *h_u = nullptr;
};
SgState g_sg[kSgModels];

SgState &sg_state(const void *model, int V, int cap, int maxpos) {
    for (SgState &s : g_sg)
        if (s.model == model) {
            if (s.V != V || s.cap != cap) throw std::runtime_error("sample: another shape for the same model");
            return s;
        }
    for (SgState &s : g_sg)
        if (!s.model) {
            const size_t P = (size_t)maxpos;
            ck(cudaMalloc(&s.wmax, P * kSgWarps * sizeof(float)), "maxima");
            ck(cudaMalloc(&s.tau, P * sizeof(float)), "thresholds");
            ck(cudaMalloc(&s.val, P * cap * sizeof(float)), "values");
            ck(cudaMalloc(&s.oy, P * cap * sizeof(float)), "out logits");
            ck(cudaMalloc(&s.xn, P * sizeof(float)), "norms");
            ck(cudaMalloc(&s.cand, P * cap * sizeof(int)), "candidates");
            ck(cudaMalloc(&s.cnt, P * sizeof(int)), "counts");
            ck(cudaMalloc(&s.bad, P * sizeof(int)), "flags");
            ck(cudaMalloc(&s.otok, P * cap * sizeof(int)), "out tokens");
            ck(cudaMalloc(&s.ocnt, P * sizeof(int)), "out counts");
            ck(cudaMalloc(&s.out4, P * 4 * sizeof(int)), "screen out");
            ck(cudaMalloc(&s.ou, P * cap * sizeof(double)), "out u");
            ck(cudaMalloc(&s.pos, P * sizeof(int64_t)), "positions");
            ck(cudaMallocHost(&s.h_ocnt, P * sizeof(int)), "out counts (host)");
            ck(cudaMallocHost(&s.h_bad, P * sizeof(int)), "flags (host)");
            ck(cudaMallocHost(&s.h_cnt, P * sizeof(int)), "counts (host)");
            ck(cudaMallocHost(&s.h_tok, P * cap * sizeof(int)), "out tokens (host)");
            ck(cudaMallocHost(&s.h_y, P * cap * sizeof(float)), "out logits (host)");
            ck(cudaMallocHost(&s.h_u, P * cap * sizeof(double)), "out u (host)");
            s.model = model, s.V = V, s.cap = cap;
            return s;
        }
    throw std::runtime_error("sample: more than 8 models");
}

// One pass over src (full or screened): candidates, exact values, final entries, copied back. Returns whether a row had more than
// cap candidates.
bool sg_pass(SgState &s, const StblSgpu &q, SgK a) {
    cudaStream_t st = q.st;
    ck(cudaMemsetAsync(s.cnt, 0, q.n * sizeof(int), st), "counts");
    ck(cudaMemsetAsync(s.bad, 0, q.n * sizeof(int), st), "flags");
    launch(k_sg_lo, dim3(kSgParts, q.n), kSgThreads, 0, st, a, s.wmax, s.bad);
    launch(k_sg_tau, q.n, kSgThreads, 0, st, s.tau, (const float *)s.wmax, a.topk ? a.topk : 1);
    launch(k_sg_select, dim3(kSgParts, q.n), kSgThreads, 0, st, a, (const float *)s.tau, s.cand, s.cnt, s.bad);
    if (!a.full && !stbl_hr_fin(s.out4, s.val, q.head, q.x, s.cnt, s.cand, q.n, s.cap, st))  // STBL_HEAD_ROWS: rows from the drive
        stbl_head_screen_fin(s.out4, s.val, q.head, q.x, q.dim, s.cand, s.cand, s.cnt, q.n, s.cap, st);
    launch(k_sg_final, q.n, kSgThreads, 0, st, a, (const int *)s.cand, (const int *)s.cnt, (const float *)s.val, s.otok, s.oy, s.ou, s.ocnt);
    ck(cudaMemcpyAsync(s.h_ocnt, s.ocnt, q.n * sizeof(int), cudaMemcpyDeviceToHost, st), "out counts");
    ck(cudaMemcpyAsync(s.h_bad, s.bad, q.n * sizeof(int), cudaMemcpyDeviceToHost, st), "flags");
    ck(cudaMemcpyAsync(s.h_cnt, s.cnt, q.n * sizeof(int), cudaMemcpyDeviceToHost, st), "counts");
    ck(cudaMemcpyAsync(s.h_tok, s.otok, (size_t)q.n * s.cap * sizeof(int), cudaMemcpyDeviceToHost, st), "out tokens");
    ck(cudaMemcpyAsync(s.h_y, s.oy, (size_t)q.n * s.cap * sizeof(float), cudaMemcpyDeviceToHost, st), "out logits");
    ck(cudaMemcpyAsync(s.h_u, s.ou, (size_t)q.n * s.cap * sizeof(double), cudaMemcpyDeviceToHost, st), "out u");
    ck(cudaStreamSynchronize(st), "sync");
    for (int j = 0; j < q.n; j++)
        if (s.h_bad[j]) throw std::runtime_error("sample: a NaN logit");
    for (int j = 0; j < q.n; j++)
        if (s.h_ocnt[j] < 0) return true;
    return false;
}

}  // namespace

extern "C" {

void stbl_sgpu_full_head(const StblSgpu *q) {
    SgState &s = sg_state(q->model, q->V, q->cap, q->maxpos);
    stbl_gemv_bf16_n(q->logits, q->head, q->x, (size_t)q->dim, q->V, q->dim, 0, 0, q->n, q->st);  // the forward's full head
    s.full_fwd = q->fwd;
}

int stbl_sgpu_marked(const StblSgpu *q) {
    for (const SgState &s : g_sg)
        if (s.model == q->model) return s.full_fwd == q->fwd;
    return 0;
}

int stbl_sgpu_run(const StblSgpu *q, int *cnt, int *tok, float *y, double *u, int *info) {
    if (q->n < 1 || q->n > q->maxpos) throw std::runtime_error("sample: bad position count");
    if (q->topk < 0 || q->topk > kSgWarps) throw std::runtime_error("sample: top_k above " + std::to_string(kSgWarps));
    if (!(q->T > 0)) throw std::runtime_error("sample: temperature not above 0");
    SgState &s = sg_state(q->model, q->V, q->cap, q->maxpos);
    ck(cudaMemcpyAsync(s.pos, q->pos, q->n * sizeof(int64_t), cudaMemcpyHostToDevice, q->st), "positions");
    SgK a{q->logits, q->cb, s.xn, s.pos, q->seed, q->choice, (float)(1.0 / q->T), q->V, q->n, q->topk, q->full, q->hb, s.cap};
    int mode = q->full ? 1 : 0;
    if (!q->full) stbl_norm_ru(s.xn, q->x, q->n, q->dim, q->st);  // the screen's |x| (rounded up)
    if (sg_pass(s, *q, a)) {  // a row with more than cap candidates: the full head, then again from its exact logits
        if (q->full) throw std::runtime_error("sample: more candidates than cap from the full logits");
        stbl_sgpu_full_head(q);
        a.full = 1, a.src = q->logits, mode = 2;
        if (sg_pass(s, *q, a)) throw std::runtime_error("sample: more candidates than cap from the full logits");
    }
    int tot = 0, rows = 0, most = 0;
    for (int j = 0; j < q->n; j++) {
        const int c = s.h_ocnt[j];
        cnt[j] = c, tot += c, rows += s.h_cnt[j], most = s.h_cnt[j] > most ? s.h_cnt[j] : most;
        memcpy(tok + (size_t)j * s.cap, s.h_tok + (size_t)j * s.cap, c * sizeof(int));
        memcpy(y + (size_t)j * s.cap, s.h_y + (size_t)j * s.cap, c * sizeof(float));
        memcpy(u + (size_t)j * s.cap, s.h_u + (size_t)j * s.cap, c * sizeof(double));
    }
    if (info) info[0] = mode, info[1] = tot, info[2] = rows, info[3] = most;
    return 0;
}

void stbl_sgpu_forget(const void *model) {
    for (SgState &s : g_sg)
        if (model && s.model == model) {
            for (void *p : {(void *)s.wmax, (void *)s.tau, (void *)s.val, (void *)s.oy, (void *)s.xn, (void *)s.cand, (void *)s.cnt, (void *)s.bad,
                            (void *)s.otok, (void *)s.ocnt, (void *)s.out4, (void *)s.ou, (void *)s.pos})
                if (p) cudaFree(p);
            for (void *p : {(void *)s.h_ocnt, (void *)s.h_bad, (void *)s.h_tok, (void *)s.h_cnt, (void *)s.h_y, (void *)s.h_u})
                if (p) cudaFreeHost(p);
            s = SgState();
        }
}

}  // extern "C"
