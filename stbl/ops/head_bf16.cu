// The output head's logits rounded to BF16 before the greedy argmax (Qwen4Exp: its head is a BF16 linear layer with BF16
// outputs, and greedy takes the first of equal maxima, the lowest row). A compile unit of its own with its state, linked after
// everything else (Makefile QW_LAST). The recipe calls stbl_hb_open(head, rows, k) at load (after STBL_HEAD_ROWS's open; the
// two do not go together) and stbl_hb_close(head) when it is freed; the hooks at the top of stbl_head_screen (ops/head_screen.cu)
// and stbl_gemv_bf16_n (ops/gemv_n.cu) take the calls on an opened head pointer (the core's forward, the prefill's last position,
// the draft heads' calls), ahead of STBL_HEAD_ROWS's; each model's head is its own entry, so models open side by side in one
// process keep theirs:
// - the full head: stbl_gemv_bf16_n itself with round_out 1, so every logit is bf16 of the value it computes now and the
//   host's first maximum (std::max_element) is the BF16 argmax with ties to the lowest row;
// - the screen: stbl_head_screen's kernels and scratch, with the candidates' threshold lowered from L (the largest lower bound
//   of a row's value, as there) to L - d, d one BF16 spacing of |L|'s binade (two when L <= 0), and the candidates' values
//   (k_screen_rows, bit for bit the full head's) rounded to BF16 before the argmax (ties to the lowest row). A row that rounds
//   to the top BF16 value v >= bf16(L) is at least the lowest real that rounds to bf16(L), which is >= L - d; so every row
//   tied with the top one is a candidate, and out[j] = {that row, count, v (bits), 0} equals the full head's.
// A head of order 1 (stbl_hb_open_order; Inkling 2): every value as torch's BF16 F.linear takes one position, the chain of
// tensor-core MMAs along k (ops/head_mma.cuh), in place of stbl_gemv_bf16_n's order, and with softcap > 0 the logits are
// softcap tanh(bf16(value) / softcap) (fp32, the division a multiply by fp32(1 / softcap)): the full head computes every row so;
// the screen of order 1 seeds with an exact value: the row with the largest lower bound z - cb |x| has its value computed by the
// chain, B = bf16 of it; a row can tie with or beat the top one's BF16 value only if bf16 of its upper bound z + cb |x| (rounded
// up, plus kTiny1 for the products' underflow) is >= B, and one with a larger row number than the seed's only if it is > B; so
// those rows are the candidates (needing only |y_r - z_r| <= cb_r |x| for every row; the seed changes how many, not which
// rows can win). Their values come from the same chain (a row's value depends only on its row and its column), the argmax that
// of their BF16 values (ties to the lowest row), out[j]'s value that row's logit; when the BF16 value one step below the top one
// has a logit >= the top one's after the softcap (a row there could tie or win), out[j]'s count is cap + 1, so that the forward
// takes the full head. The certificate: the caller's cb (its gamma is the GEMV's, for both the row and the copy), or with
// stbl_hb_bound the head's own copy with the row's part widened to the chain's bound beta = a / (1 - a),
// a = (k + 4 ceil(k / 16)) 2^-23: every product aligned to the largest addend and truncated (no extra bits), and each MMA step
// rounding its result toward zero in up to 4 sub-steps (no documentation for sm_121; the model Fasi et al. 2021 measured on
// V100 / T4 / A100 has fewer roundings): cb' = cb + (beta - gamma) |w_r|.
// Off (no head open): each hook returns 0 after one test.
#include "ops/common.cuh"
#include "ops/argmax.cuh"
#include "ops/head_mma.cuh"
#include "ops/head_screen.cuh"
#include "core/head_rows.h"

namespace {

struct HeadBf16 {  // stbl_hb_open's head and its shape; order 1: the tensor-core chain, softcap > 0 (inv its fp32 reciprocal)
    const void *head;
    int rows, k, order;
    float softcap, inv;
    const float *cb_src = nullptr;  // stbl_hb_bound: the caller's cb, and the head's own widened copy (cudaMalloc, freed at close)
    float *cb = nullptr;
};
constexpr int kHbMax = 8;  // models with the BF16 head open at once
HeadBf16 g_hb[kHbMax];
int g_hb_n = 0;  // none: off
HeadBf16 *hb_find(const void *w) {
    for (int i = 0; i < g_hb_n; i++)
        if (g_hb[i].head == w) return &g_hb[i];
    return nullptr;
}
thread_local bool g_hb_busy = false;  // this thread is in stbl_hb_gemv's own call of stbl_gemv_bf16_n on the head

constexpr float kTiny = 1e-37f;  // as ops/head_screen.cu kScreenTiny: covers the underflow of the dot products' roundings
constexpr float kTiny1 = 1e-33f;  // order 1: k products each flushed to zero (2^-126 at most) if the MMA does that

// L - d rounded down (d: one BF16 spacing of |L|'s binade, two when L <= 0; at least the smallest BF16 spacing).
__device__ __forceinline__ float bf16_floor_spacing(float L) {
    if (!isfinite(L)) return L;
    const int e = ilogbf(fmaxf(fabsf(L), 1.17549435e-38f));
    return __fsub_rd(L, ldexpf(1.f, e - (L > 0.f ? 7 : 6)));
}

// As ops/head_screen.cu k_screen_lo: position blockIdx.y, per block the largest lower bound z - cb |x| (rounded down).
__global__ void k_hb_lo(float *part, const float *z, const float *cb, const float *xn, int rows) {
    pdl_wait();
    const int j = blockIdx.y;
    const float X = xn[j], *zr = z + (size_t)j * rows;
    float a = -INFINITY;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        a = fmaxf(a, __fadd_rd(__fmaf_rd(-cb[r], X, zr[r]), -kTiny));
    a = warp_max(a);
    __shared__ float sa[8];
    if ((threadIdx.x & 31) == 0) sa[threadIdx.x / 32] = a;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; i++) a = fmaxf(a, sa[i]);
        part[(size_t)j * gridDim.x + blockIdx.x] = a;
    }
}

// As k_screen_select with the threshold bf16_floor_spacing(L): rows whose upper bound z + cb |x| (rounded up) reaches it.
__global__ void k_hb_select(int *cand, int *count, const float *part, int nparts, const float *z, const float *cb, const float *xn,
                            int rows, int cap) {
    pdl_wait();
    const int j = blockIdx.y;
    __shared__ float T;
    if (threadIdx.x == 0) {
        float a = -INFINITY;
        for (int p = 0; p < nparts; p++) a = fmaxf(a, part[(size_t)j * nparts + p]);
        T = bf16_floor_spacing(a);
    }
    __syncthreads();
    const float X = xn[j], t = T, *zr = z + (size_t)j * rows;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
        if (__fadd_ru(__fmaf_ru(cb[r], X, zr[r]), kTiny) >= t) {
            const int i = atomicAdd(count + j, 1);
            if (i < cap) cand[(size_t)j * cap + i] = r;
        }
}

// Order 1: per block the row with the largest lower bound z - cb |x| (rounded down; the lowest row on ties): part / pidx.
__global__ void k_hb_lo1(float *part, int *pidx, const float *z, const float *cb, const float *xn, int rows) {
    pdl_wait();
    const int j = blockIdx.y;
    const float X = xn[j], *zr = z + (size_t)j * rows;
    float a = -INFINITY;
    int ai = 0x7fffffff;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) amax_merge(a, ai, __fmaf_rd(-cb[r], X, zr[r]), r);
    __shared__ float s1[256];
    __shared__ int si[256];
    s1[threadIdx.x] = a, si[threadIdx.x] = ai;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(s1[threadIdx.x], si[threadIdx.x], s1[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) part[(size_t)j * gridDim.x + blockIdx.x] = s1[0], pidx[(size_t)j * gridDim.x + blockIdx.x] = si[0];
}

// Order 1: block j (one warp) picks the seed (the parts' largest lower bound, the lowest row on ties) and computes its value by
// the chain: part[j][0] = bf16 of it, part[j][1] = the seed's row (bits).
__global__ void __launch_bounds__(32) k_hb_seed(float *part, const int *pidx, int nparts, const uint4 *w, const float *x, int k) {
    pdl_wait();
    extern __shared__ float hb_sm[];
    const int j = blockIdx.x, lane = threadIdx.x, g = lane / 4, t = lane % 4;
    float a = -INFINITY;
    int s = 0;
    for (int p = 0; p < nparts; p++) amax_merge(a, s, part[(size_t)j * nparts + p], pidx[(size_t)j * nparts + p]);
    float c[4];
    hm_chain(c, w, [&](int rr) { return rr == 0 ? s : -1; }, x + (size_t)j * k, (size_t)k, k, 1, 0, (uint32_t *)hb_sm);
    __syncwarp();
    if (g == 0 && t == 0) part[(size_t)j * nparts] = bf16r(c[0]), part[(size_t)j * nparts + 1] = __int_as_float(s);
}

// Order 1's candidates: bf16 of the upper bound z + cb |x| (rounded up, + kTiny1) > B, or == B for rows up to the seed's.
__global__ void k_hb_select1(int *cand, int *count, const float *part, int nparts, const float *z, const float *cb, const float *xn, int rows,
                             int cap) {
    pdl_wait();
    const int j = blockIdx.y;
    const float X = xn[j], B = part[(size_t)j * nparts], *zr = z + (size_t)j * rows;
    const int s = __float_as_int(part[(size_t)j * nparts + 1]);
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x) {
        const float u = bf16r(__fadd_ru(__fmaf_ru(cb[r], X, zr[r]), kTiny1));
        if (u > B || (u == B && r <= s)) {
            const int i = atomicAdd(count + j, 1);
            if (i < cap) cand[(size_t)j * cap + i] = r;
        }
    }
}

// stbl_hb_bound: cb1[r] = cb[r] + dbeta |w_r| (double, rounded up), a warp a row.
__global__ void k_hb_bound(float *cb1, const float *cb, const __nv_bfloat16 *w, int rows, int k, double dbeta) {
    pdl_wait();
    const int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    double w2 = 0;
    for (int i = lane; i < k; i += 32) {
        const double a = __bfloat162float(w[(size_t)r * k + i]);
        w2 += a * a;
    }
    for (int o = 16; o > 0; o >>= 1) w2 += __shfl_xor_sync(0xffffffffu, w2, o);
    if (lane == 0) cb1[r] = __double2float_ru(((double)cb[r] + dbeta * sqrt(w2)) * (1 + 1e-9));
}

__device__ __forceinline__ float hb_softcap(float v, float softcap, float inv) { return __fmul_rn(tanhf(__fmul_rn(v, inv)), softcap); }

// The BF16 value one step below v (a BF16 value).
__device__ __forceinline__ float bf16_below(float v) {
    uint32_t u = __float_as_uint(v) >> 16;
    if (v > 0.f) u -= 1;
    else if (v == 0.f) u = 0x8001u;
    else u += 1;
    return __uint_as_float(u << 16);
}

// Order 1's full head: a warp 16 rows of y [n][rows] (x [n][k], xs apart), each value bf16 of the chain, then the softcap.
__global__ void __launch_bounds__(128) k_hb_full(float *y, const uint4 *w, const float *x, size_t xs, int rows, int k, int n, float softcap,
                                                  float inv) {
    pdl_wait();
    extern __shared__ float hb_sm[];
    const int wp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int r0 = (blockIdx.x * kHmWarps + wp) * 16;
    if (r0 >= rows) return;  // the whole warp: it shares only its own stage
    float c[4];
    hm_chain(c, w, [&](int rr) { return r0 + rr < rows ? r0 + rr : -1; }, x, xs, k, n, 0, (uint32_t *)hb_sm + wp * 16 * kHmStride);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = r0 + g + 8 * (i >> 1), col = 2 * t + (i & 1);
        if (r < rows && col < n) y[(size_t)col * rows + r] = softcap > 0.f ? hb_softcap(bf16r(c[i]), softcap, inv) : bf16r(c[i]);
    }
}

// Order 1's candidates: val[j][i] = candidate i's value by the chain (logits 1: its logit, bf16 then the softcap), x's column j
// alone in B's column 0; a warp 16 candidates of position blockIdx.y; nothing for a position with more than cap candidates.
__global__ void __launch_bounds__(128) k_hb_cand(float *val, const uint4 *w, const float *x, int k, const int *cand, const int *count, int cap,
                                                  int logits, float softcap, float inv) {
    pdl_wait();
    extern __shared__ float hb_sm[];
    const int j = blockIdx.y, wp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    const int cnt = count[j] > cap ? 0 : count[j], i0 = (blockIdx.x * kHmWarps + wp) * 16;
    if (i0 >= cnt) return;
    const int *cj = cand + (size_t)j * cap;
    float c[4];
    hm_chain(c, w, [&](int rr) { return i0 + rr < cnt ? cj[i0 + rr] : -1; }, x + (size_t)j * k, (size_t)k, k, 1, 0,
             (uint32_t *)hb_sm + wp * 16 * kHmStride);
    if (logits)
        for (int i = 0; i < 4; i += 2) c[i] = softcap > 0.f ? hb_softcap(bf16r(c[i]), softcap, inv) : bf16r(c[i]);
    if (t == 0) {  // column 0: c[0] is row g's, c[2] row g + 8's
        if (i0 + g < cnt) val[(size_t)j * cap + i0 + g] = c[0];
        if (i0 + g + 8 < cnt) val[(size_t)j * cap + i0 + g + 8] = c[2];
    }
}

// Block j: out[j] = {the row of the greatest bf16(candidate value) (the lowest on ties), count, that value (bits), 0}; overwrites
// what stbl_head_screen_fin's own argmax (of the values before rounding) wrote there.
__global__ void k_hb_reduce(int *out, const float *val, const int *cand, const int *count, int cap) {
    pdl_wait();
    const int j = blockIdx.x, cnt = count[j] > cap ? 0 : count[j];
    float v1 = -INFINITY;
    int i1 = 0x7fffffff;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) amax_merge(v1, i1, bf16r(val[(size_t)j * cap + i]), cand[(size_t)j * cap + i]);
    __shared__ float s1[256];
    __shared__ int si[256];
    s1[threadIdx.x] = v1, si[threadIdx.x] = i1;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(s1[threadIdx.x], si[threadIdx.x], s1[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) out[j * 4] = si[0], out[j * 4 + 1] = count[j], out[j * 4 + 2] = __float_as_int(s1[0]), out[j * 4 + 3] = 0;
}

// Order 1's k_hb_reduce: the same argmax; with softcap > 0 out[j]'s value is that row's logit, and its count cap + 1 when the
// BF16 value one step below the top one has the same logit.
__global__ void k_hb_reduce1(int *out, const float *val, const int *cand, const int *count, int cap, float softcap, float inv) {
    pdl_wait();
    const int j = blockIdx.x, cnt = count[j] > cap ? 0 : count[j];
    float v1 = -INFINITY;
    int i1 = 0x7fffffff;
    for (int i = threadIdx.x; i < cnt; i += blockDim.x) amax_merge(v1, i1, bf16r(val[(size_t)j * cap + i]), cand[(size_t)j * cap + i]);
    __shared__ float s1[256];
    __shared__ int si[256];
    s1[threadIdx.x] = v1, si[threadIdx.x] = i1;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) amax_merge(s1[threadIdx.x], si[threadIdx.x], s1[threadIdx.x + o], si[threadIdx.x + o]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = s1[0];
        int c = count[j];
        if (softcap > 0.f && cnt > 0) {
            if (hb_softcap(bf16_below(v), softcap, inv) >= hb_softcap(v, softcap, inv)) c = cap + 1;
            v = hb_softcap(v, softcap, inv);
        }
        out[j * 4] = si[0], out[j * 4 + 1] = c, out[j * 4 + 2] = __float_as_int(v), out[j * 4 + 3] = 0;
    }
}

}  // namespace

extern "C" {

void stbl_hb_open_order(const void *head, int rows, int k, int order, float softcap) {
    if (stbl_hr_owns(head)) throw std::runtime_error("the BF16 output head (logits rounded before the argmax) does not go with STBL_HEAD_ROWS");
    if (!head || rows <= 0 || k <= 0) throw std::runtime_error("stbl_hb_open: no head");
    if (hb_find(head)) throw std::runtime_error("stbl_hb_open: the head is open already");
    if (g_hb_n == kHbMax) throw std::runtime_error("stbl_hb_open: more than " + std::to_string(kHbMax) + " heads");
    if (order < 0 || order > 1 || (order == 1 && (k % 16 || ((uintptr_t)head & 15))) || softcap < 0.f || (softcap > 0.f && order != 1))
        throw std::runtime_error("stbl_hb_open_order: order " + std::to_string(order) + ", softcap " + std::to_string(softcap) +
                                 " (order 1: k a multiple of 16, rows 16-byte aligned; a softcap with order 1 only)");
    g_hb[g_hb_n++] = {head, rows, k, order, softcap, softcap > 0.f ? 1.f / softcap : 0.f};
}

void stbl_hb_open(const void *head, int rows, int k) { stbl_hb_open_order(head, rows, k, 0, 0.f); }

void stbl_hb_bound(const void *head, const float *cb) {
    HeadBf16 *hb = g_hb_n ? hb_find(head) : nullptr;
    if (!hb || hb->order != 1 || !cb || hb->cb) throw std::runtime_error("stbl_hb_bound: not an opened head of order 1, no cb, or bound already");
    const double u = 1.0 / (1 << 24), n = hb->k / 32 + 5, gamma = n * u / (1 - n * u);
    const double a = (hb->k + 4.0 * ((hb->k + 15) / 16)) * 2 * u, beta = a / (1 - a);
    if (cudaMalloc(&hb->cb, (size_t)hb->rows * sizeof(float)) != cudaSuccess) throw std::runtime_error("stbl_hb_bound: cudaMalloc");
    launch(k_hb_bound, GRID(hb->rows, 8), 256, 0, nullptr, hb->cb, cb, (const __nv_bfloat16 *)head, hb->rows, hb->k, beta - gamma);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) throw std::runtime_error("stbl_hb_bound: the bound's kernel");
    hb->cb_src = cb;
}

void stbl_hb_close(const void *head) {
    for (int i = 0; i < g_hb_n; i++)
        if (g_hb[i].head == head) {
            if (g_hb[i].cb) cudaFree(g_hb[i].cb);
            g_hb[i] = g_hb[--g_hb_n];
            return;
        }
}

int stbl_hb_owns(const void *w) { return g_hb_n && hb_find(w); }

int stbl_hb_order(const void *w) {
    const HeadBf16 *hb = g_hb_n ? hb_find(w) : nullptr;
    return hb ? hb->order : 0;
}

int stbl_hb_rows(float *val, const void *w, const float *x, int k, const int *cand, const int *count, int n, int cap, cudaStream_t st) {
    const HeadBf16 *hb = g_hb_n ? hb_find(w) : nullptr;
    if (!hb || hb->order != 1) return 0;
    launch(k_hb_cand, dim3((unsigned)((cap + 16 * kHmWarps - 1) / (16 * kHmWarps)), n), 32 * kHmWarps, kHmWarps * 16 * kHmStride * 4, st, val,
           (const uint4 *)w, x, k, cand, count, cap, 1, hb->softcap, hb->inv);
    return 1;
}

int stbl_hb_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap,
                   void *scratch, cudaStream_t st) {
    if (!g_hb_n) return 0;
    const HeadBf16 *hb = hb_find(w);
    if (!hb) return 0;
    if (rows != hb->rows || k != hb->k) throw std::runtime_error("the BF16 output head: a screen of another shape");
    if (hb->cb) {  // stbl_hb_bound: the head's own widened copy of the caller's cb
        if (cb != hb->cb_src) throw std::runtime_error("the BF16 output head: a screen with another cb than stbl_hb_bound's");
        cb = hb->cb;
    }
    float *part = (float *)scratch;  // stbl_head_screen's layout (stbl_head_screen_scratch)
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    stbl_norm_ru(xn, x, n, k, st);
    if (hb->order == 1) {
        if (cap < kScreenParts) throw std::runtime_error("the BF16 output head of order 1: a screen of fewer than " + std::to_string(kScreenParts) + " candidates");
        launch(k_hb_lo1, dim3(kScreenParts, n), 256, 0, st, part, cand, z, cb, xn, rows);  // the parts' rows in cand (free until the select)
        launch(k_hb_seed, n, 32, 16 * kHmStride * 4, st, part, (const int *)cand, kScreenParts, (const uint4 *)w, x, k);
        launch(k_hb_select1, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    } else {
        launch(k_hb_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
        launch(k_hb_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    }
    if (hb->order == 1) {
        launch(k_hb_cand, dim3((unsigned)((cap + 16 * kHmWarps - 1) / (16 * kHmWarps)), n), 32 * kHmWarps, kHmWarps * 16 * kHmStride * 4, st, val,
               (const uint4 *)w, x, k, cand, count, cap, 0, 0.f, 0.f);
        launch(k_hb_reduce1, n, 256, 0, st, out, val, cand, count, cap, hb->softcap, hb->inv);
    } else {
        stbl_head_screen_fin(out, val, w, x, k, cand, cand, count, n, cap, st);
        launch(k_hb_reduce, n, 256, 0, st, out, val, cand, count, cap);
    }
    return 1;
}

int stbl_hb_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
                 cudaStream_t st) {
    if (!g_hb_n || g_hb_busy) return 0;
    const HeadBf16 *hb = hb_find(w);
    if (!hb) return 0;
    (void)round_out;
    if (hb->order == 1) {
        if (rows != hb->rows || k != hb->k || n < 1 || n > 8 || xs < (size_t)k)
            throw std::runtime_error("the BF16 output head of order 1: " + std::to_string(rows) + " x " + std::to_string(k) + ", " + std::to_string(n) +
                                     " columns (at most 8)");
        launch(k_hb_full, (unsigned)GRID(rows, 16 * kHmWarps), 32 * kHmWarps, kHmWarps * 16 * kHmStride * 4, st, y, (const uint4 *)w, x, xs, rows,
               k, n, hb->softcap, hb->inv);
        return 1;
    }
    g_hb_busy = true;  // the call below comes back through this hook: it passes it by
    try {
        stbl_gemv_bf16_n(y, w, x, xs, rows, k, 1, group_rows, n, st);
    } catch (...) {
        g_hb_busy = false;
        throw;
    }
    g_hb_busy = false;
    return 1;
}

}  // extern "C"
