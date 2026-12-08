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
// Off (no head open): each hook returns 0 after one test.
#include "ops/common.cuh"
#include "ops/argmax.cuh"
#include "ops/head_screen.cuh"
#include "core/head_rows.h"

namespace {

struct HeadBf16 {  // stbl_hb_open's head and its shape
    const void *head;
    int rows, k;
};
constexpr int kHbMax = 8;  // models with the BF16 head open at once
HeadBf16 g_hb[kHbMax];
int g_hb_n = 0;  // none: off
const HeadBf16 *hb_find(const void *w) {
    for (int i = 0; i < g_hb_n; i++)
        if (g_hb[i].head == w) return &g_hb[i];
    return nullptr;
}
thread_local bool g_hb_busy = false;  // this thread is in stbl_hb_gemv's own call of stbl_gemv_bf16_n on the head

constexpr float kTiny = 1e-37f;  // as ops/head_screen.cu kScreenTiny: covers the underflow of the dot products' roundings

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

}  // namespace

extern "C" {

void stbl_hb_open(const void *head, int rows, int k) {
    if (stbl_hr_owns(head)) throw std::runtime_error("the BF16 output head (logits rounded before the argmax) does not go with STBL_HEAD_ROWS");
    if (!head || rows <= 0 || k <= 0) throw std::runtime_error("stbl_hb_open: no head");
    if (hb_find(head)) throw std::runtime_error("stbl_hb_open: the head is open already");
    if (g_hb_n == kHbMax) throw std::runtime_error("stbl_hb_open: more than " + std::to_string(kHbMax) + " heads");
    g_hb[g_hb_n++] = {head, rows, k};
}

void stbl_hb_close(const void *head) {
    for (int i = 0; i < g_hb_n; i++)
        if (g_hb[i].head == head) {
            g_hb[i] = g_hb[--g_hb_n];
            return;
        }
}

int stbl_hb_owns(const void *w) { return g_hb_n && hb_find(w); }

int stbl_hb_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap,
                   void *scratch, cudaStream_t st) {
    if (!g_hb_n) return 0;
    const HeadBf16 *hb = hb_find(w);
    if (!hb) return 0;
    if (rows != hb->rows || k != hb->k) throw std::runtime_error("the BF16 output head: a screen of another shape");
    float *part = (float *)scratch;  // stbl_head_screen's layout (stbl_head_screen_scratch)
    float *xn = (float *)(part + (size_t)n * kScreenParts), *val = xn + n;
    int *count = (int *)(val + (size_t)n * cap), *cand = count + n;
    cudaMemsetAsync(count, 0, n * sizeof(int), st);
    stbl_norm_ru(xn, x, n, k, st);
    launch(k_hb_lo, dim3(kScreenParts, n), 256, 0, st, part, z, cb, xn, rows);
    launch(k_hb_select, dim3(kScreenParts, n), 256, 0, st, cand, count, part, kScreenParts, z, cb, xn, rows, cap);
    stbl_head_screen_fin(out, val, w, x, k, cand, cand, count, n, cap, st);
    launch(k_hb_reduce, n, 256, 0, st, out, val, cand, count, cap);
    return 1;
}

int stbl_hb_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
                 cudaStream_t st) {
    if (!g_hb_n || g_hb_busy || !hb_find(w)) return 0;
    (void)round_out;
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
