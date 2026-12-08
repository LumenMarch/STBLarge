// Qwen3.8-Flash-Next: STBL_QW_DRAFT_SPECIAL (mtp.cu QwMtp::ctx_draft). A draft scored on the first V rows of the draft output
// head (STBL_QW_DRAFT_ROWS) gets the tokenizer's added tokens' rows of the head's MXFP6 copy too, merged into its pick. A compile
// unit (linked last, Makefile QW_LAST).
#include "ops/common.cuh"
#include "ops/gemv_mx6.cuh"

namespace {

// v[j] = row ids[j] of the MXFP6 copy (all rows: its planes' offsets) times x [k], in k_gemv_mx6<1, R>'s arithmetic (lane l:
// values 512 t + 16 l .. + 15 by FMA in order, then the warp's butterfly), bit for bit that kernel's value of the row. One warp a
// row; k % 512 == 0, x 16-byte aligned.
__global__ void __launch_bounds__(256) kq_dspec_rows(float *v, const uint8_t *q6, const float *x, const int *ids, int n, int all, int k) {
    const int lane = threadIdx.x & 31, j = blockIdx.x * 8 + threadIdx.x / 32;
    pdl_wait();
    if (j >= n) return;
    const size_t rk = (size_t)all * k, rr = (size_t)ids[j];
    const uint2 *lo = (const uint2 *)(q6 + rr * (k / 2)) + lane;
    const uint32_t *hi = (const uint32_t *)(q6 + rk / 2 + rr * (k / 4)) + lane;
    const uint8_t *sc = q6 + rk / 2 + rk / 4 + rr * (k / 32) + lane / 2;
    const float *xl = x + 16 * lane;
    float acc = 0.f;
    for (int t = 0; t < k / 512; t++) {
        const uint2 l = lo[32 * t];
        const uint32_t cl[2] = {l.x, l.y}, ch = hi[32 * t];
        const float cs = mx6_scale(sc[16 * t]);
#pragma unroll
        for (int q = 0; q < 4; q++) {  // values 4q .. 4q + 3: pairs 2q, 2q + 1
            const float2 a = mx6_pair(cl[q / 2], (2 * q) & 3, ch, 2 * q, cs);
            const float2 b = mx6_pair(cl[q / 2], (2 * q + 1) & 3, ch, 2 * q + 1, cs);
            const float4 xv = *(const float4 *)(xl + 512 * t + 4 * q);
            acc = fmaf(xv.x, a.x, acc);
            acc = fmaf(xv.y, a.y, acc);
            acc = fmaf(xv.z, b.x, acc);
            acc = fmaf(xv.w, b.y, acc);
        }
    }
    const float s = warp_sum(acc);
    if (lane == 0) v[j] = s;
}

// The draft's pick (*out, vals = {top, the largest of the others}) with the rows v [n] (ids[j], ascending) in: a row strictly above
// the top takes the pick (the screen keeps the lowest row on ties, these come after its rows; among them the lowest), the old top
// becomes the runner-up; a row already the pick is not counted twice.
__global__ void kq_dspec_merge(int *out, float *vals, const float *v, const int *ids, int n) {
    pdl_wait();
    if (threadIdx.x) return;
    int o = *out;
    float t = vals[0], s = vals[1];
    for (int j = 0; j < n; j++) {
        if (ids[j] == o) continue;
        if (v[j] > t) s = t, t = v[j], o = ids[j];
        else if (v[j] > s) s = v[j];
    }
    *out = o, vals[0] = t, vals[1] = s;
}

}  // namespace

extern "C" {

void stbl_qw_dspec(int *out, float *vals, const void *q6, const float *xq, const int *ids, int n, int all, int k, float *scratch,
                   cudaStream_t st) {
    launch(kq_dspec_rows, GRID(n, 8), 256, 0, st, scratch, (const uint8_t *)q6, xq, ids, n, all, k);
    launch(kq_dspec_merge, 1, 32, 0, st, out, vals, (const float *)scratch, ids, n);
}

}  // extern "C"
