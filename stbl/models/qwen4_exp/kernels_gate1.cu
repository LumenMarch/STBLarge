// STBL_QW_GATE1 (on by default on the 4-bit checkpoint): the shared expert's gate (a BF16 matrix of one row, k = dim) of n >= 2 positions with a warp per
// position. stbl_gemv_bf16_n gives a one-row matrix of n >= 2 columns to k_gemv_wide_n (ops/gemv_n.cu; k_gemv_wv needs rows % 4 == 0),
// whose grid is then one block with one live warp doing every column; here warp c does column c alone, with that kernel's
// arithmetic per column: lane l adds x[i] * w[i] for i = l, l + 32, .. < k in that order into one accumulator (the same
// expression, so the same contraction into FMA), then warp_sum's butterfly (xor 16, 8, 4, 2, 1), and round_out's BF16 rounding.
// So y is bit for bit stbl_gemv_bf16_n's. A compile unit of its own: models/qwen4_exp/layer.cu calls in when the switch is on.
#include "ops/common.cuh"

#include <stdio.h>
#include <string.h>

#include <stdexcept>
#include <string>

namespace {

__global__ void __launch_bounds__(256) kq_gate1(float *y, const __nv_bfloat16 *w, const float *x, size_t xs, int k, int round_out, int n) {
    pdl_wait();
    const int c = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (c >= n) return;
    const float *xc = x + (size_t)c * xs;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) {
        const float wv = to_f32(w[i]);
        acc += xc[i] * wv;
    }
    const float a = warp_sum(acc);
    if (lane == 0) y[c] = round_out ? bf16r(a) : a;
}

int gate1_def = 0;  // stbl_qw_gate1_default

}  // namespace

extern "C" {

// STBL_QW_GATE1's value where it is unset or empty (the recipe's load: 1 on the 4-bit checkpoint), before the first stbl_qw_gate1_on.
void stbl_qw_gate1_default(int on) { gate1_def = on; }

// STBL_QW_GATE1: unset or empty the default above (else 0), "0" off, "1" on (read once; the first call with it on prints a line);
// any other value refused.
int stbl_qw_gate1_on() {
    static const int v = [] {
        const char *e = getenv("STBL_QW_GATE1");
        if (!e || !e[0]) e = gate1_def ? "1" : "0";
        if (!strcmp(e, "0")) return 0;
        if (strcmp(e, "1")) throw std::runtime_error(std::string("STBL_QW_GATE1=") + e + ": 0 or 1");
        fprintf(stderr, "stbl: STBL_QW_GATE1: 1 (the shared expert's one-row gate at n >= 2: a warp per position, the bits of stbl_gemv_bf16_n)\n");
        return 1;
    }();
    return v;
}

// y[c] (c < n) = the one-row BF16 matrix w [k] times x + c xs, as stbl_gemv_bf16_n(y, w, x, xs, 1, k, round_out, 0, n). Returns 0
// (nothing queued) where that call would not go to k_gemv_wide_n: n outside 2 .. 8, k not a multiple of 8.
int stbl_qw_gate1(float *y, const void *w, const float *x, size_t xs, int k, int round_out, int n, cudaStream_t st) {
    if (n < 2 || n > 8 || k <= 0 || k % 8) return 0;
    launch(kq_gate1, 1, 32 * n, 0, st, y, (const __nv_bfloat16 *)w, x, xs, k, round_out, n);
    return 1;
}

}  // extern "C"
