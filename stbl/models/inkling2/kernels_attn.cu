// Inkling 2: the attention core (eager_attention_forward of the official modeling_inkling2.py with its per-token sink, relative
// bias and masks), the output gate, and the block attention residual. Each step follows the official forward with its rounding
// points; the sums whose order is the GPU library's (the matmuls) take an arm. Sizes come from the arguments. A compile unit;
// the entry points are declared in models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "models/inkling2/tree_dot.cuh"
#include "ops/common.cuh"

#include <math.h>

#include <stdexcept>
#include <string>

namespace {

#include "models/inkling2/attn1_tables.inc"  // kIkQk1Class / kIkPv1Class: the official one-query orders by key count, read by s3k

constexpr int kMaxSoftmax = 2048;      // torch's persistent (one warp a row) softmax covers rows up to this many values (dispatch_softmax_forward)
constexpr int kMaxIt = kMaxSoftmax / 32;
constexpr int kMaxSoftmaxBlk = 9216;    // a block of 1024 threads a row, strided (measured on the machine: 2049 .. 9216; 9217 is another path)
// Above: torch 2.14's cunn_SoftMaxForwardSmem<4> (n % 4 == 0 and n < its shared-memory capacity in fp32 values) or cunn_SoftMaxForward<4>
// (SoftMax.cu host_softmax; the row is fp32, softmax's dtype=float32 converted it first: SoftMax.cpp softmax)
constexpr float kMinBf16 = -0x1.fep127f;  // torch.finfo(bfloat16).min, the additive mask's value

// One mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 onto c (fragment layout as in kernels_dense.cu's ik_mma16816).
__device__ __forceinline__ void ik_mma_a(float *c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned ik_pk(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// A 16 x 8 tile of A B (A(r, k), B(k, n) BF16 values, k < K, zero past the edges) on the tensor cores: fp32 from 0, k in chunks
// of 16 in order. Lane g = lane / 4, t = lane % 4 gets rows g, g + 8 and columns 2t, 2t + 1 in c[0..3] (c0 / c1 row g).
template <class FA, class FB>
__device__ void ik_tile16x8(float *c, FA A, FB B, int K) {
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    c[0] = c[1] = c[2] = c[3] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16)
        ik_mma_a(c, ik_pk(A(g, k0 + 2 * t), A(g, k0 + 2 * t + 1)), ik_pk(A(g + 8, k0 + 2 * t), A(g + 8, k0 + 2 * t + 1)),
                 ik_pk(A(g, k0 + 2 * t + 8), A(g, k0 + 2 * t + 9)), ik_pk(A(g + 8, k0 + 2 * t + 8), A(g + 8, k0 + 2 * t + 9)),
                 ik_pk(B(k0 + 2 * t, g), B(k0 + 2 * t + 1, g)), ik_pk(B(k0 + 2 * t + 8, g), B(k0 + 2 * t + 9, g)));
}

// The sum of a(i) b(i), i < n: arm 0 fp32 fma from 0 in order, 2 exact (fp64; products of BF16 / fp32 values) then one rounding.
template <class F>
__device__ float ik_dot(F ab, int n, int arm) {
    if (arm == 2) {
        double s = 0.;
        for (int i = 0; i < n; i++) {
            float a, b;
            ab(i, a, b);
            s += (double)a * (double)b;
        }
        return (float)s;
    }
    float acc = 0.f;
    for (int i = 0; i < n; i++) {
        float a, b;
        ab(i, a, b);
        acc = fmaf(a, b, acc);
    }
    return acc;
}

__device__ __forceinline__ int ik_slot(int kpos0, int j, int ring) { return ring ? (kpos0 + j) % ring : j; }

// The sum of a(k) b(k), k < K, in W = K / C contiguous runs of C each summed by fma from 0, the runs then by xor halving W / 2, ..., 1 as
// run 0 sees it (s3k: torch's BF16 q k at one query for some key counts). C a power of two dividing K, W <= 32.
template <int C, class F>
__device__ float ik_chunk_dot(F ab, int K) {
    float part[32];
    const int W = K / C;
    for (int l = 0; l < W; l++) {
        float acc = 0.f;
#pragma unroll
        for (int e = 0; e < C; e++) {
            float a, b;
            ab(l * C + e, a, b);
            acc = __fmaf_rn(a, b, acc);
        }
        part[l] = acc;
    }
    for (int off = W / 2; off > 0; off /= 2)
        for (int l = 0; l < off; l++) part[l] = __fadd_rn(part[l], part[l + off]);
    return part[0];
}

// s1 = bf16(q k) into p [heads][Sq][Sk]; arms 0 / 2 a thread an element; arm 3 (one query): the official order of class cls
// (kIkQk1Class: 1 / 2 / 3 contiguous runs of 8 / 16 / 32 and halving, 4 (16, D, 0), 5 (8, D, 1)).
__global__ void ik_qk(float *p, const float *q, const float *kc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring, int arm,
                      int cls) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)heads * Sq * Sk) return;
    const int j = (int)(i % Sk), r = (int)(i / Sk % Sq), h = (int)(i / ((size_t)Sk * Sq));
    const float *qr = q + ((size_t)r * heads + h) * D, *kr = kc + ((size_t)ik_slot(kpos0, j, ring) * kvh + h / (heads / kvh)) * D;
    auto ab = [&](int d, float &a, float &b) { a = qr[d], b = kr[d]; };
    float v;
    if (arm != 3) v = ik_dot(ab, D, arm);
    else if (cls == 1) v = ik_chunk_dot<8>(ab, D);
    else if (cls == 2) v = ik_chunk_dot<16>(ab, D);
    else if (cls == 3) v = ik_chunk_dot<32>(ab, D);
    else v = ik_tree_dot(ab, D, cls == 4 ? 16 : 8, D, cls == 4 ? 0 : 1);
    p[i] = bf16r(v);
}

// Arm 1: a warp a 16 (query rows) x 8 (keys) tile of one head.
__global__ void ik_qk_mma(float *p, const float *q, const float *kc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring) {
    pdl_wait();
    // the keys' tiles along x (up to 2^31 - 1 of them: a grid's y and z stop at 65,535, 524,280 keys), the queries' along y
    const int h = blockIdx.z, r0 = blockIdx.y * 16, c0 = blockIdx.x * 8, kh = h / (heads / kvh);
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    float c[4];
    ik_tile16x8(
        c, [&](int r, int d) { return r0 + r < Sq ? q[((size_t)(r0 + r) * heads + h) * D + d] : 0.f; },
        [&](int d, int n) { return c0 + n < Sk ? kc[((size_t)ik_slot(kpos0, c0 + n, ring) * kvh + kh) * D + d] : 0.f; }, D);
    for (int e = 0; e < 4; e++) {
        const int r = r0 + g + 8 * (e >> 1), j = c0 + 2 * t + (e & 1);
        if (r < Sq && j < Sk) p[((size_t)h * Sq + r) * Sk + j] = bf16r(c[e]);
    }
}

// torch's softmax of one row of n values (PersistentSoftmax.cuh softmax_warp_forward, a warp a row): W = min(next power of two
// of n, 32) lanes, lane l holds values l + W it; its max and the sum of exp(z - max) from 0 in it order; both across the lanes by
// xor offsets W / 2, ..., 1; out = e / sum. z(j) the value j, put(j, v) stores the probability j.
template <class FZ, class FP>
__device__ void ik_softmax_row(FZ z, FP put, int n) {
    int np2 = 1;
    while (np2 < n) np2 *= 2;
    const int W = np2 < 32 ? np2 : 32, IT = np2 / W, lane = threadIdx.x & 31;
    float v[kMaxIt];
    for (int it = 0; it < IT; it++) {
        const int j = lane + it * W;
        v[it] = lane < W && j < n ? z(j) : -INFINITY;
    }
    float mx = v[0];
    for (int it = 0; it < IT; it++) mx = mx > v[it] ? mx : v[it];
    for (int off = W / 2; off > 0; off /= 2) {
        const float b = __shfl_xor_sync(0xffffffffu, mx, off);
        mx = mx < b ? b : mx;
    }
    float s = 0.f;
    for (int it = 0; it < IT; it++) {
        v[it] = expf(__fsub_rn(v[it], mx));
        s = __fadd_rn(s, v[it]);
    }
    for (int off = W / 2; off > 0; off /= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
    for (int it = 0; it < IT; it++) {
        const int j = lane + it * W;
        if (lane < W && j < n) put(j, __fdiv_rn(v[it], s));
    }
}

// torch's block softmax of one row of kMaxSoftmax + 1 .. kMaxSoftmaxBlk values (a block of 1024 threads a row; the order the torch 2.14
// probe reads on the machine for these lengths, either alignment): thread t takes j = t + 1024 k; its max and its sum of exp(z - max)
// from 0 in k order; each warp folds by offsets 16, ..., 1 (torch's shfl_down fold; lane 0 gets the same sum by xor), then warp 0 folds
// the 32 warp results the same way; out = e / sum.
// red: 34 floats of shared memory.
template <class FZ, class FP>
__device__ void ik_softmax_row_blk(FZ z, FP put, int n, float *red) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mx = -INFINITY;
    for (int j = t; j < n; j += 1024) {
        const float v = z(j);
        mx = mx > v ? mx : v;
    }
    for (int off = 16; off > 0; off /= 2) {
        const float b = __shfl_xor_sync(0xffffffffu, mx, off);
        mx = mx < b ? b : mx;
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    if (w == 0) {
        mx = red[lane];
        for (int off = 16; off > 0; off /= 2) {
            const float b = __shfl_xor_sync(0xffffffffu, mx, off);
            mx = mx < b ? b : mx;
        }
        if (lane == 0) red[32] = mx;
    }
    __syncthreads();
    mx = red[32];
    float s = 0.f;
    for (int j = t; j < n; j += 1024) s = __fadd_rn(s, expf(__fsub_rn(z(j), mx)));
    for (int off = 16; off > 0; off /= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
    if (lane == 0) red[w] = s;
    __syncthreads();
    if (w == 0) {
        s = red[lane];
        for (int off = 16; off > 0; off /= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
        if (lane == 0) red[33] = s;
    }
    __syncthreads();
    s = red[33];
    for (int j = t; j < n; j += 1024) put(j, __fdiv_rn(expf(__fsub_rn(z(j), mx)), s));
}

// torch's softmax of one row of n > kMaxSoftmaxBlk fp32 values (a block of 1024 threads a row; SoftMax.cu v2.14.0). Each thread's own
// running max / sum of exp(z - max), in the order of ilpReduce<ILP = 4> (cunn_SoftMaxForward): with shift = the row's start % 16 bytes in
// values (s > 0), thread t first takes value t - s (t >= s), then from p = 1024 - s (else p = 0) the vectorized part
// p + 4 (t + 1024 k) + i (i = 0..3) over the first 4096 floor((n - p) / 4096) values, then the rest p + 4096 q + t + 1024 k; smem (the
// row through shared memory, cunn_SoftMaxForwardSmem<4>: n % 4 == 0, rows 16-byte aligned) takes 4 (t + 1024 k) + i. The block's partials
// by BlockReduce: each warp folds by shfl_down 16 .. 1 (lane 0's tree is the xor fold's), warp 0 folds the 32 warp results the same way;
// out = exp(z - max) / sum. red: 34 floats of shared memory.
template <class F>
__device__ __forceinline__ void ik_softmax_order_big(F f, int n, int shift, int smem) {
    const int t = threadIdx.x;
    if (smem) {
        for (int o = t; 4 * o < n; o += 1024)
            for (int i = 0; i < 4; i++) f(4 * o + i);
        return;
    }
    int p = 0, R = n;
    if (shift > 0) {
        if (t >= shift && t < n + shift) f(t - shift);
        p = 1024 - shift, R = n + shift - 1024;
    }
    const int last = R % 4096;
    for (int o = t; 4 * o < R - last; o += 1024)
        for (int i = 0; i < 4; i++) f(p + 4 * o + i);
    for (int o = R - last + t; o < R; o += 1024) f(p + o);
}

template <class FZ, class FP>
__device__ void ik_softmax_row_big(FZ z, FP put, int n, float *red, int shift, int smem) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    float mx = -INFINITY;
    ik_softmax_order_big([&](int j) { const float v = z(j); mx = mx > v ? mx : v; }, n, shift, smem);
    for (int off = 16; off > 0; off /= 2) {
        const float b = __shfl_xor_sync(0xffffffffu, mx, off);
        mx = mx < b ? b : mx;
    }
    if (lane == 0) red[w] = mx;
    __syncthreads();
    if (w == 0) {
        mx = red[lane];
        for (int off = 16; off > 0; off /= 2) {
            const float b = __shfl_xor_sync(0xffffffffu, mx, off);
            mx = mx < b ? b : mx;
        }
        if (lane == 0) red[32] = mx;
    }
    __syncthreads();
    mx = red[32];
    float s = 0.f;
    ik_softmax_order_big([&](int j) { s = __fadd_rn(s, expf(__fsub_rn(z(j), mx))); }, n, shift, smem);
    for (int off = 16; off > 0; off /= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
    if (lane == 0) red[w] = s;
    __syncthreads();
    if (w == 0) {
        s = red[lane];
        for (int off = 16; off > 0; off /= 2) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, off));
        if (lane == 0) red[33] = s;
    }
    __syncthreads();
    s = red[33];
    for (int j = t; j < n; j += 1024) put(j, __fdiv_rn(expf(__fsub_rn(z(j), mx)), s));
}

// torch's choice for a row of n fp32 values above kMaxSoftmaxBlk: smem when n % 4 == 0 and n < (shared memory per block - 128) / 4.
inline int ik_softmax_smem(int n) {
    static int cap = -1;
    if (cap < 0) {
        int dev = 0, b = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlock, dev) != cudaSuccess) b = 49152;
        cap = (b - 128) / 4;
    }
    return n % 4 == 0 && n < cap;
}

// The value j of row (h, r) of the scores: s2 = bf16(s1 scaling), s3 = bf16(s2 + bias), masked keys bf16(s3 + min), the sink last.
__device__ __forceinline__ float ik_score(const float *pr, const float *br, const float *sink, int j, int Sk, int r, int heads, int h, int qpos,
                                          int kpos0, int window, float scaling) {
    if (j == Sk) return sink[(size_t)r * heads + h];
    const float s3 = bf16r(__fadd_rn(bf16r(__fmul_rn(pr[j], scaling)), br[j]));
    const int dist = qpos - (kpos0 + j);
    return dist < 0 || (window > 0 && dist >= window) ? bf16r(__fadd_rn(s3, kMinBf16)) : s3;
}

// A block of 1024 threads a row of more than kMaxSoftmaxBlk values: row (h, r) is row h Sq + r of torch's [heads][Sq][Sk + 1] fp32
// softmax input, whose start sets the shift (the tensor itself 16-byte aligned).
__global__ void ik_attn_softmax_big(float *p, const float *bias, const float *sink, int Sq, int Sk, int heads, int qpos0, int kpos0, int window,
                                    float scaling, int smem) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const int row = blockIdx.x, h = row / Sq, r = row % Sq, qpos = qpos0 + r, n = Sk + 1;
    float *pr = p + (size_t)row * Sk;
    const float *br = bias + (size_t)row * Sk;
    ik_softmax_row_big([&](int j) { return ik_score(pr, br, sink, j, Sk, r, heads, h, qpos, kpos0, window, scaling); },
                       [&](int j, float v) {
                           if (j < Sk) pr[j] = bf16r(v);
                       },
                       n, ik_sm, (int)(((size_t)row * n) % 4), smem);
}

// stbl_ik_softmax_test: rows of n fp32 values z [rows][n] (one tensor) into out, by the path a row of n values takes in stbl_ik_attn.
__global__ void ik_softmax_test(float *out, const float *z, int rows, int n, int smem) {
    extern __shared__ float ik_sm[];
    if (n <= kMaxSoftmax) {
        const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (row >= rows) return;
        ik_softmax_row([&](int j) { return z[(size_t)row * n + j]; }, [&](int j, float v) { out[(size_t)row * n + j] = v; }, n);
        return;
    }
    const int row = blockIdx.x;
    if (n <= kMaxSoftmaxBlk)
        ik_softmax_row_blk([&](int j) { return z[(size_t)row * n + j]; }, [&](int j, float v) { out[(size_t)row * n + j] = v; }, n, ik_sm);
    else
        ik_softmax_row_big([&](int j) { return z[(size_t)row * n + j]; }, [&](int j, float v) { out[(size_t)row * n + j] = v; }, n, ik_sm,
                           (int)(((size_t)row * n) % 4), smem);
}

// A warp a row (h, r) of p (rows up to kMaxSoftmax values); p = bf16(softmax).
__global__ void ik_attn_softmax(float *p, const float *bias, const float *sink, int Sq, int Sk, int heads, int qpos0, int kpos0, int window,
                                float scaling) {
    pdl_wait();
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= heads * Sq) return;  // whole warps leave together
    const int h = row / Sq, r = row % Sq, qpos = qpos0 + r;
    float *pr = p + (size_t)row * Sk;
    const float *br = bias + (size_t)row * Sk;
    ik_softmax_row([&](int j) { return ik_score(pr, br, sink, j, Sk, r, heads, h, qpos, kpos0, window, scaling); },
                   [&](int j, float v) {
                       if (j < Sk) pr[j] = bf16r(v);
                   },
                   Sk + 1);
}

// A block of 1024 threads a row (rows of kMaxSoftmax + 1 .. kMaxSoftmaxBlk values).
__global__ void ik_attn_softmax_blk(float *p, const float *bias, const float *sink, int Sq, int Sk, int heads, int qpos0, int kpos0, int window,
                                    float scaling) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    const int row = blockIdx.x, h = row / Sq, r = row % Sq, qpos = qpos0 + r;
    float *pr = p + (size_t)row * Sk;
    const float *br = bias + (size_t)row * Sk;
    ik_softmax_row_blk([&](int j) { return ik_score(pr, br, sink, j, Sk, r, heads, h, qpos, kpos0, window, scaling); },
                       [&](int j, float v) {
                           if (j < Sk) pr[j] = bf16r(v);
                       },
                       Sk + 1, ik_sm);
}

// The sum of a(k) b(k), k < K, in tiles of T keys taken in turn by two accumulators (tile t by t % 2), each by fma from 0 in key
// order, then the two added (s3l: torch's BF16 p v at one query for even key counts 674 and up that are not multiples of 8).
template <class F>
__device__ float ik_tile2_dot(F ab, int K, int T) {
    float acc[2] = {0.f, 0.f};
    bool two = false;
    for (int s = 0, t = 0; s < K; s += T, t++) {
        const int e = s + T < K ? s + T : K;
        float x = t & 1 ? acc[1] : acc[0];
        for (int k = s; k < e; k++) {
            float a, b;
            ab(k, a, b);
            x = __fmaf_rn(a, b, x);
        }
        if (t & 1) acc[1] = x, two = true;
        else acc[0] = x;
    }
    return two ? __fadd_rn(acc[0], acc[1]) : acc[0];
}

// o [Sq][heads][D] = bf16(p v); arms 0 / 2 a thread an element; arm 3 by the summation tree (W, tile, comb) of ik_pv1_tree (W < 0:
// ik_tile2_dot with tiles of -W keys).
__global__ void ik_pv(float *o, const float *p, const float *vc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring, int arm,
                      int W, int tile, int comb) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)Sq * heads * D) return;
    const int d = (int)(i % D), h = (int)(i / D % heads), r = (int)(i / ((size_t)D * heads)), kh = h / (heads / kvh);
    const float *pr = p + ((size_t)h * Sq + r) * Sk;
    auto ab = [&](int j, float &a, float &b) { a = pr[j], b = vc[((size_t)ik_slot(kpos0, j, ring) * kvh + kh) * D + d]; };
    o[i] = bf16r(arm == 3 ? (W < 0 ? ik_tile2_dot(ab, Sk, -W) : ik_tree_dot(ab, Sk, W, tile, comb)) : ik_dot(ab, Sk, arm));
}

// A probe of GEMV orders for one query's p v (stbl_ik_pv_gemv_test): W partials, partial l takes the runs of V keys l, l + W, l + 2W, ...
// (run c = keys cV .. cV + V - 1) into its fp32 sum from 0, each product by fma (fm 0), by a rounded product then an add (fm 1), or a
// run summed from 0 first and then added (fm 2); then groups of G consecutive partials by xor halving G / 2, ..., 1 as the first of
// them sees it, and the W / G group sums in order (cross 0), by xor halving (1) or by doubling offsets 1, 2, ... (2). W <= 256.
__global__ void ik_pv_gemv_probe(float *o, const float *p, const float *vc, int Sk, int heads, int kvh, int D, int W, int V, int fm, int G,
                                 int cross) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)heads * D) return;
    const int d = (int)(i % D), h = (int)(i / D), kh = h / (heads / kvh);
    const float *pr = p + (size_t)h * Sk;
    float part[256];
    for (int l = 0; l < W; l++) {
        float acc = 0.f;
        for (int c = l; (size_t)c * V < (size_t)Sk; c += W) {
            float run = 0.f;
            for (int e = 0; e < V && c * V + e < Sk; e++) {
                const int k = c * V + e;
                const float a = pr[k], b = vc[((size_t)k * kvh + kh) * D + d];
                if (fm == 2) run = __fmaf_rn(a, b, run);
                else acc = fm ? __fadd_rn(acc, __fmul_rn(a, b)) : __fmaf_rn(a, b, acc);
            }
            if (fm == 2) acc = __fadd_rn(acc, run);
        }
        part[l] = acc;
    }
    for (int g = 0; g < W; g += G)
        for (int off = G / 2; off > 0; off /= 2)
            for (int l = 0; l < off; l++) part[g + l] = __fadd_rn(part[g + l], part[g + l + off]);
    const int n = W / G;
    if (cross == 0) {
        float r = part[0];
        for (int g = 1; g < n; g++) r = __fadd_rn(r, part[g * G]);
        o[i] = bf16r(r);
        return;
    }
    if (cross == 1) {
        for (int off = n / 2; off > 0; off /= 2)
            for (int g = 0; g < off; g++) part[g * G] = __fadd_rn(part[g * G], part[(g + off) * G]);
    } else {
        for (int off = 1; off < n; off *= 2)
            for (int g = 0; g + off < n; g += 2 * off) part[g * G] = __fadd_rn(part[g * G], part[(g + off) * G]);
    }
    o[i] = bf16r(part[0]);
}

// The official orders for one query (torch's BF16 matmuls at M = 1, read by s3k for 1..kIk*1Class_N keys): the class of Sk keys, 0 =
// not read or no closed form (the caller takes arm 1 and counts it). Past the table: odd Sk as the table's last odd, multiples of 8 as
// its last one, other even Sk as its last even key count that is not a multiple of 8, except where s3o2's trees (every even count
// 938..1598, then 1602..16,386 sparsely) show another order: q k the tensor-core chain (6) from 940 keys, p v 9 = (8, Sk, 1) past
// kIkPv1W8 keys (s3s read the trees: 2038 the table's class, 2042 and 2046 (8, Sk, 1); 2050 and 4098 too). p v at multiples of 8 past kIkPv1Gemv keys: cuBLAS takes a GEMV kernel
// (gemvx, no workspace: no split-K) from 24,576 keys, the tensor-core GEMM up to 24,568 (s3t: kernel names, and (8, Sk, 1) the one
// order bitwise at 262,144 and 1,048,576 keys of about 490 tried).
constexpr int kIkPv1W8 = 2040, kIkPv1Gemv = 24568;
int ik_attn1_class(const unsigned char *tab, int n, int Sk) {
    if (Sk < 1) return 0;
    if (Sk <= n) return tab[Sk - 1];
    if (tab == kIkPv1Class && Sk % 8 == 0 && Sk > kIkPv1Gemv) return 9;
    if (Sk % 2 == 0 && Sk % 8) {
        if (tab == kIkQk1Class && Sk >= 940) return 6;
        if (tab == kIkPv1Class && Sk > kIkPv1W8) return 9;
    }
    for (int s = n; s >= 1; s--)
        if ((s & 1) == (Sk & 1) && ((s % 8 == 0) == (Sk % 8 == 0))) return tab[s - 1];
    return 0;
}
long g_ik_attn1_fallback = 0;  // one-query calls whose class is 0 (arm 1 taken instead)

// p v's tree of class cls (kIkPv1Class: 1 one key, 2 (1, ceil(Sk / 2), 0), 3 (4, Sk, 1), 4 (1, Sk, 0), 5 (1, Sk / 4, 0), 6 (2, Sk, 0);
// 7 the tensor-core chain = arm 1; 8 tiles of 64 keys by two accumulators in turn, W = -64; 9 (8, Sk, 1)).
void ik_pv1_tree(int cls, int Sk, int *W, int *tile, int *comb) {
    *W = 1, *tile = Sk, *comb = 0;
    if (cls == 2) *tile = (Sk + 1) / 2;
    else if (cls == 3) *W = 4, *comb = 1;
    else if (cls == 5) *tile = Sk / 4;
    else if (cls == 6) *W = 2;
    else if (cls == 8) *W = -64;
    else if (cls == 9) *W = 8, *comb = 1;
}

// The key at place v of the chunked order: off 0, v itself (past Sk: none); else the first Sk % 32 keys with off zeros after them,
// then the rest (-1 = a zero).
__device__ __forceinline__ int ik_pv_key(int v, int Sk, int off) {
    if (!off) return v < Sk ? v : -1;
    const int r = Sk % 32, a = r / 16 * 16;
    if (v < a) return v;
    if (v < a + 16) return v < r ? v : -1;
    return v - off < Sk ? v - off : -1;
}

// Arm 1: a warp a 16 (query rows) x 8 (dims) tile of one head, the keys in chunks of 16 from key 0, the last chunk filled with zeros.
// off > 0 (arm 3's tensor-core class, the official chain s3m read): the first r = Sk % 32 keys in chunks of 16 from key 0, the last of
// them partial (zeros after it), then the rest in chunks of 16 from key r; off = 16 - Sk % 16.
__global__ void ik_pv_mma(float *o, const float *p, const float *vc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring, int off) {
    pdl_wait();
    const int h = blockIdx.z, r0 = blockIdx.x * 16, c0 = blockIdx.y * 8, kh = h / (heads / kvh);
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    float c[4];
    ik_tile16x8(
        c, [&](int r, int v) { const int j = ik_pv_key(v, Sk, off); return r0 + r < Sq && j >= 0 ? p[((size_t)h * Sq + r0 + r) * Sk + j] : 0.f; },
        [&](int v, int n) {
            const int j = ik_pv_key(v, Sk, off);
            return j >= 0 && c0 + n < D ? vc[((size_t)ik_slot(kpos0, j, ring) * kvh + kh) * D + c0 + n] : 0.f;
        },
        Sk + off);
    for (int e = 0; e < 4; e++) {
        const int r = r0 + g + 8 * (e >> 1), d = c0 + 2 * t + (e & 1);
        if (r < Sq && d < D) o[((size_t)r * heads + h) * D + d] = bf16r(c[e]);
    }
}

__global__ void ik_gate(float *u, const float *o, const float *g, size_t n) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) u[i] = bf16r(__fmul_rn(o[i], __fdiv_rn(1.f, __fadd_rn(1.f, expf(-g[i])))));
}

// ik_tree_dot's sum with the warp together (every lane calls it; every lane gets the value): lane l < W computes ik_tree_dot's part l,
// the parts then combined in the same order (comb 1: xor halving as lane 0 sees it; comb 0: in lane order). W <= 32.
template <class F>
__device__ float ik_tree_dot_warp(F ab, int K, int W, int tile, int comb) {
    const int lane = threadIdx.x & 31;
    float tot = 0.f;
    if (lane < W) {
        bool first = true;
        for (int s = 0; s < K; s += tile) {
            const int e = s + tile < K ? s + tile : K;
            float acc = 0.f;
            for (int k = s + lane; k < e; k += W) {
                float a, b;
                ab(k, a, b);
                acc = __fmaf_rn(a, b, acc);
            }
            tot = first ? acc : __fadd_rn(tot, acc);
            first = false;
        }
    }
    if (comb == 1) {
        for (int off = W / 2; off > 0; off /= 2) {
            const float o = __shfl_xor_sync(0xffffffffu, tot, off);
            if (lane < off) tot = __fadd_rn(tot, o);
        }
        return __shfl_sync(0xffffffffu, tot, 0);
    }
    float r = __shfl_sync(0xffffffffu, tot, 0);
    for (int l = 1; l < W; l++) r = __fadd_rn(r, __shfl_sync(0xffffffffu, tot, l));
    return r;
}

// The official one-position, one-query logits order (s3j read the tree, s3k the pairs; H 4608, m 2..9): the products in segments of
// 256; segment c a balanced pairwise sum over q = 0..127 of the pairs a(o) b(o) + a(o + 1) b(o + 1) (each product rounded, then added),
// o = bit-reversed7(q) * 2: first the pairs, then the halves whose q differ in bit 0, 1, ..., 6; segment c onto group c % 4 in segment
// order, the four groups added in order. The warp together (every lane gets the value): lane l holds q = l + 32 j (j < 4); q's bits
// 0..4 by xor 1..16, bits 5, 6 in the lane. K a multiple of 256.
template <class F>
__device__ float ik_bfly_dot_warp(F ab, int K) {
    const int lane = threadIdx.x & 31, nseg = K / 256;
    float grp[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c0 = 0; c0 < nseg; c0 += 4) {
#pragma unroll
        for (int g = 0; g < 4; g++) {
            const int c = c0 + g;
            if (c >= nseg) break;
            float x[4];
#pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                const int qq = lane + 32 * jj;
                int o = 0;
#pragma unroll
                for (int b = 0; b < 7; b++) o |= ((qq >> b) & 1) << (7 - b);
                float a0, b0, a1, b1;
                ab(256 * c + o, a0, b0);
                ab(256 * c + o + 1, a1, b1);
                x[jj] = __fadd_rn(__fmul_rn(a0, b0), __fmul_rn(a1, b1));
            }
#pragma unroll
            for (int off = 1; off < 32; off *= 2)
#pragma unroll
                for (int jj = 0; jj < 4; jj++) x[jj] = __fadd_rn(x[jj], __shfl_xor_sync(0xffffffffu, x[jj], off));
            const float sc = __fadd_rn(__fadd_rn(x[0], x[1]), __fadd_rn(x[2], x[3]));
            grp[g] = c < 4 ? sc : __fadd_rn(grp[g], sc);
        }
    }
    float r = grp[0];
    for (int g = 1; g < (nseg < 4 ? nseg : 4); g++) r = __fadd_rn(r, grp[g]);
    return r;
}

// Block attention residual, a block of 32 threads a position t: logits [nq][m] into shared memory, a warp's softmax per query,
// then the output, a thread a value. use_tree: both sums by their trees {W, tile, comb} x 2 (a kernel argument), the arms unused.
struct IkBarTree {
    int v[6];
};

__global__ void ik_bar(float *out, const float *S, const float *Q, int T, int m, int nq, int H, float scaling, int qk_arm, int pv_arm,
                       int use_tree, IkBarTree tr) {
    const int *tree = use_tree ? tr.v : nullptr;
    pdl_wait();
    extern __shared__ float ik_sm[];
    const int t = blockIdx.x, lane = threadIdx.x;
    const float *St = S + (size_t)t * m * H;
    for (int e = 0; e < nq * m; e++) {  // the warp together: arm 2 needs all lanes
        const float *qi = Q + (size_t)(e / m) * H, *sj = St + (size_t)(e % m) * H;
        float v;
        if (tree && tree[0] < 0) {
            v = ik_bfly_dot_warp([&](int h, float &a, float &b) { a = qi[h], b = sj[h]; }, H);
        } else if (tree) {
            v = ik_tree_dot_warp([&](int h, float &a, float &b) { a = qi[h], b = sj[h]; }, H, tree[0], tree[1], tree[2]);
        } else if (qk_arm == 2) {
            float a = 0.f;
            for (int h = lane; h < H; h += 32) a = fmaf(qi[h], sj[h], a);
            for (int off = 16; off > 0; off /= 2) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, off));
            v = a;
        } else {
            v = ik_dot([&](int h, float &a, float &b) { a = qi[h], b = sj[h]; }, H, qk_arm ? 2 : 0);
        }
        if (lane == 0) ik_sm[e] = __fmul_rn(v, scaling);
        __syncwarp();
    }
    __syncwarp();
    for (int i = 0; i < nq; i++) {
        ik_softmax_row([&](int j) { return ik_sm[i * m + j]; }, [&](int j, float v) { ik_sm[nq * m + i * m + j] = v; }, m);
        __syncwarp();
    }
    for (int i = 0; i < nq; i++) {
        const float *P = ik_sm + nq * m + i * m;
        for (int h = lane; h < H; h += 32) {
            float v;
            if (tree) {
                v = ik_tree_dot([&](int j, float &a, float &b) { a = P[j], b = St[(size_t)j * H + h]; }, m, tree[3], tree[4], tree[5]);
            } else if (pv_arm == 2) {
                v = 0.f;
                for (int j = 0; j < m; j++) v = __fadd_rn(v, __fmul_rn(P[j], St[(size_t)j * H + h]));
            } else {
                v = ik_dot([&](int j, float &a, float &b) { a = P[j], b = St[(size_t)j * H + h]; }, m, pv_arm ? 2 : 0);
            }
            out[((size_t)i * T + t) * H + h] = v;
        }
    }
}

int ik_arm(int arm, const char *who) {
    if (arm < 0 || arm > 2) throw std::runtime_error(std::string(who) + ": arm " + std::to_string(arm));
    return arm;
}

}  // namespace

extern "C" {

void stbl_ik_attn(float *o, float *p, const float *q, const float *kc, const float *vc, const float *bias, const float *sink, int Sq, int Sk,
                  int heads, int kv_heads, int D, int qpos0, int kpos0, int ring, int window, int qk_arm, int pv_arm, cudaStream_t st) {
    if (Sq <= 0 || Sk <= 0) return;
    if (kv_heads <= 0 || heads % kv_heads || D % 16)
        throw std::runtime_error("stbl_ik_attn: " + std::to_string(heads) + " heads over " + std::to_string(kv_heads) + " of " + std::to_string(D));
    const float scaling = (float)pow((double)D, -0.5);  // head_dim ** -0.5 in Python, as fp32
    if (qk_arm >= 0) {
        int qcls = 0;
        if (qk_arm == 3) {
            if (Sq != 1) throw std::runtime_error("stbl_ik_attn: qk arm 3 (the one-query order) with " + std::to_string(Sq) + " queries");
            qcls = D == 128 ? ik_attn1_class(kIkQk1Class, kIkQk1Class_N, Sk) : 0;
            if (!qcls) g_ik_attn1_fallback++;
        } else {
            ik_arm(qk_arm, "stbl_ik_attn");
        }
        if (qk_arm == 1 || (qk_arm == 3 && (!qcls || qcls == 6)))
            launch(ik_qk_mma, dim3((unsigned)((Sk + 7) / 8), (unsigned)((Sq + 15) / 16), (unsigned)heads), 32, 0, st, p, q, kc, Sq, Sk, heads, kv_heads,
                   D, kpos0, ring);
        else
            launch(ik_qk, (unsigned)GRID((size_t)heads * Sq * Sk, 256), 256, 0, st, p, q, kc, Sq, Sk, heads, kv_heads, D, kpos0, ring, qk_arm, qcls);
        if (Sk + 1 <= kMaxSoftmax)
            launch(ik_attn_softmax, (unsigned)GRID((size_t)heads * Sq, 4), 128, 0, st, p, bias, sink, Sq, Sk, heads, qpos0, kpos0, window, scaling);
        else if (Sk + 1 <= kMaxSoftmaxBlk)
            launch(ik_attn_softmax_blk, (unsigned)((size_t)heads * Sq), 1024, 34 * sizeof(float), st, p, bias, sink, Sq, Sk, heads, qpos0, kpos0, window,
                   scaling);
        else
            launch(ik_attn_softmax_big, (unsigned)((size_t)heads * Sq), 1024, 34 * sizeof(float), st, p, bias, sink, Sq, Sk, heads, qpos0, kpos0, window,
                   scaling, ik_softmax_smem(Sk + 1));
    }
    int W = 1, tile = Sk, comb = 0, pcls = 0;
    int off = 0;
    if (pv_arm == 3) {
        if (Sq != 1) throw std::runtime_error("stbl_ik_attn: pv arm 3 (the one-query order) with " + std::to_string(Sq) + " queries");
        pcls = D == 128 ? ik_attn1_class(kIkPv1Class, kIkPv1Class_N, Sk) : 0;
        if (!pcls) g_ik_attn1_fallback++;
        ik_pv1_tree(pcls, Sk, &W, &tile, &comb);
        if (pcls == 7 && Sk % 16) off = 16 - Sk % 16;  // the official chain: the partial chunk ends the first Sk % 32 keys
    } else {
        ik_arm(pv_arm, "stbl_ik_attn");
    }
    if (pv_arm == 1 || (pv_arm >= 3 && (pcls == 0 || pcls == 7)))
        launch(ik_pv_mma, dim3((unsigned)((Sq + 15) / 16), (unsigned)((D + 7) / 8), (unsigned)heads), 32, 0, st, o, p, vc, Sq, Sk, heads, kv_heads, D,
               kpos0, ring, off);
    else
        launch(ik_pv, (unsigned)GRID((size_t)Sq * heads * D, 256), 256, 0, st, o, p, vc, Sq, Sk, heads, kv_heads, D, kpos0, ring, pv_arm,
               W, tile, comb);
}

long stbl_ik_attn1_fallback(void) { return g_ik_attn1_fallback; }

void stbl_ik_softmax_test(float *out, const float *z, int rows, int n, cudaStream_t st) {
    if (rows <= 0 || n <= 0) return;
    if (n <= kMaxSoftmax) launch(ik_softmax_test, (unsigned)((rows + 3) / 4), 128, 0, st, out, z, rows, n, 0);
    else launch(ik_softmax_test, (unsigned)rows, 1024, 34 * sizeof(float), st, out, z, rows, n, n > kMaxSoftmaxBlk ? ik_softmax_smem(n) : 0);
}

void stbl_ik_pv_tree_test(float *o, const float *p, const float *vc, int Sk, int heads, int kv_heads, int D, int W, int tile, int comb,
                          cudaStream_t st) {
    if (Sk <= 0 || W == 0 || W > 32 || W < -4096 || tile <= 0 || kv_heads <= 0 || heads % kv_heads) throw std::runtime_error("stbl_ik_pv_tree_test: bad arguments");
    launch(ik_pv, (unsigned)GRID((size_t)heads * D, 256), 256, 0, st, o, p, vc, 1, Sk, heads, kv_heads, D, 0, 0, 3, W, tile, comb);
}

void stbl_ik_pv_gemv_test(float *o, const float *p, const float *vc, int Sk, int heads, int kv_heads, int D, int W, int V, int fm, int G, int cross,
                          cudaStream_t st) {
    const bool pow2 = W > 0 && !(W & (W - 1)) && G > 0 && !(G & (G - 1));
    if (Sk <= 0 || !pow2 || W > 256 || G > W || V < 1 || V > 64 || fm < 0 || fm > 2 || cross < 0 || cross > 2 || kv_heads <= 0 || heads % kv_heads)
        throw std::runtime_error("stbl_ik_pv_gemv_test: bad arguments");
    launch(ik_pv_gemv_probe, (unsigned)GRID((size_t)heads * D, 256), 256, 0, st, o, p, vc, Sk, heads, kv_heads, D, W, V, fm, G, cross);
}

void stbl_ik_gate(float *u, const float *o, const float *g, size_t n, cudaStream_t st) {
    if (n) launch(ik_gate, (unsigned)GRID(n, 256), 256, 0, st, u, o, g, n);
}

void stbl_ik_bar(float *out, const float *S, const float *Q, int T, int m, int nq, int H, int qk_arm, int pv_arm, cudaStream_t st) {
    if (T <= 0) return;
    if (m < 1 || m > kMaxSoftmax || nq < 1) throw std::runtime_error("stbl_ik_bar: " + std::to_string(m) + " states, " + std::to_string(nq) + " queries");
    ik_arm(qk_arm, "stbl_ik_bar"), ik_arm(pv_arm, "stbl_ik_bar");
    launch(ik_bar, T, 32, 2 * (size_t)nq * m * sizeof(float), st, out, S, Q, T, m, nq, H, (float)pow((double)H, -0.5), qk_arm, pv_arm, 0,
           IkBarTree{});
}

void stbl_ik_bar_tree(float *out, const float *S, const float *Q, int T, int m, int nq, int H, const int *tree, cudaStream_t st) {
    if (T <= 0) return;
    if (m < 1 || m > kMaxSoftmax || nq < 1) throw std::runtime_error("stbl_ik_bar_tree: " + std::to_string(m) + " states, " + std::to_string(nq) + " queries");
    if (tree[0] < 0 && (tree[0] != -1 || H % 256))
        throw std::runtime_error("stbl_ik_bar_tree: the one-query logits order " + std::to_string(tree[0]) + " over " + std::to_string(H));
    for (int i = tree[0] < 0 ? 3 : 0; i < 6; i += 3)
        if (tree[i] < 1 || tree[i] > 32 || tree[i + 1] < 1 || tree[i + 2] < 0 || tree[i + 2] > 1 || (tree[i + 2] == 1 && (tree[i] & (tree[i] - 1))))
            throw std::runtime_error("stbl_ik_bar_tree: tree " + std::to_string(tree[i]) + " / " + std::to_string(tree[i + 1]) + " / " + std::to_string(tree[i + 2]));
    IkBarTree tr;
    for (int i = 0; i < 6; i++) tr.v[i] = tree[i];
    launch(ik_bar, T, 32, 2 * (size_t)nq * m * sizeof(float), st, out, S, Q, T, m, nq, H, (float)pow((double)H, -0.5), 0, 0, 1, tr);
}

}  // extern "C"
