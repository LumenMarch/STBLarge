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

constexpr int kMaxSoftmax = 2048;      // torch's persistent (one warp a row) softmax covers rows up to this many values (dispatch_softmax_forward)
constexpr int kMaxIt = kMaxSoftmax / 32;
constexpr int kMaxSoftmaxBlk = 9216;    // a block of 1024 threads a row, strided (measured on the machine: 2049 .. 9216; 9217 is another path)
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

// s1 = bf16(q k) into p [heads][Sq][Sk]; arms 0 / 2 a thread an element.
__global__ void ik_qk(float *p, const float *q, const float *kc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring, int arm) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)heads * Sq * Sk) return;
    const int j = (int)(i % Sk), r = (int)(i / Sk % Sq), h = (int)(i / ((size_t)Sk * Sq));
    const float *qr = q + ((size_t)r * heads + h) * D, *kr = kc + ((size_t)ik_slot(kpos0, j, ring) * kvh + h / (heads / kvh)) * D;
    p[i] = bf16r(ik_dot([&](int d, float &a, float &b) { a = qr[d], b = kr[d]; }, D, arm));
}

// Arm 1: a warp a 16 (query rows) x 8 (keys) tile of one head.
__global__ void ik_qk_mma(float *p, const float *q, const float *kc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring) {
    pdl_wait();
    const int h = blockIdx.z, r0 = blockIdx.x * 16, c0 = blockIdx.y * 8, kh = h / (heads / kvh);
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

// The value j of row (h, r) of the scores: s2 = bf16(s1 scaling), s3 = bf16(s2 + bias), masked keys bf16(s3 + min), the sink last.
__device__ __forceinline__ float ik_score(const float *pr, const float *br, const float *sink, int j, int Sk, int r, int heads, int h, int qpos,
                                          int kpos0, int window, float scaling) {
    if (j == Sk) return sink[(size_t)r * heads + h];
    const float s3 = bf16r(__fadd_rn(bf16r(__fmul_rn(pr[j], scaling)), br[j]));
    const int dist = qpos - (kpos0 + j);
    return dist < 0 || (window > 0 && dist >= window) ? bf16r(__fadd_rn(s3, kMinBf16)) : s3;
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

// o [Sq][heads][D] = bf16(p v); arms 0 / 2 a thread an element; arm 3 by the summation tree (W, tile, comb) of ik_pv1_tree.
__global__ void ik_pv(float *o, const float *p, const float *vc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring, int arm,
                      int W, int tile, int comb) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)Sq * heads * D) return;
    const int d = (int)(i % D), h = (int)(i / D % heads), r = (int)(i / ((size_t)D * heads)), kh = h / (heads / kvh);
    const float *pr = p + ((size_t)h * Sq + r) * Sk;
    auto ab = [&](int j, float &a, float &b) { a = pr[j], b = vc[((size_t)ik_slot(kpos0, j, ring) * kvh + kh) * D + d]; };
    o[i] = bf16r(arm == 3 ? ik_tree_dot(ab, Sk, W, tile, comb) : ik_dot(ab, Sk, arm));
}

// The official p v for one query over Sk keys (torch's BF16 matmul at M = 1; s3j read 40 and 51 keys as (1, ceil(Sk / 2), 0) and 127,
// 129, 255, 767 as (2, Sk, 0)) -- PROVISIONAL: the switch between the two at 64 is not read yet (a later measurement reads every Sk).
void ik_pv1_tree(int Sk, int *W, int *tile, int *comb) {
    if (Sk <= 64) *W = 1, *tile = (Sk + 1) / 2, *comb = 0;
    else *W = 2, *tile = Sk, *comb = 0;
}

// Arm 1: a warp a 16 (query rows) x 8 (dims) tile of one head, the keys in chunks of 16 from key 0.
__global__ void ik_pv_mma(float *o, const float *p, const float *vc, int Sq, int Sk, int heads, int kvh, int D, int kpos0, int ring) {
    pdl_wait();
    const int h = blockIdx.z, r0 = blockIdx.x * 16, c0 = blockIdx.y * 8, kh = h / (heads / kvh);
    const int lane = threadIdx.x, g = lane / 4, t = lane % 4;
    float c[4];
    ik_tile16x8(
        c, [&](int r, int j) { return r0 + r < Sq && j < Sk ? p[((size_t)h * Sq + r0 + r) * Sk + j] : 0.f; },
        [&](int j, int n) { return j < Sk && c0 + n < D ? vc[((size_t)ik_slot(kpos0, j, ring) * kvh + kh) * D + c0 + n] : 0.f; }, Sk);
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

// The official one-position, one-query logits order (s3j, read on the machine for H 4608, m 2..9): the products in segments of
// 256; segment c's sum a balanced pairwise sum over q = 0..127 of the pairs (o, o + 1), o = bit-reversed7(q) * 2 (first the pairs,
// then the halves whose o differ in bit 7, 6, ..., 1); segment c onto group c % 4 in segment order, the four groups added in order.
// leaf: a pair as fma(a1, b1, a0 b0) (0), fma(a0, b0, a1 b1) (1) or a0 b0 + a1 b1 (2), each product rounded once. K a multiple of 256.
template <class F>
__device__ float ik_bfly_dot(F ab, int K, int leaf) {
    float grp[4];
    for (int c = 0; c < K / 256; c++) {
        float st[8];
        for (int q = 0; q < 128; q++) {
            int o = 0;
            for (int b = 0; b < 7; b++) o |= ((q >> b) & 1) << (7 - b);
            float a0, b0, a1, b1;
            ab(256 * c + o, a0, b0);
            ab(256 * c + o + 1, a1, b1);
            float x = leaf == 0 ? __fmaf_rn(a1, b1, __fmul_rn(a0, b0)) : leaf == 1 ? __fmaf_rn(a0, b0, __fmul_rn(a1, b1))
                                                                                   : __fadd_rn(__fmul_rn(a0, b0), __fmul_rn(a1, b1));
            int l = 0;
            for (; (q >> l) & 1; l++) x = __fadd_rn(st[l], x);
            st[l] = x;
        }
        grp[c % 4] = c < 4 ? st[7] : __fadd_rn(grp[c % 4], st[7]);
    }
    const int ng = K / 256 < 4 ? K / 256 : 4;
    float r = grp[0];
    for (int g = 1; g < ng; g++) r = __fadd_rn(r, grp[g]);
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
            v = ik_bfly_dot([&](int h, float &a, float &b) { a = qi[h], b = sj[h]; }, H, -tree[0] - 1);
        } else if (tree) {
            v = ik_tree_dot([&](int h, float &a, float &b) { a = qi[h], b = sj[h]; }, H, tree[0], tree[1], tree[2]);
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
    if (kv_heads <= 0 || heads % kv_heads || D % 16 || Sk + 1 > kMaxSoftmaxBlk)
        throw std::runtime_error("stbl_ik_attn: " + std::to_string(heads) + " heads over " + std::to_string(kv_heads) + " of " + std::to_string(D) +
                                 ", " + std::to_string(Sk) + " keys (torch's softmax order is written for up to " + std::to_string(kMaxSoftmaxBlk - 1) +
                                 ")");
    const float scaling = (float)pow((double)D, -0.5);  // head_dim ** -0.5 in Python, as fp32
    if (qk_arm >= 0) {
        if (ik_arm(qk_arm, "stbl_ik_attn") == 1)
            launch(ik_qk_mma, dim3((unsigned)((Sq + 15) / 16), (unsigned)((Sk + 7) / 8), (unsigned)heads), 32, 0, st, p, q, kc, Sq, Sk, heads, kv_heads,
                   D, kpos0, ring);
        else
            launch(ik_qk, (unsigned)GRID((size_t)heads * Sq * Sk, 256), 256, 0, st, p, q, kc, Sq, Sk, heads, kv_heads, D, kpos0, ring, qk_arm);
        if (Sk + 1 <= kMaxSoftmax)
            launch(ik_attn_softmax, (unsigned)GRID((size_t)heads * Sq, 4), 128, 0, st, p, bias, sink, Sq, Sk, heads, qpos0, kpos0, window, scaling);
        else
            launch(ik_attn_softmax_blk, (unsigned)((size_t)heads * Sq), 1024, 34 * sizeof(float), st, p, bias, sink, Sq, Sk, heads, qpos0, kpos0, window,
                   scaling);
    }
    int W = 1, tile = Sk, comb = 0;
    if (pv_arm == 3) {
        if (Sq != 1) throw std::runtime_error("stbl_ik_attn: pv arm 3 (the one-query order) with " + std::to_string(Sq) + " queries");
        ik_pv1_tree(Sk, &W, &tile, &comb);
    }
    if (pv_arm != 3) ik_arm(pv_arm, "stbl_ik_attn");
    if (pv_arm == 1)
        launch(ik_pv_mma, dim3((unsigned)((Sq + 15) / 16), (unsigned)((D + 7) / 8), (unsigned)heads), 32, 0, st, o, p, vc, Sq, Sk, heads, kv_heads, D,
               kpos0, ring);
    else
        launch(ik_pv, (unsigned)GRID((size_t)Sq * heads * D, 256), 256, 0, st, o, p, vc, Sq, Sk, heads, kv_heads, D, kpos0, ring, pv_arm, W, tile,
               comb);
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
    if (tree[0] < 0 && (tree[0] < -3 || H % 256))
        throw std::runtime_error("stbl_ik_bar_tree: the one-query logits order " + std::to_string(tree[0]) + " over " + std::to_string(H));
    for (int i = tree[0] < 0 ? 3 : 0; i < 6; i += 3)
        if (tree[i] < 1 || tree[i] > 32 || tree[i + 1] < 1 || tree[i + 2] < 0 || tree[i + 2] > 1 || (tree[i + 2] == 1 && (tree[i] & (tree[i] - 1))))
            throw std::runtime_error("stbl_ik_bar_tree: tree " + std::to_string(tree[i]) + " / " + std::to_string(tree[i + 1]) + " / " + std::to_string(tree[i + 2]));
    IkBarTree tr;
    for (int i = 0; i < 6; i++) tr.v[i] = tree[i];
    launch(ik_bar, T, 32, 2 * (size_t)nq * m * sizeof(float), st, out, S, Q, T, m, nq, H, (float)pow((double)H, -0.5), 0, 0, 1, tr);
}

}  // extern "C"
