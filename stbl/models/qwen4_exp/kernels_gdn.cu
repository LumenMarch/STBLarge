// Qwen3.8-Flash-Next: Gated DeltaNet (the linear_attention layers), on its recurrent path for every position, decode and prefill
// alike (both references prefill with a chunked algorithm whose fp32 sums differ; the recurrent path is the engine's bit-for-bit
// baseline, as GLM's KDA). The state stays in registers while one launch runs its positions in order, so n positions of one
// launch are n one-position launches bit for bit; a multi-position forward keeps its positions as records that the next launch
// folds into the committed state first (core/state_list.h kRecurrent: deferred commit). Two forms of the elementwise steps
// (models/qwen4_exp/kq_dense_dev.cuh): kVllm as the 4-bit checkpoint is served (vLLM mamba/ops/causal_conv1d.py's Triton update
// kernel, b12x sequence/gdn_decode/_cute_kernels.py's recurrence, its Triton gated norm _kernels.py:495-518), kHf as Transformers
// runs it (modeling_qwen4_exp.py causal_conv1d_update 212-228, l2norm 302-306, torch_recurrent_gated_delta_rule 461-525,
// Qwen4ExpTextGatedDeltaNet 640-715, Qwen4ExpTextRMSNormGated 182-197). The recurrence itself is b12x's CuTe kernel's order in
// both forms. A compile unit.
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_dense.h"

namespace {

// The value heads kVh are every kernel's template parameter (KQ_VH: 48 for Qwen3.8-Flash-Next, 32 for Qwen4-35B-A3B); value head h
// reads key head h / (kVh / kKh) (Transformers' repeat_interleave of q and k, modeling 355-358).
constexpr int kHd = 128, kKh = 16;  // head dim, key heads
constexpr int kVRec = kHd + 2;      // a value head's record: v [128], g, beta
// the convolution's channels (q 2048 | k 2048 | v kVh x 128, flat, not per key head: 10240 at 48 value heads, 8192 at 32) and a
// position's record (kQwRecPos: 8288 floats at 48, 6208 at 32)
__host__ __device__ constexpr int conv_ch(int vh) { return 2 * kKh * kHd + vh * kHd; }
__host__ __device__ constexpr int rec_pos(int vh) { return kKh * kHd + vh * kVRec; }
constexpr float kQScale = 0.0883883461356163f;       // fp32(128^-0.5) = fp32(1 / fp32(sqrt(128)))

// One output of the convolution from its window win (tap 0 the oldest position) and weights wc. kVllm: the Triton update kernel's
// taps (causal_conv1d.py:1059-1072): acc from 0 plus each BF16 product (bf16 * bf16 in Triton), oldest first, then acc / (1 +
// tl.exp(-acc)) (div.full), stored BF16. kHf: F.conv1d in BF16 (fp32 sums, BF16 output), then F.silu in BF16.
template <int M>
__device__ __forceinline__ float gdn_conv_out(const float *win, const float *wc) {
    float a = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) a = __fadd_rn(a, M == kVllm ? bf16r(__fmul_rn(win[t], wc[t])) : __fmul_rn(win[t], wc[t]));
    return M == kVllm ? bf16r(div_full(a, __fadd_rn(1.f, exp_fast(-a)))) : bf16r(silu_torch(bf16r(a)));
}

// Channel c (thread), positions in order; w [ch][4].
template <int M, int kVh>
__global__ void kq_gdn_conv(float *out, float *ring, const float *x, const uint16_t *w, int n, int pos0, int R, int write) {
    pdl_wait();
    constexpr int kConvCh = conv_ch(kVh);
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= kConvCh) return;
    float win[4], wc[4];
#pragma unroll
    for (int t = 0; t < 4; t++) wc[t] = bfw(w[(size_t)c * 4 + t]);
#pragma unroll
    for (int t = 0; t < 3; t++) {
        const int p = pos0 - 3 + t;
        win[t] = p < 0 ? 0.f : ring[(size_t)(p % R) * kConvCh + c];
    }
    for (int j = 0; j < n; j++) {
        const float xv = x[(size_t)j * kConvCh + c];
        win[3] = xv;
        out[(size_t)j * kConvCh + c] = gdn_conv_out<M>(win, wc);
#pragma unroll
        for (int t = 0; t < 3; t++) win[t] = win[t + 1];
        if (write && j >= n - R) ring[(size_t)((pos0 + j) % R) * kConvCh + c] = xv;
    }
}

// Block (key head kh, position j), 64 threads: warp 0 the query head, warp 1 the key head, each lane summing the squares of
// columns lane + 32 e in order, then the butterfly (b12x's warp 0 in _cute_kernels.py:580-605); 1 / norm = rsqrt(sum + 1e-6).
// kVllm: q (q * inv) * fp32(128^-0.5), k * inv (fp32, no rounding); kHf: the same expressions (l2norm, then the query times
// 1 / fp32(sqrt(128)), the same fp32 constant). Then the 3 value heads of kh: v, g = -exp(A_log) softplus(a + dt_bias) (softplus
// the identity past 20; libdevice expf / log1pf in both: _cute_kernels.py:614-626, modeling 669), beta: kVllm bf16(rcp.approx(1
// + expf(-b))) (_cute_kernels.py:627-631), kHf bf16(sigmoid(b)) (modeling 668).
// The block's work (key head kh, position j, thread t of 64); row(c): channel c of the position's convolution output.
template <int M, bool F, int kVh, typename Row>
__device__ __forceinline__ void gdn_prep_head(float *rec, float *qn, const Row &row, const float *a, const float *b, const uint16_t *A_log,
                                              const uint16_t *dt_bias, int kh, int j, int t) {
    constexpr int kRecPos = rec_pos(kVh), kR = kVh / kKh;  // kR value heads a key head
    static_assert(kR * kKh == kVh && kR <= 64, "value heads a multiple of the key heads");
    const int lane = t & 31, wi = t >> 5;
    const int src = wi * kKh * kHd + kh * kHd;  // warp 0: q, warp 1: k
    float v[4], ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        v[e] = row(src + lane + 32 * e);
        ss = F ? __fmaf_rn(v[e], v[e], ss) : __fadd_rn(ss, __fmul_rn(v[e], v[e]));
    }
    const float inv = rsqrtf(__fadd_rn(bfly_sum(ss), 1e-6f));
    float *r = rec + (size_t)j * kRecPos;
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int col = lane + 32 * e;
        if (wi == 0) qn[((size_t)j * kKh + kh) * kHd + col] = __fmul_rn(__fmul_rn(v[e], inv), kQScale);
        else r[kh * kHd + col] = __fmul_rn(v[e], inv);
    }
    for (int i = t; i < kR * kHd; i += 64) {
        const int h = kh * kR + i / kHd;
        r[kKh * kHd + h * kVRec + i % kHd] = row(2 * kKh * kHd + h * kHd + i % kHd);
    }
    if (t < kR) {
        const int h = kh * kR + t;
        const float x = __fadd_rn(a[(size_t)j * kVh + h], bfw(dt_bias[h]));
        const float sp = x <= 20.f ? log1pf(expf(x)) : x;
        const float bv = b[(size_t)j * kVh + h];
        float *vr = r + kKh * kHd + h * kVRec;
        vr[kHd] = __fmul_rn(-expf(bfw(A_log[h])), sp);
        vr[kHd + 1] = bf16r(M == kVllm ? rcp_approx(__fadd_rn(1.f, expf(-bv))) : sig_torch(bv));
    }
}

template <int M, bool F, int kVh>
__global__ void __launch_bounds__(64) kq_gdn_prep(float *rec, float *qn, const float *qkv, const float *a, const float *b,
                                                  const uint16_t *A_log, const uint16_t *dt_bias) {
    pdl_wait();
    const float *row = qkv + (size_t)blockIdx.y * conv_ch(kVh);
    gdn_prep_head<M, F, kVh>(rec, qn, [row](int c) { return row[c]; }, a, b, A_log, dt_bias, blockIdx.x, blockIdx.y, threadIdx.x);
}

// kq_gdn_conv and kq_gdn_prep in one launch (STBL_QW_FUSE): block (key head kh, position j), 64 threads. The convolution of the
// (2 + kR) 128 channels the block's prep reads (q and k of kh, v of its kR value heads), each output from its window (the ring before pos0,
// x within the launch) as kq_gdn_conv computes it, into out, shared memory and (write) the ring row of pos0 + j; then the prep
// on them. n <= R - 3: no position's ring row is one another position's window reads.
// A leaf (core/leaf.h; lc its column, lp its position, -1: none): column lc's window is its path's, positions lp - 3 .. lp - 1
// (the drafts' columns or the ring) and its own input; its input goes into ring row (pos0 + lc) % R as every column's does, a row
// no window reads (R = 3 + kMaxPos, the leaf the last column), from which a kept leaf's row is copied into place.
template <int M, bool F, int kVh>
__global__ void __launch_bounds__(64) kq_gdn_conv_prep(float *out, float *ring, const float *x, const uint16_t *w, int n, int pos0, int R,
                                                       int write, float *rec, float *qn, const float *a, const float *b,
                                                       const uint16_t *A_log, const uint16_t *dt_bias, int lc, int lp) {
    pdl_wait();
    constexpr int kConvCh = conv_ch(kVh);
    __shared__ float cv[(2 + kVh / kKh) * kHd];  // q of kh, k of kh, v of value heads kR kh .. kR kh + kR - 1
    const int kh = blockIdx.x, j = blockIdx.y, t = threadIdx.x, pj = j == lc ? lp : pos0 + j;
    const auto ch = [kh](int i) {
        return i < kHd ? kh * kHd + i : i < 2 * kHd ? kKh * kHd + kh * kHd + i - kHd : 2 * kKh * kHd + kh * (kVh / kKh) * kHd + i - 2 * kHd;
    };
    for (int i = t; i < (2 + kVh / kKh) * kHd; i += 64) {
        const int c = ch(i);
        float win[4], wc[4];
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int p = pj - 3 + u;
            wc[u] = bfw(w[(size_t)c * 4 + u]);
            win[u] = p < 0 ? 0.f : p < pos0 ? ring[(size_t)(p % R) * kConvCh + c] : x[(size_t)(u == 3 ? j : p - pos0) * kConvCh + c];
        }
        cv[i] = out[(size_t)j * kConvCh + c] = gdn_conv_out<M>(win, wc);
        if (write && j >= n - R) ring[(size_t)((pos0 + j) % R) * kConvCh + c] = x[(size_t)j * kConvCh + c];
    }
    __syncthreads();
    const float *sv = cv;
    const auto row = [kh, sv](int c) {
        return sv[c < kKh * kHd ? c - kh * kHd : c < 2 * kKh * kHd ? kHd + c - kKh * kHd - kh * kHd : 2 * kHd + c - 2 * kKh * kHd - kh * (kVh / kKh) * kHd];
    };
    gdn_prep_head<M, F, kVh>(rec, qn, row, a, b, A_log, dt_bias, kh, j, t);
}

// Block (value head h, 32 value rows), 256 threads: value row vt * 32 + t / 8, key lane t % 8 holding the state's columns
// k = lane + 8 e, e = 0 .. 15 (b12x _cute_kernels.py:527-541, 1024-1027; the state is [kVh][v 128][k 128]). Per position
// (_cute_kernels.py:648-675): s *= exp(g); m = sum over e of s k (in e order), butterflied over the 8 key lanes (1, 2, 4);
// delta = (v - m) beta; s += delta k; o = sum of s q the same way, BF16. F: the multiply-adds fused (the caller's fma).
// A leaf (core/leaf.h; lc its column, the last; lpar the column it follows, -1: none): after column lpar's step a copy of the
// state takes column lc's record (its output into column lc) and is dropped; the columns after lpar go on from the state itself.
// A kept leaf's record is copied into the place of column lpar + 1, which the next launch folds.
template <bool F, int kVh>
__global__ void __launch_bounds__(256) kq_gdn_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn,
                                                  float *o, int n, int commit, int write, int lc, int lpar) {
    pdl_wait();
    constexpr int kRecPos = rec_pos(kVh);
    __shared__ float kk[kHd], qq[kHd], vv[32], gb[2];
    const int h = blockIdx.x, kh = h / (kVh / kKh), t = threadIdx.x, vr = blockIdx.y * 32 + (t >> 3), kl = t & 7;
    float *Sh = S + ((size_t)h * kHd + vr) * kHd;
    float s[16];
#pragma unroll
    for (int e = 0; e < 16; e++) s[e] = Sh[kl + 8 * e];
    auto step = [&](float (&s)[16], const float *r, const float *q, int j) {  // r: this position's record; q null: no output
        if (t < kHd) kk[t] = r[kh * kHd + t];
        else if (q) qq[t - kHd] = q[kh * kHd + t - kHd];
        const float *hr = r + kKh * kHd + h * kVRec;
        if (t < 32) vv[t] = hr[blockIdx.y * 32 + t];
        else if (t < 34) gb[t - 32] = t == 32 ? expf(hr[kHd]) : hr[kHd + 1];
        __syncthreads();
        const float decay = gb[0], beta = gb[1];
        float m = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) {
            s[e] = __fmul_rn(s[e], decay);
            m = F ? __fmaf_rn(s[e], kk[kl + 8 * e], m) : __fadd_rn(m, __fmul_rn(s[e], kk[kl + 8 * e]));
        }
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) m = __fadd_rn(m, __shfl_xor_sync(0xffffffffu, m, d));
        const float delta = __fmul_rn(__fsub_rn(vv[t >> 3], m), beta);
        float a = 0.f;
#pragma unroll
        for (int e = 0; e < 16; e++) {
            s[e] = F ? __fmaf_rn(delta, kk[kl + 8 * e], s[e]) : __fadd_rn(s[e], __fmul_rn(delta, kk[kl + 8 * e]));
            if (q) a = F ? __fmaf_rn(s[e], qq[kl + 8 * e], a) : __fadd_rn(a, __fmul_rn(s[e], qq[kl + 8 * e]));
        }
        if (q) {
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, d));
            if (kl == 0) o[((size_t)j * kVh + h) * kHd + vr] = bf16r(a);
        }
        __syncthreads();
    };
    for (int j = 0; j < fold; j++) step(s, rec_old + (size_t)j * kRecPos, nullptr, j);
    if (write && fold > 0 && !commit)
#pragma unroll
        for (int e = 0; e < 16; e++) Sh[kl + 8 * e] = s[e];
    for (int j = 0; j < n; j++) {
        if (j == lc) continue;
        step(s, rec_new + (size_t)j * kRecPos, qn + (size_t)j * kKh * kHd, j);
        if (j == lpar) {
            float sl[16];
#pragma unroll
            for (int e = 0; e < 16; e++) sl[e] = s[e];
            step(sl, rec_new + (size_t)lc * kRecPos, qn + (size_t)lc * kKh * kHd, lc);
        }
    }
    if (write && commit && (fold > 0 || n > 0))
#pragma unroll
        for (int e = 0; e < 16; e++) Sh[kl + 8 * e] = s[e];
}

// The gated RMSNorm per value head: block (head, position), 128 threads. o fp32 -> x rsqrt(sum / 128 + 1e-6) -> BF16 -> times w
// -> BF16 -> times sigmoid(z) (fp32) -> BF16 (kVllm: b12x's Triton _gated_rmsnorm_kernel, _kernels.py:500-518, tl.sigmoid;
// kHf: Qwen4ExpTextRMSNormGated with the sigmoid gate, torch.sigmoid). / 128 is exact in both.
template <int M, int kVh>
__global__ void __launch_bounds__(128) kq_gdn_out(float *out, const float *o, const float *z, const uint16_t *w) {
    pdl_wait();
    __shared__ float sh[4];
    const int h = blockIdx.x, j = blockIdx.y, i = threadIdx.x;
    const size_t at = ((size_t)j * kVh + h) * kHd + i;
    const float x = o[at];
    const float ss = block_sum<4>(__fmul_rn(x, x), sh);
    const float nx = bf16r(__fmul_rn(x, rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / kHd), 1e-6f))));
    const float wx = bf16r(__fmul_rn(nx, bfw(w[i])));
    out[at] = bf16r(__fmul_rn(wx, M == kVllm ? sig_triton(z[at]) : sig_torch(z[at])));
}

}  // namespace

extern "C" {

int stbl_qw_gdn_rec_row(int vh) {
    int r = 0;
    KQ_VH(vh, r = rec_pos(V));
    return r;
}

void stbl_qw_gdn_conv(float *out, float *ring, const float *x, const uint16_t *w, int n, int pos0, int R, int write, int vh, int mode,
                      cudaStream_t st) {
    if (n <= 0) return;
    if (mode == kHf) KQ_VH(vh, launch(kq_gdn_conv<kHf, V>, GRID(conv_ch(V), 256), 256, 0, st, out, ring, x, w, n, pos0, R, write));
    else KQ_VH(vh, launch(kq_gdn_conv<kVllm, V>, GRID(conv_ch(V), 256), 256, 0, st, out, ring, x, w, n, pos0, R, write));
}

void stbl_qw_gdn_prep(float *rec, float *qn, const float *qkv, const float *a, const float *b, const uint16_t *A_log,
                      const uint16_t *dt_bias, int n, int vh, int mode, int fma, cudaStream_t st) {
    if (n <= 0) return;
    const dim3 g(kKh, n);
    if (mode == kHf) KQ_VH(vh, launch(kq_gdn_prep<kHf, false, V>, g, 64, 0, st, rec, qn, qkv, a, b, A_log, dt_bias));
    else if (fma) KQ_VH(vh, launch(kq_gdn_prep<kVllm, true, V>, g, 64, 0, st, rec, qn, qkv, a, b, A_log, dt_bias));
    else KQ_VH(vh, launch(kq_gdn_prep<kVllm, false, V>, g, 64, 0, st, rec, qn, qkv, a, b, A_log, dt_bias));
}

void stbl_qw_gdn_conv_prep(float *out, float *ring, const float *x, const uint16_t *w, int pos0, int R, int write, float *rec, float *qn,
                           const float *a, const float *b, const uint16_t *A_log, const uint16_t *dt_bias, int n, int vh, int mode, int fma,
                           cudaStream_t st, int lc, int lp) {
    if (n <= 0) return;
    if (n > R - 3) throw std::runtime_error("stbl_qw_gdn_conv_prep: " + std::to_string(n) + " positions on a ring of " + std::to_string(R));
    if (lc >= 0 && (lc != n - 1 || lp <= pos0 || lp >= pos0 + lc))
        throw std::runtime_error("stbl_qw_gdn_conv_prep: a leaf is the last column, at a position of the drafts' after the first");
    const dim3 g(kKh, n);
    if (mode == kHf) KQ_VH(vh, launch(kq_gdn_conv_prep<kHf, false, V>, g, 64, 0, st, out, ring, x, w, n, pos0, R, write, rec, qn, a, b, A_log, dt_bias, lc, lp));
    else if (fma) KQ_VH(vh, launch(kq_gdn_conv_prep<kVllm, true, V>, g, 64, 0, st, out, ring, x, w, n, pos0, R, write, rec, qn, a, b, A_log, dt_bias, lc, lp));
    else KQ_VH(vh, launch(kq_gdn_conv_prep<kVllm, false, V>, g, 64, 0, st, out, ring, x, w, n, pos0, R, write, rec, qn, a, b, A_log, dt_bias, lc, lp));
}

void stbl_qw_gdn_rec(float *S, const float *rec_old, int fold, const float *rec_new, const float *qn, float *o, int n, int commit,
                     int write, int vh, int fma, cudaStream_t st, int lc, int lpar) {
    if (fold <= 0 && n <= 0) return;
    if (lc >= 0 && (lc != n - 1 || lpar < 0 || lpar >= lc - 1 || commit))
        throw std::runtime_error("stbl_qw_gdn_rec: a leaf is the last column, after a column of the drafts' but the last, in a forward");
    const dim3 g(vh, kHd / 32);
    if (fma) KQ_VH(vh, launch(kq_gdn_rec<true, V>, g, 256, 0, st, S, rec_old, fold, rec_new, qn, o, n, commit, write, lc, lpar));
    else KQ_VH(vh, launch(kq_gdn_rec<false, V>, g, 256, 0, st, S, rec_old, fold, rec_new, qn, o, n, commit, write, lc, lpar));
}

void stbl_qw_gdn_out(float *out, const float *o, const float *z, const uint16_t *w, int n, int vh, int mode, cudaStream_t st) {
    if (n <= 0) return;
    if (mode == kHf) KQ_VH(vh, launch(kq_gdn_out<kHf, V>, dim3(V, n), kHd, 0, st, out, o, z, w));
    else KQ_VH(vh, launch(kq_gdn_out<kVllm, V>, dim3(V, n), kHd, 0, st, out, o, z, w));
}

}  // extern "C"
