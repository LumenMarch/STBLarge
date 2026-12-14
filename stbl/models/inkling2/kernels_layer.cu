// Inkling 2: a layer's steps in the official forward's order (modeling_inkling2.py Inkling2{Sliding,Full}DecoderLayer.forward, the
// block attention residual of Inkling2Model.forward), on the kernels of kernels_dense / attn / moe / mma.cu and the shared BF16
// GEMV. Each position is computed as a one-position forward computes it: its own key range (the cache a decode step sees: the
// whole past in a full-attention layer, the last `window` positions in a sliding one), its own rows in every reduction whose
// order follows torch's for the rows reduced at once (stbl_ik_rms, stbl_ik_l2clip), its own softmax row; so a forward of n
// positions gives the values of n one-position forwards. Also the routed experts' row quantization and products in the cache
// slot's layout. A compile unit; the entry points are declared in models/inkling2/kernels.h.
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2: ") + what + " failed (" + std::to_string((int)e) + ")");
}

__global__ void ik_add(float *out, const float *a, const float *b, size_t n, int round) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = round ? bf16r(__fadd_rn(a[i], b[i])) : __fadd_rn(a[i], b[i]);
}

void add(float *out, const float *a, const float *b, size_t n, int round, cudaStream_t st) {
    if (n) launch(ik_add, (unsigned)GRID(n, 256), 256, 0, st, out, a, b, n, round);
}

constexpr int kLensMax = 16;  // block states a lens reads, the stream included
struct IkLensIn {
    const float *p[kLensMax];
};

// The sum of v over the block's 256 threads (every thread gets it).
__device__ float ik_lens_sum(float *red, float v) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// The look-ahead lens (one block of 256 threads, the positions in turn): the block attention residual of the m states
// in[i] + j dim (each normalized without weight, their logits q . s dim^-0.5, softmax), then the norm with weight gamma.
// A guess of a router input: fp32 in any order, not the official's.
__global__ void ik_lens(float *out, IkLensIn in, int m, const float *q, const float *gamma, int n, int dim, float eps) {
    pdl_wait();
    __shared__ float red[256], inv[kLensMax], w[kLensMax];
    const int t = threadIdx.x;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < m; i++) {
            const float *x = in.p[i] + (size_t)j * dim;
            float ss = 0.f, qd = 0.f;
            for (int d = t; d < dim; d += 256) ss += x[d] * x[d], qd += q[d] * x[d];
            ss = ik_lens_sum(red, ss);
            qd = ik_lens_sum(red, qd);
            if (t == 0) inv[i] = rsqrtf(ss / dim + eps), w[i] = qd * rsqrtf(ss / dim + eps) * rsqrtf((float)dim);
        }
        if (t == 0) {
            float mx = w[0], z = 0.f;
            for (int i = 1; i < m; i++) mx = fmaxf(mx, w[i]);
            for (int i = 0; i < m; i++) z += w[i] = expf(w[i] - mx);
            for (int i = 0; i < m; i++) w[i] = w[i] / z * inv[i];
        }
        __syncthreads();
        float *o = out + (size_t)j * dim, ss = 0.f;
        for (int d = t; d < dim; d += 256) {
            float y = 0.f;
            for (int i = 0; i < m; i++) y += w[i] * in.p[i][(size_t)j * dim + d];
            o[d] = y, ss += y * y;
        }
        const float r = rsqrtf(ik_lens_sum(red, ss) / dim + eps);
        for (int d = t; d < dim; d += 256) o[d] *= r * gamma[d];
        __syncthreads();
    }
}

constexpr int kLens2Threads = 512;

// The lens with the known parts (stbl_ik_lens2): block j = position pos + j. The stream s (and, at a block's first layer, the new
// state b) into shared memory from res and the two convolutions' terms on the positions before pos; each state normalized without
// weight and its logit by a warp; softmax; the weighted sum; the norm with weight gamma.
__global__ void ik_lens2(float *out, IkLensIn in, int nb, const float *res, const float *ring_mlp, const float *taps_mlp,
                         const float *ring_attn, const float *taps_attn, int rows, int K, float inv, int first, const unsigned *dpos,
                         int hpos, const float *q, const float *gamma, int dim, float eps) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    __shared__ float red[kLens2Threads / 32], sinv[kLensMax + 1], sw[kLensMax + 1];
    float *s = ik_sm, *b = ik_sm + dim;
    const int t = threadIdx.x, j = blockIdx.x, lane = t & 31, wp = t >> 5;
    const int pos = dpos ? (int)*dpos : hpos;
    const long p0 = (long)pos + j;
    for (int d = t; d < dim; d += kLens2Threads) {
        float hm = 0.f, ha = 0.f;
        if (ring_mlp)
            for (int k = 0; k < K - 1; k++) {
                const long p = p0 + k - (K - 1);
                if (p < 0 || p >= pos) continue;  // before position 0, or a row this forward has not written yet
                const size_t r = (size_t)(p % rows) * dim + d;
                hm += taps_mlp[(size_t)d * K + k] * ring_mlp[r];
                ha += taps_attn[(size_t)d * K + k] * ring_attn[r];
            }
        const float x = res[(size_t)j * dim + d];
        if (first) b[d] = x + hm * inv, s[d] = ha * inv;
        else s[d] = x + (hm + ha) * inv;
    }
    __syncthreads();
    const int m = nb + (first ? 2 : 1);
    for (int i = wp; i < m; i += kLens2Threads / 32) {
        const float *x = i < nb ? in.p[i] + (size_t)j * dim : i == m - 1 ? s : b;
        float ss = 0.f, qd = 0.f;
        for (int d = lane; d < dim; d += 32) ss += x[d] * x[d], qd += q[d] * x[d];
        ss = warp_sum(ss), qd = warp_sum(qd);
        if (lane == 0) sinv[i] = rsqrtf(ss / dim + eps), sw[i] = qd * rsqrtf(ss / dim + eps) * rsqrtf((float)dim);
    }
    __syncthreads();
    if (t == 0) {
        float mx = sw[0], z = 0.f;
        for (int i = 1; i < m; i++) mx = fmaxf(mx, sw[i]);
        for (int i = 0; i < m; i++) z += sw[i] = expf(sw[i] - mx);
        for (int i = 0; i < m; i++) sw[i] = sw[i] / z * sinv[i];
    }
    __syncthreads();
    float *o = out + (size_t)j * dim, ss = 0.f;
    for (int d = t; d < dim; d += kLens2Threads) {
        float y = 0.f;
        for (int i = 0; i < m; i++) y += sw[i] * (i < nb ? in.p[i][(size_t)j * dim + d] : i == m - 1 ? s[d] : b[d]);
        o[d] = y, ss += y * y;
    }
    ss = warp_sum(ss);
    if (lane == 0) red[wp] = ss;
    __syncthreads();
    if (t < 32) {
        float v = t < kLens2Threads / 32 ? red[t] : 0.f;
        v = warp_sum(v);
        if (t == 0) red[0] = v;
    }
    __syncthreads();
    const float r = rsqrtf(red[0] / dim + eps);
    for (int d = t; d < dim; d += kLens2Threads) o[d] *= r * gamma[d];
}

void copy(void *dst, const void *src, size_t bytes, cudaStream_t st) {
    if (bytes && dst != src) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st), "a copy");
}

// STBL_IK_FUSE: up to kMcMax independent copies (a null source: zeros) in one launch, 4-byte words as they are.
constexpr int kMcMax = 16;
struct McJob {
    uint32_t *dst[kMcMax];
    const uint32_t *src[kMcMax];
    int n[kMcMax];
};
__global__ void ik_mcopy(McJob j) {
    pdl_wait();
    const int s = blockIdx.y, n = j.n[s];
    uint32_t *d = j.dst[s];
    const uint32_t *a = j.src[s];
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) d[i] = a ? a[i] : 0u;
}

// A step's copies of n floats (src null: zeros): with STBL_IK_FUSE gathered and launched at flush (the caller adds only copies that
// touch none of each other's bytes), else each queued as it is added, as before.
struct Copies {
    const IkDims *d;
    cudaStream_t st;
    McJob j{};
    int cnt = 0, most = 0;
    void add(float *dst, const float *src, size_t n) {
        if (!n || dst == src) return;
        if (!d->fuse) {
            if (src) copy(dst, src, n * 4, st);
            else ck(cudaMemsetAsync(dst, 0, n * 4, st), "a memset");
            return;
        }
        if (cnt == kMcMax) flush();
        j.dst[cnt] = (uint32_t *)dst, j.src[cnt] = (const uint32_t *)src, j.n[cnt] = (int)n, cnt++;
        most = (int)n > most ? (int)n : most;
    }
    void flush() {
        if (!cnt) return;
        launch(ik_mcopy, dim3(GRID(most, 256) < 32 ? GRID(most, 256) : 32, cnt), 256, 0, st, j);
        j = McJob{}, cnt = 0, most = 0;
    }
};

// One forward's scratch, carved from the caller's floats.
struct Scr {
    float *stage, *snorm, *bout, *xin, *qraw, *q, *rraw, *rs, *ks, *vs, *kc, *vc, *wd, *bias, *p, *sink, *o, *g, *u, *a, *a2, *cst;
};

size_t carve(Scr *s, float *base, const IkDims *d, int heads, int kvh, int hd, int dr, int sk_cap) {
    const size_t N = d->maxpos, D = d->dim, KV = (size_t)kvh * hd, QH = (size_t)heads * hd, C = D > KV ? D : KV;
    const size_t sz[] = {d->mmax * D, d->mmax * D, 4 * D, 3 * N * D, N * QH, N * QH, N * heads * dr, N * heads * dr, N * KV, N * KV,
                         N * KV, N * KV, N * kvh * d->K, (size_t)heads * sk_cap, (size_t)heads * sk_cap, N * heads, N * QH, N * QH, N * QH,
                         N * D, N * D, (size_t)d->K * C};
    float **at[] = {&s->stage, &s->snorm, &s->bout, &s->xin, &s->qraw, &s->q, &s->rraw, &s->rs, &s->ks, &s->vs, &s->kc, &s->vc, &s->wd,
                    &s->bias, &s->p, &s->sink, &s->o, &s->g, &s->u, &s->a, &s->a2, &s->cst};
    size_t off = 0;
    for (size_t i = 0; i < sizeof sz / sizeof sz[0]; i++) {
        if (base) *at[i] = base + off;
        off += (sz[i] + 63) / 64 * 64;
    }
    return off;
}

// y [n][rows] = x [n][k] W^T, BF16 weights, each column as a one-column call, rounded to BF16: the order (16, k, 1) when w16
// (stbl_ik_proj16), else the shared GEMV's (32, k, 1) (stbl_gemv_bf16_n).
// f11: W is a resident F11 block (STBL_F11_RES), stbl_gemv_f11 8 columns a launch: each output the shared GEMV's on the BF16 matrix.
void gemv(float *y, const void *w, const float *x, int rows, int k, int n, cudaStream_t st, int w16 = 0, int f11 = 0) {
    if (f11) {
        if (w16) throw std::runtime_error("inkling2: an F11 block for the (16, k, 1) order");
        for (int c0 = 0; c0 < n; c0 += 8)
            if (!stbl_gemv_f11(y + (size_t)c0 * rows, w, rows, k, x + (size_t)c0 * k, (size_t)k, 1, n - c0 < 8 ? n - c0 : 8, st))
                throw std::runtime_error("inkling2: STBL_F11_RES: " + std::to_string(rows) + " x " + std::to_string(k) + " not taken by stbl_gemv_f11");
        return;
    }
    if (w16) stbl_ik_proj16(y, w, x, rows, k, n, 1, st);
    else stbl_gemv_bf16_n(y, w, x, (size_t)k, rows, k, 1, 0, n, st);
}

// The block attention residual of one position: states[0 .. m) (each [dim], fp32 or BF16 values) normalized without weight
// (fp32), then nq queries Q [nq][dim] -> out [nq][dim] (fp32).
void bar1(const IkDims *d, Scr &s, const float *const *states, int m, const float *Q, int nq, float *out, cudaStream_t st) {
    const size_t D = d->dim;
    if (m > d->mmax) throw std::runtime_error("inkling2: " + std::to_string(m) + " block states, over " + std::to_string(d->mmax));
    Copies cp{d, st};
    for (int i = 0; i < m; i++) cp.add(s.stage + i * D, states[i], D);
    cp.flush();
    stbl_ik_rms(s.snorm, s.stage, nullptr, m, d->dim, d->eps, 0, 0, 0, st);
    if (d->bar_pos) stbl_ik_bar_pos_v(out, s.snorm, Q, 1, m, nq, d->dim, d->bar_pos, st);
    else stbl_ik_bar(out, s.snorm, Q, 1, m, nq, d->dim, d->bar_qk, d->bar_pv, st);
}

// A causal convolution of positions pos .. pos + n - 1 over C channels, x [n][C]: the K - 1 inputs before pos from the ring
// (rows before position 0 are zero) into a linear state, the kernel, then x into the ring (write 0: not; a stall-time guess's).
// Static taps (wd null) [C][K]; dynamic: wd [n][heads K] and static_w [K][C].
void conv(const IkDims *d, Scr &s, float *ring, int rows, int C, const float *x, float *out, int n, int pos, const float *taps,
          const float *wd, const float *sw, int heads, cudaStream_t st, int write = 1) {
    const int K = d->K;
    Copies cp{d, st};
    for (int i = 0; i < K - 1; i++) {
        const long p = (long)pos - (K - 1) + i;
        cp.add(s.cst + (size_t)i * C, p < 0 ? nullptr : ring + (size_t)(p % rows) * C, (size_t)C);
    }
    // STBL_IK_FUSE: x into the ring with the rows before it (rows pos .. pos + n - 1 and pos - K + 1 .. pos - 1 are distinct ring
    // rows: rows >= K - 1 + n), the kernel reading only cst and x
    if (d->fuse)
        for (int j = 0; j < n && write; j++) cp.add(ring + (size_t)((pos + j) % rows) * C, x + (size_t)j * C, (size_t)C);
    cp.flush();
    if (wd) stbl_ik_dconv(out, s.cst, x, wd, sw, n, C, heads, K, d->dconv_pair, st);
    else stbl_ik_sconv(out, s.cst, x, taps, n, C, K, d->sconv_fma, st);
    if (!d->fuse)
        for (int j = 0; j < n && write; j++) copy(ring + (size_t)((pos + j) % rows) * C, x + (size_t)j * C, (size_t)C * 4, st);
}

}  // namespace

extern "C" {

int stbl_ik_arms_parse(const char *s, int *arms) {
    static const char *const names[] = {"qk", "pv", "bar_qk", "bar_pv", "sconv_fma", "dconv_pair", "relbias", "l2_fma", "l2_recip", "exp",
                                        "proj", "bar_pos"};
    while (s && *s) {
        const char *eq = strchr(s, '='), *end = strchr(s, ',');
        if (!end) end = s + strlen(s);
        if (!eq || eq > end) return -1;
        int k = -1;
        for (int i = 0; i < 12; i++)
            if ((size_t)(eq - s) == strlen(names[i]) && !strncmp(s, names[i], eq - s)) k = i;
        if (k < 0 || end - eq != 2 || eq[1] < '0' || eq[1] > (k <= 1 || k == 9 ? '3' : k == 10 ? '1' : '2')) return -1;
        arms[k] = eq[1] - '0';
        s = *end ? end + 1 : end;
    }
    return 0;
}

// The official block residual's two matmuls in the GPU library's order for one position: the logits over H (several queries:
// (16, 256, 0); one query: (32, H, 1), its order for a whole prompt), the output over the m states in runs of ceil(m / s), each
// run summed by fma from 0, the runs added in order.
void stbl_ik_bar_pos(float *out, const float *S, const float *Q, int T, int m, int nq, int H, cudaStream_t st) {
    stbl_ik_bar_pos_v(out, S, Q, T, m, nq, H, 1, st);
}

// variant 1: as stbl_ik_bar_pos; 2: one query's logits in the official order (s3j's tree, s3k's pairs: ik_bfly_dot_warp).
void stbl_ik_bar_pos_v(float *out, const float *S, const float *Q, int T, int m, int nq, int H, int variant, cudaStream_t st) {
    if (variant < 1 || variant > 2) throw std::runtime_error("stbl_ik_bar_pos_v: variant " + std::to_string(variant));
    const int s = nq > 1 ? 4 : 2;
    const int one = nq > 1 ? 0 : variant == 2 ? -1 : 32;
    const int tree[6] = {nq > 1 ? 16 : one, nq > 1 ? 256 : H, nq > 1 ? 0 : 1, 1, (m + s - 1) / s, 0};
    stbl_ik_bar_tree(out, S, Q, T, m, nq, H, tree, st);
}

size_t stbl_ik_scratch_floats(const IkDims *d, int heads, int kvh, int hd, int dr, int sk_cap) {
    Scr s;
    return carve(&s, nullptr, d, heads, kvh, hd, dr, sk_cap);
}

void stbl_ik_front(const IkLayerW *w, const IkDims *d, const IkLayerS *ls, float *scr, int sk_cap, const float *h, float *blk, int nb,
                   float *res, float *xn, int n, int pos, cudaStream_t st) {
    if (n <= 0) return;
    if (n > d->maxpos) throw std::runtime_error("inkling2: " + std::to_string(n) + " positions in a forward");
    Scr s;
    carve(&s, scr, d, w->heads, w->kvh, w->hd, w->dr, sk_cap);
    const int D = d->dim, H = w->heads, KVH = w->kvh, HD = w->hd, KV = KVH * HD, QH = H * HD;
    const size_t BS = (size_t)d->maxpos * D;  // a block state's stride
    if (w->first) {
        Copies cp{d, st};
        for (int j = 0; j < n; j++) cp.add(blk + nb * BS + (size_t)j * D, h + (size_t)j * D, (size_t)D);
        cp.flush();
    }
    const int nbs = nb + (w->first ? 1 : 0);  // the block states this layer's residuals read
    const float *states[64];
    if (nbs + 1 > 64) throw std::runtime_error("inkling2: too many block states");
    // the attention's inputs: q, k, v normed (BF16 values) into xin [3][n][dim]
    float *xq = s.xin, *xk = s.xin + (size_t)d->maxpos * D, *xv = s.xin + 2 * (size_t)d->maxpos * D;
    for (int j = 0; j < n; j++) {
        const float *hj = h + (size_t)j * D;
        const float *ins[3] = {hj, hj, hj};
        if (w->nq) {
            int m = 0;
            for (int b = 0; b < nbs; b++) states[m++] = blk + b * BS + (size_t)j * D;
            if (!w->first) states[m++] = hj;
            bar1(d, s, states, m, w->attn_q, w->nq, s.bout, st);
            for (int i = 0; i < 3; i++) ins[i] = s.bout + (size_t)(i < w->nq ? i : w->nq - 1) * D;
        }
        float *dst[3] = {xq + (size_t)j * D, xk + (size_t)j * D, xv + (size_t)j * D};
        for (int i = 0; i < 3; i++) stbl_ik_rms(dst[i], ins[i], w->in_norm[i], 1, D, d->eps, 0, 0, 1, st);
    }
    // projections (each column as a one-column call)
    const int f = w->f11;
    gemv(s.qraw, w->wq, xq, QH, D, n, st, 0, f & kIkF11Q);
    gemv(s.rraw, w->wr, xq, H * w->dr, D, n, st, d->proj, f & kIkF11R);
    gemv(s.ks, w->wk, xk, KV, D, n, st, d->proj, f & kIkF11K);
    gemv(s.vs, w->wv, xv, KV, D, n, st, d->proj, f & kIkF11V);
    gemv(s.sink, w->ws, xq, H, D, n, st, 0, f & kIkF11S);
    for (int j = 0; j < n; j++) {  // the clips a position at a time (the rows a decode step reduces at once)
        float *qj = s.q + (size_t)j * QH, *rj = s.rs + (size_t)j * H * w->dr;
        stbl_ik_l2clip(qj, s.qraw + (size_t)j * QH, w->q_scale, H, H, HD, d->qk_thr, 0, d->l2_fma, d->l2_recip, 1, st);
        stbl_ik_l2clip(rj, s.rraw + (size_t)j * H * w->dr, w->r_scale, H, H, w->dr, d->rel_thr, 0, d->l2_fma, d->l2_recip, 1, st);
        if (w->full) {  // elementwise, in place
            stbl_ik_logscale(qj, qj, QH, QH, pos + j, d->log_alpha, d->log_floor, st);
            stbl_ik_logscale(rj, rj, H * w->dr, H * w->dr, pos + j, d->log_alpha, d->log_floor, st);
        }
    }
    // short convolutions of k and v (dynamic in full-attention layers), then their clip / norm
    if (w->full) {
        gemv(s.wd, w->k_wp, xk, KVH * d->K, D, n, st, 0, f & kIkF11KP);
        conv(d, s, ls->conv[0], ls->conv_rows, KV, s.ks, s.kc, n, pos, nullptr, s.wd, w->k_sw, KVH, st);
        gemv(s.wd, w->v_wp, xv, KVH * d->K, D, n, st, 0, f & kIkF11VP);
        conv(d, s, ls->conv[1], ls->conv_rows, KV, s.vs, s.vc, n, pos, nullptr, s.wd, w->v_sw, KVH, st);
    } else {
        conv(d, s, ls->conv[0], ls->conv_rows, KV, s.ks, s.kc, n, pos, w->k_conv, nullptr, nullptr, 0, st);
        conv(d, s, ls->conv[1], ls->conv_rows, KV, s.vs, s.vc, n, pos, w->v_conv, nullptr, nullptr, 0, st);
    }
    {
        Copies cp{d, st};  // STBL_IK_FUSE: the rows into the cache after the loop, one launch
        for (int j = 0; j < n; j++) {  // into ks / vs (the convolutions' inputs are in their rings now)
            float *kj = s.ks + (size_t)j * KV, *vj = s.vs + (size_t)j * KV;
            stbl_ik_l2clip(kj, s.kc + (size_t)j * KV, nullptr, KVH, KVH, HD, d->qk_thr, 0, d->l2_fma, d->l2_recip, 1, st);
            stbl_ik_rms(vj, s.vc + (size_t)j * KV, nullptr, KVH, HD, d->eps, 0, 0, 1, st);
            const size_t row = ls->kv_ring ? (size_t)((pos + j) % ls->kv_ring) : (size_t)(pos + j);
            cp.add(ls->kc + row * KV, kj, (size_t)KV);
            cp.add(ls->vc + row * KV, vj, (size_t)KV);
        }
        cp.flush();
    }
    // attention, a query at a time over the keys a decode step at its position sees
    for (int j = 0; j < n; j++) {
        const int qp = pos + j, kp0 = w->full ? 0 : (qp - (d->window - 1) > 0 ? qp - (d->window - 1) : 0), sk = qp - kp0 + 1;
        if (sk > sk_cap) throw std::runtime_error("inkling2: position " + std::to_string(qp) + " sees " + std::to_string(sk) + " keys, over " + std::to_string(sk_cap));
        stbl_ik_relbias(s.bias, s.rs + (size_t)j * H * w->dr, w->proj, 1, sk, H, w->dr, w->ext, qp, kp0, d->relbias, st);
        stbl_ik_attn(s.o + (size_t)j * QH, s.p, s.q + (size_t)j * QH, ls->kc, ls->vc, s.bias, s.sink + (size_t)j * H, 1, sk, H, KVH, HD, qp, kp0,
                     ls->kv_ring, w->full ? 0 : d->window, d->qk, d->pv, st);
    }
    // the output gate, o_proj, the post-attention convolution, the residual
    gemv(s.g, w->wg, xq, QH, D, n, st, 0, f & kIkF11G);
    stbl_ik_gate(s.u, s.o, s.g, (size_t)n * QH, st);
    gemv(s.a, w->wo, s.u, D, QH, n, st, 0, f & kIkF11O);
    conv(d, s, ls->conv[2], ls->conv_rows, D, s.a, s.a2, n, pos, w->attn_sconv, nullptr, nullptr, 0, st);
    if (w->first) copy(res, s.a2, (size_t)n * D * 4, st);  // the residual restarts at a block's first layer
    else add(res, h, s.a2, (size_t)n * D, 0, st);
    // the MLP's input: the block attention residual of the block states and res, its norm (rounded to BF16)
    for (int j = 0; j < n; j++) {
        int m = 0;
        for (int b = 0; b < nbs; b++) states[m++] = blk + b * BS + (size_t)j * D;
        states[m++] = res + (size_t)j * D;
        bar1(d, s, states, m, w->mlp_q, 1, s.bout, st);
        stbl_ik_rms(xn + (size_t)j * D, s.bout, w->mlp_norm, 1, D, d->eps, 0, 0, 1, st);
    }
}

void stbl_ik_back(const IkLayerW *w, const IkDims *d, const IkLayerS *ls, float *scr, const float *sub, const float *res, float *h_out, int n,
                  int pos, cudaStream_t st) {
    if (n <= 0) return;
    Scr s;
    carve(&s, scr, d, w->heads, w->kvh, w->hd, w->dr, 0);
    conv(d, s, ls->conv[3], ls->conv_rows, d->dim, sub, s.a2, n, pos, w->mlp_sconv, nullptr, nullptr, 0, st);
    add(h_out, res, s.a2, (size_t)n * d->dim, 1, st);
}

void stbl_ik_back_guess(const IkLayerW *w, const IkDims *d, const IkLayerS *ls, float *scr, const float *sub, const float *res, float *h_out,
                        int n, int pos, cudaStream_t st) {
    if (n <= 0) return;
    Scr s;
    carve(&s, scr, d, w->heads, w->kvh, w->hd, w->dr, 0);
    conv(d, s, ls->conv[3], ls->conv_rows, d->dim, sub, s.a2, n, pos, w->mlp_sconv, nullptr, nullptr, 0, st, 0);
    add(h_out, res, s.a2, (size_t)n * d->dim, 1, st);
}

void stbl_ik_lens2(float *out, const float *blk, int nb, const float *res, const float *ring_mlp, const float *taps_mlp,
                   const float *ring_attn, const float *taps_attn, int rows, int first, const unsigned *dpos, int hpos, const float *q,
                   const float *gamma, const IkDims *d, int n, cudaStream_t st) {
    if (n <= 0) return;
    if (nb + 1 > kLensMax) throw std::runtime_error("inkling2: the lens reads up to " + std::to_string(kLensMax) + " states");
    const size_t smem = 2 * (size_t)d->dim * sizeof(float);
    if (smem > 48 * 1024) throw std::runtime_error("inkling2: the lens's stream does not fit in shared memory");
    IkLensIn in{};
    const size_t BS = (size_t)d->maxpos * d->dim;
    for (int b = 0; b < nb; b++) in.p[b] = blk + b * BS;
    launch(ik_lens2, n, kLens2Threads, smem, st, out, in, nb, res, ring_mlp, taps_mlp, ring_attn, taps_attn, rows, d->K,
           (float)(1.0 / sqrt(d->K + 1.0)), first, dpos, hpos, q, gamma, d->dim, d->eps);
}

void stbl_ik_lens(float *out, const float *blk, int nb, const float *res, const float *q, const float *gamma, const IkDims *d, int n, cudaStream_t st) {
    if (n <= 0) return;
    if (nb + 1 > kLensMax) throw std::runtime_error("inkling2: the lens reads up to " + std::to_string(kLensMax) + " states");
    IkLensIn in{};
    const size_t BS = (size_t)d->maxpos * d->dim;
    for (int b = 0; b < nb; b++) in.p[b] = blk + b * BS;
    in.p[nb] = res;
    launch(ik_lens, 1, 256, 0, st, out, in, nb + 1, q, gamma, n, d->dim, d->eps);
}

void stbl_ik_final(const float *oq, const float *norm, const IkDims *d, float *scr, const float *h, const float *blk, int nb, float *xn, int n,
                   cudaStream_t st) {
    Scr s;
    carve(&s, scr, d, 1, 1, 1, 1, 0);
    const size_t D = d->dim, BS = (size_t)d->maxpos * D;
    const float *states[64];
    if (nb + 1 > 64) throw std::runtime_error("inkling2: too many block states");
    for (int j = 0; j < n; j++) {
        int m = 0;
        for (int b = 0; b < nb; b++) states[m++] = blk + b * BS + j * D;
        states[m++] = h + j * D;
        bar1(d, s, states, m, oq, 1, s.bout, st);
        stbl_ik_rms(xn + j * D, s.bout, norm, 1, d->dim, d->eps, 0, 0, 1, st);
    }
}

void stbl_ik_embed_norm(float *h, const float *x, const float *w, const IkDims *d, int n, cudaStream_t st) {
    for (int j = 0; j < n; j++) stbl_ik_rms(h + (size_t)j * d->dim, x + (size_t)j * d->dim, w, 1, d->dim, d->eps, 0, 0, 1, st);
}

size_t stbl_ik_xrow_bytes(int k, int fp4) { return fp4 ? (size_t)k / 2 + k / 16 + 4 : (size_t)k + k / 32; }

void stbl_ik_xquant(uint8_t *dst, size_t dst_stride, const float *x, size_t x_stride, int n, int k, int fp4, float *scr, cudaStream_t st) {
    if (n <= 0) return;
    const uint8_t *xb = (const uint8_t *)x, *xe = xb + ((size_t)(n - 1) * x_stride + k) * 4;
    if (dst < xe && xb < dst + (size_t)(n - 1) * dst_stride + stbl_ik_xrow_bytes(k, fp4)) {  // in place: from a copy
        for (int r = 0; r < n; r++) copy(scr + (size_t)r * k, x + (size_t)r * x_stride, (size_t)k * 4, st);
        x = scr, x_stride = k;
    }
    for (int r = 0; r < n; r++) {  // a row at a time (the row is the unit of both rules)
        uint8_t *o = dst + (size_t)r * dst_stride;
        const float *xr = x + (size_t)r * x_stride;
        if (fp4) stbl_ik_q46(o, o + k / 2, (float *)(o + k / 2 + k / 16), nullptr, xr, 1, k, st);
        else stbl_ik_mxq(o, o + k, xr, 1, k, st);
    }
}

void stbl_ik_xmm(float *y, const uint8_t *w, int rows, int k, const uint8_t *x, int fp4, int arm, cudaStream_t st) {
    if (fp4) {
        const size_t c = (size_t)rows * k / 2, s = (size_t)rows * k / 16;
        stbl_ik_nvfp4_mm_p(y, w, w + c, (const float *)(w + c + s), x, x + k / 2, (const float *)(x + k / 2 + k / 16), rows, k, 1, arm, st);
    } else {
        stbl_ik_mx8_mm(y, w, w + (size_t)rows * k, x, x + k, rows, k, 1, arm, st);
    }
}

}  // extern "C"
