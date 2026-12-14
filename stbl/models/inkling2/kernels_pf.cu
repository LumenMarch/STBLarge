// Inkling 2's layer-wise prefill (models/inkling2/prefill.cu): what only it uses, a compile unit of its own.
// stbl_ik_front_cols is stbl_ik_front (kernels_layer.cu) for a whole sub-chunk of positions with its seven BF16 projections (and
// a full-attention layer's two dynamic-convolution weight projections) handed to the caller's proj (STBL_PF_FAST: the core's
// GEMMs on the tensor cores, else the decode path's one-column products); every other step is stbl_ik_front's, position by
// position, with the same kernels and arguments. Its helpers (carve, bar1, conv, add, copy) are kernels_layer.cu's, copied as they
// are; carve must give the decode scratch's layout (checked against stbl_ik_scratch_floats).
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"

#include <stdexcept>
#include <string>

namespace {

void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2: ") + what + " failed (" + std::to_string((int)e) + ")");
}

__global__ void ik_pf_add(float *out, const float *a, const float *b, size_t n, int round) {
    pdl_wait();
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = round ? bf16r(__fadd_rn(a[i], b[i])) : __fadd_rn(a[i], b[i]);
}

void add(float *out, const float *a, const float *b, size_t n, int round, cudaStream_t st) {
    if (n) launch(ik_pf_add, (unsigned)GRID(n, 256), 256, 0, st, out, a, b, n, round);
}

void copy(void *dst, const void *src, size_t bytes, cudaStream_t st) {
    if (bytes && dst != src) ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st), "a copy");
}

// kernels_layer.cu's Scr and carve, as they are (the decode scratch's layout).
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

// The per-position arrays of n positions (the decode scratch's are kMaxPos wide).
struct Cols {
    float *xin, *qraw, *q, *rraw, *rs, *ks, *vs, *kc, *vc, *wd, *sink, *o, *g, *u, *a, *a2;
};

size_t carve_cols(Cols *c, float *base, const IkDims *d, int heads, int kvh, int hd, int dr, int n) {
    const size_t N = n, D = d->dim, KV = (size_t)kvh * hd, QH = (size_t)heads * hd;
    const size_t sz[] = {3 * N * D, N * QH, N * QH, N * heads * dr, N * heads * dr, N * KV, N * KV, N * KV, N * KV, N * kvh * d->K, N * heads,
                         N * QH, N * QH, N * QH, N * D, N * D};
    float **at[] = {&c->xin, &c->qraw, &c->q, &c->rraw, &c->rs, &c->ks, &c->vs, &c->kc, &c->vc, &c->wd, &c->sink, &c->o, &c->g, &c->u, &c->a, &c->a2};
    size_t off = 0;
    for (size_t i = 0; i < sizeof sz / sizeof sz[0]; i++) {
        if (base) *at[i] = base + off;
        off += (sz[i] + 63) / 64 * 64;
    }
    return off;
}

// kernels_layer.cu's bar1, as it is.
void bar1(const IkDims *d, Scr &s, const float *const *states, int m, const float *Q, int nq, float *out, cudaStream_t st) {
    const size_t D = d->dim;
    if (m > d->mmax) throw std::runtime_error("inkling2: " + std::to_string(m) + " block states, over " + std::to_string(d->mmax));
    for (int i = 0; i < m; i++) copy(s.stage + i * D, states[i], D * 4, st);
    stbl_ik_rms(s.snorm, s.stage, nullptr, m, d->dim, d->eps, 0, 0, 0, st);
    if (d->bar_pos) stbl_ik_bar_pos_v(out, s.snorm, Q, 1, m, nq, d->dim, d->bar_pos, st);
    else stbl_ik_bar(out, s.snorm, Q, 1, m, nq, d->dim, d->bar_qk, d->bar_pv, st);
}

// kernels_layer.cu's conv, as it is (it reads the K - 1 ring rows before pos before it writes x's rows).
void conv(const IkDims *d, Scr &s, float *ring, int rows, int C, const float *x, float *out, int n, int pos, const float *taps,
          const float *wd, const float *sw, int heads, cudaStream_t st) {
    const int K = d->K;
    for (int i = 0; i < K - 1; i++) {
        const long p = (long)pos - (K - 1) + i;
        if (p < 0) ck(cudaMemsetAsync(s.cst + (size_t)i * C, 0, (size_t)C * 4, st), "a memset");
        else copy(s.cst + (size_t)i * C, ring + (size_t)(p % rows) * C, (size_t)C * 4, st);
    }
    if (wd) stbl_ik_dconv(out, s.cst, x, wd, sw, n, C, heads, K, d->dconv_pair, st);
    else stbl_ik_sconv(out, s.cst, x, taps, n, C, K, d->sconv_fma, st);
    for (int j = 0; j < n; j++) copy(ring + (size_t)((pos + j) % rows) * C, x + (size_t)j * C, (size_t)C * 4, st);
}

// Pair q's fp32 output row (BF16 values: the experts' down projection rounds) into the pass's BF16 outputs at row yi[q].
__global__ void k_ik_scatter16(uint16_t *eo, const float *src, const int *yi, int width) {
    pdl_wait();
    const int q = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i < width) eo[(size_t)yi[q] * width + i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[(size_t)q * width + i]));
}

}  // namespace

extern "C" {

void stbl_ik_scatter_bf16(uint16_t *eo, const float *src, const int *yi, int q, int width, cudaStream_t st) {
    if (q > 0) launch(k_ik_scatter16, dim3(GRID(width, 256), q), 256, 0, st, eo, src, yi, width);
}

size_t stbl_ik_cols_floats(const IkDims *d, int heads, int kvh, int hd, int dr, int n) {
    Cols c;
    return carve_cols(&c, nullptr, d, heads, kvh, hd, dr, n);
}

void stbl_ik_front_cols(const IkLayerW *w, const IkDims *d, const IkLayerS *ls, float *scr, size_t scr_floats, int sk_cap, float *cols,
                        const float *h, float *blk, size_t bs, int nb, float *res, float *xn, int n, int pos, IkProjFn proj, void *ctx,
                        cudaStream_t st) {
    if (n <= 0) return;
    Scr s;
    if (carve(&s, nullptr, d, w->heads, w->kvh, w->hd, w->dr, sk_cap) > scr_floats)
        throw std::runtime_error("inkling2: the prefill's front reads past the decode scratch");
    carve(&s, scr, d, w->heads, w->kvh, w->hd, w->dr, sk_cap);
    Cols c;
    carve_cols(&c, cols, d, w->heads, w->kvh, w->hd, w->dr, n);
    const int D = d->dim, H = w->heads, KVH = w->kvh, HD = w->hd, KV = KVH * HD, QH = H * HD;
    if (w->first) copy(blk + nb * bs, h, (size_t)n * D * 4, st);  // block state nb of the n positions (rows j at nb bs + j D)
    const int nbs = nb + (w->first ? 1 : 0);
    const float *states[64];
    if (nbs + 1 > 64) throw std::runtime_error("inkling2: too many block states");
    float *xq = c.xin, *xk = c.xin + (size_t)n * D, *xv = c.xin + 2 * (size_t)n * D;
    for (int j = 0; j < n; j++) {
        const float *hj = h + (size_t)j * D;
        const float *ins[3] = {hj, hj, hj};
        if (w->nq) {
            int m = 0;
            for (int b = 0; b < nbs; b++) states[m++] = blk + b * bs + (size_t)j * D;
            if (!w->first) states[m++] = hj;
            bar1(d, s, states, m, w->attn_q, w->nq, s.bout, st);
            for (int i = 0; i < 3; i++) ins[i] = s.bout + (size_t)(i < w->nq ? i : w->nq - 1) * D;
        }
        float *dst[3] = {xq + (size_t)j * D, xk + (size_t)j * D, xv + (size_t)j * D};
        for (int i = 0; i < 3; i++) stbl_ik_rms(dst[i], ins[i], w->in_norm[i], 1, D, d->eps, 0, 0, 1, st);
    }
    proj(ctx, c.qraw, w->wq, xq, QH, D, n, 0);
    proj(ctx, c.rraw, w->wr, xq, H * w->dr, D, n, d->proj);
    proj(ctx, c.ks, w->wk, xk, KV, D, n, d->proj);
    proj(ctx, c.vs, w->wv, xv, KV, D, n, d->proj);
    proj(ctx, c.sink, w->ws, xq, H, D, n, 0);
    for (int j = 0; j < n; j++) {
        float *qj = c.q + (size_t)j * QH, *rj = c.rs + (size_t)j * H * w->dr;
        stbl_ik_l2clip(qj, c.qraw + (size_t)j * QH, w->q_scale, H, H, HD, d->qk_thr, 0, d->l2_fma, d->l2_recip, 1, st);
        stbl_ik_l2clip(rj, c.rraw + (size_t)j * H * w->dr, w->r_scale, H, H, w->dr, d->rel_thr, 0, d->l2_fma, d->l2_recip, 1, st);
        if (w->full) {
            stbl_ik_logscale(qj, qj, QH, QH, pos + j, d->log_alpha, d->log_floor, st);
            stbl_ik_logscale(rj, rj, H * w->dr, H * w->dr, pos + j, d->log_alpha, d->log_floor, st);
        }
    }
    if (w->full) {
        proj(ctx, c.wd, w->k_wp, xk, KVH * d->K, D, n, 0);
        conv(d, s, ls->conv[0], ls->conv_rows, KV, c.ks, c.kc, n, pos, nullptr, c.wd, w->k_sw, KVH, st);
        proj(ctx, c.wd, w->v_wp, xv, KVH * d->K, D, n, 0);
        conv(d, s, ls->conv[1], ls->conv_rows, KV, c.vs, c.vc, n, pos, nullptr, c.wd, w->v_sw, KVH, st);
    } else {
        conv(d, s, ls->conv[0], ls->conv_rows, KV, c.ks, c.kc, n, pos, w->k_conv, nullptr, nullptr, 0, st);
        conv(d, s, ls->conv[1], ls->conv_rows, KV, c.vs, c.vc, n, pos, w->v_conv, nullptr, nullptr, 0, st);
    }
    // keys and values, then the attention, kMaxPos positions at a time: a sliding layer's ring holds window + kMaxPos - 1 rows,
    // so a later group's keys are written only after this group's queries have read theirs (as forwards of kMaxPos do)
    for (int g0 = 0; g0 < n; g0 += d->maxpos) {
        const int g1 = g0 + d->maxpos < n ? g0 + d->maxpos : n;
        for (int j = g0; j < g1; j++) {
            float *kj = c.ks + (size_t)j * KV, *vj = c.vs + (size_t)j * KV;
            stbl_ik_l2clip(kj, c.kc + (size_t)j * KV, nullptr, KVH, KVH, HD, d->qk_thr, 0, d->l2_fma, d->l2_recip, 1, st);
            stbl_ik_rms(vj, c.vc + (size_t)j * KV, nullptr, KVH, HD, d->eps, 0, 0, 1, st);
            const size_t row = ls->kv_ring ? (size_t)((pos + j) % ls->kv_ring) : (size_t)(pos + j);
            copy(ls->kc + row * KV, kj, (size_t)KV * 4, st);
            copy(ls->vc + row * KV, vj, (size_t)KV * 4, st);
        }
        for (int j = g0; j < g1; j++) {
            const int qp = pos + j, kp0 = w->full ? 0 : (qp - (d->window - 1) > 0 ? qp - (d->window - 1) : 0), sk = qp - kp0 + 1;
            if (sk > sk_cap) throw std::runtime_error("inkling2: position " + std::to_string(qp) + " sees " + std::to_string(sk) + " keys, over " + std::to_string(sk_cap));
            stbl_ik_relbias(s.bias, c.rs + (size_t)j * H * w->dr, w->proj, 1, sk, H, w->dr, w->ext, qp, kp0, d->relbias, st);
            stbl_ik_attn(c.o + (size_t)j * QH, s.p, c.q + (size_t)j * QH, ls->kc, ls->vc, s.bias, c.sink + (size_t)j * H, 1, sk, H, KVH, HD, qp, kp0,
                         ls->kv_ring, w->full ? 0 : d->window, d->qk, d->pv, st);
        }
    }
    proj(ctx, c.g, w->wg, xq, QH, D, n, 0);
    stbl_ik_gate(c.u, c.o, c.g, (size_t)n * QH, st);
    proj(ctx, c.a, w->wo, c.u, D, QH, n, 0);
    conv(d, s, ls->conv[2], ls->conv_rows, D, c.a, c.a2, n, pos, w->attn_sconv, nullptr, nullptr, 0, st);
    if (w->first) copy(res, c.a2, (size_t)n * D * 4, st);
    else add(res, h, c.a2, (size_t)n * D, 0, st);
    for (int j = 0; j < n; j++) {
        int m = 0;
        for (int b = 0; b < nbs; b++) states[m++] = blk + b * bs + (size_t)j * D;
        states[m++] = res + (size_t)j * D;
        bar1(d, s, states, m, w->mlp_q, 1, s.bout, st);
        stbl_ik_rms(xn + (size_t)j * D, s.bout, w->mlp_norm, 1, D, d->eps, 0, 0, 1, st);
    }
}

}  // extern "C"
