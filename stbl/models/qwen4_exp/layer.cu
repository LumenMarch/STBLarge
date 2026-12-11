// Qwen3.8-Flash-Next's forward: the dense projections' dispatch (qw_lin), a layer's front and back halves, the final mixer, the
// stall-time guess and the look-ahead lens. The same steps serve the layer-wise prefill (prefill.cu) on its own buffers (QwBufs).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after models/qwen4_exp/load.cu.
#include "gr_pick.h"  // STBL_QW_GR_SEL's pick (qw_gr_tune)

// cnt <= 4 MXFP8 projections of the same x and k in the A16 role, one launch a kMaxPos positions (stbl_qw_mxfp8_a16_multi: no
// scratch, the K split's parts added in the kernel), with its epilogue epi (kQwA16*; sg [n] for kQwA16Gate).
void qw_a16_multi(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n, int epi,
                  const float *sg) {
    const uint8_t *w[4], *sc[4];
    float *yj[4];
    int rows[4];
    for (int i = 0; i < cnt; i++) w[i] = (const uint8_t *)l[i]->w, sc[i] = l[i]->s, rows[i] = l[i]->rows;
    for (int j = 0; j < n; j += kMaxPos) {
        for (int i = 0; i < cnt; i++) yj[i] = y[i] ? y[i] + (size_t)j * rows[i] : nullptr;
        if (const int pm = qw_of(m)->a16_pipe;  // STBL_QW_A16_PIPE: the same outputs with the weights streamed (kernels_mxpipe.cu)
            pm && stbl_qw_mxfp8_a16_pipe(w, sc, yj, rows, cnt, x + j * xs, xs, l[0]->k, std::min(kMaxPos, n - j), epi, sg ? sg + j : nullptr, 0, pm, m->st))
            continue;
        stbl_qw_mxfp8_a16_multi(w, sc, yj, rows, cnt, x + j * xs, xs, l[0]->k, std::min(kMaxPos, n - j), epi, sg ? sg + j : nullptr,
                                qw_of(m)->eng.preread, m->st);
    }
}

// QwState::mx_off: cnt <= 4 MXFP8 projections of the same x and k in modelopt's W8A8 (kernels_mxpipe.cu: x quantized once into
// scratch, stbl_qw_mxfp8_xq_bytes(n, k) bytes; every output the same at any n and in any group). It has no other form: a call it
// declines stops the forward.
void qw_w8a8_off(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n, void *scratch) {
    const uint8_t *w[4], *sc[4];
    int rows[4];
    for (int i = 0; i < cnt; i++) w[i] = (const uint8_t *)l[i]->w, sc[i] = l[i]->s, rows[i] = l[i]->rows;
    if (!stbl_qw_mxfp8_w8a8_multi(w, sc, y, rows, cnt, x, xs, l[0]->k, n, kQwA16Plain, nullptr, (uint8_t *)scratch, m->st))
        throw std::runtime_error("qwen4_exp: the official W8A8 declined a projection (k " + std::to_string(l[0]->k) + ")");
}

// STBL_QW_BF_PIPE: cnt <= 3 BF16 matrices of the same x and k, n <= kMaxPos, with the weights streamed (kernels_bfpipe.cu; the outputs
// of stbl_gemv_bf16_n / stbl_gemv_multi bit for bit) when the switch has the class's bit (1 k = hc dim: the Gated Residual's down and
// inject; 2 rows = hc dim from k = hc_lowrank: its up; 4 the others), or for the down and inject at the n STBL_QW_GR_SEL's timing
// gave to it (QwState::gr_new). false: the caller goes on as before.
bool qw_bf_pipe(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n) {
    const QwState &s = *qw_of(m);
    if (!s.bf_pipe && !s.gr_sel) return false;
    const int H = m->c.hc * m->c.dim, cls = l[0]->k == H ? 0 : l[0]->k == s.c.hc_lowrank && l[0]->rows == H ? 1 : 2;
    const bool on = cls == 0 && s.gr_sel ? (s.gr_force >= 0 ? s.gr_force == 1 : (s.gr_new >> n & 1) != 0) : (s.bf_pipe >> cls & 1) != 0;
    if (!on) return false;
    const void *w[3];
    int rows[3];
    for (int i = 0; i < cnt; i++) w[i] = l[i]->w, rows[i] = l[i]->rows;
    return stbl_qw_bf16_pipe(y, w, rows, cnt, x, xs, l[0]->k, n, 1, cls, nullptr, m->st);
}

// STBL_QW_F11_MERGE / STBL_QW_F11_XS: cnt <= 4 F11 W blocks of the same x and k, n <= kMaxPos, in one launch of kernels_zwm.cu's kernel
// (QwState::f11xs: its form with a stage's x in shared memory); each output bit for bit its own qw_lin's. false: the caller goes on as
// before.
bool qw_f11_group(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n) {
    if (n < 1 || n > kMaxPos || cnt < 1 || cnt > 4) return false;
    const void *w[4];
    int rows[4];
    for (int i = 0; i < cnt; i++) {
        if (l[i]->kind != QwLinKind::kF11 || l[i]->k != l[0]->k) return false;
        w[i] = l[i]->w, rows[i] = l[i]->rows;
    }
    return stbl_qw_f11w_m(y, w, rows, cnt, l[0]->k, x, xs, 1, n, qw_of(m)->f11xs, m->st) != 0;
}

// Up to 4 projections of the same x and k, each output bit for bit its own qw_lin's (QwEng::merge; the caller checks it): MXFP8 in the
// A16 role in one launch (qw_a16_multi); 2 or 3 BF16 matrices of n <= kMaxPos in one launch (stbl_gemv_multi); otherwise one
// qw_lin each.
void qw_lin_group(stbl_model *m, const QwLinear *const *l, float *const *y, int cnt, const float *x, size_t xs, int n, QwRole role,
                  void *scratch) {
    if (n <= 0) return;
    if (qw_of(m)->mx_off && cnt <= 4) {
        bool off = true;
        for (int i = 0; i < cnt; i++) off = off && l[i]->kind == QwLinKind::kMXFP8 && !l[i]->a16 && l[i]->k == l[0]->k;
        if (off) return qw_w8a8_off(m, l, y, cnt, x, xs, n, scratch ? scratch : qw_of(m)->lin_ws);
    }
    bool mx = role != QwRole::kPrefillQ && cnt <= 4, bf = cnt >= 2 && cnt <= 3 && n <= kMaxPos;
    for (int i = 0; i < cnt; i++) {
        mx = mx && l[i]->kind == QwLinKind::kMXFP8 && (!qw_of(m)->mx_qact || l[i]->a16) && l[i]->k == l[0]->k;
        bf = bf && l[i]->kind == QwLinKind::kBF16 && l[i]->k == l[0]->k;
    }
    if (mx) return qw_a16_multi(m, l, y, cnt, x, xs, n, kQwA16Plain, nullptr);  // (with QwEng::merge qw_lin sends single ones here)
    const void *w[3];
    int rows[3], ones[3] = {1, 1, 1};
    for (int i = 0; bf && i < cnt; i++) w[i] = l[i]->w, rows[i] = l[i]->rows;
    if (bf && qw_bf_pipe(m, l, y, cnt, x, xs, n)) return;
    if (bf && stbl_gemv_multi(0, cnt, y, w, nullptr, rows, ones, x, xs, l[0]->k, n, m->st)) return;
    for (int i = 0; i < cnt; i++) qw_lin(m, *l[i], y[i], x, xs, n, role, scratch);
}

void qw_lin(stbl_model *m, const QwLinear &l, float *y, const float *x, size_t xs, int n, QwRole role, void *scratch) {
    if (n <= 0) return;
    if (!scratch) scratch = qw_of(m)->lin_ws;
    switch (l.kind) {
    case QwLinKind::kBF16:
        if (const QwLinear *one = &l; n <= kMaxPos && qw_bf_pipe(m, &one, &y, 1, x, xs, n)) return;
        if (n <= kMaxPos) stbl_gemv_bf16_n(y, l.w, x, xs, l.rows, l.k, 1, 0, n, m->st);
        else stbl_pf_strided(y, l.w, 1, nullptr, x, (int)xs, l.rows, l.rows, l.k, n, 1, 0, m->st);
        return;
    case QwLinKind::kWV12:
        for (int j = 0; j < n; j += kMaxPos)
            if (!stbl_gemv_wv_f12(y + (size_t)j * l.rows, l.w, l.s, l.esc, x + j * xs, xs, l.rows, l.k, 1, std::min(kMaxPos, n - j), m->st))
                throw std::runtime_error("qwen4_exp: a wv12 shape the kernel does not take");
        return;
    case QwLinKind::kF11:  // n > kMaxPos: the whole block decoded into BF16 once, then the BF16 matrices' prefill GEMM (same outputs)
        if (n <= kMaxPos) {
            if (const QwLinear *one = &l; qw_of(m)->f11xs && qw_f11_group(m, &one, &y, 1, x, xs, n)) return;
            if (!stbl_gemv_f11(y, l.w, l.rows, l.k, x, xs, 1, n, m->st)) throw std::runtime_error("qwen4_exp: an F11 shape the kernel does not take");
        } else {
            uint16_t *ws = qw_of(m)->f11_ws;
            if (!ws || !stbl_f11_decode(ws, l.w, l.rows, l.k, nullptr, m->st)) throw std::runtime_error("qwen4_exp: an F11 block not decoded");
            stbl_pf_strided(y, ws, 1, nullptr, x, (int)xs, l.rows, l.rows, l.k, n, 1, 0, m->st);
        }
        return;
    case QwLinKind::kMXFP8:
        if (qw_of(m)->mx_off && !l.a16) {
            const QwLinear *one = &l;
            return qw_w8a8_off(m, &one, &y, 1, x, xs, n, scratch);
        }
        if (role == QwRole::kPrefillQ || (qw_of(m)->mx_qact && !l.a16)) return stbl_qw_mxfp8_w8a8(y, (const uint8_t *)l.w, l.s, x, xs, l.rows, l.k, n, (uint8_t *)scratch, m->st);
        if (qw_of(m)->eng.merge) {
            const QwLinear *one = &l;
            return qw_lin_group(m, &one, &y, 1, x, xs, n, role, scratch);
        }
        for (int j = 0; j < n; j += kMaxPos)
            stbl_qw_mxfp8_a16(y + (size_t)j * l.rows, (const uint8_t *)l.w, l.s, x + j * xs, xs, l.rows, l.k, std::min(kMaxPos, n - j),
                              (float *)scratch, qw_of(m)->eng.preread, m->st);
        return;
    }
}

// The buffers one run of a layer's steps works on: the forward's (QwState), the stall-time guess's (its own N, inj, att) or a
// prefill sub-chunk's (QwPf).
struct QwBufs {
    float *N, *G, *lr, *lra, *injl, *x, *att;
    float *qkv, *qkvc, *z, *a, *b, *qn, *o, *go;
    float *qraw, *kraw, *vraw, *q, *gate, *kk, *iqk, *iq;
    void *ws;
};

QwBufs qw_bufs(QwState &s) {
    return {s.N,   s.G,    s.lr, s.lra, s.injl, s.x,    s.att,  s.qkv, s.qkvc, s.z,  s.a,   s.b,
            s.qn,  s.o,    s.go, s.qraw, s.kraw, s.vraw, s.q,    s.gate, s.kk,   s.iqk, s.iq, s.lin_ws};
}

// The up on the activations b.lra into b.G, then the mix (STBL_QW_UPMIX: one launch when the up is an F11 K block of n <= kMaxPos;
// STBL_QW_MIX_PLAIN: the mix as a plain launch; the same outputs either way).
void qw_gr_up_mix(stbl_model *m, const QwGr &r, const float *N, float *x, float *inj, const float *injl, int n, QwRole role, const QwBufs &b) {
    const QwState &s = *qw_of(m);
    const size_t L = s.c.hc_lowrank;
    if (s.upmix && r.up.kind == QwLinKind::kF11 && n <= kMaxPos &&
        stbl_qw_f11k_upmix(b.G, r.up.w, r.up.rows, r.up.k, b.lra, L, 1, n, x, inj, N, injl, (int)m->c.dim, s.round->gr_mix, m->st))
        return;
    qw_lin(m, r.up, b.G, b.lra, L, n, role, b.ws);
    if (s.mix_plain) return stbl_qw_hc_mix_plain(x, inj, N, b.G, injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
    stbl_qw_hc_mix(x, inj, N, b.G, injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
}

// A Gated Residual site's mix on the grouped norm N [n][hc dim]: the low-rank gate (down, silu(/4), up), the inject projection
// (inj non-null) and the mix: the sublayer input x [n][dim] and the write-back coefficients inj [n][hc].
void qw_gr_mix(stbl_model *m, const QwGr &r, const float *N, float *x, float *inj, int n, QwRole role, const QwBufs &b) {
    const QwState &s = *qw_of(m);
    const size_t H = (size_t)m->c.hc * m->c.dim;
    if ((s.eng.merge || s.gr_bf16) && inj) {  // down and inject read N: one launch (STBL_QW_GR_BF16: both BF16)
        const QwLinear *l[2] = {&r.down, &r.inject};
        float *y[2] = {b.lr, b.injl};
        qw_lin_group(m, l, y, 2, N, H, n, role, b.ws);
        stbl_qw_hc_lowrank_act(b.lra, b.lr, n, s.c.hc_lowrank, s.round->gr_mix, m->st);
        return qw_gr_up_mix(m, r, N, x, inj, b.injl, n, role, b);
    }
    qw_lin(m, r.down, b.lr, N, H, n, role, b.ws);
    stbl_qw_hc_lowrank_act(b.lra, b.lr, n, s.c.hc_lowrank, s.round->gr_mix, m->st);
    if (!inj) return qw_gr_up_mix(m, r, N, x, nullptr, nullptr, n, role, b);
    if (s.upmix || s.mix_plain) {  // the inject before the up: the mix's inputs are all in when the up's launch forms it
        qw_lin(m, r.inject, b.injl, N, H, n, role, b.ws);
        return qw_gr_up_mix(m, r, N, x, inj, b.injl, n, role, b);
    }
    qw_lin(m, r.up, b.G, b.lra, s.c.hc_lowrank, n, role, b.ws);
    qw_lin(m, r.inject, b.injl, N, H, n, role, b.ws);
    stbl_qw_hc_mix(x, inj, N, b.G, b.injl, n, (int)m->c.dim, s.round->gr_mix, m->st);
}

// The attention's projections on b.x (graph-safe: nothing depends on the position).
void qw_attn_pre(stbl_model *m, const QwLayer &W, int n, QwRole role, const QwBufs &b) {
    const size_t D = m->c.dim;
    if (qw_of(m)->eng.merge) {  // the projections of b.x: one launch
        const QwLinear *l[4] = {&W.q, &W.k, &W.v, &W.idx_qk}, *g[4] = {&W.qkv, &W.z, &W.a, &W.b};
        float *yq[4] = {b.qraw, b.kraw, b.vraw, b.iqk}, *yg[4] = {b.qkv, b.z, b.a, b.b};
        return qw_lin_group(m, W.qsa ? l : g, W.qsa ? yq : yg, 4, b.x, D, n, role, b.ws);
    }
    if (qw_of(m)->f11m) {  // STBL_QW_F11_MERGE: the four F11 projections of b.x in one launch
        const QwLinear *l[4] = {&W.q, &W.k, &W.v, &W.idx_qk}, *g[4] = {&W.qkv, &W.z, &W.a, &W.b};
        float *yq[4] = {b.qraw, b.kraw, b.vraw, b.iqk}, *yg[4] = {b.qkv, b.z, b.a, b.b};
        if (qw_f11_group(m, W.qsa ? l : g, W.qsa ? yq : yg, 4, b.x, D, n)) return;
    }
    if (W.qsa) {
        qw_lin(m, W.q, b.qraw, b.x, D, n, role, b.ws);
        qw_lin(m, W.k, b.kraw, b.x, D, n, role, b.ws);
        qw_lin(m, W.v, b.vraw, b.x, D, n, role, b.ws);
        qw_lin(m, W.idx_qk, b.iqk, b.x, D, n, role, b.ws);
        return;
    }
    qw_lin(m, W.qkv, b.qkv, b.x, D, n, role, b.ws);
    qw_lin(m, W.z, b.z, b.x, D, n, role, b.ws);
    qw_lin(m, W.a, b.a, b.x, D, n, role, b.ws);
    qw_lin(m, W.b, b.b, b.x, D, n, role, b.ws);
}

// STBL_QW_GR_SEL, at the load (kLate2: every weight and buffer in place, before any forward and any graph): for each n <= kMaxPos,
// the layers of a forward of n positions at position 0 as the forward runs them (the core's block_front and block_back for every
// layer: both Gated Residual sites with the kernels around them, the attention and the MoE; the embedding, the PLE layer's n-gram
// update and the head left out; plain launches, no graph), on zeroed streams and zeroed recurrent states and rings (the recipe's begin
// zeroes them again at a sequence's start; the K / V rows these write are written again before a sequence reads them), with the Gated
// Residual's down and inject in the core's GEMV and in the streamed kernel by turns (A B B A ..., kQwGrRounds of each after one
// untimed run of each). Each GEMV runs after the kernels a forward runs before it: what a kernel leaves behind changes the next
// one's time (a span of one kind of launch back to back slows the core's GEMV as no forward does). The pick is gr_pick.h's: the
// streamed kernel where the core's median exceeds its median by more than the timing's noise (the larger of the two kernels' first-half
// to second-half median differences), else the core's GEMV. Two lines a width (each arm's median and range, the pick; the noise and
// the rounds) and one with the time it took.
// On the BF16 checkpoint each layer runs as block_front / block_back do but without the core's MoE (moe_front: the router, the
// look-ahead, the prefetches; moe: the routed experts and their sum): the shared expert (or the dense FFN) and the write-back stay, so
// each Gated Residual site keeps the kernels right before and after it (the write-back before the attention side's, the output
// projection's write-back before the MoE side's). The core's MoE would read experts from the drive into the cache, count those reads
// as the decode's and run the stall-time guess, whose stream and buffers the load sets up only after LoadStep::kLate2
// (core/engine_load.cu); nothing here is left for the decode to read but the K / V rows and the recurrent states of position 0, which
// a sequence's start writes again.
void qw_zero_states(stbl_model *m);
constexpr int kQwGrRounds = 6;
void qw_gr_tune(stbl_model *m, QwState &s) {
    const auto c0 = std::chrono::steady_clock::now();
    const size_t H = (size_t)m->c.hc * m->c.dim;
    CK(cudaDeviceSynchronize());  // the load's uploads and memsets ran on the legacy stream, which m->st does not wait for
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto pass = [&](int n, int arm) {
        s.gr_force = arm;
        CK(cudaMemsetAsync(m->h, 0, kMaxPos * H * sizeof(float), m->st));
        qw_zero_states(m);
        s.xrun = QwXRun();
        m->undo.clear(), m->undo_used = 0;
        m->batch_pos0 = 0, m->batch_n = n;
        CK(cudaEventRecord(e0, m->st));
        for (int il = 0; il < m->c.layers; il++) {
            if (s.kind == QwKind::kNvfp4) {  // every expert resident
                block_front(m, il, n);
                block_back(m, il, n);
                continue;
            }
            Recipe &r = *m->recipe;  // the BF16 checkpoint: block_front / block_back without the core's MoE (see above)
            r.front(m, il, n, 0), r.front(m, il, n, 1), r.front(m, il, n, 2);
            if (m->L[il].kind == LayerKind::kMoE) r.shared_ffn(m, il, m->xn, n);
            else r.dense_ffn(m, il, m->xn, n);
            r.front_end(m, il, n);
            r.back(m, il, n);
        }
        CK(cudaEventRecord(e1, m->st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms;
    };
    s.gr_new = 0;
    std::string on;
    for (int n = 1; n <= kMaxPos; n++) {
        pass(n, 0), pass(n, 1);  // each width's and kernel's first launches (one-time set-ups) out of the timing
        std::vector<float> t[2];
        for (int r = 0; r < 2 * kQwGrRounds; r++) {
            const int arm = (r + r / 2) & 1;  // 0 1 1 0 0 1 1 0 ...
            t[arm].push_back(pass(n, arm));
        }
        const QwGrPick p = qw_gr_pick(t[0], t[1]);
        if (p.streamed) s.gr_new |= 1u << n, on += (on.empty() ? "" : " ") + std::to_string(n);
        fprintf(stderr, "stbl: STBL_QW_GR_SEL: n %d: a forward's %d layers %.3f ms (IQR %.3f) with the core's GEMV, %.3f ms (IQR %.3f) "
                        "streamed: %s\n", n, m->c.layers, p.med[0], p.iqr[0], p.med[1], p.iqr[1], p.streamed ? "streamed" : "the core's GEMV");
        std::string r[2];
        for (int a = 0; a < 2; a++)
            for (float x : t[a]) r[a] += (r[a].empty() ? "" : " ") + std::to_string(x).substr(0, 6);
        fprintf(stderr, "stbl: STBL_QW_GR_SEL: n %d: noise %.3f ms (each kernel's first and second half of its rounds, the larger median "
                        "difference); rounds in order, the core's GEMV %s, streamed %s\n", n, p.noise, r[0].c_str(), r[1].c_str());
        if (std::fabs(p.med[0] - p.med[1]) <= p.noise)
            fprintf(stderr, "stbl: STBL_QW_GR_SEL: n %d: a tie (the medians %.3f ms apart, within the noise)\n", n, p.med[0] - p.med[1]);
    }
    s.gr_force = -1;
    s.xrun = QwXRun();
    m->undo.clear(), m->undo_used = 0;
    m->batch_pos0 = 0, m->batch_n = 0;
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    fprintf(stderr, "stbl: STBL_QW_GR_SEL: timed at the load in %.1f s (%d rounds an arm a width after one untimed each; the streamed kernel at n %s)\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count(), kQwGrRounds, on.empty() ? "none" : on.c_str());
}

// What depends on the position (plain launches): GDN's convolution and recurrence (rec_new: this run's records; fold: the
// pending positions of rec_old to fold first; commit: the layer-wise prefill commits its positions; guess: nothing written but
// the output), or QSA's q / k post-processing, cache writes, the indexer's keys, pools and selection and the attention, at most
// kMaxPos positions (the selection buffer's). A leaf (core/leaf.h; a forward's, QwState::lf_col): lc its column (the last), lp its
// position; its rows go where its column's would (past the drafts'), the pools are the drafts' columns' only.
// The RoPE table for the sequence's rows lo .. hi - 1, indexed by position slot as cs is: cs itself (QwState::mm null: a sequence
// that never had an image), else vision_mm.cpp's (the 3-D rows of image tokens and of text after them).
inline const float *qw_cs(const QwState &s, int lo, int hi, cudaStream_t st) {
    return s.mm ? stbl_qv_mm_cs(s.mm, s.cs, lo, hi, s.c.rot, st) : s.cs;
}

void qw_attn_mid(stbl_model *m, QwLayer &W, int n, int pos0, const QwBufs &b, float *rec_new, int fold, int commit, bool guess, int lc = -1,
                 int lp = 0) {
    const QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const QwRound &r = *s.round;
    if (!W.qsa) {
        if (s.eng.fuse && n <= h.ring - 3) {  // the convolution and the prep: one launch
            stbl_qw_gdn_conv_prep(b.qkvc, W.ring, b.qkv, W.conv_w, pos0, h.ring, !guess, rec_new, b.qn, b.a, b.b, W.A_log, W.dt_bias, n,
                                  h.lv_heads, r.gdn_conv, s.fma_gdn(), m->st, lc, lp);
        } else {
            if (lc >= 0) throw std::runtime_error("qwen4_exp: a leaf runs GDN's convolution fused with its prep (STBL_QW_FUSE)");
            stbl_qw_gdn_conv(b.qkvc, W.ring, b.qkv, W.conv_w, n, pos0, h.ring, !guess, h.lv_heads, r.gdn_conv, m->st);
            stbl_qw_gdn_prep(rec_new, b.qn, b.qkvc, b.a, b.b, W.A_log, W.dt_bias, n, h.lv_heads, r.gdn_conv, s.fma_gdn(), m->st);
        }
        const float *rec_old = s.rec[m->rec_par] + (size_t)W.gidx * s.rec_layer;
        stbl_qw_gdn_rec(W.S, rec_old, fold, rec_new, b.qn, b.o, n, commit, !guess, h.lv_heads, s.fma_gdn(), m->st, lc,
                        lc >= 0 ? lp - pos0 - 1 : -1);
        return;
    }
    if (n > kMaxPos) throw std::runtime_error("qwen4_exp: QSA runs at most kMaxPos positions at a time");
    const int g0 = pos0 / h.idx_ratio, count = (pos0 + n - (lc >= 0)) / h.idx_ratio - g0;  // the groups these positions complete
    // the rows read: the positions, a leaf's, the completed groups' first positions (a pool's key: its group start's position)
    const float *cs = qw_cs(s, g0 * h.idx_ratio, std::max(pos0 + n, lc >= 0 ? lp + 1 : 0), m->st);
    stbl_qw_qk_post(b.q, b.gate, b.kk, b.qraw, b.kraw, W.q_norm, W.k_norm, cs, pos0, n, h.heads, r.rope, m->st, lc, lp);
    stbl_qw_kv_write(W.kc, W.vc, b.kk, b.vraw, pos0, n, r.kv_fp8, r.kv_fp8, m->st);
    stbl_qw_idx_post(b.iq, W.ik, b.iqk, W.idx_qn, cs, pos0, n, r.idx_key, m->st, lc, lp);
    if (count > 0) stbl_qw_idx_pool(W.gk + (size_t)g0 * h.idx_dim, W.ik, W.idx_kn, cs, g0, count, r.idx_key, m->st);
    stbl_qw_idx_select(s.sel, s.nsel, s.score, s.gcap, b.iq, W.gk, pos0, n, kQwSelCap, (s.qsa_split ? 1 : 0) | (s.qsa_idx ? 2 : 0), m->st, lc, lp);
    // splits by role (vLLM's rows of the call): forward positions as its verification (5 rows: 16), prefill passes of more than
    // 64 positions its direct entry (1), the others 16
    const int sp = !s.qsa_split ? 0 : s.role == QwRole::kPrefillQ && s.pf.n > 64 ? 1 : 16;
    stbl_qw_qsa_attn(b.go, b.q, b.gate, W.kc, W.vc, s.sel, s.nsel, pos0, n, h.heads, r.kv_fp8, r.rope, sp, s.qsa_split == 2 ? h.heads / h.kv_heads : 1,
                     s.qsa_ws, m->st, lc, lp);
}

// The attention's output projection into att [n][dim].
void qw_attn_post(stbl_model *m, const QwLayer &W, int n, QwRole role, const QwBufs &b, float *att) {
    const QwState &s = *qw_of(m);
    const size_t V = (size_t)s.c.lv_heads * s.c.lhd, A = (size_t)s.c.heads * s.c.hd;
    if (W.qsa) return qw_lin(m, W.o, att, b.go, A, n, role, b.ws);
    stbl_qw_gdn_out(b.go, b.o, b.z, W.gnorm, n, s.c.lv_heads, s.round->gdn_gate, m->st);
    qw_lin(m, W.out, att, b.go, V, n, role, b.ws);
}

// Layer il's MoE output o written back into the streams: Xo = X + o (x) inj, fused with the next module's grouped norm into N
// (layer il + 1's attention side, or after the last layer the final mixer's); before the PLE layer the write-back alone (its
// norm follows the n-gram update, in front).
void qw_writeback(stbl_model *m, int il, float *Xo, float *N, const float *X, const float *o, const float *inj, int n) {
    const QwState &s = *qw_of(m);
    const int L = m->c.layers;
    if (il + 1 < L && s.layer[il + 1].ple) return stbl_qw_hc_combine(Xo, X, o, inj, n, (int)m->c.dim, s.round->gr_wb_ple, m->st);
    const uint16_t *w = il + 1 < L ? s.layer[il + 1].gr[0].norm : s.mixer.norm;
    stbl_qw_hc_combine_norm(Xo, N, X, o, inj, w, n, (int)m->c.dim, s.round->gr_wb, s.fma_cnorm(), m->st);
}

// The attention side's norm when back did not leave it: the first layer (the embeddings) and the PLE layer.
bool qw_norm_in_front(const QwLayer &W, int il) { return il == 0 || W.ple; }

void qw_zero_states(stbl_model *m) {
    QwState &s = *qw_of(m);
    const QwCfg &h = s.c;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, H = (size_t)m->c.hc * m->c.dim;
    for (const QwLayer &y : s.layer) {
        if (!y.qsa) {
            CK(cudaMemsetAsync(y.S, 0, (size_t)h.lv_heads * h.lhd * h.lhd * 4, m->st));
            CK(cudaMemsetAsync(y.ring, 0, (size_t)h.ring * QKV * 4, m->st));
        }
        if (y.ple) CK(cudaMemsetAsync(y.ple_ring, 0, (size_t)h.ple_ring * H * 4, m->st));
    }
}

void qw_ng_read(stbl_model *m, int n);                                       // ngram.cu
void qw_ng_wait(stbl_model *m);                                              // ngram.cu
void qw_ple(stbl_model *m, const QwLayer &W, float *X, int n, int pos0, const uint8_t *stage, void *dev, float *e, float *key, float *val,
            QwRole role, void *ws, int lc = -1, int lp = 0);                 // ngram.cu

// A forward's start: a sequence's start zeroes the recurrent states and rings; the tokens into the history (the n-gram
// context) and their rows' reads started; the embedding into every copy of the stream (vLLM: embed, then repeat(1, hc)).
// A leaf hung for this forward (core/leaf.h: its last token): not in the history (its path's rows are read on their own).
void QwRecipe::begin(stbl_model *m, const int *tokens, int n) {
    const Cfg &c = m->c;
    QwState &s = *qw_of(m);
    s.mm = stbl_qv_mm_find(m);
    if (m->pos == 0) qw_zero_states(m);
    s.xrun = QwXRun();  // STBL_QW_X_SCHED: nothing held from a forward that threw
    s.lf_col = -1, s.lf_dep = 0;
    if (m->leaf)
        if (const int d = stbl_leaf_armed(m->leaf, m->pos, n, tokens)) s.lf_col = n - 1, s.lf_dep = d;
    s.tokens.assign(tokens, tokens + n);
    s.hist.resize(m->pos);
    s.hist.insert(s.hist.end(), tokens, tokens + n - (s.lf_col >= 0));
    qw_ng_read(m, n);
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, tokens, n);
    if (s.eng.embed1 && n <= kMaxPos) {  // one launch
        int rows[kMaxPos];
        for (int j = 0; j < n; j++) rows[j] = m->emb.fd[0] >= 0 ? j : tokens[j];
        stbl_qw_embed(m->h, m->embed, rows, n, (int)c.dim, m->st);
    } else {
        for (int j = 0; j < n; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
    }
    if (s.mm) stbl_qv_mm_embed(s.mm, m->h, m->pos, n, c.dim, c.hc, m->st);  // image tokens: their features
}

// The PLE layer: the n-gram update of the streams (after the previous layer's write-back, before this layer's norm).
void QwRecipe::layer_input(stbl_model *m, int il, int n) {
    QwState &s = *qw_of(m);
    const QwLayer &W = s.layer[il];
    if (!W.ple) return;
    mark(m, T_ENGRAM);
    qw_ng_wait(m);
    qw_ple(m, W, m->h, n, m->pos, s.ng_stage, s.ng_dev, s.e, s.key, s.val, QwRole::kDecode, s.lin_ws, s.lf_col, m->pos + s.lf_dep);
    mark(m, T_HC);
}

// Part 0 (a graph segment): the attention side's norm (unless back left it), mix and the attention's projections; part 1 (plain
// launches): what depends on the position; part 2 (a graph segment): the output projection, the write-back fused with the MoE
// side's norm into res, the MoE side's mix into xn (the FFN input; the router reads it).
void QwRecipe::front(stbl_model *m, int il, int n, int part) {
    QwState &s = *qw_of(m);
    QwLayer &W = s.layer[il];
    const QwBufs b = qw_bufs(s);
    if (part == 0) {
        mark(m, T_HC);
        if (qw_norm_in_front(W, il)) stbl_qw_hc_norm(s.N, m->h, W.gr[0].norm, n, (int)m->c.dim, s.round->rms, m->st);
        qw_gr_mix(m, W.gr[0], s.N, s.x, s.inj[0], n, QwRole::kDecode, b);
        mark(m, T_ATTN);
        qw_attn_pre(m, W, n, QwRole::kDecode, b);
    } else if (part == 1) {
        float *rec_new = W.qsa ? nullptr : s.rec[m->rec_par ^ 1] + (size_t)W.gidx * s.rec_layer;
        qw_attn_mid(m, W, n, m->pos, b, rec_new, m->rec_pend, 0, false, s.lf_col, m->pos + s.lf_dep);
    } else {
        qw_attn_post(m, W, n, QwRole::kDecode, b, s.att);
        mark(m, T_HC);
        stbl_qw_hc_combine_norm(m->res, s.N, m->h, s.att, s.inj[0], W.gr[1].norm, n, (int)m->c.dim, s.round->gr_wb, s.fma_cnorm(), m->st);
        qw_gr_mix(m, W.gr[1], s.N, m->xn, s.inj[1], n, QwRole::kDecode, b);
    }
}

void QwRecipe::back(stbl_model *m, int il, int n) {
    QwState &s = *qw_of(m);
    if (!s.xrun.fc1.empty() || !s.xrun.fc2.empty())
        throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED: experts of layer " + std::to_string(il) + " still held at its sum");
    qw_writeback(m, il, m->h, s.N, m->res, m->sub, s.inj[1], n);
}

// The shared expert's gate sg [n] = its one-row BF16 projection of x: with STBL_QW_GATE1 at n >= 2 a warp per position
// (kernels_gate1.cu, the same bits), else qw_lin.
void qw_sh_gate(stbl_model *m, const QwLinear &g, float *sg, const float *x, size_t xs, int n) {
    if (n >= 2 && g.kind == QwLinKind::kBF16 && g.rows == 1 && stbl_qw_gate1_on() && stbl_qw_gate1(sg, g.w, x, xs, g.k, 1, n, m->st)) return;
    qw_lin(m, g, sg, x, xs, n, QwRole::kDecode);
}

// The shared expert (SiLU(gate) * up, down) times sigmoid(shared_expert_gate) into moe_out, which the experts' sum adds.
void QwRecipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    QwState &s = *qw_of(m);
    const QwLayer &W = s.layer[il];
    const size_t D = m->c.dim, I = s.c.shared_inter;
    // STBL_QW_XIN_EARLY: the routed experts' input copy moe() would queue after the host's routing, the same call, ahead of the shared
    // expert (expert_input_ready: the core skips its own); moe() reads the same x (block_back's m->xn)
    if (s.xin_early) m->L[il].xop->in_quant(m->moe_xq, expert_input(m, il, x, n), n * m->c.xw, m->st);
    const bool mx = W.sh_gate.kind == QwLinKind::kMXFP8 && W.sh_up.kind == QwLinKind::kMXFP8 && W.sh_down.kind == QwLinKind::kMXFP8;
    if (s.sh_pipe && mx && s.mx_off && n <= kMaxPos && W.sh_g.kind == QwLinKind::kBF16 && W.sh_g.rows == 1 && W.sh_g.k == (int)D &&
        W.sh_gate.rows == (int)I && W.sh_up.rows == (int)I && W.sh_gate.k == (int)D && W.sh_up.k == (int)D && W.sh_down.rows == (int)D &&
        W.sh_down.k == (int)I && !W.sh_gate.a16 && !W.sh_up.a16 && !W.sh_down.a16) {  // STBL_QW_SH_PIPE: the same outputs in one launch
        const uint8_t *w[3] = {(const uint8_t *)W.sh_gate.w, (const uint8_t *)W.sh_up.w, (const uint8_t *)W.sh_down.w};
        const uint8_t *sc[3] = {W.sh_gate.s, W.sh_up.s, W.sh_down.s};
        if (stbl_qw_shared_pipe(w, sc, W.sh_g.w, x, D, (int)D, (int)I, n, s.round->shared_act == kQwFormHf ? kQwA16ActHf : kQwA16ActVllm, s.smid,
                                s.sgate, m->moe_out, 0, nullptr, m->st))
            return;
    }
    if (s.eng.fuse && mx && !s.mx_qact && W.sh_gate.rows == W.sh_up.rows && W.sh_gate.k == W.sh_up.k) {
        // gate, up and SiLU(gate) up in one launch; the gate projection, then down times sigmoid(gate) in one launch
        const QwLinear *gu[2] = {&W.sh_gate, &W.sh_up}, *dn = &W.sh_down;
        float *mid[2] = {s.smid, nullptr}, *out = m->moe_out;
        qw_a16_multi(m, gu, mid, 2, x, D, n, s.round->shared_act == kQwFormHf ? kQwA16ActHf : kQwA16ActVllm, nullptr);
        qw_sh_gate(m, W.sh_g, s.sgate, x, D, n);
        return qw_a16_multi(m, &dn, &out, 1, s.smid, I, n, kQwA16Gate, s.sgate);
    }
    if (s.eng.merge) {  // gate and up read x: one launch
        const QwLinear *l[2] = {&W.sh_gate, &W.sh_up};
        float *y[2] = {s.sg, s.su};
        qw_lin_group(m, l, y, 2, x, D, n, QwRole::kDecode, nullptr);
    } else if (!(s.shgu && n <= kMaxPos && W.sh_gate.kind == QwLinKind::kF11 && W.sh_up.kind == QwLinKind::kF11 && W.sh_gate.rows == W.sh_up.rows &&
                 W.sh_gate.k == W.sh_up.k &&
                 stbl_qw_f11w_pair(s.sg, s.su, W.sh_gate.w, W.sh_up.w, W.sh_gate.rows, W.sh_gate.k, x, D, 1, n, m->st))) {  // STBL_QW_SHGU
        qw_lin(m, W.sh_gate, s.sg, x, D, n, QwRole::kDecode);
        qw_lin(m, W.sh_up, s.su, x, D, n, QwRole::kDecode);
    }
    stbl_qw_shared_act(s.smid, s.sg, s.su, n, (int)I, s.round->shared_act, m->st);
    qw_lin(m, W.sh_down, m->moe_out, s.smid, I, n, QwRole::kDecode);
    qw_sh_gate(m, W.sh_g, s.sgate, x, D, n);
    stbl_qw_shared_gate(m->moe_out, m->moe_out, s.sgate, n, (int)D, s.round->shared_gate, m->st);
}

// The streams after the last write-back kept for the draft head (hfin4), then the final mixer (back left its norm in N): the
// output head's input into xn (no final norm).
void QwRecipe::final_hidden(stbl_model *m, int n) {
    QwState &s = *qw_of(m);
    const size_t H = (size_t)m->c.hc * m->c.dim;
    CK(cudaMemcpyAsync(s.hfin4, m->h, n * H * 4, cudaMemcpyDeviceToDevice, m->st));
    qw_gr_mix(m, s.mixer, s.N, m->xn, nullptr, n, QwRole::kDecode, qw_bufs(s));
}

bool QwRecipe::lookahead(const stbl_model *m) const { return qw_of(m)->lens; }

// The look-ahead lens (STBL_LENS): layer il + 1's router input guessed from res, the streams after layer il's attention: layer
// il + 1's MoE-side norm and mix on them (its attention left out).
const float *QwRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    QwState &s = *qw_of(m);
    if (il + 1 >= m->c.layers) return nullptr;
    const QwLayer &T = s.layer[il + 1];
    stbl_qw_hc_norm(s.lens_N, res, T.gr[1].norm, n, (int)m->c.dim, s.round->rms, m->st);
    qw_gr_mix(m, T.gr[1], s.lens_N, s.lens_xn, nullptr, n, QwRole::kDecode, qw_bufs(s));
    return s.lens_xn;
}

// The stall-time guess (core/moe_guess.cu): layer il's write-back from the guessed sum into sp_h (its norm into sp_N); layer t's
// front half on sp_h with the guess's own norm, coefficients and attention output, GDN read-only (no ring row, no state written),
// QSA's cache rows saved and put back (guess_save). The PLE update is left out of a guess.
void QwRecipe::guess_back(stbl_model *m, int il, const float *sum, int n) {
    QwState &s = *qw_of(m);
    qw_writeback(m, il, m->sp_h, s.sp_N, m->res, sum, s.inj[1], n);
}

void QwRecipe::guess_front(stbl_model *m, int t, int n) {
    QwState &s = *qw_of(m);
    QwLayer &W = s.layer[t];
    QwBufs b = qw_bufs(s);
    b.N = s.sp_N, b.att = s.sp_att;
    if (qw_norm_in_front(W, t)) stbl_qw_hc_norm(s.sp_N, m->sp_h, W.gr[0].norm, n, (int)m->c.dim, s.round->rms, m->st);
    qw_gr_mix(m, W.gr[0], s.sp_N, s.x, s.sp_inj, n, QwRole::kDecode, b);
    qw_attn_pre(m, W, n, QwRole::kDecode, b);
    if (W.qsa) guess_save(m, t, m->pos, n);
    qw_attn_mid(m, W, n, m->pos, b, s.rec_guess, m->rec_pend, 0, true);
    if (W.qsa) guess_restore(m);
    qw_attn_post(m, W, n, QwRole::kDecode, b, s.sp_att);
    stbl_qw_hc_combine_norm(m->sp_h, s.sp_N, m->sp_h, s.sp_att, s.sp_inj, W.gr[1].norm, n, (int)m->c.dim, s.round->gr_wb, s.fma_cnorm(), m->st);
    qw_gr_mix(m, W.gr[1], s.sp_N, m->sp_xn, s.sp_inj, n, QwRole::kDecode, b);
}
