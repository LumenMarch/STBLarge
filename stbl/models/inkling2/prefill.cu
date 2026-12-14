// Inkling 2's layer-wise prefill (core/recipe.h pf_*; core/prefill_pass.cu runs the pass): every position of a pass through a
// layer before the next layer, so a layer's routed experts are read once for the whole pass (ExpertOp::batch below). Bit for bit
// the decode path: the front and back halves run in groups of kMaxPos positions through the decode path's own stbl_ik_front /
// stbl_ik_back (each position as a one-position forward computes it; the layer's keys, values and convolution rings written in
// position order, as forwards of kMaxPos write them), the routed experts' pairs each as the decode path's one-column products
// (ik_expert_gemv, act2: the same kernels and arguments), their BF16 outputs summed by the core in the decode path's order. The
// pass's stream, attention residuals and block states stay in IkPf (state b of position j at (b ncap + j) dim); a group's block
// states go into the decode path's IkState::blk ([b][kMaxPos][dim]) for stbl_ik_front, a first layer's new one comes back.
// STBL_PF_FAST=2 or 3 set at the load (core/pf_fast.cu; default off): a sub-chunk's front half at once through
// stbl_ik_front_cols (kernels_pf.cu), its BF16 projections as the core's GEMMs (not bit for bit the decode path); every other
// step as above. (A fast mode set later through stbl_prefill_fast alone leaves the front half exact: its buffers are the load's.)
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after core/prefill.cu.

void IkRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    IkState &s = *ik_of(m);
    IkPf &f = s.pf;
    const size_t N = p.ncap, S = std::min(p.sub, p.ncap), D = c.dim;
    f.ncap = p.ncap;
    f.h = a.dev(N * D), f.res = a.dev(N * D), f.blk = a.dev((size_t)s.c.nblocks * N * D), f.emb = a.dev(S * D);
    f.gu = a.dev((size_t)p.pairs_cap * 2 * c.inter), f.dout = a.dev((size_t)p.pairs_cap * c.xw);
    const char *e = getenv("STBL_PF_FAST");  // (read, not pff_mode(): that starts cuBLAS, which a pass does at its first layer)
    f.cols = e && atoi(e) >= 2 ? a.dev(stbl_ik_cols_floats(&s.c.d, s.c.wide_heads, s.c.wide_kvh, s.c.wide_hd, s.c.wide_dr, (int)S)) : nullptr;
    f.dacc = m->drafter ? a.dev(ik_draft_pf_floats(m, N)) : nullptr;
}

// The embedding rows of a sub-chunk at a time (as begin, from the table or the rows read for them), embed_norm into the stream.
void IkRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    IkState &s = *ik_of(m);
    IkPf &f = s.pf;
    const size_t D = c.dim;
    const bool rows = m->emb.fd[0] >= 0;
    for (int j0 = 0; j0 < n; j0 += p.sub) {
        const int sn = std::min(p.sub, n - j0);
        const void *tab = m->embed;
        if (rows) {
            CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
            const size_t row = D * 2;
            for (int j = 0; j < sn; j++)
                if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row)) throw std::runtime_error("embedding row read failed");
            CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
            tab = p.emb_dev;
        }
        for (int j = 0; j < sn; j++) stbl_embed(f.emb + (size_t)j * D, tab, rows ? j : tokens[j0 + j], c.dim, 1, m->st);
        stbl_ik_embed_norm(f.h + (size_t)j0 * D, f.emb, s.embed_norm, &s.c.d, sn, m->st);
        if (QvMm *mm = stbl_qv_mm_find(m)) stbl_qv_mm_embed(mm, f.h + (size_t)j0 * D, m->pos + j0, sn, c.dim, 1, m->st);  // image tokens
    }
}

// Block states b < nb of positions j .. j + cnt - 1 into IkState::blk; block state b of the group back into the pass's.
void ik_pf_blk_in(stbl_model *m, int nb, int j, int cnt) {
    IkState &s = *ik_of(m);
    const size_t D = m->c.dim;
    if (nb > 0 && cnt > 0)
        CK(cudaMemcpy2DAsync(s.blk, (size_t)kMaxPos * D * 4, s.pf.blk + (size_t)j * D, (size_t)s.pf.ncap * D * 4, (size_t)cnt * D * 4, nb,
                             cudaMemcpyDeviceToDevice, m->st));
}
void ik_pf_blk_out(stbl_model *m, int b, int j, int cnt) {
    IkState &s = *ik_of(m);
    const size_t D = m->c.dim;
    CK(cudaMemcpyAsync(s.pf.blk + ((size_t)b * s.pf.ncap + j) * D, s.blk + (size_t)b * kMaxPos * D, (size_t)cnt * D * 4, cudaMemcpyDeviceToDevice,
                       m->st));
}

// STBL_PF_FAST's projection for stbl_ik_front_cols: the core's GEMM when it takes the matrix (2: FP32 on the weights widened to
// F32; 3, where the tree has it: BF16 operands), else the decode path's products
// (kernels_layer.cu gemv: stbl_ik_proj16 when w16, else the shared GEMV; each column as a one-column call, kMaxPos a launch).
int ik_pf_proj(void *ctx, float *y, const void *w, const float *x, int rows, int k, int n, int w16) {
    stbl_model *m = (stbl_model *)ctx;
    Linear l;  // (pff_linear: the core's entry for a BF16 matrix on packed columns, in every tree that has STBL_PF_FAST)
    l.type = DT_BF16, l.w = (void *)w, l.rows = rows, l.k = k;
    if (pff_linear(m, l, y, x, n, true)) return 1;
    for (int j = 0; j < n; j += kMaxPos) {
        const int cn = std::min(kMaxPos, n - j);
        if (w16) stbl_ik_proj16(y + (size_t)j * rows, w, x + (size_t)j * k, rows, k, cn, 1, m->st);
        else stbl_gemv_bf16_n(y + (size_t)j * rows, w, x + (size_t)j * k, (size_t)k, rows, k, 1, 0, cn, m->st);
    }
    return 0;
}

// The front half of rows j0 .. j0 + sn - 1: the attention residual into IkPf::res, the FFN input into p.xn.
void IkRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    IkState &s = *ik_of(m);
    IkLayer &y = s.layer[il];
    IkPf &f = s.pf;
    const size_t D = m->c.dim;
    const int nb = ik_blocks_before(s.c, il);
    if (f.cols && sn >= 32 && pff_mode() >= 2) {  // STBL_PF_FAST
        const size_t sf = stbl_ik_scratch_floats(&s.c.d, s.c.wide_heads, s.c.wide_kvh, s.c.wide_hd, s.c.wide_dr, s.c.sk_cap);
        stbl_ik_front_cols(&y.w, &s.c.d, &y.s, s.scr, sf, s.c.sk_cap, f.cols, f.h + (size_t)j0 * D, f.blk + (size_t)j0 * D, (size_t)f.ncap * D, nb,
                           f.res + (size_t)j0 * D, p.xn, sn, m->pos + j0, ik_pf_proj, m, m->st);
        return;
    }
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        ik_pf_blk_in(m, nb, j, cnt);
        stbl_ik_front(&y.w, &s.c.d, &y.s, s.scr, s.c.sk_cap, f.h + (size_t)j * D, s.blk, nb, f.res + (size_t)j * D, p.xn + (size_t)g * D, cnt,
                      m->pos + j, m->st);
        if (y.w.first) ik_pf_blk_out(m, nb, j, cnt);
    }
}

// The routed experts' input of rows j0.. (ExpertOp::in_quant of p.xn, as the decode path's MoE quantizes it); no shared expert:
// its output rows zero (the core's sum adds it last, as the decode path's moe_out).
void IkRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const size_t D = m->c.dim;
    expert_op(il).in_quant(p.xq + (size_t)j0 * D, p.xn, sn * (int)D, m->st);
    CK(cudaMemsetAsync(p.shared + (size_t)j0 * D, 0, (size_t)sn * D * 4, m->st));
}

// The back half of rows j0..: the post-MLP convolution of the experts' sum (p.sub_out) and the layer's output into the stream.
void IkRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    IkState &s = *ik_of(m);
    IkLayer &y = s.layer[il];
    IkPf &f = s.pf;
    const size_t D = m->c.dim;
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        stbl_ik_back(&y.w, &s.c.d, &y.s, s.scr, p.sub_out + (size_t)g * D, f.res + (size_t)j * D, f.h + (size_t)j * D, cnt, m->pos + j, m->st);
    }
}

// The output head's input of row j into p.xn (final_hidden's).
void IkRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    IkState &s = *ik_of(m);
    ik_pf_blk_in(m, s.c.nblocks, j, 1);
    stbl_ik_final(s.out_query, m->out_norm, &s.c.d, s.scr, s.pf.h + (size_t)j * m->c.dim, s.blk, s.c.nblocks, p.xn, 1, m->st);
}

// A group of experts over many pairs: each pair's w13, softcapped SwiGLU (quantized for w2) and w2 as the decode path computes its
// column (ik_expert_gemv, ik_expert_act2), its BF16 output into p.eo row yi (the routing weight goes to the core's sum: kOnOutput).
// act2 quantizes its rows in place through ik_xscr(st) (kMaxPos topk rows): kMaxPos topk pairs a call (a row at a time either way).
template <int kFp4>
void ik_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    IkPf &f = ik_of(m)->pf;
    const int XW = c.xw, I = c.inter, GI = 2 * I;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {  // per expert its pairs, 8 columns a matrix entry
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) ik_expert_gemv<kFp4>(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += 8) {
                const int cn = std::min(8, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < 8; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMxBatch) flush();
            }
        flush();
    };
    cols(xs.mat_at[0], GI, XW, [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * XW; }, [&](int q) { return f.gu + (size_t)q * GI; });
    const int R = kMaxPos * c.topk;
    for (int q0 = 0; q0 < b.q; q0 += R)
        ik_expert_act2<kFp4>(p.mid + (size_t)q0 * I, f.gu + (size_t)q0 * GI, nullptr, std::min(R, b.q - q0), limit, I, true, st);
    cols(xs.mat_at[1], XW, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return f.dout + (size_t)q * XW; });
    stbl_ik_scatter_bf16(p.eo, f.dout, p.yi, b.q, XW, st);
}

// The draft head in the layer-wise prefill (STBL_DSPARK; models/inkling2/drafter.cu): at each target layer's input the pass's rows
// go into the context sums of the draft layers that keep them (IkPf::dacc: a local layer the window's last rows, another every row,
// the Markov head the last), each weighted by its fuse_weight row; pf_end adds the final norm's rows (stbl_ik_final, as
// final_hidden, kMaxPos rows at a time), normalizes the sums with each layer's dflare_norm and writes the context rows of the
// pass's positions, and f_rnn of its last. The mixes are those of the decode path's flush, summed a feature at a time.
void IkDrafter::pf_layer_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const int t = (int)(std::find(targets.begin(), targets.end(), il) - targets.begin());
    if (t == (int)targets.size()) return;
    IkPf &f = ik_of(m)->pf;
    const int D = m->c.dim;
    for (int i = 0; i <= (int)L.size(); i++) {
        int r0, cnt;
        pf_rows(i, n, &r0, &cnt);
        const int lo = std::max(j0, r0), hi = std::min(j0 + sn, r0 + cnt);
        if (lo >= hi) continue;
        stbl_ik_draft_acc(f.dacc + pf_at(i, f.ncap, D) + (size_t)(lo - r0) * D, f.h + (size_t)lo * D, alpha + (size_t)i * nf + t, t == 0,
                          hi - lo, D, m->st);
    }
}

void IkDrafter::pf_end(stbl_model *m, PfState &p, int n) {
    IkState &s = *ik_of(m);
    IkPf &f = s.pf;
    const int D = m->c.dim, P0 = m->pos, tf = nf - 1, NL = (int)L.size();
    int first = n;
    for (int i = 0; i <= NL; i++) {
        int r0, cnt;
        pf_rows(i, n, &r0, &cnt);
        first = std::min(first, r0);
    }
    for (int j = first; j < n; j += kMaxPos) {  // the final norm's rows
        const int cn = std::min(kMaxPos, n - j);
        ik_pf_blk_in(m, s.c.nblocks, j, cn);
        stbl_ik_final(s.out_query, m->out_norm, &s.c.d, s.scr, f.h + (size_t)j * D, s.blk, s.c.nblocks, pfin, cn, m->st);
        for (int i = 0; i <= NL; i++) {
            int r0, cnt;
            pf_rows(i, n, &r0, &cnt);
            const int lo = std::max(j, r0), hi = std::min(j + cn, r0 + cnt);
            if (lo < hi)
                stbl_ik_draft_acc(f.dacc + pf_at(i, f.ncap, D) + (size_t)(lo - r0) * D, pfin + (size_t)(lo - j) * D, alpha + (size_t)i * nf + tf,
                                  0, hi - lo, D, m->st);
        }
    }
    for (int i = 0; i < NL; i++) {  // the context rows
        int r0, cnt;
        pf_rows(i, n, &r0, &cnt);
        for (int a = 0; a < cnt; a += kMaxPos) {
            const int cn = std::min(kMaxPos, cnt - a);
            stbl_ik_draft_mix_rms(cx, f.dacc + pf_at(i, f.ncap, D) + (size_t)a * D, one, L[i].dflare, 1, D, cn, eps, 1, m->st);
            ctx_kv(m, i, cn, P0 + r0 + a);
        }
    }
    stbl_ik_draft_mix_rms(frnn, f.dacc + pf_at(NL, f.ncap, D), one, mk_norm, 1, D, 1, eps, 1, m->st);
    d_pos = P0 + n, heat.n = 0;
    CK(cudaStreamSynchronize(m->st));  // the sums are in the pass's borrowed memory
}
