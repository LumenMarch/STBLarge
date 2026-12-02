// STBL_F12_RES: GlmResRecipe's layer-wise prefill front and its buffers (models/glm5_next/res_copy.cu; the copy checked by
// scripts/f12/check_glm_res_copy.py). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// models/glm5_next/prefill.cu.

// The recipe's buffers, then room for four decoded KDA matrices (BF16 [HD][dim] or [dim][HD]) in the same borrowed memory; a new
// borrow forgets what they held.
void GlmResRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    r.pf_alloc(m, p, a);
    const GlmCfg &h = glm_of(m)->c;
    for (int q = 0; q < 4; q++) scr_[q] = a.dev16((size_t)h.kda_heads * h.kda_hd * m->c.dim), tag_[q] = nullptr;
    next_ = 0;
}

// glm_gemv for the KDA projections in the prefill: up to kMaxPos columns (rows xs = k apart) through glm_res_gemv (the decode's
// path); more columns on a packed matrix: its BF16 values decoded into one of the four buffers (unless one holds them: a pass runs
// a layer's sub-chunks one after another) and glm_gemv on that, the same lane-strided GEMM as on the checkpoint's matrix.
void GlmResRecipe::pf_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa) {
    if (l.fp8 || !l.ws || (n <= kMaxPos && xs == (size_t)l.k)) return glm_res_gemv(m, l, y, x, xs, n, qa);
    int q = 0;
    while (q < 4 && tag_[q] != l.w) q++;
    if (q == 4) {
        q = next_, next_ = (next_ + 1) % 4;
        const uint16_t *esc = (const uint16_t *)((const uint8_t *)l.ws + (size_t)l.rows * wv12::kRec);
        if (!scr_[q] || !stbl_glm_wv12_decode(scr_[q], l.w, l.ws, esc, l.rows, l.k, m->st))
            glm_res_io_error("the prefill's decode: no buffer or a shape it does not cover");
        tag_[q] = l.w;
    }
    GLinear d = l;
    d.w = scr_[q], d.ws = nullptr;
    glm_gemv(m, d, y, x, xs, n, qa);
}

// Copy of GlmRecipe::pf_front (prefill.cu): the KDA projections through pf_gemv (4 lines), glm_res_attn_pre / glm_res_attn_post
// for glm_attn_pre / glm_attn_post.
void GlmResRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    GlmPf &f = s.pf;
    GlmLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim, HD = (size_t)h.kda_heads * h.kda_hd;
    float *Sg = f.S + (size_t)j0 * H;
    auto hc_in = [&](int q, float *pre, float *post, float *comb, const float *norm, float *out) {
        stbl_glm_hc_coef(pre, post, comb, Sg, W.hc_fn[q], W.hc_scale[q], W.hc_base[q], c.hc, c.dim, h.sinkhorn, c.eps, h.hc_eps, sn,
                         f.part, m->st);
        stbl_hy_ihc_pre(f.hcin, Sg, pre, c.hc, c.dim, sn, m->st);
        stbl_hy_rms_norm(out, c.dim, f.hcin, c.dim, norm, sn, c.dim, c.eps, m->st);
    };
    hc_in(0, f.pre, f.apost, f.acomb, W.in_norm, f.x);
    if (W.kda) {
        pf_gemv(m, W.q, f.qkv_raw, f.x, c.dim, sn, nullptr);
        pf_gemv(m, W.k, f.qkv_raw + sn * HD, f.x, c.dim, sn, nullptr);
        pf_gemv(m, W.v, f.qkv_raw + 2 * sn * HD, f.x, c.dim, sn, nullptr);
        glm_gemv(m, W.fa, f.fa, f.x, c.dim, sn, nullptr);
        glm_gemv(m, W.fb, f.fb, f.fa, h.kda_hd, sn, nullptr);
        glm_gemv(m, W.ga, f.ga, f.x, c.dim, sn, nullptr);
        glm_gemv(m, W.gb, f.gb, f.ga, h.kda_hd, sn, nullptr);
        glm_gemv(m, W.b, f.bb, f.x, c.dim, sn, nullptr);
        stbl_glm_kda_conv(f.qkv, W.ring, f.qkv_raw, W.conv_w, (int)(3 * HD), h.conv_kw, sn, m->pos + j0, h.ring, 1, m->st);
        stbl_glm_kda_prep(f.rec, f.qn, f.qkv, f.fb, f.bb, W.A_log, W.dt, h.lower, h.kda_heads, h.kda_hd, sn, m->st);
        const float *rec_old = s.rec[m->rec_par] + (size_t)W.kidx * s.rec_layer;
        stbl_glm_kda_rec(W.S, rec_old, j0 == 0 ? m->rec_pend : 0, f.rec, f.qn, f.o, sn, 1, 1, h.kda_heads, h.kda_hd, m->st);
        stbl_glm_gated_norm(f.on, f.o, f.gb, W.o_norm, h.kda_heads, h.kda_hd, c.eps, sn, m->st);
        pf_gemv(m, W.o, f.att, f.on, HD, sn, nullptr);
    } else {
        for (int g = 0; g < sn; g += kMaxPos) {
            const int cnt = std::min(kMaxPos, sn - g);
            glm_res_attn_pre(m, W, f.x + (size_t)g * c.dim, cnt);
            glm_attn_mid(m, W, cnt, m->pos + j0 + g, false);
            glm_res_attn_post(m, W, cnt, f.att + (size_t)g * c.dim);
        }
    }
    stbl_glm_hc_post(Sg, Sg, f.att, f.apost, f.acomb, c.hc, c.dim, sn, m->st);
    hc_in(1, f.pre, f.post + (size_t)j0 * c.hc, f.comb + (size_t)j0 * c.hc * c.hc, W.post_norm, p.xn);
}
