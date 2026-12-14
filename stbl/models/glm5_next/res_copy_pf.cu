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
    if (pff_wv12(m, l.w, l.ws, (const uint16_t *)((const uint8_t *)l.ws + (size_t)l.rows * wv12::kRec), l.rows, l.k, y, x, (int)xs, n, true))
        return;  // STBL_PF_FAST=2 (core/pf_fast.cu)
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

// STBL_PF_FP8GEMM (stbl/pf_fp8gemm.cu; off unless set): the prefill's FP8 linear layers through stbl_pf_fp8gemm, every output bit
// for bit stbl_gemv_fp8b_n's -- the shared expert and the dense FFN (pf_shared, pf_dense: copies of the recipe's own) and an MLA
// layer's q_a / kv_a / q_b / o_proj once for the whole sub-chunk (glm_res_pf_front_f8). With the switch off the hooks below call
// the recipe's functions as before. scripts/f12/check_glm_res_copy.py checks the copies line for line.

// Copy of glm_gemv (recipe.cu): the FP8 product through stbl_pf_fp8gemm (when it takes it).
void glm_pf8_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa, const float *quantized = nullptr,
              size_t qs = 0) {
    if (n <= 0) return;
    if (!l.fp8) {
        if (n <= kMaxPos && xs == (size_t)l.k) stbl_gemv_bf16_n(y, l.w, x, xs, l.rows, l.k, 1, 0, n, m->st);
        else stbl_pf_strided(y, l.w, 1, nullptr, x, (int)xs, l.rows, l.rows, l.k, n, 1, 0, m->st);
        return;
    }
    if (!quantized) {
        qs = stbl_qa128_floats(l.k);
        stbl_act_quant_b128(qa, qs, x, xs, l.k, n, m->st);
        quantized = qa;
    }
    if (kGlmFp8Dot != 1 || !stbl_pf_fp8gemm(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, m->st))
        stbl_gemv_fp8b_n(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, kGlmFp8Dot, m->st);
}

// Copy of glm_mlp (recipe.cu): glm_pf8_gemv for glm_gemv.
void glm_pf8_mlp(stbl_model *m, const GLinear &gate, const GLinear &up, const GLinear &down, const float *x, float *out, int n, float *qa,
             float *g, float *u, float *mid) {
    const Cfg &c = m->c;
    const size_t qs = stbl_qa128_floats(c.dim);
    stbl_act_quant_b128(qa, qs, x, c.dim, c.dim, n, m->st);
    glm_pf8_gemv(m, gate, g, nullptr, 0, n, nullptr, qa, qs);
    glm_pf8_gemv(m, up, u, nullptr, 0, n, nullptr, qa, qs);
    stbl_glm_swiglu_q(mid, g, u, gate.rows, n, gate.rows, c.swiglu_limit, m->st);
    glm_pf8_gemv(m, down, out, nullptr, 0, n, nullptr, mid, gate.rows);
}

// Copy of GlmRecipe::pf_shared (prefill.cu): glm_pf8_gemv for glm_gemv.
void glm_pf8_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    GlmPf &f = s.pf;
    const GlmLayer &W = s.layer[il];
    float *xq = p.xq + (size_t)j0 * c.dim;
    stbl_act_quant_b128(xq, c.dim, p.xn, c.dim, c.dim, sn, m->st);
    glm_pf8_gemv(m, W.sh_gate, f.g, nullptr, 0, sn, nullptr, xq, c.dim);
    glm_pf8_gemv(m, W.sh_up, f.u, nullptr, 0, sn, nullptr, xq, c.dim);
    stbl_glm_swiglu_q(f.mid, f.g, f.u, c.inter, sn, c.inter, c.swiglu_limit, m->st);
    glm_pf8_gemv(m, W.sh_down, p.shared + (size_t)j0 * c.dim, nullptr, 0, sn, nullptr, f.mid, c.inter);
}

// Copy of GlmRecipe::pf_dense (prefill.cu): glm_pf8_mlp for glm_mlp.
void glm_pf8_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
    GlmState &s = *glm_of(m);
    GlmPf &f = s.pf;
    const GlmLayer &W = s.layer[il];
    glm_pf8_mlp(m, W.d_gate, W.d_up, W.d_down, p.xn, p.shared + (size_t)j0 * m->c.dim, sn, f.qa, f.g, f.u, f.mid);
}

void GlmResRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    if (!stbl_pf_fp8gemm_mode()) return r.pf_shared(m, p, il, j0, sn);
    glm_pf8_shared(m, p, il, j0, sn);
}
void GlmResRecipe::pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) {
    if (!stbl_pf_fp8gemm_mode()) return r.pf_dense(m, p, il, j0, sn);
    glm_pf8_dense(m, p, il, j0, sn);
}

// GlmResRecipe::pf_front of an MLA layer with its four FP8 products over the whole sub-chunk: the sub-chunk's input quantized once,
// q_a and kv_a, the two norms, q_b for all its positions; then per group of kMaxPos positions in position order what
// glm_res_attn_pre does besides (q_absorb on the group's q rows, the indexer's four BF16 products), glm_attn_mid (s.kvl pointed at
// the group's latent rows) and the value up-projection into the group's rows of the run's output; then o_proj for all positions.
// Every product is per position (a column's outputs depend on that column alone: stbl_act_quant_b128, the FP8 products, the row
// norms), and glm_attn_mid sees the same rows in the same group order, so every value is the per-group loop's. The run's rows are
// in the experts' f.dout (idle until this layer's experts, on the same stream); the value up-projection's rows overwrite the q
// rows of groups already done (vdim heads <= nope heads, else after them). False, nothing queued: a KDA layer, or a sub-chunk the
// buffer does not hold.
bool glm_res_pf_front_f8(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    GlmPf &f = s.pf;
    GlmLayer &W = s.layer[il];
    if (W.kda) return false;
    const size_t QN = (size_t)h.heads * h.nope, OK = (size_t)h.heads * h.vdim, QA = (size_t)h.q_rank, KV = (size_t)h.kv_rank;
    const size_t need = (size_t)sn * (2 * QA + KV + (OK <= QN ? QN : QN + OK)), cap = f.dout ? (size_t)p.pairs_cap * c.dim : 0;
    if (need > cap) return false;
    float *const MQA = f.dout, *const MQR = MQA + (size_t)sn * QA, *const KVL = MQR + (size_t)sn * QA, *const MQ = KVL + (size_t)sn * KV;
    float *const AO = OK <= QN ? MQ : MQ + (size_t)sn * QN;
    const size_t H = (size_t)c.hc * c.dim;
    float *Sg = f.S + (size_t)j0 * H;
    auto hc_in = [&](int q, float *pre, float *post, float *comb, const float *norm, float *out) {  // GlmResRecipe::pf_front's
        stbl_glm_hc_coef(pre, post, comb, Sg, W.hc_fn[q], W.hc_scale[q], W.hc_base[q], c.hc, c.dim, h.sinkhorn, c.eps, h.hc_eps, sn,
                         f.part, m->st);
        stbl_hy_ihc_pre(f.hcin, Sg, pre, c.hc, c.dim, sn, m->st);
        stbl_hy_rms_norm(out, c.dim, f.hcin, c.dim, norm, sn, c.dim, c.eps, m->st);
    };
    hc_in(0, f.pre, f.apost, f.acomb, W.in_norm, f.x);
    const size_t qs = stbl_qa128_floats(c.dim);
    stbl_act_quant_b128(f.qa, qs, f.x, c.dim, c.dim, sn, m->st);
    glm_pf8_gemv(m, W.q_a, MQA, nullptr, 0, sn, nullptr, f.qa, qs);
    glm_pf8_gemv(m, W.kv_a, KVL, nullptr, 0, sn, nullptr, f.qa, qs);
    stbl_hy_rms_norm(MQR, h.q_rank, MQA, h.q_rank, W.q_a_norm, sn, h.q_rank, c.eps, m->st);
    stbl_hy_rms_norm(KVL, h.kv_rank, KVL, h.kv_rank, W.kv_a_norm, sn, h.kv_rank, c.eps, m->st);
    glm_pf8_gemv(m, W.q_b, MQ, MQR, h.q_rank, sn, f.qa);
    struct Keep {  // the decode's latent rows back as they were
        GlmState &s;
        float *kvl;
        ~Keep() { s.kvl = kvl; }
    } keep{s, s.kvl};
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g);
        const float *x = f.x + (size_t)g * c.dim;
        stbl_hy_q_absorb(s.qab, MQ + (size_t)g * QN, W.kv_b.w, cnt, h.heads, h.nope, 0, h.vdim, h.kv_rank, m->st);
        glm_gemv(m, W.wq_b, s.iq, MQR + (size_t)g * QA, h.q_rank, cnt, nullptr);
        glm_gemv(m, W.wk, s.ik, x, c.dim, cnt, nullptr);
        glm_gemv(m, W.wproj, s.iw, x, c.dim, cnt, nullptr);
        stbl_hy_scale(s.iw, (float)pow((double)h.idx_heads, -0.5), cnt * h.idx_heads, m->st);  // .float() * n_heads ** -0.5
        glm_gemv(m, W.kgate, s.ig, x, c.dim, cnt, nullptr);
        s.kvl = KVL + (size_t)g * KV;
        glm_attn_mid(m, W, cnt, m->pos + j0 + g, false);
        s.kvl = keep.kvl;
        stbl_hy_attn_vup_gate(AO + (size_t)g * OK, s.olat, W.kv_b.w, nullptr, cnt, h.heads, h.nope, h.vdim, h.kv_rank, m->st);
    }
    glm_pf8_gemv(m, W.o_mla, f.att, AO, OK, sn, f.qa);
    stbl_glm_hc_post(Sg, Sg, f.att, f.apost, f.acomb, c.hc, c.dim, sn, m->st);
    hc_in(1, f.pre, f.post + (size_t)j0 * c.hc, f.comb + (size_t)j0 * c.hc * c.hc, W.post_norm, p.xn);
    return true;
}

// Copy of GlmRecipe::pf_front (prefill.cu): the KDA projections through pf_gemv (4 lines), glm_res_attn_pre / glm_res_attn_post
// for glm_attn_pre / glm_attn_post.
void GlmResRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    if (stbl_pf_fp8gemm_mode() && glm_res_pf_front_f8(m, p, il, j0, sn)) return;  // STBL_PF_FP8GEMM (stbl/pf_fp8gemm.cu)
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
        glm_pf_gemv(m, W.fa, f.fa, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.fb, f.fb, f.fa, h.kda_hd, sn, nullptr);
        glm_pf_gemv(m, W.ga, f.ga, f.x, c.dim, sn, nullptr);
        glm_pf_gemv(m, W.gb, f.gb, f.ga, h.kda_hd, sn, nullptr);
        glm_pf_gemv(m, W.b, f.bb, f.x, c.dim, sn, nullptr);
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
