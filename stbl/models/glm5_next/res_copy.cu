// STBL_F12_RES (default on; models/glm5_next/load.cu): the KDA layers' q_proj, k_proj, v_proj and o_proj resident in their wv12
// form (core/wv12_format.h), computed by stbl_gemv_wv_f12 bit for bit as the BF16 matrices. The recipe's factory
// (glm5_next_recipe, recipe.cu) makes GlmResRecipe when the switch is on, GlmRecipe when it is off: the forwards reach the copies
// below through the recipe's own virtual calls, chosen at load, and with the switch off the original functions run, their text
// and code untouched. Each copy is its original but for the products with the four matrices (glm_gemv -> glm_res_gemv; in the
// prefill pf_gemv) and the names of the copies it calls; scripts/f12/check_glm_res_copy.py checks them line for line. The draft
// head (mtp.cu, an MLA layer) keeps the originals. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace,
// after models/glm5_next/recipe.cu, load.cu and attn.cu.

// y [n][rows] = W x for the KDA projections (glm_gemv's arguments): one in its wv12 form (ws its row records) through
// stbl_gemv_wv_f12, bit for bit what glm_gemv gives on the BF16 matrix (stbl_gemv_bf16_n, n <= kMaxPos, rows `xs` = k floats
// apart); one the converter left BF16 (ws null) through glm_gemv. More columns than kMaxPos only in the prefill (pf_gemv).
void glm_res_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa) {
    if (l.fp8 || !l.ws) return glm_gemv(m, l, y, x, xs, n, qa);
    if (n <= 0) return;
    const uint16_t *esc = (const uint16_t *)((const uint8_t *)l.ws + (size_t)l.rows * wv12::kRec);
    if (n > kMaxPos || xs != (size_t)l.k || !stbl_gemv_wv_f12(y, l.w, l.ws, esc, x, xs, l.rows, l.k, 1, n, m->st))
        glm_res_io_error("a shape, column count or alignment the wv12 kernel does not cover");
}

// Copy of glm_attn_pre (attn.cu): q_proj, k_proj and v_proj through glm_res_gemv (3 lines), its name.
void glm_res_attn_pre(stbl_model *m, const GlmLayer &W, const float *x, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    if (W.kda) {
        const size_t HD = (size_t)h.kda_heads * h.kda_hd;
        glm_res_gemv(m, W.q, s.qkv_raw, x, c.dim, n, nullptr);
        glm_res_gemv(m, W.k, s.qkv_raw + n * HD, x, c.dim, n, nullptr);
        glm_res_gemv(m, W.v, s.qkv_raw + 2 * n * HD, x, c.dim, n, nullptr);
        glm_gemv(m, W.fa, s.fa, x, c.dim, n, nullptr);
        glm_gemv(m, W.fb, s.fb, s.fa, h.kda_hd, n, nullptr);
        glm_gemv(m, W.ga, s.ga, x, c.dim, n, nullptr);
        glm_gemv(m, W.gb, s.gb, s.ga, h.kda_hd, n, nullptr);
        glm_gemv(m, W.b, s.bb, x, c.dim, n, nullptr);
        return;
    }
    const size_t qs = stbl_qa128_floats(c.dim);
    stbl_act_quant_b128(s.qa, qs, x, c.dim, c.dim, n, m->st);
    glm_gemv(m, W.q_a, s.mq_a, nullptr, 0, n, nullptr, s.qa, qs);
    glm_gemv(m, W.kv_a, s.kvl, nullptr, 0, n, nullptr, s.qa, qs);
    stbl_hy_rms_norm(s.mq_r, h.q_rank, s.mq_a, h.q_rank, W.q_a_norm, n, h.q_rank, c.eps, m->st);
    stbl_hy_rms_norm(s.kvl, h.kv_rank, s.kvl, h.kv_rank, W.kv_a_norm, n, h.kv_rank, c.eps, m->st);
    glm_gemv(m, W.q_b, s.mq, s.mq_r, h.q_rank, n, s.qa2);
    stbl_hy_q_absorb(s.qab, s.mq, W.kv_b.w, n, h.heads, h.nope, 0, h.vdim, h.kv_rank, m->st);
    glm_gemv(m, W.wq_b, s.iq, s.mq_r, h.q_rank, n, nullptr);
    glm_gemv(m, W.wk, s.ik, x, c.dim, n, nullptr);
    glm_gemv(m, W.wproj, s.iw, x, c.dim, n, nullptr);
    stbl_hy_scale(s.iw, (float)pow((double)h.idx_heads, -0.5), n * h.idx_heads, m->st);  // .float() * n_heads ** -0.5
    glm_gemv(m, W.kgate, s.ig, x, c.dim, n, nullptr);
}

// Copy of glm_attn_post (attn.cu): o_proj through glm_res_gemv (1 line), its name.
void glm_res_attn_post(stbl_model *m, const GlmLayer &W, int n, float *out) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    if (W.kda) {
        const int HD = h.kda_heads * h.kda_hd;
        stbl_glm_gated_norm(s.on, s.o, s.gb, W.o_norm, h.kda_heads, h.kda_hd, c.eps, n, m->st);
        glm_res_gemv(m, W.o, out, s.on, HD, n, nullptr);
        return;
    }
    stbl_hy_attn_vup_gate(s.ao, s.olat, W.kv_b.w, nullptr, n, h.heads, h.nope, h.vdim, h.kv_rank, m->st);
    glm_gemv(m, W.o_mla, out, s.ao, (size_t)h.heads * h.vdim, n, s.qa2);
}

// Copy of glm_hc_in (recipe.cu), its name only: the copies below call it, so that the original keeps its callers.
void glm_res_hc_in(stbl_model *m, const GlmLayer &W, int q, const float *S, float *pre, float *post, float *comb, const float *norm,
               float *out, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    stbl_glm_hc_coef(pre, post, comb, S, W.hc_fn[q], W.hc_scale[q], W.hc_base[q], c.hc, c.dim, s.c.sinkhorn, c.eps, s.c.hc_eps, n,
                     s.part, m->st);
    stbl_hy_ihc_pre(s.hcin, S, pre, c.hc, c.dim, n, m->st);
    stbl_hy_rms_norm(out, c.dim, s.hcin, c.dim, norm, n, c.dim, c.eps, m->st);
}

class GlmResRecipe final : public Recipe {
    GlmRecipe r;  // everything but the attention's three callers and the prefill's buffers goes to the recipe itself
    uint16_t *scr_[4] = {};      // the prefill's decoded matrices (pf_alloc: in the borrowed buffers)
    const void *tag_[4] = {};    // whose wv12 block each holds (its device pointer; reset with every pf_alloc)
    int next_ = 0;                 // the one a miss overwrites

   public:
    void front(stbl_model *m, int il, int n, int part) override;
    void guess_front(stbl_model *m, int t, int n) override;
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;                 // models/glm5_next/res_copy_pf.cu
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;  // models/glm5_next/res_copy_pf.cu
    void pf_gemv(stbl_model *m, const GLinear &l, float *y, const float *x, size_t xs, int n, float *qa);
    const char *name() const override { return r.name(); }
    void meta(CkptMeta &g, const std::string &dir) const override { r.meta(g, dir); }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override { r.load(m, g, step); }
    LayerKind layer_kind(const stbl_model *m, int il) const override { return r.layer_kind(m, il); }
    void dense_ffn(stbl_model *m, int il, const float *x, int n) override { r.dense_ffn(m, il, x, n); }
    RouterSpec router(const CkptMeta &g) const override { return r.router(g); }
    void begin(stbl_model *m, const int *tokens, int n) override { r.begin(m, tokens, n); }
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override { r.shared_ffn(m, il, x, n); }
    bool lookahead(const stbl_model *m) const override { return r.lookahead(m); }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override { return r.lookahead_input(m, il, res, n); }
    void state(stbl_model *m, StateList &s) const override { r.state(m, s); }
    void state_fold(stbl_model *m) override { r.state_fold(m); }
    const ExpertOp &expert_op(int il) const override { return r.expert_op(il); }
    void back(stbl_model *m, int il, int n) override { r.back(m, il, n); }
    void final_hidden(stbl_model *m, int n) override { r.final_hidden(m, n); }
    bool guesses() const override { return r.guesses(); }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override { r.guess_back(m, il, sum, n); }
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override { r.pf_begin(m, p, tokens, n); }
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;  // models/glm5_next/res_copy_pf.cu
    bool pf_dense_layers() const override { return r.pf_dense_layers(); }
    void pf_dense(stbl_model *m, PfState &p, int il, int j0, int sn) override;  // models/glm5_next/res_copy_pf.cu
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override { r.pf_back(m, p, il, j0, sn); }
    void pf_final(stbl_model *m, PfState &p, int j) override { r.pf_final(m, p, j); }
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override { return r.drafter(m, g, slot); }
    double load_reserve_gib(const stbl_model *m, const std::string &dir) const override { return r.load_reserve_gib(m, dir); }
    void close(stbl_model *m) override { r.close(m); }
};

// Copy of GlmRecipe::front (recipe.cu): glm_res_hc_in / glm_res_attn_pre / glm_res_attn_post for glm_hc_in / glm_attn_pre /
// glm_attn_post.
void GlmResRecipe::front(stbl_model *m, int il, int n, int part) {
    GlmState &s = *glm_of(m);
    const GlmLayer &W = s.layer[il];
    const Cfg &c = m->c;
    if (part == 0) {
        mark(m, T_HC);
        glm_res_hc_in(m, W, 0, m->h, s.pre[0], s.post[0], s.comb[0], W.in_norm, s.x, n);
        mark(m, T_ATTN);
        glm_res_attn_pre(m, W, s.x, n);
    } else if (part == 1) {
        glm_attn_mid(m, s.layer[il], n, m->pos, false);
    } else {
        glm_res_attn_post(m, W, n, m->sub);
        mark(m, T_HC);
        stbl_glm_hc_post(m->res, m->h, m->sub, s.post[0], s.comb[0], c.hc, c.dim, n, m->st);
        glm_res_hc_in(m, W, 1, m->res, s.pre[1], s.post[1], s.comb[1], W.post_norm, m->xn, n);
    }
}

// Copy of GlmRecipe::guess_front (recipe.cu): the same three copies.
void GlmResRecipe::guess_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    GlmLayer &W = s.layer[t];
    glm_res_hc_in(m, W, 0, m->sp_h, s.sp_pre[0], s.sp_post[0], s.sp_comb[0], W.in_norm, s.x, n);
    glm_res_attn_pre(m, W, s.x, n);
    if (!W.kda) guess_save(m, t, m->pos, n);
    glm_attn_mid(m, W, n, m->pos, true);
    if (!W.kda) guess_restore(m);
    glm_res_attn_post(m, W, n, s.sp_sub);
    stbl_glm_hc_post(s.sp_res, m->sp_h, s.sp_sub, s.sp_post[0], s.sp_comb[0], c.hc, c.dim, n, m->st);
    glm_res_hc_in(m, W, 1, s.sp_res, s.sp_pre[1], s.sp_post[1], s.sp_comb[1], W.post_norm, m->sp_xn, n);
}

// STBL_F12_RES is on (the factory's choice; the load checks the directory): set and not 0, or not set (the default; without the
// directory beside the checkpoint the copies run on the BF16 matrices, glm_res_gemv / pf_gemv's ws-null path).
bool glm_res_on() {
    const char *v = getenv("STBL_F12_RES");
    return !v || !v[0] || strcmp(v, "0");
}

std::unique_ptr<Recipe> glm_res_recipe() { return std::make_unique<GlmResRecipe>(); }
