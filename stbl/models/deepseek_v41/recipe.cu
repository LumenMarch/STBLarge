// split_engine.py: stbl/model.cu lines 4346-4423, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

void block_front(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    graph_part(m, gkey(m, il, n, 0), [&] {
        bool f0 = (m->fuse & 1) && !(m->ds->fuse_skip & 1) && !m->dump_attn && l.ds->wq_a.type == DT_F8_E4M3;
        const bool rd = f0 && m->ds->hc_fuse && !(m->ds->fuse_skip & 64) &&
                        ride_set(m, n, m->ds->pre_attn, m->h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0]);
        const bool hf = !rd && f0 && m->ds->hc_fuse && !(m->ds->fuse_skip & 64) &&
                        stbl_hc_fused(m->ds->pre_attn, m->ds->post, m->ds->comb, m->xn, m->xq, m->t0, m->h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0],
                                      m->ds->pre_mix, l.ds->norm[0], c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(m->ds->pre_attn, m->ds->post, m->ds->comb, m->h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0], c.hc, c.dim,
                            c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
        if (hf) {
        } else if (f0 && (m->ds->fuse_skip & 64)) {  // (debug) hc_pre on its own, then norm + quantization
            stbl_hc_pre_n(m->t0, m->h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
            if (!stbl_norm_q(m->xn, m->xq, m->t0, l.ds->norm[0], n, c.dim, c.eps, nullptr, nullptr, 0, m->st))
                throw std::runtime_error("STBL_FUSE: norm shape not covered");
        } else if (f0) {
            f0 = stbl_hc_pre_norm(m->xn, m->xq, m->t0, m->h, m->ds->pre_mix, l.ds->norm[0], c.hc, c.dim, c.eps, n, m->st);
        }
        if (!f0) stbl_hc_pre_n(m->t0, m->h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
        if (m->dump_attn) {
            const int hdr[3] = {il, n, m->pos};
            fwrite(hdr, 4, 3, m->dump_attn);
            const std::vector<float> th = to_host(m, m->t0, n * c.dim);
            std::vector<uint16_t> tb(th.size());
            for (size_t i = 0; i < th.size(); i++) {
                uint32_t u;
                memcpy(&u, &th[i], 4);
                tb[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            }
            fwrite(tb.data(), 2, tb.size(), m->dump_attn);
        }
        if (!f0) stbl_rms_norm(m->xn, m->t0, l.ds->norm[0], n, c.dim, c.eps, m->st);
        mark(m, T_ATTN);
        m->ds->xq_attn = f0;
        attention(m, il, m->xn, m->sub, n, 0);
        m->ds->xq_attn = false;
    });
    attention(m, il, m->xn, m->sub, n, 1);
    if (il == 0) m->or_base = m->or_next, m->or_next += (size_t)c.layers * n * c.topk;
    // the new stream goes into res (the back half's input), the back half's output into h
    m->lens_now[il & 1] = m->ds->lens && m->ahead > 0 && il + 1 < c.layers;  // STBL_LENS: moe_front queues the lens
    graph_part(m, gkey(m, il, n, 1), [&] {
        attention(m, il, m->xn, m->sub, n, 2);
        mark(m, T_HC);
        stbl_hc_post_n(m->res, m->sub, m->h, m->ds->post, m->ds->comb, c.hc, c.dim, n, m->st);
        const bool xe = moe_xq_early(m, l);
        const bool fn = ((m->fuse & 1) && !(m->ds->fuse_skip & 32)) || xe;
        const bool rd = fn && m->ds->hc_fuse && !(m->ds->fuse_skip & 64) &&
                        ride_set(m, n, m->ds->pre_ffn, m->res, l.ds->hc_fn[1], l.ds->hc_scale[1], l.ds->hc_base[1]);
        const bool hf = !rd && fn && m->ds->hc_fuse && !(m->ds->fuse_skip & 64) &&
                        stbl_hc_fused(m->ds->pre_ffn, m->ds->post, m->ds->comb, m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, l.ds->hc_fn[1],
                                      l.ds->hc_scale[1], l.ds->hc_base[1], m->ds->pre_attn, l.ds->norm[1], c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(m->ds->pre_ffn, m->ds->post, m->ds->comb, m->res, l.ds->hc_fn[1], l.ds->hc_scale[1], l.ds->hc_base[1], c.hc, c.dim,
                            c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
        if (fn && (m->ds->fuse_skip & 64)) stbl_hc_pre_n(m->t0, m->res, m->ds->pre_attn, c.hc, c.dim, n, m->st);
        if (hf) {
        } else if (!fn || ((m->ds->fuse_skip & 64) ? !stbl_norm_q(m->xn, xe ? m->moe_xq : nullptr, m->t0, l.ds->norm[1], n, c.dim, c.eps, nullptr, nullptr, 0, m->st)
                                      : !stbl_hc_pre_norm(m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, m->ds->pre_attn, l.ds->norm[1], c.hc, c.dim, c.eps, n, m->st))) {
            if (xe) throw std::runtime_error("STBL_FUSE: ffn norm shape not covered");
            stbl_hc_pre_n(m->t0, m->res, m->ds->pre_attn, c.hc, c.dim, n, m->st);
            stbl_rms_norm(m->xn, m->t0, l.ds->norm[1], n, c.dim, c.eps, m->st);
        }
        moe_front(m, il, m->xn, n, m->res);
    });
    m->ds->b_in = m->res, m->ds->b_out = m->h;
    std::swap(m->ds->pre_mix, m->ds->pre_ffn);  // pre_ffn is written afresh before its next read
}

void block_back(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    moe(m, il, m->xn, m->sub, n);
    stbl_hc_post_n(m->ds->b_out, m->sub, m->ds->b_in, m->ds->post, m->ds->comb, c.hc, c.dim, n, m->st);
}

// The DeepSeek-V4.1 recipe (core/recipe.h).
class DsRecipe final : public Recipe {
   public:
    const char *name() const override { return "deepseek_v41"; }
};

std::unique_ptr<Recipe> deepseek_v41_recipe() { return std::make_unique<DsRecipe>(); }
