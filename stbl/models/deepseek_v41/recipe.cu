// split_engine.py: stbl/model.cu lines 4346-4423, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The DeepSeek-V4.1 recipe (core/recipe.h): mHC around each layer half, the DSA attention, Engram; its draft head is
// DSpark (DsDrafter, models/deepseek_v41/dspark.cu).
class DsRecipe final : public Recipe {
   public:
    const char *name() const override { return "deepseek_v41"; }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/deepseek_v41/load.cu
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    void layer_input(stbl_model *m, int il, int n) override;
    void front(stbl_model *m, int il, int n, int part) override;
    void front_end(stbl_model *m, int il, int n) override;
    void begin_late(stbl_model *m, int n) override;
    bool lookahead(const stbl_model *m) const override { return m->ds->lens; }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    bool expert_input_ready(const stbl_model *m, int il) const override { return ds_xq_early(m, m->L[il]); }
    bool guesses() const override { return true; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override {  // mHC's post on the guess's sum
        const Cfg &c = m->c;
        stbl_hc_post_n(m->sp_h, sum, m->ds->b_in, m->ds->post, m->ds->comb, c.hc, c.dim, n, m->st);
    }
    void guess_front(stbl_model *m, int t, int n) override { ds_guess_front(m, t, n); }
    void state(stbl_model *m, StateList &s) const override;
    const ExpertOp &expert_op(int il) const override { return kDsExpertOp; }
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    uint32_t graph_variant(const stbl_model *m, int il) const override;
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_layer(stbl_model *m, PfState &p, int il, int n) override;
    void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override { return load_dspark(m, g, slot); }
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    const float *pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_layer_end(stbl_model *m, PfState &p, int il) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    void pf_end(stbl_model *m, PfState &p, bool ok) override;
    void close(stbl_model *m) override {
        if (m->ds && m->ds->eng_ring.ur) ::close(m->ds->eng_ring.ur->fd);  // STBL_ENGRAM_URING's ring
    }
    int block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                   float *pre_out, int stage) override;
};

// sqrt(softplus) scores, top k of score + bias, w = s / (sum + 1e-20) * routed_scaling_factor multiplied into the SwiGLU.
RouterSpec DsRecipe::router(const CkptMeta &g) const {
    RouterSpec r;
    r.fn = ScoreFn::kSqrtSoftplus, r.norm = NormRule::kSum, r.at = WeightAt::kInAct;
    r.scale = g.f32("routed_scaling_factor");
    return r;
}

// The tokens' Engram history and rows (read in the background, or on the ring when layer 0 has Engram), the embeddings
// into every copy of the stream, pre_mix one-hot (the first copy).
void DsRecipe::begin(stbl_model *m, const int *tokens, int n) {
    const Cfg &c = m->c;
    for (int j = 0; j < n; j++) m->ds->history.push_back((int64_t)m->ds->token_map[tokens[j]]);
    if (!m->ds->eng_ring.ur && !m->ds->eng_layers.empty()) m->ds->eng_read = std::async(std::launch::async, read_engram, m, n);
    else if (m->ds->eng_ring.ur && m->L[0].ds->engram >= 0) read_engram(m, n);
    const size_t H = (size_t)c.hc * c.dim;
    static const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};  // static: the copies may still read it after this returns
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) {
        stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], c.dim, c.hc, m->st);
        CK(cudaMemcpyAsync(m->ds->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
}

void DsRecipe::layer_input(stbl_model *m, int il, int n) {
    if (m->L[il].ds->engram >= 0) engram(m, il, n);
}

// Part 0: the attention side's hc and norm, the attention's start; 1: its candidate blocks on the host; 2: the
// attention's end, hc_post into res, the FFN side's hc and norm (the routed experts' FP8 input with STBL_FUSE bit 2).
void DsRecipe::front(stbl_model *m, int il, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    if (part == 0) {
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
    } else if (part == 1) {
        attention(m, il, m->xn, m->sub, n, 1);
    } else {
        attention(m, il, m->xn, m->sub, n, 2);
        mark(m, T_HC);
        stbl_hc_post_n(m->res, m->sub, m->h, m->ds->post, m->ds->comb, c.hc, c.dim, n, m->st);
        const bool xe = ds_xq_early(m, l);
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
    }
}

// The new stream went into res (the back half's input), the back half's output goes into h.
void DsRecipe::front_end(stbl_model *m, int il, int n) {
    m->ds->b_in = m->res, m->ds->b_out = m->h;
    std::swap(m->ds->pre_mix, m->ds->pre_ffn);  // pre_ffn is written afresh before its next read
}

// STBL_ENGRAM_URING: submitting the reads keeps the host busy for a while (page cache lookups, the misses sent to
// the drive), so unless layer 0 has Engram it runs once layer 0's front half is queued
void DsRecipe::begin_late(stbl_model *m, int n) {
    if (m->ds->eng_ring.ur && m->L[0].ds->engram < 0) read_engram(m, n);
}

// STBL_LENS: layer il + 1's mHC and ffn norm on res (lens_input), as its router reads them.
const float *DsRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    lens_input(m, il, res, n);
    return m->ds->lens_xn;
}

// The shared expert (FP8 w1, w3, w2; SwiGLU with swiglu_limit): w1 and w3 merged, fused or carrying the riding hc blocks
// as STBL_GEMV_MERGE / STBL_FUSE / STBL_HC_RIDE allow.
void DsRecipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    // STBL_GEMV_MERGE bit 2: w1 and w3 in one launch (x quantized first, as gemv_n would)
    const bool sm = (m->gmerge & 2) && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3 && l.sh_w1.k == l.sh_w3.k;
    const float *sxq = ds_xq_early(m, l) ? m->moe_xq : nullptr;  // STBL_FUSE bit 2: x's quantization is in moe_xq
    if (!sxq && sm) {
        stbl_act_quant_fp8_to(m->xq, x, n * l.sh_w1.k, m->st);
        sxq = m->xq;
    }
    if (sxq) {
        float *sy[2] = {m->moe_g, m->moe_u};
        const void *sw[2] = {l.sh_w1.w, l.sh_w3.w}, *ss[2] = {l.sh_w1.s, l.sh_w3.s};
        const int sr[2] = {l.sh_w1.rows, l.sh_w3.rows}, s1[2] = {1, 1};
        if (sm && m->ds->ride_on && stbl_gemv_multi_hc(&m->ds->ride, 2, sy, sw, ss, sr, s1, sxq, l.sh_w1.k, n, m->st)) {
            m->ds->ride_on = false;
        } else if (!sm || !stbl_gemv_multi(1, 2, sy, sw, ss, sr, s1, sxq, 0, l.sh_w1.k, n, m->st)) {
            stbl_gemv_fp8_n(m->moe_g, l.sh_w1.w, l.sh_w1.s, sxq, l.sh_w1.rows, l.sh_w1.k, 1, n, m->st);
            stbl_gemv_fp8_n(m->moe_u, l.sh_w3.w, l.sh_w3.s, sxq, l.sh_w3.rows, l.sh_w3.k, 1, n, m->st);
        }
    } else {
        gemv_n(m, l.sh_w1, m->moe_g, x, n, true);
        gemv_n(m, l.sh_w3, m->moe_u, x, n, true, l.sh_w1.type == DT_F8_E4M3);
    }
    ride_flush(m, n);
    const float one = 1.f;
    if ((m->fuse & 2) && l.sh_w2.type == DT_F8_E4M3 &&
        stbl_swiglu_q_batch(nullptr, m->xq, m->moe_g, m->moe_u, &one, 1, c.swiglu_limit, n * c.inter, m->st))
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true, true);
    else {
        stbl_swiglu(m->moe_mid, m->moe_g, m->moe_u, 1.f, c.swiglu_limit, n * c.inter, m->st);
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
    }
}

void DsRecipe::back(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    stbl_hc_post_n(m->ds->b_out, m->sub, m->ds->b_in, m->ds->post, m->ds->comb, c.hc, c.dim, n, m->st);
}

void DsRecipe::final_hidden(stbl_model *m, int n) {
    const Cfg &c = m->c;
    if (!(m->fuse & 1) || (m->ds->fuse_skip & 32) || !stbl_hc_pre_norm(m->xn, nullptr, m->t0, m->h, m->ds->pre_mix, m->out_norm, c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->t0, m->h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->xn, m->t0, m->out_norm, n, c.dim, c.eps, m->st);
    }
}

// Every layer's window ring; the kv source layers' compressed KV and index key rows (one per `ratio` positions; the index
// keys written only by the index source layers) and with ratio > 1 the compressor's half-block state; the draft blocks'
// the Engram history. (The draft blocks' window rings: DsDrafter::state.)
void DsRecipe::state(stbl_model *m, StateList &s) const {
    const Cfg &c = m->c;
    const size_t hd = c.ds->head_dim;
    for (int il = 0; il < c.layers; il++) {
        DsLayer &d = *m->L[il].ds;
        s.e.push_back({StateKind::kRing, il, d.win_kv, hd, c.ds->window, 1, true, &d.undo_win});  // stbl_win_write saves rows
        if (d.comp_kv) {
            const int r = c.ds->ratio[il], rows = m->ctx / r + 1;
            s.e.push_back({StateKind::kAppend, il, d.comp_kv, hd, rows, r});
            s.e.push_back({StateKind::kAppend, il, d.idx_k, (size_t)c.ds->idim, rows, r, d.index_source});
        }
        if (d.comp_state_kv) {
            s.e.push_back({StateKind::kSlot, il, d.comp_state_kv, hd, c.ds->ratio[il]});
            s.e.push_back({StateKind::kSlot, il, d.comp_state_sc, hd, c.ds->ratio[il]});
        }
    }
    s.hist = &m->ds->history;
}

// pre_mix / pre_ffn and h / res alternate between the layers' buffers.
uint32_t DsRecipe::graph_variant(const stbl_model *m, int il) const {
    return (m->ds->pre_mix == m->ds->pre_mix0) * 2 + (m->h == m->ds->h0);
}

// stbl_block_test (test_layers.py): one layer (stage 0), Engram only (1), the layer without its Engram (2), the attention
// alone (3) or the MoE alone (4) at position pos; h: the stream [hc][dim], pre: pre_mix [hc] (3, 4: one row [dim] each way).
int DsRecipe::block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                         float *pre_out, int stage) {
    const Cfg &c = m->c;
    const size_t n = (size_t)c.hc * c.dim;
    m->pos = pos;
    m->batch_n = 1;
    if (pos == 0) m->ds->history.clear();
    if ((int)m->ds->history.size() == pos) m->ds->history.push_back((int64_t)m->ds->token_map[token]);
    if ((int)m->ds->history.size() != pos + 1) throw std::runtime_error("positions must be fed in order");
    // copies go on m->st: a plain cudaMemcpy runs on the legacy stream, which the non-blocking
    // m->st does not wait for, and may return before a pageable source reaches the device
    if (stage >= 3) {
        CK(cudaMemcpyAsync(m->xn, h_in, (size_t)c.dim * 4, cudaMemcpyHostToDevice, m->st));
        if (stage == 3)
            for (int part = 0; part < 3; part++) attention(m, il, m->xn, m->sub, 1, part);
        else moe_front(m, il, m->xn, 1), moe(m, il, m->xn, m->sub, 1);
        CK(cudaStreamSynchronize(m->st));
        CK(cudaMemcpy(h_out, m->sub, (size_t)c.dim * 4, cudaMemcpyDeviceToHost));
        return 0;
    }
    CK(cudaMemcpyAsync(m->h, h_in, n * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaMemcpyAsync(m->ds->pre_mix, pre_in, (size_t)c.hc * 4, cudaMemcpyHostToDevice, m->st));
    if (m->L[il].ds->engram >= 0 && stage != 2) {
        read_engram(m, 1);
        engram(m, il, 1);
    }
    if (stage != 1) block_front(m, il, 1), block_back(m, il, 1);
    CK(cudaStreamSynchronize(m->st));
    CK(cudaMemcpy(h_out, m->h, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pre_out, m->ds->pre_mix, (size_t)c.hc * 4, cudaMemcpyDeviceToHost));
    return 0;
}

std::unique_ptr<Recipe> deepseek_v41_recipe() { return std::make_unique<DsRecipe>(); }
