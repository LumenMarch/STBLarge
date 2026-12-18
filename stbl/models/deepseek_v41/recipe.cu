// split_engine.py: stbl/model.cu lines 4346-4423, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The DeepSeek-V4.1 recipe (core/recipe.h): mHC around each layer half, the DSA attention, Engram; its draft head is
// DSpark (DsDrafter, models/deepseek_v41/dspark.cu).
class DsRecipe final : public Recipe {
   public:
    const char *name() const override { return "deepseek_v41"; }
    void meta(CkptMeta &g, const std::string &dir) const override;  // models/deepseek_v41/load.cu
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/deepseek_v41/load.cu
    void load_post_drafter(stbl_model *m) override {
        if (!ds_of(m)->scale_comp) return;
        std::string path;
        if (const char *e = getenv("STBL_SCALE_COMP_PATH"); e && e[0]) {
            path = e;
        } else if (const char *cd = getenv("STBL_CACHE_DIR"); cd && cd[0]) {
            path = std::string(cd) + "/mxfp4-scales.bin";
        } else {
            struct stat st{};
            if (stat("/home/stbl/.cache/stblarge", &st) == 0 && S_ISDIR(st.st_mode))
                path = "/home/stbl/.cache/stblarge/mxfp4-scales.bin";
            else if (const char *hm = getenv("HOME"); hm && hm[0])
                path = std::string(hm) + "/.cache/stblarge/mxfp4-scales.bin";
        }
        ds_of(m)->cscale.build_and_load(m->f, path);
    }
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    void layer_input(stbl_model *m, int il, int n) override;
    void front(stbl_model *m, int il, int n, int part) override;
    void front_end(stbl_model *m, int il, int n) override;
    void begin_late(stbl_model *m, int n) override;
    bool lookahead(const stbl_model *m) const override { return ds_of(m)->lens; }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    bool expert_input_ready(const stbl_model *m, int il) const override { return ds_xq_early(m, m->L[il]); }
    bool guesses() const override { return true; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override {  // mHC's post on the guess's sum
        const Cfg &c = m->c;
        stbl_hc_post_n(m->sp_h, sum, ds_of(m)->b_in, ds_of(m)->post, ds_of(m)->comb, c.hc, c.dim, n, m->st);
    }
    void guess_front(stbl_model *m, int t, int n) override { ds_guess_front(m, t, n); }
    void state(stbl_model *m, StateList &s) const override;
    void cone_rewind(stbl_model *m, int replay_pos, int donor_valid_to) override {
        const Cfg &c = m->c;
        DsState *ds = ds_of(m);
        const size_t hd = ds_of(c)->head_dim;
        for (int il = 0; il < c.layers; il++) {
            DsLayer *dl = ds_of(m->L[il]);
            CK(cudaMemsetAsync(dl->win_kv, 0, (size_t)ds_of(c)->window * hd * 4, m->st));
            const int ratio = ds_of(c)->ratio[il];
            if (dl->kv_source && ratio > 1) {
                CK(cudaMemsetAsync(dl->comp_state_kv, 0, (size_t)ratio * hd * 4, m->st));
                CK(cudaMemsetAsync(dl->comp_state_sc, 0, (size_t)ratio * hd * 4, m->st));
            }
        }
        if ((int)ds->history.size() > replay_pos) ds->history.resize(replay_pos);
        ds->ds_pos = replay_pos;
        ds->cone_donor_to = donor_valid_to;
        ds->lf_col = -1, ds->lf_dep = 0, ds->lf_tok = -1;
        m->pos = replay_pos;
        m->batch_pos0 = replay_pos;
        m->batch_n = 0;
        m->seq_epoch++;
        draft_engram_invalidate_ds(m);
        CK(cudaStreamSynchronize(m->st));
    }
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
    const std::vector<float> *pf_bias_vl(const stbl_model *m, int il) const override {
        const auto &b = ds_of(m->L[il])->bias_vl_h;
        return b.empty() ? nullptr : &b;
    }
    const float *pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    bool pf_moe_back(stbl_model *m, PfState &p, int il, int j0, int sn, const void *eo, const float *shared, int K) override;
    void pf_layer_end(stbl_model *m, PfState &p, int il) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    void pf_end(stbl_model *m, PfState &p, bool ok) override;
    int pf_ced_layer(const stbl_model *m) const override { return ds_of(m)->ced_w > 0 ? ds_of(m)->ced_layer : -1; }
    int pf_ced_window(const stbl_model *m) const override { return ds_of(m)->ced_w; }
    void pf_ced_kv(stbl_model *m, PfState &p, int il, int j_skip, int n) override;
    bool pf_split() const override { return true; }  // cluster support: prefill_cluster.cu
    size_t pf_split_export(stbl_model *m, PfState &p, int il, int n, uint8_t *dst, int *f32) override;
    size_t pf_split_load(stbl_model *m, PfState &p, int il, const uint8_t *src, int n) override;
    void pf_split_input(stbl_model *m, PfState &p, int il, int j0, int sn, const uint8_t *src, bool f32) override;
    void pf_split_ctx(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    size_t pf_split_pack(stbl_model *m, PfState &p, int il, int M, int n, uint8_t *dst) override;
    void pf_split_unpack(stbl_model *m, PfState &p, int il, int M, int n, const uint8_t *src) override;
    void pf_split_xq(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void draft_engram_prefetch(stbl_model *m, int offset, int token) override { draft_engram_prefetch_ds(m, offset, token); }
    void draft_engram_invalidate(stbl_model *m) override { draft_engram_invalidate_ds(m); }
    int engram_hot_keys(const stbl_model *m, uint64_t *keys, int cap) const override { return engram_hot_keys_ds(m, keys, cap); }
    int engram_prewarm(stbl_model *m, const uint64_t *keys, int n) override { return engram_prewarm_ds(m, keys, n); }
    int l20_prune(stbl_model *m, const int *tokens, int n, int lin_n) override;
    void l20_dump_finish(stbl_model *m, const int *tokens, int orig_n, const int *next) override;
    void quiesce(stbl_model *m) override {  // a thrown forward's Engram read (std::async) still running: wait, its error dropped
        draft_engram_invalidate_ds(m);
        if (!ds_of(m)->eng_read.valid()) return;
        try {
            ds_of(m)->eng_read.get();
        } catch (...) {
        }
    }
    void close(stbl_model *m) override {
        if (m->rs) {
            draft_engram_invalidate_ds(m);
            ds_of(m)->nvme_ka.stop();
            ds_of(m)->dma_lat.disable();
            ds_of(m)->eng_cache.log_stats();
            if (ds_of(m)->eng_dedup_total > 0)
                fprintf(stderr, "stbl: engram prefill dedup: saved %llu / %llu rows (%.1f%%)\n",
                        (unsigned long long)ds_of(m)->eng_dedup_saved, (unsigned long long)ds_of(m)->eng_dedup_total,
                        100.0 * (double)ds_of(m)->eng_dedup_saved / (double)ds_of(m)->eng_dedup_total);
            if (ds_of(m)->eng_dedup_ev) {
                cudaEventDestroy(ds_of(m)->eng_dedup_ev);
                ds_of(m)->eng_dedup_ev = nullptr;
                ds_of(m)->eng_dedup_ev_armed = false;
            }
            ds_of(m)->l20.close();
            ds_of(m)->cscale.close();
            if (ds_of(m)->lf_nh) cudaFreeHost(ds_of(m)->lf_nh), ds_of(m)->lf_nh = nullptr;
            if (ds_of(m)->lf_nd) cudaFree(ds_of(m)->lf_nd), ds_of(m)->lf_nd = nullptr;
            if (ds_of(m)->lf_picks) cudaFree(ds_of(m)->lf_picks), ds_of(m)->lf_picks = nullptr;
            if (ds_of(m)->lf_ib_keep) cudaFree(ds_of(m)->lf_ib_keep), ds_of(m)->lf_ib_keep = nullptr;
            if (ds_of(m)->lf_comp_kv) cudaFree(ds_of(m)->lf_comp_kv), ds_of(m)->lf_comp_kv = nullptr;
            if (ds_of(m)->lf_idx_k) cudaFree(ds_of(m)->lf_idx_k), ds_of(m)->lf_idx_k = nullptr;
            if (ds_of(m)->lf_save_kv) cudaFree(ds_of(m)->lf_save_kv), ds_of(m)->lf_save_kv = nullptr;
            if (ds_of(m)->lf_save_ik) cudaFree(ds_of(m)->lf_save_ik), ds_of(m)->lf_save_ik = nullptr;
            if (ds_of(m)->l20_emb) cudaFree(ds_of(m)->l20_emb), ds_of(m)->l20_emb = nullptr;
            if (ds_of(m)->idx_prune_stats) {
                unsigned long long st[2] = {};
                if (cudaMemcpy(st, ds_of(m)->idx_prune_stats, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess && st[1] > 0)
                    fprintf(stderr, "stbl: idx prune (Higham 0-ULP): skipped %llu / %llu pages (%.1f%%)\n",
                            st[0], st[1], 100.0 * (double)st[0] / (double)st[1]);
            }
            if (ds_of(m)->eng_ring.ur) ::close(ds_of(m)->eng_ring.ur->fd);  // STBL_ENGRAM_URING's ring
        }
        if (m->rs && ds_of(m)->vision) {
            ds_vision_free(ds_of(m)->vision);
            ds_of(m)->vision = nullptr;
        }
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
    DsState *ds = ds_of(m);
    ds->lf_col = -1, ds->lf_dep = 0, ds->lf_tok = -1;
    if (m->leaf)
        if (const int d = stbl_leaf_armed(m->leaf, m->pos, n, tokens))
            ds->lf_col = n - 1, ds->lf_dep = d, ds->lf_tok = tokens[n - 1];
    const int n_lin = (ds->lf_col == n - 1) ? (n - 1) : n;
    for (int j = 0; j < n_lin; j++) ds->history.push_back((int64_t)ds->token_map[tokens[j]]);
    if (!ds->eng_ring.ur && !ds->eng_layers.empty()) ds->eng_read = std::async(std::launch::async, read_engram, m, n);
    else if (ds->eng_ring.ur && ds_of(m->L[0])->engram >= 0) read_engram(m, n);
    const size_t H = (size_t)c.hc * c.dim;
    static const float one_hot[4] = {1.f, 0.f, 0.f, 0.f};  // static: the copies may still read it after this returns
    embed_rows(m, tokens, n);
    const bool keep_emb = ds->l20.active() && ds->l20_emb != nullptr;
    for (int j = 0; j < n; j++) {
        const int row_idx = m->emb.fd[0] >= 0 ? j : tokens[j];
        stbl_embed(m->h + j * H, m->embed, row_idx, c.dim, c.hc, m->st);
        if (keep_emb) stbl_embed(ds->l20_emb + (size_t)j * c.dim, m->embed, row_idx, c.dim, 1, m->st);
        CK(cudaMemcpyAsync(ds->pre_mix + (size_t)j * c.hc, one_hot, sizeof(one_hot), cudaMemcpyHostToDevice, m->st));
    }
}

int DsRecipe::l20_prune(stbl_model *m, const int *tokens, int n, int lin_n) {
    DsState *ds = ds_of(m);
    L20Pruner &pr = ds->l20;
    if (!pr.active() || !ds->l20_emb || lin_n < 2 || lin_n < n) return n;
    const Cfg &c = m->c;
    const int n_pairs = std::min(lin_n - 1, kMaxPos - 1);

    // Optional DSpark top1-top2 margin per draft j = 1..n_pairs (default 4.5 when SAM bypassed DSpark so SAM isn't penalized as margin=0)
    float margins_h[kMaxPos];
    uint8_t has_m[kMaxPos] = {};
    for (int p = 0; p < kMaxPos; p++) margins_h[p] = 4.5f;
    if ((pr.dump_fp || pr.w_m != 0.f) && m->round_open && m->dh.top2 && m->ext_nv > 0) {
        const int nm = std::min(n_pairs, m->ext_nv);
        float t2[2 * kMaxPos] = {};
        CK(cudaMemcpyAsync(t2, m->dh.top2, (size_t)(2 * nm) * sizeof(float), cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        for (int p = 0; p < nm; p++) {
            const float mg = t2[2 * p] - t2[2 * p + 1];
            if (std::isfinite(mg)) {
                margins_h[p] = mg;
                has_m[p] = 1;
            }
        }
    }

    // Calibration data collector (STBL_L20_DUMP): record BF16 (h_20[j-1], e(x_j)) before L20..L39 runs
    if (pr.dump_fp && pr.d_dump_h && pr.d_dump_e) {
        stbl_l20_extract_bf16(pr.d_dump_h, pr.d_dump_e, m->h, ds->l20_emb, c.hc, c.dim, n_pairs, m->st);
        CK(cudaMemcpyAsync(pr.h_dump_h.data(), pr.d_dump_h, (size_t)n_pairs * c.dim * sizeof(uint16_t), cudaMemcpyDeviceToHost, m->st));
        CK(cudaMemcpyAsync(pr.h_dump_e.data(), pr.d_dump_e, (size_t)n_pairs * c.dim * sizeof(uint16_t), cudaMemcpyDeviceToHost, m->st));
        CK(cudaStreamSynchronize(m->st));
        for (int p = 0; p < n_pairs; p++) pr.dump_margins[p] = margins_h[p], pr.dump_has_m[p] = has_m[p];
        pr.dump_n_pairs = n_pairs;
    }

    if (!pr.enabled) return n;
    // Never prune SAM / SpecMemory bypass rounds (exact high-order n-gram matches have ~90% chain acceptance and no DSpark margin).
    if (!m->round_open) return n;

    // Upload per-draft margins if the probe uses them
    const float *d_mptr = nullptr;
    if (pr.w_m != 0.f) {
        CK(cudaMemcpyAsync(pr.d_margins, margins_h, (size_t)n_pairs * sizeof(float), cudaMemcpyHostToDevice, m->st));
        d_mptr = pr.d_margins;
    }
    stbl_l20_probe_eval(pr.d_scores, m->h, ds->l20_emb, pr.d_A_i8, pr.d_A_sc, pr.d_B_i8, pr.d_B_sc,
                        pr.d_wh, pr.d_we, d_mptr, pr.w_m, pr.bias, c.hc, c.dim, pr.rank, n_pairs, m->st);
    CK(cudaMemcpyAsync(pr.h_scores, pr.d_scores, (size_t)n_pairs * sizeof(float), cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));

    pr.rounds++;
    pr.checked_rows += (uint64_t)n_pairs;
    double cum_p = 1.0;
    int keep = n;
    for (int p = 0; p < n_pairs; p++) {
        const float z = pr.h_scores[p];
        if (!std::isfinite(z)) {
            pr.safe_fallbacks++;
            return n;  // fail-safe: keep all rows on non-finite score
        }
        const float ps = L20Pruner::safe_sigmoid((double)z);
        cum_p *= (double)ps;
        // Cost-aware cutoff: dropping r = n - (p + 1) suffix rows saves r * ~10 ms vs ~45 ms false-negative penalty.
        const int r_drop = n - (p + 1);
        const double eff_thresh = (r_drop == 1) ? std::min<double>(pr.thresh, 0.20) : (double)pr.thresh;
        if (cum_p < eff_thresh) {
            keep = p + 1;  // drop rows j = p+1 .. n-1; ALWAYS keep row p (= j-1) that evaluates x_{p+1} at L39
            break;
        }
    }
    if (keep < n) {
        pr.pruned_rounds++;
        pr.pruned_rows += (uint64_t)(n - keep);
    }
    return keep;
}

void DsRecipe::l20_dump_finish(stbl_model *m, const int *tokens, int orig_n, const int *next) {
    DsState *ds = ds_of(m);
    L20Pruner &pr = ds->l20;
    if (!pr.dump_fp || pr.dump_n_pairs <= 0 || !next || !tokens) {
        pr.dump_n_pairs = 0;
        return;
    }
    const int n_pairs = std::min(pr.dump_n_pairs, orig_n - 1);
    const int dim = m->c.dim;
    bool pref = true;
    for (int p = 0; p < n_pairs; p++) {
        const uint8_t acc = (next[p] == tokens[p + 1]) ? 1u : 0u;
        const uint8_t pok = pref ? 1u : 0u;
        const uint8_t step_idx = (uint8_t)(p + 1);
        const uint8_t flags = pr.dump_has_m[p];
        const float mg = pr.dump_margins[p];
        fwrite(pr.h_dump_h.data() + (size_t)p * dim, sizeof(uint16_t), (size_t)dim, pr.dump_fp);
        fwrite(pr.h_dump_e.data() + (size_t)p * dim, sizeof(uint16_t), (size_t)dim, pr.dump_fp);
        fwrite(&mg, sizeof(float), 1, pr.dump_fp);
        uint8_t meta[4] = {acc, pok, step_idx, flags};
        fwrite(meta, 1, 4, pr.dump_fp);
        pr.dump_written++;
        if (!acc) pref = false;
    }
    fflush(pr.dump_fp);
    pr.dump_n_pairs = 0;
}

void DsRecipe::layer_input(stbl_model *m, int il, int n) {
    if (ds_of(m->L[il])->engram >= 0) engram(m, il, n);
}

// Part 0: the attention side's hc and norm, the attention's start; 1: its candidate blocks on the host; 2: the
// attention's end, hc_post into res, the FFN side's hc and norm (the routed experts' FP8 input with STBL_FUSE bit 2).
void DsRecipe::front(stbl_model *m, int il, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    if (part == 0) {
        bool f0 = (m->fuse & 1) && !(ds_of(m)->fuse_skip & 1) && !m->dump_attn && ds_of(l)->wq_a.type == DT_F8_E4M3;
        const bool rd = f0 && ds_of(m)->hc_fuse && !(ds_of(m)->fuse_skip & 64) &&
                        ride_set(m, n, ds_of(m)->pre_attn, m->h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0]);
        const bool hf = !rd && f0 && ds_of(m)->hc_fuse && !(ds_of(m)->fuse_skip & 64) &&
                        stbl_hc_fused(ds_of(m)->pre_attn, ds_of(m)->post, ds_of(m)->comb, m->xn, m->xq, m->t0, m->h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0],
                                      ds_of(m)->pre_mix, ds_of(l)->norm[0], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(ds_of(m)->pre_attn, ds_of(m)->post, ds_of(m)->comb, m->h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                            ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
        if (hf) {
        } else if (f0 && (ds_of(m)->fuse_skip & 64)) {  // (debug) hc_pre on its own, then norm + quantization
            stbl_hc_pre_n(m->t0, m->h, ds_of(m)->pre_mix, c.hc, c.dim, n, m->st);
            if (!stbl_norm_q(m->xn, m->xq, m->t0, ds_of(l)->norm[0], n, c.dim, c.eps, nullptr, nullptr, 0, m->st))
                throw std::runtime_error("STBL_FUSE: norm shape not covered");
        } else if (f0) {
            f0 = stbl_hc_pre_norm(m->xn, m->xq, m->t0, m->h, ds_of(m)->pre_mix, ds_of(l)->norm[0], c.hc, c.dim, c.eps, n, m->st);
        }
        if (!f0) stbl_hc_pre_n(m->t0, m->h, ds_of(m)->pre_mix, c.hc, c.dim, n, m->st);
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
        if (!f0) stbl_rms_norm(m->xn, m->t0, ds_of(l)->norm[0], n, c.dim, c.eps, m->st);
        mark(m, T_ATTN);
        ds_of(m)->xq_attn = f0;
        attention(m, il, m->xn, m->sub, n, 0);
        ds_of(m)->xq_attn = false;
    } else if (part == 1) {
        attention(m, il, m->xn, m->sub, n, 1);
    } else {
        attention(m, il, m->xn, m->sub, n, 2);
        mark(m, T_HC);
        stbl_hc_post_n(m->res, m->sub, m->h, ds_of(m)->post, ds_of(m)->comb, c.hc, c.dim, n, m->st);
        const bool xe = ds_xq_early(m, l);
        const bool fn = ((m->fuse & 1) && !(ds_of(m)->fuse_skip & 32)) || xe;
        const bool rd = fn && ds_of(m)->hc_fuse && !(ds_of(m)->fuse_skip & 64) &&
                        ride_set(m, n, ds_of(m)->pre_ffn, m->res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1]);
        const bool hf = !rd && fn && ds_of(m)->hc_fuse && !(ds_of(m)->fuse_skip & 64) &&
                        stbl_hc_fused(ds_of(m)->pre_ffn, ds_of(m)->post, ds_of(m)->comb, m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, ds_of(l)->hc_fn[1],
                                      ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], ds_of(m)->pre_attn, ds_of(l)->norm[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
        if (!hf && !rd)
            stbl_hc_mixes_n(ds_of(m)->pre_ffn, ds_of(m)->post, ds_of(m)->comb, m->res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim,
                            ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
        if (fn && (ds_of(m)->fuse_skip & 64)) stbl_hc_pre_n(m->t0, m->res, ds_of(m)->pre_attn, c.hc, c.dim, n, m->st);
        if (hf) {
        } else if (!fn || ((ds_of(m)->fuse_skip & 64) ? !stbl_norm_q(m->xn, xe ? m->moe_xq : nullptr, m->t0, ds_of(l)->norm[1], n, c.dim, c.eps, nullptr, nullptr, 0, m->st)
                                      : !stbl_hc_pre_norm(m->xn, xe ? m->moe_xq : nullptr, m->t0, m->res, ds_of(m)->pre_attn, ds_of(l)->norm[1], c.hc, c.dim, c.eps, n, m->st))) {
            if (xe) throw std::runtime_error("STBL_FUSE: ffn norm shape not covered");
            stbl_hc_pre_n(m->t0, m->res, ds_of(m)->pre_attn, c.hc, c.dim, n, m->st);
            stbl_rms_norm(m->xn, m->t0, ds_of(l)->norm[1], n, c.dim, c.eps, m->st);
        }
    }
}

// The new stream went into res (the back half's input), the back half's output goes into h.
void DsRecipe::front_end(stbl_model *m, int il, int n) {
    ds_of(m)->b_in = m->res, ds_of(m)->b_out = m->h;
    std::swap(ds_of(m)->pre_mix, ds_of(m)->pre_ffn);  // pre_ffn is written afresh before its next read
}

// STBL_ENGRAM_URING: submitting the reads keeps the host busy for a while (page cache lookups, the misses sent to
// the drive), so unless layer 0 has Engram it runs once layer 0's front half is queued
void DsRecipe::begin_late(stbl_model *m, int n) {
    if (ds_of(m)->eng_ring.ur && ds_of(m->L[0])->engram < 0) read_engram(m, n);
}

// STBL_LENS: layer il + 1's mHC and ffn norm on res (lens_input), as its router reads them.
const float *DsRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    lens_input(m, il, res, n);
    return ds_of(m)->lens_xn;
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
        if (sm && ds_of(m)->ride_on && stbl_gemv_multi_hc(&ds_of(m)->ride, 2, sy, sw, ss, sr, s1, sxq, l.sh_w1.k, n, m->st)) {
            ds_of(m)->ride_on = false;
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
    stbl_hc_post_n(ds_of(m)->b_out, m->sub, ds_of(m)->b_in, ds_of(m)->post, ds_of(m)->comb, c.hc, c.dim, n, m->st);
}

void DsRecipe::final_hidden(stbl_model *m, int n) {
    const Cfg &c = m->c;
    if (!(m->fuse & 1) || (ds_of(m)->fuse_skip & 32) || !stbl_hc_pre_norm(m->xn, nullptr, m->t0, m->h, ds_of(m)->pre_mix, m->out_norm, c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->t0, m->h, ds_of(m)->pre_mix, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->xn, m->t0, m->out_norm, n, c.dim, c.eps, m->st);
    }
}

// Every layer's window ring; the kv source layers' compressed KV and index key rows (one per `ratio` positions; the index
// keys written only by the index source layers) and with ratio > 1 the compressor's half-block state; the draft blocks'
// the Engram history. (The draft blocks' window rings: DsDrafter::state.)
void DsRecipe::state(stbl_model *m, StateList &s) const {
    const Cfg &c = m->c;
    const size_t hd = ds_of(c)->head_dim;
    for (int il = 0; il < c.layers; il++) {
        DsLayer &d = *ds_of(m->L[il]);
        s.e.push_back({StateKind::kRing, il, d.win_kv, hd, ds_of(c)->window, 1, true, &d.undo_win});  // stbl_win_write saves rows
        if (d.comp_kv) {
            const int r = ds_of(c)->ratio[il], rows = m->ctx / r + 1;
            const size_t comp_w = ds_of(m)->kv_fp4 ? kDsCompKvFp4Floats : hd;
            const size_t idx_w = ds_of(m)->kv_fp4 ? kDsIdxKFp4Floats : (size_t)ds_of(c)->idim;
            s.e.push_back({StateKind::kAppend, il, d.comp_kv, comp_w, rows, r});
            s.e.push_back({StateKind::kAppend, il, d.idx_k, idx_w, rows, r, d.index_source});
        }
        if (d.comp_state_kv) {
            s.e.push_back({StateKind::kSlot, il, d.comp_state_kv, hd, ds_of(c)->ratio[il]});
            s.e.push_back({StateKind::kSlot, il, d.comp_state_sc, hd, ds_of(c)->ratio[il]});
        }
    }
    s.hist = &ds_of(m)->history;
}

// pre_mix / pre_ffn and h / res alternate between the layers' buffers.
uint32_t DsRecipe::graph_variant(const stbl_model *m, int il) const {
    return (ds_of(m)->pre_mix == ds_of(m)->pre_mix0) * 2 + (m->h == ds_of(m)->h0);
}

// stbl_block_test (test_layers.py): one layer (stage 0), Engram only (1), the layer without its Engram (2), the attention
// alone (3) or the MoE alone (4) at position pos; h: the stream [hc][dim], pre: pre_mix [hc] (3, 4: one row [dim] each way).
int DsRecipe::block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out,
                         float *pre_out, int stage) {
    const Cfg &c = m->c;
    const size_t n = (size_t)c.hc * c.dim;
    m->pos = pos;
    m->batch_n = 1;
    if (pos == 0) ds_of(m)->history.clear();
    if ((int)ds_of(m)->history.size() == pos) ds_of(m)->history.push_back((int64_t)ds_of(m)->token_map[token]);
    if ((int)ds_of(m)->history.size() != pos + 1) throw std::runtime_error("positions must be fed in order");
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
    CK(cudaMemcpyAsync(ds_of(m)->pre_mix, pre_in, (size_t)c.hc * 4, cudaMemcpyHostToDevice, m->st));
    if (ds_of(m->L[il])->engram >= 0 && stage != 2) {
        read_engram(m, 1);
        engram(m, il, 1);
    }
    if (stage != 1) block_front(m, il, 1), block_back(m, il, 1);
    CK(cudaStreamSynchronize(m->st));
    CK(cudaMemcpy(h_out, m->h, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(pre_out, ds_of(m)->pre_mix, (size_t)c.hc * 4, cudaMemcpyDeviceToHost));
    return 0;
}

std::unique_ptr<Recipe> deepseek_v41_recipe() { return std::make_unique<DsRecipe>(); }
