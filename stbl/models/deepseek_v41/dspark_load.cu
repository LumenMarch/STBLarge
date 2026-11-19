// split_engine.py: stbl/model.cu lines 4206-4311, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The DSpark draft head's shape from config.json's dspark_* keys (DeepSeek-V4.1-Flash: a block of 5, noise token 128799,
// target layers 37 / 38 / 39, 128 experts, top 3, 3 blocks, markov rank 256; scripts/generic_v1/draft_cfg.cpp checks them).
DsDraftCfg ds_draft_cfg(const CkptMeta &g) {
    DsDraftCfg d;
    d.block = (int)g.u32("dspark_block_size");
    d.noise = (int)g.u32("dspark_noise_token_id");
    for (uint64_t v : g.uints("dspark_target_layer_ids")) d.targets.push_back((int)v);
    d.experts = (int)g.u32("dspark_n_routed_experts");
    d.topk = (int)g.u32("dspark_num_experts_per_tok");
    d.blocks = (int)g.u32("num_nextn_predict_layers");
    d.rank = (int)g.u32("dspark_markov_rank");
    const int layers = (int)g.u32("num_hidden_layers");
    if (d.block < 1 || d.block + 1 > kMaxPos) throw std::runtime_error("dspark_block_size: a block and its token must fit a forward");
    if (d.targets.empty() || d.blocks < 1 || d.topk < 1 || d.topk > d.experts || d.rank < 1)
        throw std::runtime_error("unexpected dspark_* config");
    for (int t : d.targets)
        if (t < 0 || t >= layers) throw std::runtime_error("dspark_target_layer_ids out of range");
    return d;
}

void load_dspark(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const DsDraftCfg &dc = m->ds->dc = ds_draft_cfg(g);
    m->ds->D.resize(dc.blocks);
    m->ds->draft_ds.resize(dc.blocks);
    for (int s = 0; s < dc.blocks; s++) m->ds->D[s].ds = &m->ds->draft_ds[s];
    const char *res = getenv("STBL_DRAFT_RESIDENT");  // 1: the routed experts resident; else read into the expert cache
    if (res && res[0] && atoi(res)) CK(cudaMalloc(&m->ds->ds_exp, (size_t)dc.blocks * dc.experts * slot));
    for (int s = 0; s < dc.blocks; s++) {
        Layer &l = m->ds->D[s];
        const std::string b = "mtp." + std::to_string(s) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int k = 0; k < 2; k++) {
            l.ds->hc_fn[k] = upload_f32(f, b + "hc_" + site[k] + "_fn");
            l.ds->hc_scale[k] = upload_f32(f, b + "hc_" + site[k] + "_scale");
            l.ds->hc_base[k] = upload_f32(f, b + "hc_" + site[k] + "_base");
            l.ds->norm[k] = upload_f32(f, b + site[k] + "_norm.weight");
        }
        l.ds->sinks = upload_f32(f, b + "attn.attn_sink");
        l.ds->q_norm = upload_f32(f, b + "attn.q_norm.weight");
        l.ds->kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        l.ds->wq_a = load_linear(f, b + "attn.wq_a");
        l.ds->wq_b = load_linear(f, b + "attn.wq_b");
        l.ds->wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        l.ds->wo_b = load_linear(f, b + "attn.wo_b");
        gate_bf16(l, f, b + "ffn.gate.weight", dc.experts, c.dim);
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        if ((int)l.bias_h.size() != dc.experts) throw std::runtime_error("unexpected draft expert count");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(f, l, b, dc.experts);
        if (!same_layout(l.xs, m->L[0].xs)) throw std::runtime_error("draft experts differ in size");
        l.xop = &kDsExpertOp;
        l.ds->win_kv = dalloc((size_t)c.ds->window * c.ds->head_dim);
        if (!m->ds->ds_exp) continue;
        for (int p = 0; p < l.xs.nseg; p++) {
            const ExpSeg &g = l.xs.seg[p];
            for (int x = 0; x < dc.experts; x++) {
                const ExpSrc &src = l.xs.src[p][x];
                uint8_t *dst = m->ds->ds_exp + ((size_t)s * dc.experts + x) * slot;  // as read
                CK(cudaMemcpy(dst + g.at, f.map[src.shard] + src.w, g.bytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(dst + g.scale_at, f.map[src.shard] + src.s, g.bytes / g.sdiv, cudaMemcpyHostToDevice));
            }
        }
        CK(cudaDeviceSynchronize());
    }
    m->ds->ds_proj = load_linear(f, "mtp.0.main_proj");
    if (m->ds->ds_proj.k != (int)(dc.targets.size() * c.dim)) throw std::runtime_error("draft main_proj does not read the target layers");
    m->ds->ds_main_norm = upload_f32(f, "mtp.0.main_norm.weight");
    const std::string last = "mtp." + std::to_string(dc.blocks - 1) + ".";  // the head after the last block
    m->ds->ds_norm = upload_f32(f, last + "norm.weight");
    m->ds->ds_mk_embd = upload(f, need(f, last + "markov_head.embed.weight"));
    m->ds->ds_mk_head = upload(f, need(f, last + "markov_head.head.weight"));
    m->ds->ds_conf = host_f32(f, last + "confidence_head.proj.weight");
    if (m->ds->ds_conf.size() != (size_t)c.dim + dc.rank) throw std::runtime_error("unexpected draft confidence head");
    m->ds->mh = dalloc((size_t)kMaxPos * dc.targets.size() * c.dim);
    m->ds->ds_mx = dalloc((size_t)kMaxPos * c.dim);
    m->ds->ds_emb = dalloc(dc.rank);
    m->ds->ds_bias = dalloc(c.vocab);
    m->ds->ds_embs = dalloc((size_t)kMaxPos * dc.rank), m->ds->ds_pv = dalloc(256), m->ds->ds_pv2 = dalloc(256);
    m->ds->ds_top2 = dalloc(2 * kMaxPos);
    CK(cudaMalloc(&m->ds->ds_ids, kMaxPos * sizeof(int)));
    CK(cudaMalloc(&m->ds->ds_pi, 256 * sizeof(int)));
    if (const char *h8 = getenv("STBL_DS_HEAD8"); !h8 || !h8[0] || atoi(h8)) {  // the draft's output head in FP8 (=0: BF16)
        if (head6_make(m, 2)) {  // STBL_HEAD_MX6=2: MXFP6 instead
            m->ds->ds_head6 = m->head6;
        } else {
            CK(cudaMalloc(&m->ds->ds_head8, (size_t)c.vocab * c.dim));
            CK(cudaMalloc(&m->ds->ds_head8_s, (size_t)c.vocab / 32 * (c.dim / 32)));
            stbl_quant_fp8_tiles(m->ds->ds_head8, m->ds->ds_head8_s, m->head, c.vocab, c.dim, m->st);
        }
        CK(cudaStreamSynchronize(m->st));
        // STBL_DS_SCREEN=1: the drafts' head scored by an MXFP4 copy of the FP8 copy, exact (FP8) on the rows within
        // STBL_DS_SCREEN_C (default 0.1) times their error bound of the top two; =2 also counts the drafts where the full
        // FP8 head picks otherwise
        const char *dse = getenv("STBL_DS_SCREEN");
        if (const int ds = dse && dse[0] ? atoi(dse) : 1; ds) {
            if (const char *sc = getenv("STBL_DS_SCREEN_C"); sc && sc[0]) m->ds->ds_screen_c = (float)atof(sc);
            CK(cudaMalloc(&m->ds->ds_q4, (size_t)c.vocab * c.dim / 2));
            CK(cudaMalloc(&m->ds->ds_q4_s, (size_t)c.vocab * (c.dim / 32)));
            m->ds->ds_cb = dalloc(c.vocab), m->ds->ds_xnorm = dalloc(kMaxPos);
            CK(cudaMalloc(&m->ds->ds_scr, stbl_ds_screen_scratch(kScreenCap)));
            CK(cudaMalloc(&m->ds->ds_cnt, kMaxPos * sizeof(int)));
            const void *hq = m->ds->ds_head6 ? (const void *)m->ds->ds_head6 : m->ds->ds_head8, *hs = m->ds->ds_head6 ? nullptr : m->ds->ds_head8_s;
            stbl_quant_mx4(m->ds->ds_q4, m->ds->ds_q4_s, hq, hs, c.vocab, c.dim, m->st);
            stbl_ds_bound(m->ds->ds_cb, hq, hs, m->ds->ds_q4, m->ds->ds_q4_s, c.vocab, c.dim, m->st);
            if (ds == 2) {
                m->ds->ds_chk = dalloc((size_t)kMaxPos * c.vocab);
                CK(cudaMalloc(&m->ds->ds_chk_id, 4 * sizeof(int)));
            }
            CK(cudaStreamSynchronize(m->st));
        }
    }
    m->ds->dspark = true;
}
