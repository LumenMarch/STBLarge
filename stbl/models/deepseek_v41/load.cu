// DeepSeek-V4.1's part of the load (core/recipe.h LoadStep; core/engine_load.cu calls DsRecipe::load at each step). Its
// buffers are spread over the steps so that each keeps its place in the allocation order of the load before the recipe
// split (scripts/generic_v1/load_order.cpp compares the order and the sizes). Not a compile unit: stbl/model.cu includes
// it inside the anonymous namespace, after models/deepseek_v41/recipe.cu.

// config.json (ckpt_meta.py's records): the core's fields of Cfg and DsCfg.
void ds_config(stbl_model *m, const CkptMeta &g) {
    m->ds = std::make_unique<DsState>();  // value-initialized (zeroed), as stbl_open's new stbl_model()
    m->c.ds = &m->ds->c;
    Cfg &c = m->c;
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.ds->heads = g.u32("num_attention_heads");
    c.ds->head_dim = g.u32("head_dim");
    c.ds->rope = g.u32("qk_rope_head_dim");
    c.ds->q_rank = g.u32("q_lora_rank");
    c.ds->o_rank = g.u32("o_lora_rank");
    c.ds->o_groups = g.u32("o_groups");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.ds->window = g.u32("sliding_window");
    c.ds->ih = g.u32("index_n_heads");
    c.ds->idim = g.u32("index_head_dim");
    c.ds->index_topk = g.u32("index_topk");
    c.ds->cand_layer = (int)g.u32("candidate_source_layer_id");
    c.ds->cand_blocks = g.u32("candidate_topk_blocks");
    c.ds->cand_block = g.u32("candidate_block_size");
    c.hc = g.u32("hc_mult");
    c.ds->sinkhorn = g.u32("hc_sinkhorn_iters");
    c.eps = g.f32("rms_norm_eps");
    c.ds->hc_eps = g.f32("hc_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    c.scratch = c.ds->heads * c.ds->head_dim;  // the attention's q and o rows
    for (uint64_t v : g.uints("compress_ratios")) c.ds->ratio.push_back((int)v);
    for (uint64_t v : g.uints("kv_source_layer_ids")) c.ds->kv_source.push_back((int)v);
    for (uint64_t v : g.uints("index_source_layer_ids")) c.ds->index_source.push_back((int)v);
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
}

// The rope tables, the Engram layout, the token embedding, the output head and norm, then every layer's weights (mHC,
// attention, compressor and indexer, router, shared expert, the routed experts' segment table, Engram) and state buffers
// (m->L has its c.layers entries).
void ds_weights(stbl_model *m, const CkptMeta &g) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const int ctx = m->ctx;
    m->ds->rope_plain = rope_table(c.ds->rope, ctx, 0, g.u32("rope_theta"), 1, 0, 0);
    m->ds->rope_comp = rope_table(c.ds->rope, ctx, g.f32("rope_scaling.original_max_position_embeddings"),
                              g.u32("compress_rope_theta"), g.f32("rope_scaling.factor"),
                              g.f32("rope_scaling.beta_fast"), g.f32("rope_scaling.beta_slow"));

    for (uint64_t v : g.uints("engram.layer_ids")) m->ds->eng_layers.push_back((int)v);
    m->ds->token_map = g.uints("engram.token_map");
    m->ds->primes = g.uints("engram.primes");
    m->ds->mult = g.uints("engram.multipliers");
    m->ds->eng_pad = g.u32("engram.pad_id");
    m->ds->eng_ngram = (int)(m->ds->mult.size() / m->ds->eng_layers.size());
    m->ds->eng_heads = (int)(m->ds->primes.size() / m->ds->eng_layers.size() / (m->ds->eng_ngram - 1));

    embed_open(m, need(f, "embed.weight"));
    m->head = upload(f, need(f, "head.weight"));
    m->out_norm = upload_f32(f, "norm.weight");
    m->ds->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].ds = &m->ds->layer_ds[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        const std::string b = "layers." + std::to_string(il) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int s = 0; s < 2; s++) {
            l.ds->hc_fn[s] = upload_f32(f, b + "hc_" + site[s] + "_fn");
            l.ds->hc_scale[s] = upload_f32(f, b + "hc_" + site[s] + "_scale");
            l.ds->hc_base[s] = upload_f32(f, b + "hc_" + site[s] + "_base");
            l.ds->norm[s] = upload_f32(f, b + site[s] + "_norm.weight");
        }
        l.ds->sinks = upload_f32(f, b + "attn.attn_sink");
        l.ds->q_norm = upload_f32(f, b + "attn.q_norm.weight");
        l.ds->kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        l.ds->wq_a = load_linear(f, b + "attn.wq_a");
        l.ds->wq_b = load_linear(f, b + "attn.wq_b");
        l.ds->wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        l.ds->wo_b = load_linear(f, b + "attn.wo_b");
        l.ds->kv_source = std::find(c.ds->kv_source.begin(), c.ds->kv_source.end(), il) != c.ds->kv_source.end();
        l.ds->index_source = std::find(c.ds->index_source.begin(), c.ds->index_source.end(), il) != c.ds->index_source.end();
        const int ratio = c.ds->ratio[il];
        if (l.ds->kv_source) {
            l.ds->comp_wkv = load_linear(f, b + "attn.compressor.wkv");
            l.ds->comp_norm = upload_f32(f, b + "attn.compressor.norm.weight");
            l.ds->idx_wk = load_linear(f, b + "attn.indexer.wk");
            l.ds->idx_k_norm = upload_f32(f, b + "attn.indexer.k_norm.weight");
            if (ratio > 1) {
                l.ds->comp_gate = load_linear(f, b + "attn.compressor.wgate");
                l.ds->comp_state_kv = dalloc((size_t)ratio * c.ds->head_dim);
                l.ds->comp_state_sc = dalloc((size_t)ratio * c.ds->head_dim);
                std::vector<float> ninf((size_t)ratio * c.ds->head_dim, -INFINITY);
                CK(cudaMemcpy(l.ds->comp_state_sc, ninf.data(), ninf.size() * 4, cudaMemcpyHostToDevice));
            }
            l.ds->comp_kv = dalloc((size_t)(ctx / ratio + 1) * c.ds->head_dim);
            l.ds->idx_k = dalloc((size_t)(ctx / ratio + 1) * c.ds->idim);
        }
        if (l.ds->index_source) {
            l.ds->idx_wq_b = load_linear(f, b + "attn.indexer.wq_b");
            l.ds->idx_proj = load_linear(f, b + "attn.indexer.weights_proj");
        }
        gate_bf16(l, f, b + "ffn.gate.weight", c.experts, c.dim);
        l.gate_b = upload_f32(f, b + "ffn.gate.bias");
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(f, l, "layers." + std::to_string(il) + ".", c.experts);
        auto eit = std::find(m->ds->eng_layers.begin(), m->ds->eng_layers.end(), il);
        if (eit != m->ds->eng_layers.end()) {
            l.ds->engram = (int)(eit - m->ds->eng_layers.begin());
            l.ds->eng_kv = load_linear(f, b + "engram.wkv");
            l.ds->eng_q = upload_f32(f, b + "engram.q_weight");
            l.ds->eng_k = upload_f32(f, b + "engram.k_weight");
            const StTensor &ew = need(f, b + "engram.embed.weight"), &es = need(f, b + "engram.embed.scale");
            if (ew.type != DT_F8_E4M3 || es.type != DT_F8_E8M0 || ew.dims[0] != 256 || es.dims[0] != 8 ||
                ew.dims[1] != es.dims[1])
                throw std::runtime_error("unexpected Engram table in layer " + std::to_string(il));
            RowTable &t = l.ds->eng_rows;  // 256 bytes of E4M3 values and 8 of E8M0 scales per row
            t.off[0] = ew.offset, t.off[1] = es.offset, t.bytes[0] = 256, t.bytes[1] = 8;
            t.fd[0] = f.fd[ew.shard], t.fd[1] = f.fd[es.shard];
            t.shard[0] = (int)ew.shard, t.shard[1] = (int)es.shard;
        }
        l.ds->win_kv = dalloc((size_t)c.ds->window * c.ds->head_dim);
    }
}

void DsRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    const Cfg &c = m->c;
    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.scratch, NP = kMaxPos;
    switch (step) {
    case LoadStep::kConfig:
        ds_config(m, g);
        break;
    case LoadStep::kWeights:
        ds_weights(m, g);
        break;
    case LoadStep::kFiles:  // STBL_ENG_DIRECT: the Engram rows through the O_DIRECT descriptors
        if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) m->ds->eng_direct = atoi(ed);
        if (m->ds->eng_direct && m->direct)
            for (int il : m->ds->eng_layers)
                for (int r = 0; r < 2; r++) m->L[il].ds->eng_rows.dfd[r] = m->rfd[m->L[il].ds->eng_rows.shard[r]];
        break;
    case LoadStep::kRows: {  // the Engram rows' staging and (STBL_ENGRAM_URING, default on) their io_uring ring
        if ((m->ds->eng_ngram - 1) * m->ds->eng_heads > 64) throw std::runtime_error("too many engram rows per layer");
        CK(cudaMallocHost(&m->ds->eng_stage, (size_t)kMaxPos * std::max<size_t>(m->ds->eng_layers.size(), 1) * 64 * 264));
        CK(cudaMalloc(&m->ds->eng_raw, (size_t)kMaxPos * 64 * 264));
        const char *eu = getenv("STBL_ENGRAM_URING");
        if (!m->ds->eng_layers.empty() && (!eu || !eu[0] || atoi(eu))) {
            RowRing &rr = m->ds->eng_ring;
            rr.ur = std::make_unique<Uring>();
            ring_setup(*rr.ur, (unsigned)(kMaxPos * m->ds->eng_layers.size() * 64 * 2));
            rr.left.assign(m->ds->eng_layers.size(), 0);
            if ((m->ds->eng_direct & 2) && m->direct && m->dio_align >= 256) {  // a row or its scales span at most 2 blocks
                rr.cp.resize(kMaxPos * m->ds->eng_layers.size() * 64 * 2);
                rr.dio = (uint8_t *)aligned_alloc(4096, (rr.cp.size() * 2 * m->dio_align + 4095) / 4096 * 4096);
            }
        }
        break;
    }
    case LoadStep::kStream:  // mHC's coefficients
        m->ds->pre_mix = dalloc(NP * c.hc); m->ds->pre_attn = dalloc(NP * c.hc); m->ds->pre_ffn = dalloc(NP * c.hc);
        m->ds->post = dalloc(NP * c.hc); m->ds->comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kScratch:  // the attention's
        m->ds->qr = dalloc(NP * c.ds->q_rank); m->ds->q = dalloc(NP * qd);
        m->ds->o = dalloc(NP * qd);
        m->ds->kvs = dalloc(NP * c.ds->head_dim); m->ds->compk = dalloc(NP * c.ds->head_dim); m->ds->compg = dalloc(NP * c.ds->head_dim);
        m->ds->low = dalloc(NP * c.ds->o_groups * c.ds->o_rank);
        m->ds->idx_q = dalloc(NP * c.ds->ih * c.ds->idim); m->ds->idx_w = dalloc(NP * c.ds->ih); m->ds->idx_score = dalloc(m->ctx);
        break;
    case LoadStep::kSwitches:
        if (const char *ab = getenv("STBL_ATTN_BATCH"); ab && ab[0]) m->ds->attn_batch = atoi(ab) != 0;
        if (const char *fs = getenv("STBL_FUSE_SKIP"); fs && fs[0]) m->ds->fuse_skip = atoi(fs);
        if (const char *hf = getenv("STBL_HC_FUSE"); hf && hf[0]) m->ds->hc_fuse = atoi(hf) != 0;
        if (const char *hr = getenv("STBL_HC_RIDE"); hr && hr[0]) m->ds->hc_ride = atoi(hr) & 255;
        m->ds->xq2 = dalloc(NP * c.ds->q_rank);
        m->ds->pre_mix0 = m->ds->pre_mix, m->ds->h0 = m->h;
        break;
    case LoadStep::kLookahead:  // STBL_LENS (default on): the lens's buffers
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) m->ds->lens = atoi(ln) != 0;
        if (m->ds->lens) {
            m->ds->lens_pre = dalloc(NP * c.hc), m->ds->lens_post = dalloc(NP * c.hc), m->ds->lens_comb = dalloc(NP * c.hc * c.hc);
            m->ds->lens_t0 = dalloc(NP * c.dim), m->ds->lens_xn = dalloc(NP * c.dim);
        }
        break;
    case LoadStep::kLate:  // Engram's values and keys
        m->ds->eng_vals = dalloc(NP * 64 * 256); m->ds->eng_kv = dalloc(NP * (c.hc + 1) * c.dim);
        break;
    case LoadStep::kLate2:  // the attention's picks and the indexer's switches and batch buffers
        CK(cudaMalloc(&m->ds->attn_idx, NP * (c.ds->window + c.ds->index_topk + 8) * sizeof(int)));
        CK(cudaMalloc(&m->ds->picks, NP * c.ds->index_topk * sizeof(int)));
        if (const char *v = getenv("STBL_IDX_BATCH"); v && v[0]) m->ds->idx_batch = atoi(v) != 0;
        if (const char *v = getenv("STBL_IDX_SHARE"); v && v[0]) m->ds->idx_share = atoi(v) != 0;
        if (c.ds->idim != 128) m->ds->idx_batch = false;  // stbl_pf_index_score's width
        if (const char *v = getenv("STBL_IDX_CAND"); v && v[0]) m->ds->idx_cand = atoi(v) != 0;
        // fewer kept keys than picks possible past the threshold: the masked full row
        if ((int64_t)(c.ds->cand_blocks - 1) * c.ds->cand_block + 1 < c.ds->index_topk) m->ds->idx_cand = false;
        if (m->ds->idx_batch && m->ds->attn_batch) {
            m->ds->ib_score = dalloc(NP * ((size_t)m->ctx + 8));
            CK(cudaMalloc(&m->ds->ib_nd, (size_t)c.layers * 2 * NP * sizeof(int)));
            CK(cudaMallocHost(&m->ds->ib_nh, (size_t)c.layers * 2 * NP * sizeof(int)));
            if (c.ds->cand_layer >= 0 && m->ctx > (int64_t)c.ds->cand_blocks * c.ds->cand_block) {
                m->ds->ib_ldk = (size_t)m->ctx / c.ds->cand_block + 8;
                CK(cudaMalloc(&m->ds->ib_keep, NP * m->ds->ib_ldk));
                m->ds->ib_bs = dalloc(NP * m->ds->ib_ldk);
                CK(cudaMalloc(&m->ds->ib_nb, NP * sizeof(int)));
                CK(cudaMalloc(&m->ds->ib_cpicks, NP * c.ds->cand_blocks * sizeof(int)));
            }
        }
        break;
    case LoadStep::kGuess0:  // the guess's stream and its experts' sum
        m->ds->sp_res = dalloc(NP * n);
        m->ds->sp_sub = dalloc(NP * c.dim);
        break;
    case LoadStep::kGuess1:  // the guess's mHC coefficients
        m->ds->sp_pre_attn = dalloc(NP * c.hc), m->ds->sp_pre_ffn = dalloc(NP * c.hc), m->ds->sp_post = dalloc(NP * c.hc);
        m->ds->sp_comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kGuess2:  // the guess's attention picks
        CK(cudaMalloc(&m->ds->sp_picks, NP * c.ds->index_topk * sizeof(int)));
        break;
    }
}
