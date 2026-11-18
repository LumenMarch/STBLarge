// split_engine.py: stbl/model.cu lines 4206-4311, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

void load_dspark(stbl_model *m, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    m->ds->D.resize(3);
    m->ds->draft_ds.resize(3);
    for (int s = 0; s < 3; s++) m->ds->D[s].ds = &m->ds->draft_ds[s];
    const char *res = getenv("STBL_DRAFT_RESIDENT");  // 1: the routed experts resident; else read into the expert cache
    if (res && res[0] && atoi(res)) CK(cudaMalloc(&m->ds->ds_exp, (size_t)3 * kDsExperts * slot));
    for (int s = 0; s < 3; s++) {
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
        gate_bf16(l, f, b + "ffn.gate.weight", kDsExperts, c.dim);
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        if ((int)l.bias_h.size() != kDsExperts) throw std::runtime_error("unexpected draft expert count");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(f, l, b, kDsExperts);
        for (int p = 0; p < 3; p++)
            if (l.exp_bytes[p] != m->L[0].exp_bytes[p]) throw std::runtime_error("draft experts differ in size");
        l.ds->win_kv = dalloc((size_t)c.ds->window * c.ds->head_dim);
        if (!m->ds->ds_exp) continue;
        uint8_t *raw;  // one part's codes and scales, repacked into the slot
        CK(cudaMalloc(&raw, l.exp_bytes[0] / 17 * 16 + l.exp_bytes[0] / 17));
        uint64_t at = 0;
        for (int p = 0; p < 3; p++) {
            const uint64_t blocks = l.exp_bytes[p] / 17;
            for (int x = 0; x < kDsExperts; x++) {
                const Layer::ExpSrc &src = l.exp_src[p][x];
                if (m->mx_split) {  // as read
                    uint8_t *dst = m->ds->ds_exp + ((size_t)s * kDsExperts + x) * slot + at;
                    CK(cudaMemcpy(dst, f.map[src.shard] + src.w, blocks * 16, cudaMemcpyHostToDevice));
                    CK(cudaMemcpy(dst + blocks * 16, f.map[src.shard] + src.s, blocks, cudaMemcpyHostToDevice));
                    continue;
                }
                CK(cudaMemcpy(raw, f.map[src.shard] + src.w, blocks * 16, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(raw + blocks * 16, f.map[src.shard] + src.s, blocks, cudaMemcpyHostToDevice));
                if (stbl_mxfp4_pack(m->ds->ds_exp + ((size_t)s * kDsExperts + x) * slot + at, raw, raw + blocks * 16, blocks, 0) != 0)
                    throw std::runtime_error("draft expert repacking failed");
            }
            at += l.exp_bytes[p];
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(raw));
    }
    m->ds->ds_proj = load_linear(f, "mtp.0.main_proj");
    m->ds->ds_main_norm = upload_f32(f, "mtp.0.main_norm.weight");
    m->ds->ds_norm = upload_f32(f, "mtp.2.norm.weight");
    m->ds->ds_mk_embd = upload(f, need(f, "mtp.2.markov_head.embed.weight"));
    m->ds->ds_mk_head = upload(f, need(f, "mtp.2.markov_head.head.weight"));
    m->ds->ds_conf = host_f32(f, "mtp.2.confidence_head.proj.weight");
    if (m->ds->ds_conf.size() != (size_t)c.dim + 256) throw std::runtime_error("unexpected draft confidence head");
    m->ds->mh = dalloc((size_t)kMaxPos * 3 * c.dim);
    m->ds->ds_mx = dalloc((size_t)kMaxPos * c.dim);
    m->ds->ds_emb = dalloc(256);
    m->ds->ds_bias = dalloc(c.vocab);
    m->ds->ds_embs = dalloc((size_t)kMaxPos * 256), m->ds->ds_pv = dalloc(256), m->ds->ds_pv2 = dalloc(256);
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
