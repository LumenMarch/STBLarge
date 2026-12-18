// split_engine.py: stbl/model.cu lines 4206-4311, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The DSpark draft head's shape from config.json's dspark_* keys (DeepSeek-V4.1-Flash: a block of 5, noise token 128799,
// target layers 37 / 38 / 39, 128 experts, top 3, 3 blocks, markov rank 256; a host-only check confirms them).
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

// The DSpark draft head (STBL_DSPARK): its blocks, the main projection and norm of the target layers' inputs, the markov
// and confidence heads after the last block (the core makes the draft output head: draft_head_init).
std::unique_ptr<Drafter> load_dspark(stbl_model *m, const CkptMeta &g, uint64_t slot) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const DsDraftCfg &dc = ds_of(m)->dc = ds_draft_cfg(g);
    ds_of(m)->D.resize(dc.blocks);
    ds_of(m)->draft_ds.resize(dc.blocks);
    for (int s = 0; s < dc.blocks; s++) ds_of(m)->D[s].rl = &ds_of(m)->draft_ds[s];
    const char *res = getenv("STBL_DRAFT_RESIDENT");  // 1: the routed experts resident; else read into the expert cache
    if (res && res[0] && atoi(res)) CK(cudaMalloc(&ds_of(m)->ds_exp, (size_t)dc.blocks * dc.experts * slot));
    for (int s = 0; s < dc.blocks; s++) {
        Layer &l = ds_of(m)->D[s];
        const std::string b = "mtp." + std::to_string(s) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int k = 0; k < 2; k++) {
            ds_of(l)->hc_fn[k] = upload_f32(f, b + "hc_" + site[k] + "_fn");
            ds_of(l)->hc_scale[k] = upload_f32(f, b + "hc_" + site[k] + "_scale");
            ds_of(l)->hc_base[k] = upload_f32(f, b + "hc_" + site[k] + "_base");
            ds_of(l)->norm[k] = upload_f32(f, b + site[k] + "_norm.weight");
        }
        ds_of(l)->sinks = upload_f32(f, b + "attn.attn_sink");
        ds_of(l)->q_norm = upload_f32(f, b + "attn.q_norm.weight");
        ds_of(l)->kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        ds_of(l)->wq_a = load_linear(f, b + "attn.wq_a");
        ds_of(l)->wq_b = load_linear(f, b + "attn.wq_b");
        ds_of(l)->wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        ds_of(l)->wo_b = load_linear(f, b + "attn.wo_b");
        gate_bf16(l, f, b + "ffn.gate.weight", dc.experts, c.dim);
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        if ((int)l.bias_h.size() != dc.experts) throw std::runtime_error("unexpected draft expert count");
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(m, f, l, b, dc.experts, c.layers + s);
        if (!same_layout(l.xs, m->L[0].xs)) throw std::runtime_error("draft experts differ in size");
        l.xop = &kDsExpertOp;
        ds_of(l)->win_kv = dalloc((size_t)ds_of(c)->window * ds_of(c)->head_dim);
        if (!ds_of(m)->ds_exp) continue;
        for (int p = 0; p < l.xs.nseg; p++) {
            const ExpSeg &g = l.xs.seg[p];
            for (int x = 0; x < dc.experts; x++) {
                const ExpSrc &src = l.xs.src[p][x];
                uint8_t *dst = ds_of(m)->ds_exp + ((size_t)s * dc.experts + x) * slot;  // as read
                const std::string what = b + "expert " + std::to_string(x) + " segment " + std::to_string(p);
                stbl_upload_range(dst + g.at, f, src.shard, src.w, g.bytes, what.c_str());
                if (g.sdiv) stbl_upload_range(dst + g.scale_at, f, src.shard, src.s, g.bytes / g.sdiv, (what + " scales").c_str());
            }
        }
        CK(cudaDeviceSynchronize());
    }
    ds_of(m)->ds_proj = load_linear(f, "mtp.0.main_proj");
    if (ds_of(m)->ds_proj.k != (int)(dc.targets.size() * c.dim)) throw std::runtime_error("draft main_proj does not read the target layers");
    ds_of(m)->ds_main_norm = upload_f32(f, "mtp.0.main_norm.weight");
    const std::string last = "mtp." + std::to_string(dc.blocks - 1) + ".";  // the head after the last block
    ds_of(m)->ds_norm = upload_f32(f, last + "norm.weight");
    ds_of(m)->ds_mk_embd = upload(f, need(f, last + "markov_head.embed.weight"));
    ds_of(m)->ds_mk_head = upload(f, need(f, last + "markov_head.head.weight"));
    ds_of(m)->ds_conf = host_f32(f, last + "confidence_head.proj.weight");
    if (ds_of(m)->ds_conf.size() != (size_t)c.dim + dc.rank) throw std::runtime_error("unexpected draft confidence head");
    ds_of(m)->mh = dalloc((size_t)kMaxPos * dc.targets.size() * c.dim);
    ds_of(m)->ds_mx = dalloc((size_t)kMaxPos * c.dim);
    ds_of(m)->ds_emb = dalloc(dc.rank);
    ds_of(m)->ds_bias = dalloc(c.vocab);
    ds_of(m)->dspark = true;
    if (const char *mc = getenv("STBL_DS_MK_CACHE"); !mc || !mc[0]) {  // DeepSeek-V4.1-Flash's recipe default
        setenv("STBL_DS_MK_CACHE", "1", 1);
        fprintf(stderr, "stbl: STBL_DS_MK_CACHE: 1 (DeepSeek-V4.1-Flash's recipe default, not set; a value set is used as is)\n");
    }
    std::unique_ptr<DsDrafter> d;
    if (const char *mc = getenv("STBL_DS_MK_CACHE"); mc && mc[0] && atoi(mc)) {  // the bias vectors of recent context tokens kept
        const int cap = (int)std::max<size_t>(1, (size_t)c.vocab * dc.rank * 2 / ((size_t)c.vocab * 4));  // the markov head's bytes
        fprintf(stderr, "stbl: STBL_DS_MK_CACHE=%d: the markov bias of the last %d draft-context tokens kept on the device (%.1f MiB), "
                "a kept token's bias not recomputed%s\n", atoi(mc), cap, (double)cap * c.vocab * 4 / (1 << 20),
                atoi(mc) == 2 ? "; every hit also recomputed and compared" : "");
        d = std::make_unique<DsDrafterMk>(ds_of(m), cap, c.vocab, atoi(mc) == 2);
    } else {
        d = std::make_unique<DsDrafter>(ds_of(m));
    }
    d->heat.open(m);
    return d;
}
