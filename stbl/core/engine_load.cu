// split_engine.py: stbl/model.cu lines 4593-5191, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// generic: mixed
void load(stbl_model *m, const char *path, int ctx, int slots) {
    // eager module loading: no kernel's first launch waits for the device under lazy loading
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    // and a hardware queue per stream: a stream must not hold up the read copies of a stream that would share its queue
    // (18+ streams with the io_uring copy streams; 8 queues by default)
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32", 0);
    const size_t uploaded0 = g_uploaded;  // this load's resident weights (stbl_model::resident)
    m->ds = std::make_unique<DsState>();  // value-initialized (zeroed), as stbl_open's new stbl_model()
    m->c.ds = &m->ds->c;
    std::string e;
    std::string dir = path;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    m->recipe = make_recipe(dir);
    if (!m->f.open(dir, e)) throw std::runtime_error(e);
    const StDir &f = m->f;
    CkptMeta g;  // config.json and the Engram layout (safetensors.cpp)
    if (!g.open(dir, e)) throw std::runtime_error(e);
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
    c.router = m->recipe->router(g);
    c.xw = m->recipe->expert_width(m);
    if (!c.xw) c.xw = c.dim;
    if (c.router.n_group != 1 || c.router.topk_group != 1) throw std::runtime_error("grouped expert selection is not supported");
    if (c.router.fn != ScoreFn::kSqrtSoftplus) throw std::runtime_error("no kernel for the router's score function");
    for (uint64_t v : g.uints("compress_ratios")) c.ds->ratio.push_back((int)v);
    for (uint64_t v : g.uints("kv_source_layer_ids")) c.ds->kv_source.push_back((int)v);
    for (uint64_t v : g.uints("index_source_layer_ids")) c.ds->index_source.push_back((int)v);
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
    m->ctx = ctx;
    // the compute stream at the highest priority: work on the copy streams only takes the SMs it leaves
    int prio_lo, prio_hi;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&m->st, cudaStreamNonBlocking, prio_hi));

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

    const StTensor &emb = need(f, "embed.weight");
    if (emb.type != DT_BF16 || emb.dims[0] != (uint64_t)c.dim) throw std::runtime_error("unexpected token embedding");
    const char *er = getenv("STBL_EMBED_RESIDENT");  // set and not 0: the whole table on the GPU
    if (er && er[0] && strcmp(er, "0")) {
        m->embed = upload(f, emb);
    } else {
        m->emb.fd[0] = f.fd[emb.shard], m->emb.shard[0] = emb.shard, m->emb.off[0] = emb.offset, m->emb.bytes[0] = c.dim * 2;
        CK(cudaMalloc(&m->embed, (size_t)kMaxPos * c.dim * 2));
        CK(cudaMallocHost(&m->emb_stage, (size_t)kMaxPos * c.dim * 2));
    }
    m->head = upload(f, need(f, "head.weight"));
    m->out_norm = upload_f32(f, "norm.weight");
    m->L.resize(c.layers);
    m->ds->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].ds = &m->ds->layer_ds[il];
    uint64_t expert_bytes = 0;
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
        expert_bytes = std::max(expert_bytes, expert_srcs(f, l, "layers." + std::to_string(il) + ".", c.experts));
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
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        l.kind = m->recipe->layer_kind(m, il);
        if (l.kind == LayerKind::kDense) {  // the core's look-ahead and guesses target the next layer as an MoE layer
            if (il > 0 && m->L[il - 1].kind != LayerKind::kDense)
                throw std::runtime_error("layer " + std::to_string(il) + ": a dense layer after an MoE layer is not run by the core");
            continue;
        }
        check_layout(l.xs, "layer " + std::to_string(il));
        l.xop = &m->recipe->expert_op(il);
        // moe() has the branches for the other forms (core/expert_store.h); the stall-time wave (STBL_WAVE), the guesses'
        // approximate sums and the prefill's batch do not yet: two matrices and weights on the outputs are refused until they
        // do, as are experts at another width than the model's (the routed sum is added to the shared FFN's output at one
        // width: LatentMoE's up-projection has no hook yet)
        const std::string at = "layer " + std::to_string(il) + ": ";
        if (l.xop->matrices != l.xs.matrices || (l.xop->matrices != 2 && l.xop->matrices != 3))
            throw std::runtime_error(at + "the experts' segment table and their arithmetic disagree on the matrices");
        if (l.xop->at != c.router.at) throw std::runtime_error(at + "the routing rule and the experts' arithmetic disagree on where the weights go");
        if (l.xop->matrices == 2) throw std::runtime_error(at + "experts with gate and up in one matrix are not run by the core's loops yet");
        if (l.xop->at == WeightAt::kOnOutput)
            throw std::runtime_error(at + "routing weights on the experts' outputs are not run by the core's loops yet");
        if (c.xw != c.dim) throw std::runtime_error(at + "experts at another width than the model's (LatentMoE) are not run by the core yet");
    }
    const char *dsp = getenv("STBL_DSPARK");  // set and not 0: the draft head too
    if (dsp && dsp[0] && strcmp(dsp, "0")) {  // before the cache is sized from free memory
        m->drafter = m->recipe->drafter(m, g, expert_bytes);
        if (!m->drafter) throw std::runtime_error(std::string("STBL_DSPARK: ") + m->recipe->name() + " has no draft head");
        draft_head_init(m);
        const DraftCalib &k = m->drafter->cal;  // the conf auto rule's priors
        m->dc_b = k.dc_b, m->dc_hm = k.dc_hm, m->dc_m = k.dc_m, m->rt_tok = k.rt_tok, m->rt_sec = k.rt_sec;
    }
    for (Layer &l : m->L) m->xg.push_back({&l.xs, c.experts, false});  // the expert groups: the layers, the drafter's
    if (m->drafter)
        for (const ExpertGroup &x : m->drafter->groups(m)) m->xg.push_back(x);
    for (const ExpertGroup &x : m->xg)
        if (x.experts > c.experts) throw std::runtime_error("a draft expert group larger than a layer's");  // ev_freq's stride
    {  // STBL_DS_NOWAIT: the drafter's groups, when they are in the cache and of one size
        int stride = 0;
        bool ok = m->xg.size() > (size_t)c.layers;
        for (size_t g = c.layers; g < m->xg.size(); g++) {
            if (m->xg[g].resident || (stride && m->xg[g].experts != stride)) ok = false;
            stride = m->xg[g].experts;
        }
        m->nw_stride = ok ? stride : 0;
    }
    const char *hs = getenv("STBL_HEAD_SCREEN");
    m->head_screen = hs && hs[0] ? atoi(hs) : m->dh.head8 || m->dh.head6 ? 1 : 0;
    if (m->head_screen) head_screen_init(m);  // so is its FP8 copy when the draft has none
    if (const char *pl = getenv("STBL_PREFILL_LAYERWISE"); !pl || !pl[0] || atoi(pl)) {  // buffers: borrowed slots (prefill.cuh)
        m->lwp = new PfState();
        PfState &p = *m->lwp;
        auto env = [](const char *k, int d) {
            const char *v = getenv(k);
            return v && v[0] ? atoi(v) : d;
        };
        p.cap = std::max(1, std::min(env("STBL_PREFILL_MAX", 16384), ctx));
        p.sub = std::max(8, std::min(env("STBL_PF_SUB", 256), p.cap));
        p.pool_n = env("STBL_PF_POOL", 1024);
        p.lazy = env("STBL_PF_LAZY", 1);
        p.ahead = env("STBL_PF_AHEAD", 512);
        p.tr = env("STBL_PF_TR", 2) == 1 ? 1 : 2;
        p.min_n = env("STBL_PF_MIN", 64);
        p.keep = env("STBL_PF_KEEP", 64);
        p.all_n = env("STBL_PF_ALL", 0);
        p.retain = env("STBL_PF_RETAIN", 1);
        p.par = std::max(1, env("STBL_PF_PAR", 8));
        p.timing = env("STBL_PF_TIMING", 0);
        if (const char *d = getenv("STBL_PF_DUMP"); d && d[0] && !(p.dump = fopen(d, "wb"))) throw std::runtime_error("cannot open STBL_PF_DUMP");
        if (m->L[0].kind == LayerKind::kDense)
            throw std::runtime_error("the layer-wise prefill does not run dense layers yet: STBL_PREFILL_LAYERWISE=0");
        pf_alloc(m, p, p.cap, nullptr);  // counts only
        fprintf(stderr, "stbl: layer-wise prefill: %d positions per pass, up to %.2f GiB borrowed from the expert cache\n", p.cap,
                p.bytes / (double)(1 << 30));
    }
    {  // STBL_NURSERY: pinned slots in chunks of 16 (large pinned blocks can stall on GB10), before the cache takes the rest
        const char *nv = getenv("STBL_NURSERY"), *ur = getenv("STBL_URING");
        const int want = nv && nv[0] ? std::max(0, atoi(nv)) : 0;  // default off (milestone 13-sample A/B); 64: nurs4 / nurs5
        bool same = !ur || !ur[0] || atoi(ur);
        same = same && m->L[0].xs.nseg == 3;  // three matrices with their scales
        for (int p = 0; same && p < 3; p++) same = m->L[0].xs.seg[p].sdiv > 0;
        for (int il = 1; il < c.layers; il++) same = same && same_layout(m->L[il].xs, m->L[0].xs);
        if (want > 0 && !same && nv && nv[0]) fprintf(stderr, "stbl: STBL_NURSERY needs io_uring, the checkpoint layout and equal experts: off\n");
        if (want > 0 && same) {
            const ExpertLayout &xs = m->L[0].xs;
            m->nur_slot_bytes = xs.slot + kAlign;
            for (int p = 0; p < 3; p++) m->nur_slot_bytes += (xs.seg[p].bytes / xs.seg[p].sdiv + 2 * kAlign - 1) & ~(kAlign - 1);
            m->nur.resize(want);
            for (int s0 = 0; s0 < want; s0 += 16) {
                const int k = std::min(16, want - s0);
                uint8_t *chunk;
                CK(cudaMallocHost(&chunk, (size_t)k * m->nur_slot_bytes));
                m->nur_chunk.emplace_back(chunk, (size_t)k * m->nur_slot_bytes);
                if ((uintptr_t)chunk % kAlign) throw std::runtime_error("nursery chunk is not page aligned");
                for (int i = 0; i < k; i++) m->nur[s0 + i].start = chunk + (size_t)i * m->nur_slot_bytes;
            }
            for (int s0 = want - 1; s0 >= 0; s0--) m->nur_free.push_back(s0);
            m->nur_n = want;
            auto env = [](const char *k, int d) {
                const char *v = getenv(k);
                return v && v[0] ? atoi(v) : d;
            };
            m->nur_pf = env("STBL_NURSERY_PF", 1) != 0;
            m->nur_promote = std::max(1, env("STBL_NURSERY_PROMOTE", 1));
            m->nur_keep = std::max(1, std::min(env("STBL_NURSERY_FREE", std::max(8, want / 8)), want));
            m->nur_idle = env("STBL_NURSERY_IDLE", 1) != 0;
            int lo, hi;
            CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CK(cudaStreamCreateWithPriority(&m->nur_st, cudaStreamNonBlocking, lo));
            CK(cudaEventCreateWithFlags(&m->nur_ev, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&m->nur_cev, cudaEventDisableTiming));
            if (slots > 0) slots = std::max(c.topk, slots - (int)((uint64_t)want * m->nur_slot_bytes / expert_bytes));
            fprintf(stderr, "stbl: nursery %d slots (%.1f GiB pinned), promote at %d uses, %d kept free%s%s\n", want,
                    want * (double)m->nur_slot_bytes / (1 << 30), m->nur_promote, m->nur_keep, m->nur_pf ? "" : ", demand reads only",
                    m->nur_idle ? "" : ", copies without waiting for an idle GPU");
        }
    }
    if (slots <= 0) {
        // MemAvailable less the headroom; on GB10 cudaMemGetInfo counts only MemFree, which leaves out the page cache Linux can
        // give back
        uint64_t avail_kb = 0;
        if (FILE *mi = fopen("/proc/meminfo", "r")) {
            char line[128];
            while (fgets(line, sizeof line, mi))
                if (sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) break;
            fclose(mi);
        }
        // Headroom left to the rest of the process and the system: STBL_CACHE_HEADROOM_GIB, or by default (turbo: the machine
        // is ours) kTurboBaseGiB plus the host memory that grows with the sequence (Engram history, the caller's token lists:
        // kHostPerPos bytes per position of ctx); the KV buffers of ctx are allocated above, so MemAvailable already lacks them.
        // STBL_CACHE_RESERVE_GIB more for host buffers the caller will fill later (serve.py: its saved sessions).
        const char *hr = getenv("STBL_CACHE_HEADROOM_GIB"), *rs = getenv("STBL_CACHE_RESERVE_GIB");
        const double head = (hr && hr[0] ? atof(hr) : kTurboBaseGiB + (double)ctx * kHostPerPos / (1LL << 30)) + (rs && rs[0] ? atof(rs) : 0.0);
        const int64_t room = (int64_t)(avail_kb << 10) - (int64_t)(head * (1LL << 30));
        slots = (int)std::max<int64_t>(0, room / (int64_t)expert_bytes);
        if (const char *mx = getenv("STBL_CACHE_MAX_GIB"); mx && mx[0] && atof(mx) > 0)  // a fixed upper bound
            slots = (int)std::min<int64_t>(slots, (int64_t)(atof(mx) * (1LL << 30)) / (int64_t)expert_bytes);
        if (slots < c.topk) throw std::runtime_error("not enough memory for the expert cache");
        fprintf(stderr, "stbl: expert cache %d slots (%.1f GiB)\n", slots, slots * (double)expert_bytes / (1 << 30));
    }
    m->ec.slots = slots;
    m->ec.slot_bytes = expert_bytes;
    // The load read the resident weights through the shards' mappings (about 10 GiB of mapped page cache, which reclaim can only
    // take by unmapping). Dropped here (STBL_LOAD_DROPCACHE=0: kept): unmapped from the process, then out of the page cache, so the
    // cache allocation right below finds free memory instead of making the kernel reclaim in a hurry, which swaps out anonymous
    // pages (0.6 - 0.9 GiB per load, serve3 / serve4). Anything read from the mappings or files later faults in again.
    if (const char *dc = getenv("STBL_LOAD_DROPCACHE"); !dc || !dc[0] || atoi(dc))
        for (size_t i = 0; i < f.fd.size(); i++) {
            if (i < f.map.size()) madvise((void *)f.map[i], f.size[i], MADV_DONTNEED);
            posix_fadvise(f.fd[i], 0, 0, POSIX_FADV_DONTNEED);
        }
    if (const char *ds = getenv("STBL_DIRECT_SLOT"); !ds || !ds[0] || atoi(ds)) m->ec.mem = dslot_alloc(m, f.paths, slots, expert_bytes,
                                                                                        m->lwp ? m->lwp->bytes : 0);
    m->ec.slots = slots;
    if (!m->ec.mem) CK(cudaMalloc(&m->ec.mem, (size_t)slots * expert_bytes));
    if (m->dslot) m->ds_use.assign(slots, 0);
    if (m->lwp) m->lwp->pool_n = std::max(0, std::min(m->lwp->pool_n, slots / 4));
    const char *rt = getenv("STBL_READ_THREADS");
    const int readers = std::max(1, std::min(rt && rt[0] ? atoi(rt) : 4, 16));
    m->rstage.resize(readers);
    m->rstream.resize(readers);
    for (int w = 0; w < readers; w++) {
        CK(cudaMallocHost(&m->rstage[w], kStage));
        if ((uintptr_t)m->rstage[w] % kAlign) throw std::runtime_error("reader stage is not page aligned");  // O_DIRECT needs it
        CK(cudaStreamCreateWithFlags(&m->rstream[w], cudaStreamNonBlocking));
    }
    m->direct = true;  // O_DIRECT descriptors for the expert reads, or buffered ones where the file system refuses it
    for (const std::string &p : f.paths) {
        m->rfd.push_back(open(p.c_str(), O_RDONLY | O_DIRECT));
        if (m->rfd.back() < 0) m->direct = false;
    }
    if (!m->direct && m->dslot) {  // STBL_DIRECT_SLOT: the pieces are copied from the stage into the host NUMA slots
        m->dslot = false;
        fprintf(stderr, "stbl: STBL_DIRECT_SLOT: no O_DIRECT descriptors, reads go through the stage\n");
    }
    if (!m->direct) {
        for (int d : m->rfd)
            if (d >= 0) close(d);
        m->rfd = f.fd;
    }
    if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) m->ds->eng_direct = atoi(ed);
    if (m->ds->eng_direct && m->direct)
        for (int il : m->ds->eng_layers)
            for (int r = 0; r < 2; r++) m->L[il].ds->eng_rows.dfd[r] = m->rfd[m->L[il].ds->eng_rows.shard[r]];
    // the machine's numbers (core/calib.cu: calib.json, or measured once) and the switches derived from them and the model
    // (core/knobs.cu; set in the environment, a switch keeps its value)
    calibrate(m);
    m->disk_bpms = m->calib.disk_bpms();
    int moe_layers = 0;
    for (const Layer &l : m->L) moe_layers += l.kind == LayerKind::kMoE;
    const Knobs kn = derive_knobs({moe_layers, c.experts, c.topk, (double)expert_bytes, m->calib.disk_gbps * 1e9});
    fprintf(stderr, "stbl: switches from the model and D: SPEC_TOPK %d, HEAT_SOFT K %d, PREFETCH_VERIFY %d, PREFETCH %d, SPEC_CAP %d, "
            "EVICT_TAIL %d, EVICT_LONG tail %d (each unless set)\n", kn.spec_topk, kn.heat_soft_k, kn.pf_verify, kn.prefetch, kn.spec_cap,
            kn.evict_tail, kn.evict_long_tail);
    m->ev_soft_k = kn.heat_soft_k;  // STBL_HEAT_SOFT's K: its environment below
    if (const char *cc = getenv("STBL_CACHE_CHECK"); m->dslot && cc && cc[0] && atoi(cc)) {  // keyed by the pieces' O_DIRECT fds
        for (size_t i = 0; i < m->rfd.size(); i++) m->cc_fd[m->rfd[i]] = open(f.paths[i].c_str(), O_RDONLY);
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: every direct read compared with the file\n");
    }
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

    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.ds->heads * c.ds->head_dim, NP = kMaxPos;
    m->h = dalloc(NP * n); m->h2 = dalloc(NP * n); m->res = dalloc(NP * n);
    m->xn = dalloc(NP * c.dim); m->sub = dalloc(NP * c.dim);
    m->xq = dalloc(NP * std::max<size_t>(qd, 32768));
    m->ds->pre_mix = dalloc(NP * c.hc); m->ds->pre_attn = dalloc(NP * c.hc); m->ds->pre_ffn = dalloc(NP * c.hc);
    m->ds->post = dalloc(NP * c.hc); m->ds->comb = dalloc(NP * c.hc * c.hc);
    m->t0 = dalloc(NP * std::max<size_t>(c.dim, qd)); m->ds->qr = dalloc(NP * c.ds->q_rank); m->ds->q = dalloc(NP * qd);
    m->ds->o = dalloc(NP * qd);
    m->ds->kvs = dalloc(NP * c.ds->head_dim); m->ds->compk = dalloc(NP * c.ds->head_dim); m->ds->compg = dalloc(NP * c.ds->head_dim);
    m->ds->low = dalloc(NP * c.ds->o_groups * c.ds->o_rank);
    m->ds->idx_q = dalloc(NP * c.ds->ih * c.ds->idim); m->ds->idx_w = dalloc(NP * c.ds->ih); m->ds->idx_score = dalloc(ctx);
    m->router = dalloc(3 * NP * c.experts); m->moe_xq = dalloc(NP * std::max(c.dim, c.xw));  // router, router2, router3 (moe_front)
    size_t gi = c.inter;  // the gate / up outputs per pair (two matrices: both in moe_g)
    for (const Layer &l : m->L) gi = l.xop && l.xop->matrices == 2 ? 2 * (size_t)c.inter : gi;
    m->moe_g = dalloc(NP * c.topk * gi);  // one row per (position, rank) pair; also the shared expert's
    m->moe_u = dalloc(NP * c.topk * c.inter); m->moe_mid = dalloc(NP * c.topk * c.inter);
    m->moe_out = dalloc(NP * c.dim);
    m->moe_eo = dalloc(NP * c.topk * c.xw);
    if (2 * c.topk > kMxBatch || kMaxPos > kMxBatch / 2) throw std::runtime_error("batched expert kernels too narrow");
    m->router2 = m->router + NP * c.experts;
    m->router3 = m->router2 + NP * c.experts;
    CK(cudaMallocHost(&m->route_h, 3 * NP * c.experts * sizeof(float)));
    for (int i = 0; i < 2; i++) {
        CK(cudaEventCreateWithFlags(&m->route_ev[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m->route2_ev[i], cudaEventDisableTiming));
    }
    if (const char *wv = getenv("STBL_WAVE"); !wv || !wv[0] || atoi(wv)) {  // kMaxPos * topk pairs
        const size_t P = (size_t)kMaxPos * c.topk;
        m->wave = 1;
        m->wave_x = dalloc((size_t)kMaxPos * c.dim), m->wave_xq = dalloc((size_t)kMaxPos * c.xw), m->wave_eo = dalloc(P * c.xw);
        m->wave_g = dalloc(P * c.inter), m->wave_u = dalloc(P * c.inter), m->wave_mid = dalloc(P * c.inter);
        CK(cudaMallocHost(&m->wave_eq, kMaxPos * sizeof(int)));
        CK(cudaEventCreateWithFlags(&m->wave_ev, cudaEventDisableTiming));
    }
    if (const char *gr = getenv("STBL_GRAPH"); gr && gr[0]) m->graphs = atoi(gr) != 0;
    if (const char *ab = getenv("STBL_ATTN_BATCH"); ab && ab[0]) m->ds->attn_batch = atoi(ab) != 0;
    if (const char *fz = getenv("STBL_FUSE"); fz && fz[0]) m->fuse = atoi(fz) & 3;
    if (const char *fs = getenv("STBL_FUSE_SKIP"); fs && fs[0]) m->ds->fuse_skip = atoi(fs);
    if (const char *gm = getenv("STBL_GEMV_MERGE"); gm && gm[0]) m->gmerge = atoi(gm) & 15;
    if (const char *hf = getenv("STBL_HC_FUSE"); hf && hf[0]) m->ds->hc_fuse = atoi(hf) != 0;
    if (const char *hr = getenv("STBL_HC_RIDE"); hr && hr[0]) m->ds->hc_ride = atoi(hr) & 255;
    m->ds->xq2 = dalloc(NP * c.ds->q_rank);
    CU(cuMemAlloc(&m->d_pos, 4));
    m->ds->pre_mix0 = m->ds->pre_mix, m->ds->h0 = m->h;
    state_build(m);  // every state buffer exists now (the draft head's too)
    {
        size_t ulog, uring;
        state_undo_sizes(m, ulog, uring);
        float *mem = dalloc(ulog);
        state_place_undo(m, mem, ulog, dalloc(uring));
    }
    const char *ahead = getenv("STBL_LOOKAHEAD");
    m->ahead = ahead && ahead[0] ? atoi(ahead) : 0;
    m->prefetch = knob_env("STBL_PREFETCH", kn.prefetch);
    const char *pf2 = getenv("STBL_PREFETCH2");
    m->prefetch2 = m->prefetch > 0 && pf2 && pf2[0] ? atoi(pf2) : 0;
    m->ahead = std::max(m->ahead, m->prefetch);
    if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) m->ds->lens = atoi(ln) != 0;
    if (m->ds->lens) {
        m->ds->lens_pre = dalloc(NP * c.hc), m->ds->lens_post = dalloc(NP * c.hc), m->ds->lens_comb = dalloc(NP * c.hc * c.hc);
        m->ds->lens_t0 = dalloc(NP * c.dim), m->ds->lens_xn = dalloc(NP * c.dim);
        CK(cudaMallocHost(&m->lens_h[0], 2 * NP * c.experts * sizeof(float)));
        m->lens_h[1] = m->lens_h[0] + NP * c.experts;
    }
    const char *pfd = getenv("STBL_PF_DEMOTE");
    m->pf_verify = knob_env("STBL_PREFETCH_VERIFY", kn.pf_verify);
    m->pf_demote = pfd && pfd[0] ? atoi(pfd) : 1;
    const char *pfe = getenv("STBL_PF_EARLY");
    m->pf_early = pfe && pfe[0] ? atoi(pfe) : 1;
    if (const char *v = getenv("STBL_PF_ABANDON"); v && v[0]) m->pf_abandon = atoi(v);
    if (const char *v = getenv("STBL_PF_REFINE"); v && v[0]) m->pf_refine = atoi(v);
    if (const char *v = getenv("STBL_PF_PROMOTE"); v && v[0]) m->pf_dem = atoi(v);
    if (const char *v = getenv("STBL_PF_ADAPT"); v && v[0]) m->pf_adapt = atoi(v);
    if (const char *v = getenv("STBL_PA_CAL"); v && v[0]) m->pa_cal = atoi(v);
    if (m->pa_cal & 16) m->pa_gamma = 0;
    if (const char *v = getenv("STBL_PF_OFF"); v && v[0]) {  // c:b[:p],...
        for (const char *q = v; *q;) {
            int c = -1, b = -1, pp = -1, k = 0;
            if (sscanf(q, "%d:%d%n", &c, &b, &k) >= 2) {
                q += k;
                if (*q == ':') pp = (int)strtol(q + 1, (char **)&q, 10);
                for (int x = 0; x < 2; x++)
                    if (c >= 0 && c < 3 && b >= 0 && b < 6 && (pp < 0 || pp == x)) m->pa_off[(c * 6 + b) * 2 + x] = true;
            }
            while (*q && *q != ',') q++;
            if (*q == ',') q++;
        }
        if (!m->pf_adapt) m->pf_adapt = 1;
    }
    if (const char *v = getenv("STBL_PF_BW_MS"); v && v[0]) m->pa_bw = atof(v);
    if (const char *v = getenv("STBL_PF_PIECE"); v && v[0])
        m->pf_piece = std::max<uint64_t>(64, std::min<uint64_t>(kPiece >> 10, (uint64_t)atoi(v))) << 10;
    const char *pth = getenv("STBL_PF_THRESH");
    m->pf_thresh = pth && pth[0] ? (float)atof(pth) : 0.f;
    const char *evh = getenv("STBL_EVICT_HALF");
    m->ev_tail = knob_env("STBL_EVICT_TAIL", kn.evict_tail);
    if (evh && evh[0]) m->ev_half = atof(evh);
    m->ev_tail0 = m->ev_tail, m->ev_half0 = m->ev_half;
    if (m->ev_tail > 0) {
        const char *v = getenv("STBL_EVICT_LONG");
        double g = 1024, t = kn.evict_long_tail, h = 256;
        const int k = v && v[0] ? sscanf(v, "%lf,%lf,%lf", &g, &t, &h) : 1;
        m->ev_long = k >= 1 ? (int)g : 0, m->ev_long_tail = (int)t, m->ev_long_half = h;
        if (m->ev_long > 0)
            fprintf(stderr, "stbl: evict long: after %d positions, tail %d, half-life %g\n", m->ev_long, m->ev_long_tail, m->ev_long_half);
    }
    if (const char *hs = getenv("STBL_HEAT_SOFT"); hs && hs[0]) {
        m->ev_soft = atof(hs);
        if (const char *k2 = strchr(hs, ',')) m->ev_soft_k = std::max(c.topk, std::min(atoi(k2 + 1), c.experts));
        if (m->ev_soft > 0) fprintf(stderr, "stbl: heat soft counts %g^(rank - %d) to rank %d\n", m->ev_soft, c.topk, m->ev_soft_k);
    }
    m->ev_freq.assign(m->xg.size() * c.experts, 0.0);  // every expert group's (the draft head's too), c.experts apart
    if (const char *cl = getenv("STBL_COSTLOG"); cl && cl[0] && !(m->costlog = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_COSTLOG");
    // STBL_HEAD_DUMP=<dir>: the draft's FP8 head copy (head8.bin, head8_s.bin) and, per draft round with a rule
    // (draft.bin) and per screened forward (main.bin), the output head's inputs, for sim/head_screen4.py
    if (const char *hd = getenv("STBL_HEAD_DUMP"); hd && hd[0] && m->dh.head8) {
        const std::string d = hd;
        auto put = [&](const char *name, const void *p, size_t bytes) {
            std::vector<uint8_t> h(bytes);
            CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
            FILE *f = fopen((d + name).c_str(), "wb");
            if (!f || fwrite(h.data(), 1, bytes, f) != bytes) throw std::runtime_error("cannot write STBL_HEAD_DUMP");
            fclose(f);
        };
        put("/head8.bin", m->dh.head8, (size_t)c.vocab * c.dim);
        put("/head8_s.bin", m->dh.head8_s, (size_t)c.vocab / 32 * (c.dim / 32));
        m->hd_draft = fopen((d + "/draft.bin").c_str(), "wb"), m->hd_main = fopen((d + "/main.bin").c_str(), "wb");
        if (!m->hd_draft || !m->hd_main) throw std::runtime_error("cannot open STBL_HEAD_DUMP");
    }
    const char *dg = getenv("STBL_DSGUESS");
    m->dsguess = dg && dg[0] ? atoi(dg) : 0;
    m->dsg.assign((size_t)c.layers * 6, 0);
    const char *pt = getenv("STBL_PREFETCH_THREADS");
    const char *ur = getenv("STBL_URING"), *ud = getenv("STBL_URING_DEPTH"), *up = getenv("STBL_URING_PF");
    if (!ur || !ur[0] || atoi(ur)) {
        const int depth = std::max(1, std::min(ud && ud[0] ? atoi(ud) : 16, 64));
        // generic: experimental (STBL_PF_DEFER)
        if (const char *v = getenv("STBL_PF_DEFER"); v && v[0]) m->pf_defer = std::max(0, std::min(atoi(v), 512));
        if (m->pf_defer) CK(cudaEventCreateWithFlags(&m->idle_ev, cudaEventDisableTiming));
        if (const char *v = getenv("STBL_PF_DEFER_FROM"); v && v[0]) m->pf_defer_from = std::max(0, atoi(v));
        uring_open(m, depth, up && up[0] ? std::max(1, atoi(up)) : std::min(depth, 8), m->pf_defer);
    }
    const int pf_readers = m->prefetch > 0 && !m->ur ? std::max(1, std::min(pt && pt[0] ? atoi(pt) : 8, 16)) : 0;
    for (int t = 0; t < pf_readers; t++) m->pf_threads.emplace_back(prefetch_worker, m);
    m->ds->eng_vals = dalloc(NP * 64 * 256); m->ds->eng_kv = dalloc(NP * (c.hc + 1) * c.dim);
    m->logits = dalloc(NP * c.vocab);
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
    CK(cudaDeviceSynchronize());  // the uploads and memsets above ran on the legacy stream, which m->st does not wait for
    const char *timing = getenv("STBL_TIMING");
    m->timing = timing && timing[0] ? atoi(timing) : 0;
    m->tlast = std::chrono::steady_clock::now();
    const char *dump = getenv("STBL_DUMP");
    if (dump && dump[0] && !(m->dump = fopen(dump, "wb"))) throw std::runtime_error("cannot open STBL_DUMP");
    const char *routes = getenv("STBL_DUMP_ROUTES");
    if (routes && routes[0] && !(m->dump_routes = fopen(routes, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_ROUTES");
    if (const char *pf = getenv("STBL_PREDICTOR"); pf && pf[0]) {
        m->pr_xs = dalloc(NP * c.dim);
        std::vector<float> one(c.dim, 1.f);
        m->pr_one = dalloc(c.dim);
        CK(cudaMemcpy(m->pr_one, one.data(), c.dim * 4, cudaMemcpyHostToDevice));
        std::string list = pf;
        for (size_t at = 0; at <= list.size();) {
            const size_t end = std::min(list.find(',', at), list.size());
            load_predictor(m, list.substr(at, end - at));
            at = end + 1;
        }
        int rank = 0;
        for (const Predictor &p : m->pr) rank = std::max(rank, p.rank);
        m->pr_h = dalloc(NP * rank);
    }
    if (const char *da = getenv("STBL_DRAFT_ALT"); da && da[0] && atoi(da)) m->draft_alt = true;
    if (const char *dt = getenv("STBL_DRAFT_TOPK"); dt && dt[0] && !(m->draft_topk = fopen(dt, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_TOPK");
    const char *dl = getenv("STBL_DRAFT_LAZY");
    m->draft_lazy = !dl || !dl[0] || atoi(dl);
    if (const char *de = getenv("STBL_DRAFT_EXT"); de && de[0]) m->draft_ext = atoi(de) != 0;
    if (const char *v = getenv("STBL_DS_NOWAIT"); v && v[0]) m->nowait = atoi(v) & 7;
    if (const char *v = getenv("STBL_DS_NOWAIT_K"); v && v[0]) m->nowait_k = std::max(0, atoi(v));
    if (const char *dx = getenv("STBL_DRAFT_EXT_LOG"); dx && dx[0] && !(m->draft_ext_log = fopen(dx, "wb")))
        throw std::runtime_error("cannot open STBL_DRAFT_EXT_LOG");
    if (m->draft_alt || m->draft_topk || m->draft_ext_log || m->dsguess > 0 || m->costlog) m->draft_lazy = false;  // they read every draft
    if (const char *cp = getenv("STBL_CONF_PRICE"); cp && cp[0]) m->conf_price = atoi(cp);
    if (const char *cl = getenv("STBL_CONF_LOG"); cl && cl[0] && !(m->conf_log = fopen(cl, "w")))
        throw std::runtime_error("cannot open STBL_CONF_LOG");
    if (const char *cf = getenv("STBL_CONF_FORCE"); cf && cf[0])
        for (const char *q = cf; *q;) {
            const int i = atoi(q);
            const char *c2 = strchr(q, ':');
            if (!c2 || i < 0) throw std::runtime_error("bad STBL_CONF_FORCE");
            if ((int)m->conf_force.size() <= i) m->conf_force.resize(i + 1, -1), m->conf_force_blk.resize(i + 1, 0);
            m->conf_force[i] = atoi(c2 + 1);
            const char *sl = strchr(c2, '/'), *cm = strchr(c2, ',');
            if (sl && (!cm || sl < cm)) {
                const int b = atoi(sl + 1);
                if (m->drafter && b != m->drafter->block() && b != m->drafter->cal.ext) throw std::runtime_error("bad STBL_CONF_FORCE block");
                m->conf_force_blk[i] = b;
            }
            const char *nx = strchr(c2, ',');
            q = nx ? nx + 1 : c2 + strlen(c2);
        }
    if (const char *cm = getenv("STBL_CONF_MARGIN"); cm && cm[0]) m->conf_margin = atoi(cm);
    if (const char *dv = getenv("STBL_DRAFT_VOCAB"); dv && dv[0]) m->draft_vocab = atoi(dv) / 32 * 32;
    if (const char *tp = getenv("STBL_TRACE"); tp && tp[0]) m->trace = true, m->trace_path = tp;
    const char *dmoe = getenv("STBL_DUMP_MOE");
    if (dmoe && dmoe[0] && !(m->dump_moe = fopen(dmoe, "wb"))) throw std::runtime_error("cannot open STBL_DUMP_MOE");
    if (const char *da = getenv("STBL_DUMP_ATTN"); da && da[0] && !(m->dump_attn = fopen(da, "wb")))
        throw std::runtime_error("cannot open STBL_DUMP_ATTN");
    if (const char *gl = getenv("STBL_GUESS_LOG"); gl && gl[0]) {
        if (!(m->guess_log = fopen(gl, "wb"))) throw std::runtime_error("cannot open STBL_GUESS_LOG");
        const int hdr[3] = {c.layers, c.experts, c.topk};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int il = 0; il < c.layers; il++) {
            std::vector<float> b = m->L[il].bias_h;
            b.resize(c.experts, 0.f);
            fwrite(b.data(), 4, c.experts, m->guess_log);
        }
    }
    {
        const char *sl = getenv("STBL_SPEC_LOG"), *sk = getenv("STBL_SPEC_CHECK");
        if (sl && sl[0] && !(m->spec_log = fopen(sl, "wb"))) throw std::runtime_error("cannot open STBL_SPEC_LOG");
        m->spec = sk && sk[0] && atoi(sk) ? 2 : m->spec_log ? 1 : 0;
        const char *sp = getenv("STBL_SPEC_PF"), *ss = getenv("STBL_SPEC_STALE");
        m->spec_pf = sp && sp[0] ? std::max(0, atoi(sp)) : 4;
        m->spec_stale = ss && ss[0] && atoi(ss) != 0;
        if (const char *v = getenv("STBL_SPEC_RULE"); v && v[0]) m->spec_rule = atoi(v) != 0;
        m->spec_topk = std::max(1, knob_env("STBL_SPEC_TOPK", kn.spec_topk));
        m->spec_cap = std::max(1, knob_env("STBL_SPEC_CAP", kn.spec_cap));
        if (const char *v = getenv("STBL_SPEC_LATE"); v && v[0]) m->spec_late = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_POLL"); v && v[0]) m->spec_poll = atoi(v) != 0;
        if (const char *v = getenv("STBL_EXPERT_EARLY"); v && v[0]) m->expert_early = std::max(0, std::min(2, atoi(v)));
        if (const char *v = getenv("STBL_SPEC_HOLD"); v && v[0]) m->spec_hold = atoi(v) != 0;
        if (const char *v = getenv("STBL_SPEC_STATS"); v && v[0]) m->spec_stats = atoi(v) != 0;
        if (const char *sm = getenv("STBL_SPEC_MIN"); sm && sm[0]) m->spec_min = std::max(1, atoi(sm));
        const char *sw = getenv("STBL_SPEC_WAIT");
        m->spec_wait_auto = !sw || !sw[0] || !strcmp(sw, "auto");
        m->spec_wait = m->spec_wait_auto ? 3.f : (float)atof(sw);
    }
    if (m->spec || m->spec_pf) {
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&m->sp_st, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&m->sp_ready, cudaEventDisableTiming));
        m->sp_h = dalloc(NP * n), m->ds->sp_res = dalloc(NP * n);
        m->ds->sp_sub = dalloc(NP * c.dim), m->sp_sub0 = dalloc(NP * c.dim), m->sp_xn = dalloc(NP * c.dim);
        m->ds->sp_pre_attn = dalloc(NP * c.hc), m->ds->sp_pre_ffn = dalloc(NP * c.hc), m->ds->sp_post = dalloc(NP * c.hc);
        m->ds->sp_comb = dalloc(NP * c.hc * c.hc), m->sp_router = dalloc(NP * c.experts);
        m->guess_cap = guess_cap(m);  // from the state list
        m->guess_mem = dalloc(m->guess_cap);
        CK(cudaMalloc(&m->ds->sp_picks, NP * c.ds->index_topk * sizeof(int)));
        CK(cudaMallocHost(&m->sp_rh, NP * c.experts * sizeof(float)));
        m->sp_router2 = dalloc(NP * c.experts);
        for (int i = 0; i < 2; i++) {
            CK(cudaMallocHost(&m->sp_rh2[i], NP * c.experts * sizeof(float)));
            CK(cudaMallocHost(&m->sp_st2h[i], NP * c.experts * sizeof(float)));
        }
        CK(cudaEventCreate(&m->sp_t0));
        CK(cudaEventCreate(&m->sp_t1));
        CK(cudaDeviceSynchronize());
    }
    m->resident = (double)(g_uploaded - uploaded0);
    print_bound(m, moe_layers);
}
