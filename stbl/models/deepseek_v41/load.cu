// DeepSeek-V4.1's part of the load (core/recipe.h LoadStep; core/engine_load.cu calls DsRecipe::load at each step). Its
// buffers are spread over the steps so that each keeps its place in the allocation order of the load before the recipe
// split (a host-only check compares the order and the sizes). Not a compile unit: stbl/model.cu includes
// it inside the anonymous namespace, after models/deepseek_v41/recipe.cu.

bool ds_is_prime(uint64_t x) {
    if (x < 2) return false;
    for (uint64_t d = 2; d * d <= x; d++)
        if (x % d == 0) return false;
    return true;
}

// DeepSeek-V4.1's records after config.json's (core: CkptMeta::open): compress_ratios cut to num_hidden_layers (the main
// layers'), and the Engram layout (ckpt_meta.py --write makes it with the checkpoint's inference/engram.py): STBL_ENGRAM_META,
// else meta/<the first 16 hex digits of tokenizer.json's sha256>.engram next to this library. Its config numbers must be
// config.json's, and what can be recomputed here is.
void DsRecipe::meta(CkptMeta &g, const std::string &dir) const {
    if (auto it = g.kv.find("compress_ratios"); it != g.kv.end())
        it->second.resize(std::min<size_t>(it->second.size(), g.u32("num_hidden_layers")));
    const std::string sha = sha256_hex(slurp(dir + "/tokenizer.json"));
    std::string path;
    if (const char *e = getenv("STBL_ENGRAM_META"); e && e[0]) path = e;
    else path = lib_dir() + "/meta/" + sha.substr(0, 16) + ".engram";
    if (FILE *f = fopen(path.c_str(), "rb")) fclose(f);
    else
        throw std::runtime_error("no Engram layout for this checkpoint's tokenizer.json (sha256 " + sha + "): " + path +
                                 " is missing. Make it with: python stbl/ckpt_meta.py " + dir +
                                 " --write (needs pip install -e \".[dev]\")");
    const std::vector<uint8_t> raw = slurp(path);
    CkptMeta em;  // the file's records
    std::istringstream in(std::string(raw.begin(), raw.end()));
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        if (!(ls >> key) || key[0] == '#') continue;
        std::vector<std::string> &x = em.kv[key];
        for (std::string t; ls >> t;) x.push_back(t);
    }
    if (em.kv["tokenizer.sha256"] != std::vector<std::string>{sha})
        throw std::runtime_error(path + " was made from another tokenizer.json (this one's sha256 is " + sha + ")");
    const auto file_uints = [&](const std::string &key) {
        if (!em.kv.count(key)) throw std::runtime_error(path + ": missing " + key);
        return em.uints(key);
    };
    for (const char *key : {"vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id", "engram_layer_ids",
                            "engram_max_ngram_size", "engram_vocab_size", "engram_n_heads", "engram_num_embeddings"})
        if (file_uints(key) != g.uints(key)) throw std::runtime_error(path + ": " + key + " differs from config.json");
    for (const char *key : {"engram.layer_ids", "engram.primes", "engram.multipliers", "engram.pad_id", "engram.token_map"}) {
        file_uints(key);
        g.kv[key] = em.kv[key];
    }
    // token_map: one compressed id per token, numbered in order of first appearance (build_compressed_token_map)
    const std::vector<uint64_t> tm = g.uints("engram.token_map");
    uint64_t next = 0;
    for (uint64_t x : tm) {
        if (x > next) throw std::runtime_error(path + ": token_map is not numbered in order of first appearance");
        next += x == next;
    }
    if (tm.size() != g.u32("vocab_size") || next != g.u32("engram_compressed_vocab_size") ||
        g.u32("engram.pad_id") != tm.at(g.u32("engram_pad_token_id")))
        throw std::runtime_error(path + ": token_map does not fit config.json");
    // primes: EngramLayout.from_args, each the smallest prime above engram_vocab_size - 1 not handed out yet
    const std::vector<uint64_t> layers = g.uints("engram_layer_ids"), sizes = g.uints("engram_num_embeddings");
    if (g.uints("engram.layer_ids") != layers || sizes.size() != layers.size())
        throw std::runtime_error(path + ": engram layers differ from config.json");
    const uint64_t ngram = g.u32("engram_max_ngram_size"), heads = g.u32("engram_n_heads");
    std::unordered_map<uint64_t, bool> seen;
    std::vector<uint64_t> primes;
    for (size_t l = 0; l < layers.size(); l++) {
        uint64_t sum = 0;
        for (uint64_t n = 0; n + 1 < ngram; n++) {
            uint64_t cur = g.u32("engram_vocab_size") - 1;
            for (uint64_t h = 0; h < heads; h++) {
                do cur++;
                while (!ds_is_prime(cur) || seen.count(cur));
                seen[cur] = true, primes.push_back(cur), sum += cur;
            }
        }
        if (sum != sizes[l]) throw std::runtime_error("config: engram_num_embeddings differs from the hash bucket layout");
    }
    if (primes != g.uints("engram.primes")) throw std::runtime_error(path + ": primes differ from the hash bucket layout");
    // multipliers (compute_hash_multipliers): per layer and lookback, odd, below 2 * max(1, int64 max // vocab // 2)
    const std::vector<uint64_t> mult = g.uints("engram.multipliers");
    const uint64_t bound = std::max<uint64_t>(1, (uint64_t)INT64_MAX / next / 2);
    if (mult.size() != layers.size() * ngram) throw std::runtime_error(path + ": wrong number of multipliers");
    for (uint64_t x : mult)
        if (x % 2 == 0 || x >= 2 * bound) throw std::runtime_error(path + ": multiplier out of range");
    // Optional vision_config & image_token_id from config.json (no-op on text-only checkpoints)
    g.add_json(dir + "/config.json", "vision_config", "vision.");
    g.add_json(dir + "/config.json", "image_token_id", "vision.image_token_id");
}

// config.json (CkptMeta's records): the core's fields of Cfg and DsCfg.
void ds_config(stbl_model *m, const CkptMeta &g) {
    m->rs = std::make_unique<DsState>();  // value-initialized (zeroed), as stbl_open's new stbl_model()
    m->c.rc = &ds_of(m)->c;
    Cfg &c = m->c;
    c.vocab = g.u32("vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("moe_intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    ds_of(c)->heads = g.u32("num_attention_heads");
    ds_of(c)->head_dim = g.u32("head_dim");
    ds_of(c)->rope = g.u32("qk_rope_head_dim");
    ds_of(c)->q_rank = g.u32("q_lora_rank");
    ds_of(c)->o_rank = g.u32("o_lora_rank");
    ds_of(c)->o_groups = g.u32("o_groups");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    ds_of(c)->window = g.u32("sliding_window");
    ds_of(c)->ih = g.u32("index_n_heads");
    ds_of(c)->idim = g.u32("index_head_dim");
    ds_of(c)->index_topk = g.u32("index_topk");
    ds_of(c)->cand_layer = (int)g.u32("candidate_source_layer_id");
    ds_of(c)->cand_blocks = g.u32("candidate_topk_blocks");
    ds_of(c)->cand_block = g.u32("candidate_block_size");
    c.hc = g.u32("hc_mult");
    ds_of(c)->sinkhorn = g.u32("hc_sinkhorn_iters");
    c.eps = g.f32("rms_norm_eps");
    ds_of(c)->hc_eps = g.f32("hc_eps");
    c.swiglu_limit = g.f32("swiglu_limit");
    c.scratch = ds_of(c)->heads * ds_of(c)->head_dim;  // the attention's q and o rows
    for (uint64_t v : g.uints("compress_ratios")) ds_of(c)->ratio.push_back((int)v);
    for (uint64_t v : g.uints("kv_source_layer_ids")) ds_of(c)->kv_source.push_back((int)v);
    for (uint64_t v : g.uints("index_source_layer_ids")) ds_of(c)->index_source.push_back((int)v);
    if (c.hc != 4) throw std::runtime_error("hc_mult must be 4");
    // Vision config (enabled when checkpoint has vision_config and STBL_VISION != 0).
    // Any missing or invalid vision_config field disables vision with a one-line reason and loads text as usual.
    const char *ve = getenv("STBL_VISION");
    const bool vis_allowed = !ve || !ve[0] || strcmp(ve, "0") != 0;
    bool has_vis_cfg = false;
    for (const auto &kv : g.kv) {
        if (kv.first.rfind("vision.", 0) == 0 && kv.first != "vision.image_token_id") {
            has_vis_cfg = true;
            break;
        }
    }
    if (vis_allowed && has_vis_cfg) {
        DsVisionCfg vc{};
        std::string reason;
        const char *req_keys[] = {
            "vision.num_hidden_layers", "vision.hidden_size", "vision.num_attention_heads",
            "vision.intermediate_size", "vision.patch_size", "vision.rope_theta", "vision.downsample_ratio",
        };
        for (const char *k : req_keys) {
            if (!g.kv.count(k)) {
                reason = std::string("vision_config missing ") + (k + 7);
                break;
            }
        }
        if (reason.empty()) {
            try {
                vc.n_layers = (int)g.u32("vision.num_hidden_layers");
                vc.dim = (int)g.u32("vision.hidden_size");
                vc.n_heads = (int)g.u32("vision.num_attention_heads");
                vc.inter_dim = (int)g.u32("vision.intermediate_size");
                vc.patch_size = (int)g.u32("vision.patch_size");
                vc.rope_theta = g.f32("vision.rope_theta");
                vc.downsample_ratio = (int)g.u32("vision.downsample_ratio");
                if (g.kv.count("vision.max_image_tokens")) vc.max_image_tokens = (int)g.u32("vision.max_image_tokens");
                if (g.kv.count("vision.min_pixels")) vc.min_pixels = (int)g.u32("vision.min_pixels");
                if (g.kv.count("vision.image_token_id")) vc.image_token_id = (int)g.u32("vision.image_token_id");
                vc.out_dim = c.dim;
                if (vc.n_layers <= 0 || vc.dim <= 0 || vc.n_heads <= 0 || vc.inter_dim <= 0 ||
                    vc.patch_size <= 0 || vc.downsample_ratio <= 0 || vc.dim % vc.n_heads != 0 ||
                    (vc.dim / vc.n_heads) % 4 != 0)
                    reason = "invalid vision_config dimensions";
            } catch (const std::exception &e) {
                reason = std::string("bad vision_config value: ") + e.what();
            }
        }
        if (reason.empty()) {
            vc.enabled = true;
            ds_of(m)->vis_cfg = vc;
        } else {
            ds_of(m)->vis_cfg.enabled = false;
            fprintf(stderr, "stbl: deepseek_v41 vision disabled: %s\n", reason.c_str());
        }
    }
}

// The rope tables, the Engram layout, the token embedding, the output head and norm, then every layer's weights (mHC,
// attention, compressor and indexer, router, shared expert, the routed experts' segment table, Engram) and state buffers
// (m->L has its c.layers entries).
void ds_weights(stbl_model *m, const CkptMeta &g) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const int ctx = m->ctx;
    ds_of(m)->rope_plain = rope_table(ds_of(c)->rope, ctx, 0, g.u32("rope_theta"), 1, 0, 0);
    ds_of(m)->rope_comp = rope_table(ds_of(c)->rope, ctx, g.f32("rope_scaling.original_max_position_embeddings"),
                              g.u32("compress_rope_theta"), g.f32("rope_scaling.factor"),
                              g.f32("rope_scaling.beta_fast"), g.f32("rope_scaling.beta_slow"));

    for (uint64_t v : g.uints("engram.layer_ids")) ds_of(m)->eng_layers.push_back((int)v);
    ds_of(m)->token_map = g.uints("engram.token_map");
    ds_of(m)->primes = g.uints("engram.primes");
    ds_of(m)->mult = g.uints("engram.multipliers");
    ds_of(m)->eng_pad = g.u32("engram.pad_id");
    ds_of(m)->eng_ngram = (int)(ds_of(m)->mult.size() / ds_of(m)->eng_layers.size());
    ds_of(m)->eng_heads = (int)(ds_of(m)->primes.size() / ds_of(m)->eng_layers.size() / (ds_of(m)->eng_ngram - 1));

    const char *kv4 = getenv("STBL_KV_FP4");
    ds_of(m)->kv_fp4 = (ds_of(c)->head_dim == 512 && ds_of(c)->idim == 128) && (!kv4 || !kv4[0] || atoi(kv4) != 0);
    if (ds_of(m)->kv_fp4) {
        ds_of(m)->lat_tmp = dalloc((size_t)ds_of(c)->head_dim);
        ds_of(m)->key_tmp = dalloc((size_t)ds_of(c)->idim);
        fprintf(stderr, "stbl: STBL_KV_FP4=1 (native compact NVFP4 comp_kv 288 B/row + MXFP4 idx_k 68 B/row, 0-ULP)\n");
    }
    const char *ipr = getenv("STBL_IDX_PRUNE");
    ds_of(m)->idx_prune = ds_of(m)->kv_fp4 && ds_of(c)->idim == 128 && ds_of(c)->ih == 32 &&
                          (ipr && ipr[0] && atoi(ipr) != 0);
    if (ds_of(m)->idx_prune) {
        fprintf(stderr, "stbl: STBL_IDX_PRUNE=1 (Higham-certified 0-ULP MXFP4 sub-page indexer pruning, >=8K keys / >=32K cand_layer)\n");
    }
    const char *sc_env = getenv("STBL_SCALE_COMP");
    const char *nur_env = getenv("STBL_NURSERY");
    const bool nur_on = nur_env && nur_env[0] && atoi(nur_env) > 0;
    ds_of(m)->scale_comp = (!sc_env || !sc_env[0] || strcmp(sc_env, "0") != 0) && !nur_on;
    if (nur_on && (!sc_env || !sc_env[0] || strcmp(sc_env, "0") != 0))
        fprintf(stderr, "stbl: STBL_SCALE_COMP disabled automatically because STBL_NURSERY is active\n");
    const size_t comp_row_floats = ds_of(m)->kv_fp4 ? kDsCompKvFp4Floats : (size_t)ds_of(c)->head_dim;
    const size_t idx_row_floats = ds_of(m)->kv_fp4 ? kDsIdxKFp4Floats : (size_t)ds_of(c)->idim;

    embed_open(m, need(f, "embed.weight"));
    const StTensor &head = need(f, "head.weight");
    if (head.type != DT_BF16 || head.dims[0] != (uint64_t)c.dim || head.dims[1] != (uint64_t)c.vocab) throw std::runtime_error("unexpected head.weight: the core reads the output head as BF16 [vocab][dim]");
    m->head = upload(f, head);
    m->out_norm = upload_f32(f, "norm.weight");
    ds_of(m)->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].rl = &ds_of(m)->layer_ds[il];
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        const std::string b = "layers." + std::to_string(il) + ".";
        const char *site[2] = {"attn", "ffn"};
        for (int s = 0; s < 2; s++) {
            ds_of(l)->hc_fn[s] = upload_f32(f, b + "hc_" + site[s] + "_fn");
            ds_of(l)->hc_scale[s] = upload_f32(f, b + "hc_" + site[s] + "_scale");
            ds_of(l)->hc_base[s] = upload_f32(f, b + "hc_" + site[s] + "_base");
            ds_of(l)->norm[s] = upload_f32(f, b + site[s] + "_norm.weight");
        }
        ds_of(l)->sinks = upload_f32(f, b + "attn.attn_sink");
        ds_of(l)->q_norm = upload_f32(f, b + "attn.q_norm.weight");
        ds_of(l)->kv_norm = upload_f32(f, b + "attn.kv_norm.weight");
        ds_of(l)->wq_a = load_linear(f, b + "attn.wq_a");
        ds_of(l)->wq_b = load_linear(f, b + "attn.wq_b");
        ds_of(l)->wkv = load_linear(f, b + "attn.wkv");
        load_wo_a(l, f, b + "attn.wo_a");
        ds_of(l)->wo_b = load_linear(f, b + "attn.wo_b");
        ds_of(l)->kv_source = std::find(ds_of(c)->kv_source.begin(), ds_of(c)->kv_source.end(), il) != ds_of(c)->kv_source.end();
        ds_of(l)->index_source = std::find(ds_of(c)->index_source.begin(), ds_of(c)->index_source.end(), il) != ds_of(c)->index_source.end();
        const int ratio = ds_of(c)->ratio[il];
        if (ds_of(l)->kv_source) {
            ds_of(l)->comp_wkv = load_linear(f, b + "attn.compressor.wkv");
            ds_of(l)->comp_norm = upload_f32(f, b + "attn.compressor.norm.weight");
            ds_of(l)->idx_wk = load_linear(f, b + "attn.indexer.wk");
            ds_of(l)->idx_k_norm = upload_f32(f, b + "attn.indexer.k_norm.weight");
            if (ratio > 1) {
                ds_of(l)->comp_gate = load_linear(f, b + "attn.compressor.wgate");
                ds_of(l)->comp_state_kv = dalloc((size_t)ratio * ds_of(c)->head_dim);
                ds_of(l)->comp_state_sc = dalloc((size_t)ratio * ds_of(c)->head_dim);
                std::vector<float> ninf((size_t)ratio * ds_of(c)->head_dim, -INFINITY);
                CK(cudaMemcpy(ds_of(l)->comp_state_sc, ninf.data(), ninf.size() * 4, cudaMemcpyHostToDevice));
            }
            ds_of(l)->comp_kv = dalloc((size_t)(ctx / ratio + 1) * comp_row_floats);
            ds_of(l)->idx_k = dalloc((size_t)(ctx / ratio + 1) * idx_row_floats);
            if (ds_of(m)->idx_prune) {
                const int max_pg = (ctx / ratio + 64) / 64;
                ds_of(l)->idx_pages_cap = max_pg;
                ds_of(l)->idx_page_c = (uint16_t *)dalloc(((size_t)max_pg * 128 + 1) / 2);  // BF16 [max_pg][128]
                ds_of(l)->idx_page_r = (void *)dalloc((size_t)max_pg * 2);                  // float2 [max_pg]
            }
        }
        if (ds_of(l)->index_source) {
            ds_of(l)->idx_wq_b = load_linear(f, b + "attn.indexer.wq_b");
            ds_of(l)->idx_proj = load_linear(f, b + "attn.indexer.weights_proj");
        }
        gate_bf16(l, f, b + "ffn.gate.weight", c.experts, c.dim);
        l.gate_b = upload_f32(f, b + "ffn.gate.bias");
        l.bias_h = host_f32(f, b + "ffn.gate.bias");
        if (ds_of(m)->vis_cfg.enabled) {
            const std::string bvl_name = b + "ffn.gate.bias_vl";
            if (!f.tensor(bvl_name)) {
                ds_of(m)->vis_cfg.enabled = false;
                for (int k = 0; k < il; k++) ds_of(m->L[k])->bias_vl_h.clear();
                fprintf(stderr, "stbl: deepseek_v41 vision disabled: layer %d missing ffn.gate.bias_vl\n", il);
            } else {
                std::vector<float> bvl = host_f32(f, bvl_name);
                if ((int)bvl.size() != c.experts) {
                    ds_of(m)->vis_cfg.enabled = false;
                    for (int k = 0; k < il; k++) ds_of(m->L[k])->bias_vl_h.clear();
                    fprintf(stderr, "stbl: deepseek_v41 vision disabled: layer %d ffn.gate.bias_vl size %zu != %d\n",
                            il, bvl.size(), c.experts);
                } else {
                    ds_of(l)->bias_vl_h = std::move(bvl);
                }
            }
        }
        l.sh_w1 = load_linear(f, b + "ffn.shared_experts.w1");
        l.sh_w3 = load_linear(f, b + "ffn.shared_experts.w3");
        l.sh_w2 = load_linear(f, b + "ffn.shared_experts.w2");
        expert_srcs(m, f, l, "layers." + std::to_string(il) + ".", c.experts, il);
        auto eit = std::find(ds_of(m)->eng_layers.begin(), ds_of(m)->eng_layers.end(), il);
        if (eit != ds_of(m)->eng_layers.end()) {
            ds_of(l)->engram = (int)(eit - ds_of(m)->eng_layers.begin());
            ds_of(l)->eng_kv = load_linear(f, b + "engram.wkv");
            ds_of(l)->eng_q = upload_f32(f, b + "engram.q_weight");
            ds_of(l)->eng_k = upload_f32(f, b + "engram.k_weight");
            const StTensor &ew = need(f, b + "engram.embed.weight"), &es = need(f, b + "engram.embed.scale");
            if (ew.type != DT_F8_E4M3 || es.type != DT_F8_E8M0 || ew.dims[0] != 256 || es.dims[0] != 8 ||
                ew.dims[1] != es.dims[1])
                throw std::runtime_error("unexpected Engram table in layer " + std::to_string(il));
            RowTable &t = ds_of(l)->eng_rows;  // 256 bytes of E4M3 values and 8 of E8M0 scales per row
            t.off[0] = ew.offset, t.off[1] = es.offset, t.bytes[0] = 256, t.bytes[1] = 8;
            t.fd[0] = f.fd[ew.shard], t.fd[1] = f.fd[es.shard];
            t.shard[0] = (int)ew.shard, t.shard[1] = (int)es.shard;
        }
        ds_of(l)->win_kv = dalloc((size_t)ds_of(c)->window * ds_of(c)->head_dim);
    }
}

// The eviction's LRU tail at STBL_DS_EVICT_FRAC (default 0.5) of the expert cache's slots, rounded, and the long-output tail the same
// (the core's switch after 1024 positions then only moves the half-life to 256): evx-ds3 11-28, six samples, +1.00% on average over
// the core's L E / 15 (tail 1024, long tail 4096), none slower. Each unless STBL_EVICT_TAIL / STBL_EVICT_LONG is set;
// STBL_DS_EVICT_FRAC=0: the core's derived values. Set over them (core/knobs.cu) at kLate, once the cache's slots are known.
void ds_evict_switches(stbl_model *m) {
    const char *f = getenv("STBL_DS_EVICT_FRAC"), *t = getenv("STBL_EVICT_TAIL"), *lg = getenv("STBL_EVICT_LONG");
    const double frac = f && f[0] ? atof(f) : 0.5;
    if (!(frac > 0)) return;
    const int tail = std::max(1, (int)std::lround(frac * m->ec.slots));
    if (!t || !t[0]) m->ev_tail = m->ev_tail0 = tail;
    if (m->ev_tail > 0 && (!lg || !lg[0])) m->ev_long_tail = tail;
    fprintf(stderr, "stbl: deepseek_v41: EVICT_TAIL %d, EVICT_LONG tail %d (%g x %d slots, each unless set)\n", m->ev_tail,
            m->ev_long_tail, frac, m->ec.slots);
    if (m->ev_tail > 0 && m->ev_long > 0)
        fprintf(stderr, "stbl: evict long: after %d positions, tail %d, time constant %g\n", m->ev_long, m->ev_long_tail, m->ev_long_half);
}

// STBL_DS_LEAF (core/leaf.h): adopt the kept runner-up leaf column (at logical position q = pos0 + dep)
// into all per-layer rings, compressor state, compressed KV/index rows, DSpark target hidden states, and Engram history.
void ds_leaf_adopt(void *mv, int pos0, int dep, int col, int tok) {
    stbl_model *m = (stbl_model *)mv;
    const Cfg &c = m->c;
    DsState *ds = ds_of(m);
    const int q = pos0 + dep;
    const size_t hd = ds_of(c)->head_dim;
    const size_t comp_row_b = ds->kv_fp4 ? kDsCompKvFp4Bytes : hd * 4;
    const size_t idx_row_b = ds->kv_fp4 ? kDsIdxKFp4Bytes : (size_t)ds_of(c)->idim * 4;
    for (int il = 0; il < c.layers; il++) {
        DsLayer *dl = ds_of(m->L[il]);
        CK(cudaMemcpyAsync(dl->win_kv + (size_t)(q % ds_of(c)->window) * hd, ds->lf_win + (size_t)il * hd, hd * 4,
                           cudaMemcpyDeviceToDevice, m->st));
    }
    const auto &kvs = ds_of(c)->kv_source;
    for (size_t k = 0; k < kvs.size(); k++) {
        const int il = kvs[k], ratio = ds_of(c)->ratio[il];
        DsLayer *dl = ds_of(m->L[il]);
        if (ratio > 1) {
            const int sl = q % ratio;
            CK(cudaMemcpyAsync(dl->comp_state_kv + (size_t)sl * hd, ds->lf_cstate_kv + k * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
            CK(cudaMemcpyAsync(dl->comp_state_sc + (size_t)sl * hd, ds->lf_cstate_sc + k * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
        }
        if (ds->lf_has_kv[k]) {
            const size_t row = (size_t)ds->lf_kv_row[k];
            CK(cudaMemcpyAsync((uint8_t *)dl->comp_kv + row * comp_row_b, ds->lf_comp_kv + k * comp_row_b, comp_row_b,
                               cudaMemcpyDeviceToDevice, m->st));
            if (dl->index_source)
                CK(cudaMemcpyAsync((uint8_t *)dl->idx_k + row * idx_row_b, ds->lf_idx_k + k * idx_row_b, idx_row_b,
                                   cudaMemcpyDeviceToDevice, m->st));
        }
    }
    if (ds->dspark && ds->mh && !ds->dc.targets.empty()) {
        const size_t row_f = ds->dc.targets.size() * (size_t)c.dim;
        CK(cudaMemcpyAsync(ds->mh + (size_t)dep * row_f, ds->mh + (size_t)col * row_f, row_f * 4, cudaMemcpyDeviceToDevice, m->st));
    }
    if ((int)ds->history.size() > q) ds->history[q] = (int64_t)ds->token_map[tok];
    ds->lf_col = -1, ds->lf_dep = 0, ds->lf_tok = -1;
    CK(cudaStreamSynchronize(m->st));
}

void ds_leaf_open(stbl_model *m) {
    const char *e = getenv("STBL_DS_LEAF");
    if (!e || !e[0] || !atoi(e)) return;
    DsState *ds = ds_of(m);
    const Cfg &c = m->c;
    if (!m->drafter || !ds->attn_batch || ds_of(c)->kv_source.size() > 8) {
        fprintf(stderr, "stbl: STBL_DS_LEAF=1 skipped (needs DSpark drafter and attn_batch)\n");
        return;
    }
    double t0 = 1.0;
    if (const char *t = getenv("STBL_LEAF_T"); t && t[0]) {
        char *end = nullptr;
        t0 = strtod(t, &end);
        if (*end || !(t0 > 0) || !std::isfinite(t0))
            throw std::runtime_error(std::string("deepseek_v41: STBL_LEAF_T=") + t + " is not a number > 0");
    }
    const size_t hd = ds_of(c)->head_dim;
    const size_t comp_row_b = ds->kv_fp4 ? kDsCompKvFp4Bytes : hd * 4;
    const size_t idx_row_b = ds->kv_fp4 ? kDsIdxKFp4Bytes : (size_t)ds_of(c)->idim * 4;
    ds->lf_win = dalloc((size_t)c.layers * hd);
    ds->lf_cstate_kv = dalloc(8 * hd);
    ds->lf_cstate_sc = dalloc(8 * hd);
    ds->lf_c2_kv = dalloc(2 * hd);
    ds->lf_c2_sc = dalloc(2 * hd);
    ds->lf_kvs = dalloc((size_t)kMaxPos * hd);
    CK(cudaMalloc(&ds->lf_comp_kv, 8 * comp_row_b));
    CK(cudaMalloc(&ds->lf_idx_k, 8 * idx_row_b));
    CK(cudaMalloc(&ds->lf_save_kv, comp_row_b));
    CK(cudaMalloc(&ds->lf_save_ik, idx_row_b));
    CK(cudaMalloc(&ds->lf_picks, (size_t)ds_of(c)->index_topk * sizeof(int)));
    CK(cudaMalloc(&ds->lf_nd, 2 * sizeof(int)));
    CK(cudaMallocHost(&ds->lf_nh, 2 * sizeof(int)));
    if (ds->ib_ldk > 0) CK(cudaMalloc(&ds->lf_ib_keep, ds->ib_ldk));
    // ratio=0, dense=0: DeepSeek-V4.1 leaf handles both even and odd positions (ratio 1 & 2) exactly.
    m->leaf = stbl_leaf_new(t0, 0, 0, kMaxPos, ds_leaf_adopt);
    fprintf(stderr, "stbl: STBL_DS_LEAF=1 active (Y-tree runner-up leaf verification, 0-ULP, temperature prior %g)\n", t0);
}

void DsRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    const Cfg &c = m->c;
    const size_t n = (size_t)c.hc * c.dim, qd = (size_t)c.scratch, NP = kMaxPos;
    switch (step) {
    case LoadStep::kConfig:
        stbl_ledger_on_idle(stbl_pf_topk_forget);  // (kernels_prefill.cu's top-k scratch: freed when the last model closes)
        ds_config(m, g);
        stbl_pf_ds_defaults();  // the prefill's STBL_PF_XSUM_FP8=1, STBL_PF_XSUM=1 and STBL_PF_STRIDED=2 unless set (ops/prefill_xsum.cu)
        break;
    case LoadStep::kWeights:
        ds_weights(m, g);
        break;
    case LoadStep::kFiles:  // STBL_ENG_DIRECT: the Engram rows through the O_DIRECT descriptors
        if (const char *ed = getenv("STBL_ENG_DIRECT"); ed && ed[0]) ds_of(m)->eng_direct = atoi(ed);
        if (ds_of(m)->eng_direct && m->direct)
            for (int il : ds_of(m)->eng_layers)
                for (int r = 0; r < 2; r++) ds_of(m->L[il])->eng_rows.dfd[r] = m->rfd[ds_of(m->L[il])->eng_rows.shard[r]];
        break;
    case LoadStep::kRows: {  // the Engram rows' staging and (STBL_ENGRAM_URING, default on) their io_uring ring
        if ((ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads > 64) throw std::runtime_error("too many engram rows per layer");
        CK(cudaMallocHost(&ds_of(m)->eng_stage, (size_t)kMaxPos * std::max<size_t>(ds_of(m)->eng_layers.size(), 1) * 64 * 264));
        CK(cudaMalloc(&ds_of(m)->eng_raw, (size_t)kMaxPos * 64 * 264));
        if (const char *cm = getenv("STBL_ENGRAM_CACHE_MIB"); cm && cm[0] && atoi(cm) > 0) {
            const size_t mib = (size_t)atoi(cm);
            const char *tl = getenv("STBL_ENGRAM_TINYLFU");
            const bool tinylfu_on = tl && tl[0] && atoi(tl) != 0;
            ds_of(m)->eng_cache.init(mib, 264, tinylfu_on);
            fprintf(stderr, "stbl: STBL_ENGRAM_CACHE_MIB=%zu (%zu sets x 4 ways = %zu rows, tinylfu=%d sketch=%.2f MiB)\n",
                    mib, ds_of(m)->eng_cache.num_sets, ds_of(m)->eng_cache.num_sets * EngramCache::kWays,
                    ds_of(m)->eng_cache.tinylfu ? 1 : 0,
                    (double)ds_of(m)->eng_cache.sketch_bytes() / (1024.0 * 1024.0));
        }
        if (const char *dp = getenv("STBL_ENGRAM_DRAFT_PF"); dp && dp[0]) ds_of(m)->eng_draft_pf = atoi(dp) != 0;
        if (const char *edp = getenv("STBL_ENGRAM_DEDUP"); edp && edp[0]) ds_of(m)->eng_dedup = atoi(edp) != 0;
        if (ds_of(m)->eng_dedup && !ds_of(m)->eng_layers.empty())
            CK(cudaEventCreateWithFlags(&ds_of(m)->eng_dedup_ev, cudaEventDisableTiming));
        ds_of(m)->l20.open(c.dim, c.vocab, c.layers);
        if (ds_of(m)->l20.active())
            CK(cudaMalloc(&ds_of(m)->l20_emb, (size_t)kMaxPos * c.dim * sizeof(float)));
        if (const char *dl = getenv("STBL_CPU_DMA_LATENCY"); dl && dl[0] && atoi(dl)) {
            ds_of(m)->dma_lat.enable();
            if (ds_of(m)->dma_lat.fd >= 0) fprintf(stderr, "stbl: STBL_CPU_DMA_LATENCY=1 (/dev/cpu_dma_latency=0 active)\n");
        }
        const char *eu = getenv("STBL_ENGRAM_URING");
        if (!ds_of(m)->eng_layers.empty() && (!eu || !eu[0] || atoi(eu))) {
            RowRing &rr = ds_of(m)->eng_ring;
            const size_t per_layer = std::max<size_t>(1, (size_t)(ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads);
            const size_t mult = ds_of(m)->eng_draft_pf ? 2 : 1;
            const size_t max_rows = (size_t)kMaxPos * ds_of(m)->eng_layers.size() * per_layer * mult;
            const size_t max_ops = max_rows * 2 + 16;
            rr.ur = std::make_unique<Uring>();
            ring_setup(*rr.ur, (unsigned)max_ops);
            rr.left.assign(ds_of(m)->eng_layers.size(), 0);
            rr.cp.resize(max_rows * 2);
            rr.part_done.assign(max_rows, 0);
            if (const char *pm = getenv("STBL_ENGRAM_URING_PAD"); pm && pm[0]) rr.pad_mod8 = atoi(pm) != 0;
            int first_dfd = -1;
            for (int il : ds_of(m)->eng_layers)
                if (ds_of(m->L[il])->eng_rows.dfd[0] >= 0) { first_dfd = ds_of(m->L[il])->eng_rows.dfd[0]; break; }
            rr.pad_fd = first_dfd;
            if ((ds_of(m)->eng_direct & 2) && m->direct && m->dio_align >= 256) {  // a row or its scales span at most 2 blocks
                const size_t dio_bytes = (rr.cp.size() * 2 * m->dio_align + 4095) / 4096 * 4096;
                rr.dio = (uint8_t *)aligned_alloc(4096, dio_bytes);
                row_ring_register(rr, dio_bytes);
            } else if (rr.pad_mod8 && first_dfd >= 0) {
                rr.pad_buf = (uint8_t *)aligned_alloc(4096, 4096);
            }
            if (ds_of(m)->eng_cache.enabled()) rr.cache = &ds_of(m)->eng_cache;
            if (const char *ka = getenv("STBL_NVME_APST_MS"); ka && ka[0] && atoi(ka) > 0 && first_dfd >= 0) {
                ds_of(m)->nvme_ka.start(first_dfd, atoi(ka));
                rr.keepalive = &ds_of(m)->nvme_ka;
                fprintf(stderr, "stbl: STBL_NVME_APST_MS=%d (4 KiB O_DIRECT keepalive active)\n", atoi(ka));
            }
            fprintf(stderr, "stbl: engram io_uring: fixed_buf=%d pad_mod8=%d draft_pf=%d slots=%zu\n",
                    rr.fixed_buf ? 1 : 0, rr.pad_mod8 ? 1 : 0, ds_of(m)->eng_draft_pf ? 1 : 0, max_rows);
        }
        break;
    }
    case LoadStep::kStream:  // mHC's coefficients
        ds_of(m)->pre_mix = dalloc(NP * c.hc); ds_of(m)->pre_attn = dalloc(NP * c.hc); ds_of(m)->pre_ffn = dalloc(NP * c.hc);
        ds_of(m)->post = dalloc(NP * c.hc); ds_of(m)->comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kScratch:  // the attention's
        ds_of(m)->qr = dalloc(NP * ds_of(c)->q_rank); ds_of(m)->q = dalloc(NP * qd);
        ds_of(m)->o = dalloc(NP * qd);
        ds_of(m)->kvs = dalloc(NP * ds_of(c)->head_dim); ds_of(m)->compk = dalloc(NP * ds_of(c)->head_dim); ds_of(m)->compg = dalloc(NP * ds_of(c)->head_dim);
        ds_of(m)->low = dalloc(NP * ds_of(c)->o_groups * ds_of(c)->o_rank);
        ds_of(m)->idx_q = dalloc(NP * ds_of(c)->ih * ds_of(c)->idim); ds_of(m)->idx_w = dalloc(NP * ds_of(c)->ih); ds_of(m)->idx_score = dalloc(m->ctx);
        if (ds_of(m)->idx_prune) {
            const size_t max_pg = (size_t)(m->ctx / 64 + 2);
            ds_of(m)->idx_prune_ldp = (max_pg + 63) & ~size_t(63);
            ds_of(m)->idx_prune_ub = dalloc((size_t)64 * ds_of(m)->idx_prune_ldp);
            ds_of(m)->idx_prune_mask = (uint8_t *)dalloc(((size_t)64 * ds_of(m)->idx_prune_ldp + 3) / 4);
            ds_of(m)->idx_prune_stats = (unsigned long long *)dalloc(4);
            CK(cudaMemset(ds_of(m)->idx_prune_stats, 0, 16));
        }
        break;
    case LoadStep::kSwitches:
        if (const char *ab = getenv("STBL_ATTN_BATCH"); ab && ab[0]) ds_of(m)->attn_batch = atoi(ab) != 0;
        if (const char *fs = getenv("STBL_FUSE_SKIP"); fs && fs[0]) ds_of(m)->fuse_skip = atoi(fs);
        if (const char *hf = getenv("STBL_HC_FUSE"); hf && hf[0]) ds_of(m)->hc_fuse = atoi(hf) != 0;
        // STBL_KOLD (the earlier kernels, ops/common.cuh): the hc blocks ride only on the current ones, so STBL_KOLD implies
        // STBL_HC_RIDE=0 unless STBL_HC_RIDE is set, and both set non-zero is a contradiction
        if (const char *ko = getenv("STBL_KOLD"), *hr = getenv("STBL_HC_RIDE"); true) {
            const int kold = ko && ko[0] ? atoi(ko) : 0;
            if (hr && hr[0]) {
                ds_of(m)->hc_ride = atoi(hr) & 255;
                if (kold && ds_of(m)->hc_ride)
                    throw std::runtime_error(std::string("STBL_HC_RIDE=") + hr + " with STBL_KOLD=" + ko + ": the hc blocks ride only on "
                                             "the current kernels, which STBL_KOLD replaces; set STBL_HC_RIDE=0 or leave STBL_KOLD unset");
            } else if (kold) {
                ds_of(m)->hc_ride = 0;
                fprintf(stderr, "stbl: STBL_KOLD=%d: STBL_HC_RIDE off (the hc blocks ride only on the current kernels)\n", kold);
            }
        }
        ds_of(m)->xq2 = dalloc(NP * ds_of(c)->q_rank);
        ds_of(m)->pre_mix0 = ds_of(m)->pre_mix, ds_of(m)->h0 = m->h;
        // STBL_DS_CED: Context Encoder-Decoder non-final row skip for layer-wise prefill (0: off; 1 -> window; >= window: replay width)
        {
            int dec = -1;
            for (int il = 1; il < c.layers; il++) {
                if (!ds_of(m->L[il])->kv_source || ds_of(c)->ratio[il] != 1) continue;
                bool has_comp = false;
                for (int k = 0; k < il; k++)
                    if (ds_of(c)->ratio[k] > 1) { has_comp = true; break; }
                bool tail_clean = true;
                for (int k = il + 1; k < c.layers; k++)
                    if (ds_of(m->L[k])->kv_source) { tail_clean = false; break; }
                for (int k = il; k < c.layers; k++)
                    if (ds_of(m->L[k])->engram >= 0) { tail_clean = false; break; }
                if (has_comp && tail_clean) { dec = il; break; }
            }
            ds_of(m)->ced_layer = dec;
            if (const char *ce = getenv("STBL_DS_CED"); ce && ce[0]) {
                const int v = atoi(ce);
                if (v > 0) {
                    if (dec < 0) {
                        fprintf(stderr, "stbl: deepseek_v41: STBL_DS_CED=%d ignored (no CED decoder boundary)\n", v);
                    } else {
                        const int w = ds_of(c)->window;
                        ds_of(m)->ced_w = v == 1 ? w : std::max(v, w);
                        if (v > 1 && v < w)
                            fprintf(stderr, "stbl: deepseek_v41: STBL_DS_CED=%d raised to window=%d\n", v, w);
                        fprintf(stderr, "stbl: deepseek_v41: STBL_DS_CED=%d (decoder start layer %d, replay window %d)\n",
                                v, dec, ds_of(m)->ced_w);
                    }
                }
            }
        }
        break;
    case LoadStep::kLookahead:  // STBL_LENS (default on): the lens's buffers
        if (const char *ln = getenv("STBL_LENS"); ln && ln[0]) ds_of(m)->lens = atoi(ln) != 0;
        if (ds_of(m)->lens) {
            ds_of(m)->lens_pre = dalloc(NP * c.hc), ds_of(m)->lens_post = dalloc(NP * c.hc), ds_of(m)->lens_comb = dalloc(NP * c.hc * c.hc);
            ds_of(m)->lens_t0 = dalloc(NP * c.dim), ds_of(m)->lens_xn = dalloc(NP * c.dim);
        }
        break;
    case LoadStep::kLate:  // Engram's values and keys; the eviction's tails
        ds_of(m)->eng_vals = dalloc(NP * 64 * 256); ds_of(m)->eng_kv = dalloc(NP * (c.hc + 1) * c.dim);
        ds_evict_switches(m);
        break;
    case LoadStep::kLate2:  // the attention's picks and the indexer's switches and batch buffers
        CK(cudaMalloc(&ds_of(m)->attn_idx, NP * (ds_of(c)->window + ds_of(c)->index_topk + 8) * sizeof(int)));
        CK(cudaMalloc(&ds_of(m)->picks, NP * ds_of(c)->index_topk * sizeof(int)));
        if (const char *v = getenv("STBL_IDX_BATCH"); v && v[0]) ds_of(m)->idx_batch = atoi(v) != 0;
        if (const char *v = getenv("STBL_IDX_SHARE"); v && v[0]) ds_of(m)->idx_share = atoi(v) != 0;
        if (ds_of(c)->idim != 128) ds_of(m)->idx_batch = false;  // stbl_pf_index_score's width
        if (const char *v = getenv("STBL_IDX_CAND"); v && v[0]) ds_of(m)->idx_cand = atoi(v) != 0;
        // fewer kept keys than picks possible past the threshold: the masked full row
        if ((int64_t)(ds_of(c)->cand_blocks - 1) * ds_of(c)->cand_block + 1 < ds_of(c)->index_topk) ds_of(m)->idx_cand = false;
        if (ds_of(m)->idx_batch && ds_of(m)->attn_batch) {
            ds_of(m)->ib_score = dalloc(NP * ((size_t)m->ctx + 8));
            CK(cudaMalloc(&ds_of(m)->ib_nd, (size_t)c.layers * 2 * NP * sizeof(int)));
            CK(cudaMallocHost(&ds_of(m)->ib_nh, (size_t)c.layers * 2 * NP * sizeof(int)));
            if (ds_of(c)->cand_layer >= 0 && m->ctx > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block) {
                ds_of(m)->ib_ldk = (size_t)m->ctx / ds_of(c)->cand_block + 8;
                CK(cudaMalloc(&ds_of(m)->ib_keep, NP * ds_of(m)->ib_ldk));
                ds_of(m)->ib_bs = dalloc(NP * ds_of(m)->ib_ldk);
                CK(cudaMalloc(&ds_of(m)->ib_nb, NP * sizeof(int)));
                CK(cudaMalloc(&ds_of(m)->ib_cpicks, NP * ds_of(c)->cand_blocks * sizeof(int)));
            }
        }
        // Eagerly load vision weights when STBL_VISION=1; otherwise lazy-loaded on first stbl_dsv_encode
        if (ds_of(m)->vis_cfg.enabled) {
            const char *ve = getenv("STBL_VISION");
            if (ve && strcmp(ve, "1") == 0) {
                ds_of(m)->vision = ds_vision_create(m->f, ds_of(m)->vis_cfg, m->st);
            }
        }
        ds_leaf_open(m);
        break;
    case LoadStep::kGuess0:  // the guess's stream and its experts' sum
        ds_of(m)->sp_res = dalloc(NP * n);
        ds_of(m)->sp_sub = dalloc(NP * c.dim);
        break;
    case LoadStep::kGuess1:  // the guess's mHC coefficients
        ds_of(m)->sp_pre_attn = dalloc(NP * c.hc), ds_of(m)->sp_pre_ffn = dalloc(NP * c.hc), ds_of(m)->sp_post = dalloc(NP * c.hc);
        ds_of(m)->sp_comb = dalloc(NP * c.hc * c.hc);
        break;
    case LoadStep::kGuess2:  // the guess's attention picks
        CK(cudaMalloc(&ds_of(m)->sp_picks, NP * ds_of(c)->index_topk * sizeof(int)));
        break;
    }
}
