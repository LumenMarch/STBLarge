// Inkling 2's part of the load (core/recipe.h LoadStep): config.json's text_config, the resident weights, the routed experts'
// segment table (NVFP4 or MXFP8 per layer, from the weights), the state and scratch buffers. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after models/inkling2/recipe.cu.

const char *const kIkPre = "model.llm.";
int g_ik_xw = 0, g_ik_inter = 0;  // the routed experts' input and SwiGLU widths, for ExpertOp's functions (one model a process)
float g_ik_cap_gate = 0, g_ik_cap_up = 0;
int g_ik_arm = 0;                 // the experts' product arm (IkArms::exp)
float *g_ik_xscr = nullptr;       // stbl_ik_xquant's scratch for the in-place quantization of the SwiGLU rows

void ik_config(stbl_model *m, const CkptMeta &g) {
    m->rs = std::make_unique<IkState>();
    IkState &s = *ik_of(m);
    m->c.rc = &s.c;
    Cfg &c = m->c;
    IkCfg &k = s.c;
    IkDims &d = k.d;
    c.vocab = g.u32("unpadded_vocab_size");
    c.dim = g.u32("hidden_size");
    c.inter = g.u32("intermediate_size");
    c.layers = g.u32("num_hidden_layers");
    c.experts = g.u32("n_routed_experts");
    c.topk = g.u32("num_experts_per_tok");
    c.hc = 1;
    c.eps = g.f32("rms_norm_eps");
    c.swiglu_limit = 0.f;
    c.scratch = c.dim;
    k.sliding.assign(c.layers, 0);
    for (const std::string &t : g.strs("local_layer_ids")) {
        const int il = std::stoi(t);
        if (il < 0 || il >= c.layers) throw std::runtime_error("inkling2: local_layer_ids " + t);
        k.sliding[il] = 1;
    }
    k.blk = g.u32("n_layers_per_attn_res_block");
    if (k.blk <= 0) throw std::runtime_error("inkling2: n_layers_per_attn_res_block");
    k.nblocks = (c.layers + k.blk - 1) / k.blk;
    k.cap_gate = g.f32("mlp_gate_softcap"), k.cap_up = g.f32("mlp_up_softcap");
    k.cap_final = g.kv.count("final_logit_softcapping") ? g.f32("final_logit_softcapping") : 0.f;
    // the screened output head (core/head_screen.cu: an MXFP6 copy scores every row, the candidates computed in the head's own
    // order by ops/head_bf16.cu) by default for this load, where the environment says nothing; the core reads it before
    // LoadStep::kLookahead, which unsets it again (before the load starts its threads)
    if (!getenv("STBL_HEAD_SCREEN")) setenv("STBL_HEAD_SCREEN", "1", 1), s.env_screen = true;
    if (!g.u32("use_value_norm_no_gamma") || !g.u32("attn_res_normalize_values") || g.u32("q_bias") || g.u32("o_bias") ||
        g.u32("pre_norm_pre_affine") || g.u32("final_norm_pre_affine"))
        throw std::runtime_error("inkling2: unexpected attention or norm configuration");
    d.dim = c.dim;
    d.K = g.u32("sconv_kernel_size");
    d.window = g.u32("sliding_window_size");
    d.maxpos = kMaxPos;
    d.mmax = k.nblocks + 2;
    d.eps = c.eps;
    d.qk_thr = g.f32("qk_l2_clip_threshold");
    d.rel_thr = g.f32("rel_l2_clip_threshold");
    d.log_alpha = g.f32("log_scaling_alpha");
    d.log_floor = g.u32("log_scaling_n_floor");
    IkArms a;  // STBL_IK_ARMS ("name=v,..."): another arm for an on-machine check against the official, else these
    int v[12] = {a.qk, a.pv, a.bar_qk, a.bar_pv, a.sconv_fma, a.dconv_pair, a.relbias, a.l2_fma, a.l2_recip, a.exp, a.proj, a.bar_pos};
    if (const char *e = getenv("STBL_IK_ARMS")) {
        if (stbl_ik_arms_parse(e, v)) throw std::runtime_error(std::string("STBL_IK_ARMS: cannot read \"") + e + "\"");
        fprintf(stderr, "stbl: inkling2 arms from STBL_IK_ARMS: %s\n", e);
    }
    a = IkArms{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]};
    d.qk = a.qk, d.pv = a.pv, d.bar_qk = a.bar_qk, d.bar_pv = a.bar_pv, d.sconv_fma = a.sconv_fma, d.dconv_pair = a.dconv_pair;
    d.relbias = a.relbias, d.l2_fma = a.l2_fma, d.l2_recip = a.l2_recip, d.proj = a.proj, d.bar_pos = a.bar_pos;
    if (d.K < 2 || d.window < 1) throw std::runtime_error("inkling2: convolution or window size");
    k.kv_ring = d.window + kMaxPos - 1;
    k.conv_rows = d.K - 1 + kMaxPos;
    g_ik_xw = c.dim, g_ik_inter = c.inter, g_ik_cap_gate = k.cap_gate, g_ik_cap_up = k.cap_up, g_ik_arm = a.exp;
}

// A BF16 matrix NAME [rows][k] (as stored), uploaded as is; rows from the tensor, k checked.
const void *ik_matrix(const StDir &f, const std::string &name, int k, int *rows) {
    const StTensor &t = need(f, name);
    if (t.type != DT_BF16 || t.dims.size() != 2 || t.dims[0] != (uint64_t)k) throw std::runtime_error(name + ": unexpected shape or dtype");
    *rows = (int)t.dims[1];
    return upload(f, t);
}

// fp32 copy of a small tensor with `want` values (0: any).
float *ik_f32(const StDir &f, const std::string &name, size_t want) {
    const StTensor &t = need(f, name);
    const size_t n = t.nbytes / (t.type == DT_F32 ? 4 : 2);
    if (want && n != want) throw std::runtime_error(name + ": " + std::to_string(n) + " values, not " + std::to_string(want));
    return upload_f32(f, name);
}

// The routed experts' segment table (core/expert_store.h). Each layer stores w13 (gate and up rows interleaved, [2 inter][dim]) and
// w2 ([dim][inter]) for all experts in one tensor each, their block scales likewise: an expert is four stretches of its shard.
// NVFP4 (a layer with w13_weight_amax): codes two a byte, an E4M3 scale per 16, and per expert alpha = amax / denominator (fp32
// division) kept resident and copied behind each matrix's scales when its codes' first piece lands (ExpSeg::cs_*). MXFP8: E4M3
// codes, a UE8M0 scale per 32. The slot: w13 codes | scales [| alpha] | (256-aligned) w2 codes | scales [| alpha].
void ik_expert_srcs(stbl_model *m, Layer &l, IkLayer &y, const std::string &pre) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const int E = c.experts;
    ExpertLayout &xs = l.xs;
    y.fp4 = f.tensor(pre + "w13_weight_amax") != nullptr;
    const char *nm[2] = {"w13", "w2"};
    const int rows[2] = {2 * c.inter, c.dim}, ks[2] = {c.dim, c.inter};
    xs.nseg = 4, xs.matrices = 2;
    uint64_t at = 0;
    for (int p = 0; p < 2; p++) {
        const uint64_t code = y.fp4 ? (uint64_t)rows[p] * ks[p] / 2 : (uint64_t)rows[p] * ks[p];
        const uint64_t sc = (uint64_t)rows[p] * ks[p] / (y.fp4 ? 16 : 32);
        const StTensor &w = need(f, pre + nm[p] + "_weight"), &s = need(f, pre + nm[p] + "_weight_scale");
        if (w.nbytes != (uint64_t)E * code || s.nbytes != (uint64_t)E * sc || (!y.fp4 && w.type != DT_F8_E4M3) || (y.fp4 && s.type != DT_F8_E4M3))
            throw std::runtime_error(pre + nm[p] + ": unexpected expert tensors");
        const uint32_t cs = y.fp4 ? 4 : 0;
        xs.seg[2 * p] = {at, code, 0, 0, (int8_t)p, cs ? at + code + sc : 0, cs};
        xs.seg[2 * p + 1] = {at + code, sc, 0, 0, (int8_t)p, 0, 0};
        xs.mat_at[p] = at;
        xs.src[2 * p].resize(E), xs.src[2 * p + 1].resize(E);
        for (int e = 0; e < E; e++) {
            xs.src[2 * p][e] = {w.shard, w.offset + (uint64_t)e * code, 0};
            xs.src[2 * p + 1][e] = {s.shard, s.offset + (uint64_t)e * sc, 0};
        }
        if (y.fp4) {
            const std::vector<float> amax = host_f32(f, pre + nm[p] + "_weight_amax"),
                                     den = host_f32(f, pre + nm[p] + "_weight_outer_scale_denominator");
            if ((int)amax.size() != E || den.size() != 1) throw std::runtime_error(pre + nm[p] + ": amax / denominator");
            float *tab;
            CK(cudaMallocHost(&tab, (size_t)E * 4));
            for (int e = 0; e < E; e++) tab[e] = amax[e] / den[0];
            xs.cs_host[2 * p] = (const uint8_t *)tab;
        }
        at += (code + sc + cs + 255) / 256 * 256;
    }
    xs.slot = at;
    xs.piece_read = kPiece;
}

void ik_weights(stbl_model *m) {
    const StDir &f = m->f;
    Cfg &c = m->c;
    IkState &s = *ik_of(m);
    IkCfg &k = s.c;
    const std::string P = kIkPre;
    const size_t D = c.dim;
    embed_open(m, need(f, P + "embed.weight"));
    s.embed_norm = ik_f32(f, P + "embed_norm.weight", D);
    {  // the output head: its first unpadded_vocab_size rows (the rest are padding), BF16 [vocab][dim]
        const StTensor &t = need(f, P + "unembed.weight");
        if (t.type != DT_BF16 || t.dims.size() != 2 || t.dims[0] != D || t.dims[1] < (uint64_t)c.vocab) throw std::runtime_error("unexpected unembed");
        const size_t bytes = (size_t)c.vocab * D * 2;
        CK(cudaMalloc(&m->head, bytes));
        CK(cudaMemcpy(m->head, f.data(t), bytes, cudaMemcpyHostToDevice));
        g_uploaded += bytes;
        g_up_list.emplace_back(m->head, bytes);
    }
    m->out_norm = ik_f32(f, P + "norm.weight", D);
    s.out_query = ik_f32(f, P + "attn_res.output_query", D);
    s.layer.resize(c.layers);
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        IkLayer &y = s.layer[il];
        IkLayerW &w = y.w;
        l.rl = &y;
        const std::string b = P + "layers." + std::to_string(il) + ".", a = b + "attn.";
        w.full = !k.sliding[il], w.first = il % k.blk == 0;
        int rq, rk, rv, rr, rs, rg, ro, rx;
        w.wq = ik_matrix(f, a + "wq_du.weight", (int)D, &rq);
        w.wk = ik_matrix(f, a + "wk_dv.weight", (int)D, &rk);
        w.wv = ik_matrix(f, a + "wv_dv.weight", (int)D, &rv);
        w.wr = ik_matrix(f, a + "wr_du.weight", (int)D, &rr);
        w.ws = ik_matrix(f, a + "attn_sink_proj.weight", (int)D, &rs);
        w.wg = ik_matrix(f, a + "gate_attn.weight", (int)D, &rg);
        const StTensor &wo = need(f, a + "wo_ud.weight");
        if (wo.type != DT_BF16 || wo.dims.size() != 2 || wo.dims[1] != D) throw std::runtime_error(a + "wo_ud.weight: unexpected");
        w.wo = upload(f, wo);
        w.heads = rs;
        w.hd = w.heads ? rq / w.heads : 0;
        w.dr = w.heads ? rr / w.heads : 0;
        w.kvh = w.hd ? rk / w.hd : 0;
        if (!w.heads || rq % w.heads || rr % w.heads || rk % w.hd || rv != rk || rg != rq || (int)wo.dims[0] != rq || w.kvh <= 0 ||
            w.heads % w.kvh)
            throw std::runtime_error(a + ": attention shapes");
        w.q_scale = ik_f32(f, a + "q_l2_clip.scale", (size_t)rq);
        w.r_scale = ik_f32(f, a + "rel_l2_clip.scale", (size_t)rr);
        const StTensor &pj = need(f, a + "rel_logits_proj.proj");
        if (pj.dims.size() != 2 || (int)pj.dims[1] != w.dr) throw std::runtime_error(a + "rel_logits_proj.proj: unexpected");
        w.ext = (int)pj.dims[0];
        w.proj = upload_f32(f, a + "rel_logits_proj.proj");
        const int K = k.d.K, KV = rk;
        if (w.full) {
            const char *in[3] = {"q_input_norm", "k_input_norm", "v_input_norm"};
            for (int i = 0; i < 3; i++) w.in_norm[i] = ik_f32(f, b + in[i] + ".weight", D);
            w.k_sw = ik_f32(f, a + "k_sconv.static_w", (size_t)K * KV);
            w.v_sw = ik_f32(f, a + "v_sconv.static_w", (size_t)K * KV);
            w.k_wp = ik_matrix(f, a + "k_sconv.weight_proj", (int)D, &rx);
            if (rx != w.kvh * K) throw std::runtime_error(a + "k_sconv.weight_proj: unexpected");
            w.v_wp = ik_matrix(f, a + "v_sconv.weight_proj", (int)D, &rx);
            if (rx != w.kvh * K) throw std::runtime_error(a + "v_sconv.weight_proj: unexpected");
        } else {
            w.in_norm[0] = w.in_norm[1] = w.in_norm[2] = ik_f32(f, b + "attn_norm.weight", D);
            w.k_conv = ik_f32(f, a + "k_sconv.weight", (size_t)KV * K);  // nn.Conv1d [C][1][K], read as [C][K]
            w.v_conv = ik_f32(f, a + "v_sconv.weight", (size_t)KV * K);
        }
        w.attn_sconv = ik_f32(f, b + "attn_sconv.weight", D * K);
        w.mlp_sconv = ik_f32(f, b + "mlp_sconv.weight", D * K);
        w.mlp_norm = ik_f32(f, b + "mlp_norm.weight", D);
        w.mlp_q = ik_f32(f, P + "attn_res.mlp_queries." + std::to_string(il), D);
        if (il > 0) {  // attn_queries.N is layer N + 1's (its attention input's queries: one, or q, k, v)
            const std::string qn = P + "attn_res.attn_queries." + std::to_string(il - 1);
            const StTensor &qt = need(f, qn);
            w.nq = (int)(qt.nbytes / (qt.type == DT_F32 ? 4 : 2) / D);
            if (w.nq < 1 || w.nq > 3 || (!w.full && w.nq != 1)) throw std::runtime_error(qn + ": unexpected");
            w.attn_q = ik_f32(f, qn, (size_t)w.nq * D);
        }
        l.gate_w = ik_f32(f, b + "mlp.gate.weight", (size_t)c.experts * D);  // the fp32 router (exact widening)
        l.gate_b = ik_f32(f, b + "mlp.gate.bias", (size_t)c.experts);
        l.bias_h = host_f32(f, b + "mlp.gate.bias");
        ik_expert_srcs(m, l, y, b + "mlp.experts.");
        // the layer's state
        y.s.kv_ring = w.full ? 0 : k.kv_ring;
        const size_t kv_rows = w.full ? (size_t)m->ctx : (size_t)k.kv_ring;
        y.s.kc = dalloc(kv_rows * KV), y.s.vc = dalloc(kv_rows * KV);
        y.s.conv_rows = k.conv_rows;
        y.s.conv[0] = dalloc((size_t)k.conv_rows * KV), y.s.conv[1] = dalloc((size_t)k.conv_rows * KV);
        y.s.conv[2] = dalloc((size_t)k.conv_rows * D), y.s.conv[3] = dalloc((size_t)k.conv_rows * D);
        k.wide_heads = std::max(k.wide_heads, w.heads), k.wide_kvh = std::max(k.wide_kvh, w.kvh);
        k.wide_hd = std::max(k.wide_hd, w.hd), k.wide_dr = std::max(k.wide_dr, w.dr);
    }
    k.sk_cap = m->ctx;
    if (m->ctx > kIkMaxKeys)  // stbl_ik_attn's limit (models/inkling2/kernels.h): a step past it returns -1 with stbl_ik_attn's error
        fprintf(stderr, "stbl: inkling2: a context of %d positions; a full-attention layer takes at most %d keys (torch's softmax order is read for "
                        "rows up to %d values), so a step at position %d or later stops with an error\n", m->ctx, kIkMaxKeys, kIkMaxKeys + 1, kIkMaxKeys);
    s.scr = dalloc(stbl_ik_scratch_floats(&k.d, k.wide_heads, k.wide_kvh, k.wide_hd, k.wide_dr, k.sk_cap));
    s.blk = dalloc((size_t)k.nblocks * kMaxPos * D);
    s.emb = dalloc((size_t)kMaxPos * D);
    g_ik_xscr = dalloc((size_t)kMaxPos * c.topk * std::max(c.inter, c.dim));
}

void IkRecipe::load(stbl_model *m, const CkptMeta &g, LoadStep step) {
    if (step == LoadStep::kConfig) return ik_config(m, g);
    IkState &s = *ik_of(m);
    if (step == LoadStep::kLookahead && s.env_screen) unsetenv("STBL_HEAD_SCREEN"), s.env_screen = false;
    if (step == LoadStep::kLate2) {  // the output head as torch's BF16 F.linear takes one position, then the final softcap
        stbl_hb_open_order(m->head, m->c.vocab, m->c.dim, 1, s.c.cap_final);
        s.hook_head = m->head;
        // the screen's bound on the chain's rounding (ops/head_bf16.cu stbl_hb_bound): STBL_IK_HEAD_BOUND=1 (default) the chain's
        // bound with no extra alignment bits and up to 4 truncations a step, 0 the GEMV's gamma the core's cb has (not a bound
        // for the chain: 288 steps round more than 149 times)
        const char *hbd = getenv("STBL_IK_HEAD_BOUND");
        if (m->hs_c && (!hbd || !hbd[0] || atoi(hbd))) stbl_hb_bound(m->head, m->hs_c);
    }
    if (step != LoadStep::kWeights) return;
    ik_weights(m);
    fp4.assign(m->c.layers, 0);
    for (int il = 0; il < m->c.layers; il++) fp4[il] = ik_of(m)->layer[il].fp4;
}
