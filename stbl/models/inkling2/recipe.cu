// The Inkling 2 recipe (core/recipe.h): thinkingmachines/Inkling-2-Small @ 885d78b (NVFP4 main checkpoint), greedy; images:
// their features (the official vision tower in the serve's process, models/inkling2/vision_serve.py) at the image tokens' rows.
// Reference: Transformers @ cff9901 modeling_inkling2.py (eager attention, the only path), its MoE with the checkpoint's NVFP4
// (4/6 activations, fouroversix) and MXFP8 experts as the definition of the S2 reference. A layer (kernels_layer.cu, one call
// each half): the block attention residual over the block states and the stream, the input norms, the q / rel / k / v / sink
// projections with their L2 clips (and the position scale in full-attention layers), the short convolutions of k and v
// (dynamic in full-attention layers), the eager attention with the per-token sink and relative bias over the keys a decode step
// sees, the output gate, o_proj, the post-attention convolution and residual, the block attention residual of the MLP; the core's
// sigmoid router (route_scale on the outputs, the halving-tree sum) and routed experts (models/inkling2/experts.cu, no shared
// expert); the post-MLP convolution and bf16(residual + it). Every position is computed as a one-position forward computes it,
// so a forward of n positions gives n decode steps' values. Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace.

class IkRecipe final : public Recipe {
   public:
    const char *name() const override { return "inkling2"; }
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // models/inkling2/load.cu
    RouterSpec router(const CkptMeta &g) const override;
    void begin(stbl_model *m, const int *tokens, int n) override;
    void front(stbl_model *m, int il, int n, int part) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    void state(stbl_model *m, StateList &s) const override;
    const ExpertOp &expert_op(int il) const override;  // models/inkling2/experts.cu
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    bool lookahead(const stbl_model *m) const override { return ik_of(m)->lens > 0; }
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    bool guesses() const override { return true; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override;
    void guess_front(stbl_model *m, int t, int n) override;
    // the draft head of mtp.safetensors (STBL_DSPARK; models/inkling2/drafter.cu)
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;
    // the layer-wise prefill (models/inkling2/prefill.cu): each position as a decode step computes it, the routed experts read
    // once a layer for the pass
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    int block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out, float *pre_out,
                   int stage) override;
    void close(stbl_model *m) override { stbl_qv_mm_forget(m); }  // the model's images (models/qwen4_exp/vision_mm.cpp)
    std::vector<char> fp4;  // per layer: NVFP4 experts (else MXFP8), from the weights at load
};

// sigmoid scores in fp32 (the fp32 router), top k of score + gate bias, w = s / (sum + 1e-20) * route_scale on the experts'
// outputs (Inkling2's MoE: routing_weights after down), the sum torch's halving tree in topk(sorted=False)'s order.
RouterSpec IkRecipe::router(const CkptMeta &g) const {
    if (!g.u32("use_gate_bias") || g.u32("n_shared_experts") != 0) throw std::runtime_error("inkling2: unexpected MoE configuration");
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid, r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput;
    r.sum_rule = SumRule::kPairTree;
    r.scale = g.f32("route_scale");
    return r;
}

// The block states before layer il (a block's first layer stores its input as the next one).
int ik_blocks_before(const IkCfg &c, int il) { return (il + c.blk - 1) / c.blk; }

// The embedding rows, then embed_norm into the stream h; an image's rows then take its features (Inkling2Model.forward: the
// normed embeddings, masked_scatter of the image features at the image tokens).
void IkRecipe::begin(stbl_model *m, const int *tokens, int n) {
    const Cfg &c = m->c;
    IkState &s = *ik_of(m);
    s.conc_back = nullptr, s.conc_run = nullptr;  // (a batched forward that threw leaves them)
    embed_rows(m, tokens, n);
    for (int j = 0; j < n; j++) stbl_embed(s.emb + (size_t)j * c.dim, m->embed, m->emb.fd[0] >= 0 ? j : tokens[j], c.dim, 1, m->st);
    stbl_ik_embed_norm(m->h, s.emb, s.embed_norm, &s.c.d, n, m->st);
    if (QvMm *mm = stbl_qv_mm_find(m)) stbl_qv_mm_embed(mm, m->h, m->pos, n, c.dim, 1, m->st);  // image tokens: their features
}

// Part 1 (plain launches: the key ranges and the convolutions' rows depend on the position): the whole front half into res (the
// attention residual) and xn (the FFN input, which the routers read). Parts 0 and 2 queue nothing.
void IkRecipe::front(stbl_model *m, int il, int n, int part) {
    if (part != 1) return;
    IkState &s = *ik_of(m);
    IkLayer &y = s.layer[il];
    mark(m, T_ATTN);
    stbl_ik_front(&y.w, &s.c.d, &y.s, s.scr, s.c.sk_cap, m->h, s.blk, ik_blocks_before(s.c, il), m->res, m->xn, n, m->pos, m->st);
}

// No shared expert: the core adds moe_out to the routed sum, so zero (bf16(sum + 0) = bf16(sum): the sum starts from +0).
void IkRecipe::shared_ffn(stbl_model *m, int il, const float *x, int n) {
    CK(cudaMemsetAsync(m->moe_out, 0, (size_t)n * m->c.dim * sizeof(float), m->st));
}

// The post-MLP convolution of the experts' sum and the layer's output into h (in a batched forward, per sequence: conc.cu).
void IkRecipe::back(stbl_model *m, int il, int n) {
    IkState &s = *ik_of(m);
    if (s.conc_back) return s.conc_back(m, il);
    IkLayer &y = s.layer[il];
    stbl_ik_back(&y.w, &s.c.d, &y.s, s.scr, m->sub, m->res, m->h, n, m->pos, m->st);
}

// The block attention residual with the output query over every block state and h, then the final norm: the head's input.
void IkRecipe::final_hidden(stbl_model *m, int n) {
    IkState &s = *ik_of(m);
    stbl_ik_final(s.out_query, m->out_norm, &s.c.d, s.scr, m->h, s.blk, s.c.nblocks, m->xn, n, m->st);
}

// The look-ahead lens: layer il + 1's router input guessed from res, the stream after layer il's attention, as layer il + 1's MLP
// input is made (its block attention residual over the block states written so far and the stream, then its MLP norm), in one
// launch (as stbl_ik_final's dozen launches it cost more than it saved, lens-1213). STBL_LENS=1: res stands for layer il + 1's
// stream (stbl_ik_lens). 2 (default, stbl_ik_lens2): res plus the terms of the two short convolutions between them that the
// positions before this forward give (layer il's post-MLP one, layer il + 1's post-attention one: their rows are in the rings);
// at a block's first layer, its input (res and the post-MLP term) as a new block state and its restarted stream (the
// post-attention term), as stbl_ik_front reads them. Queued in moe_front (a graph segment: the position from d_pos when graphs
// replay); the core scores layer il + 1's router on it for the prefetch. Only what to read: nothing in the output.
const float *IkRecipe::lookahead_input(stbl_model *m, int il, const float *res, int n) {
    IkState &s = *ik_of(m);
    if (!s.lens || il + 1 >= m->c.layers) return nullptr;
    const IkLayer &y = s.layer[il], &t = s.layer[il + 1];
    const int nb = ik_blocks_before(s.c, il + 1);
    if (s.lens == 1) {
        stbl_ik_lens(s.lens_xn, s.blk, nb, res, t.w.mlp_q, t.w.mlp_norm, &s.c.d, n, m->st);
    } else {
        stbl_ik_lens2(s.lens_xn, s.blk, nb, res, y.s.conv[3], y.w.mlp_sconv, t.s.conv[2], t.w.attn_sconv, y.s.conv_rows, t.w.first,
                      m->graph_now ? (const unsigned *)m->d_pos : nullptr, (int)m->pos, t.w.mlp_q, t.w.mlp_norm, &s.c.d, n, m->st);
    }
    return s.lens_xn;
}

// The stall-time guess (core/moe_guess.cu; GLM's, models/glm5_next/recipe.cu, on Inkling's layer): guess_back is back on the guessed
// sum into sp_h, its convolution's ring not written (the real back writes it); guess_front is layer t's front half on sp_h with
// the guess's own attention residual sp_res and FFN input sp_xn, the rows it writes in t's state (keys, values, three
// convolution rings) saved and put back (guess_save). At a block's first layer it also stores sp_h as that block's state, which
// the real front half of t writes again before anything reads it. Its scratch is the layer kernels' scr: the main stream waits
// for the guess (sp_t1) before the back half that uses it next.
void IkRecipe::guess_back(stbl_model *m, int il, const float *sum, int n) {
    IkState &s = *ik_of(m);
    IkLayer &y = s.layer[il];
    stbl_ik_back_guess(&y.w, &s.c.d, &y.s, s.scr, sum, m->res, m->sp_h, n, m->pos, m->st);
}

void IkRecipe::guess_front(stbl_model *m, int t, int n) {
    IkState &s = *ik_of(m);
    IkLayer &y = s.layer[t];
    guess_save(m, t, m->pos, n);
    stbl_ik_front(&y.w, &s.c.d, &y.s, s.scr, s.c.sk_cap, m->sp_h, s.blk, ik_blocks_before(s.c, t), s.sp_res, m->sp_xn, n, m->pos, m->st);
    guess_restore(m);
}

// Per layer: the keys and values (a sliding layer's ring of window + kMaxPos - 1 rows, a full-attention layer's rows by
// position), the four convolutions' input rings. The block states belong to the forward's positions only (not a state).
void IkRecipe::state(stbl_model *m, StateList &s) const {
    const IkState &y = *ik_of(m);
    for (int il = 0; il < m->c.layers; il++) {
        const IkLayer &L = y.layer[il];
        const size_t KV = (size_t)L.w.kvh * L.w.hd;
        const StateKind kv = L.s.kv_ring ? StateKind::kRing : StateKind::kAppend;
        const int rows = L.s.kv_ring ? L.s.kv_ring : m->ctx;
        s.e.push_back({kv, il, L.s.kc, KV, rows});
        s.e.push_back({kv, il, L.s.vc, KV, rows});
        const size_t cw[4] = {KV, KV, (size_t)m->c.dim, (size_t)m->c.dim};
        for (int i = 0; i < 4; i++) s.e.push_back({StateKind::kRing, il, L.s.conv[i], cw[i], L.s.conv_rows});
    }
}

// stbl_block_test: layer il alone for one position pos (token unused): h_in [nblocks before il + 1][dim] = the layer's block
// states, then its input; the layer's front half, the core's MoE and its back half; h_out [dim] = the layer's output. pre_in,
// pre_out, stage unused. The layer's state at pos is written (a test's own session).
int IkRecipe::block_test(stbl_model *m, int il, int pos, int token, const float *h_in, const float *pre_in, float *h_out, float *pre_out,
                         int stage) {
    IkState &s = *ik_of(m);
    const size_t D = m->c.dim;
    const int nb = ik_blocks_before(s.c, il);
    s.conc_back = nullptr, s.conc_run = nullptr;
    for (int b = 0; b < nb; b++) CK(cudaMemcpy(s.blk + (size_t)b * kMaxPos * D, h_in + b * D, D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m->h, h_in + nb * D, D * 4, cudaMemcpyHostToDevice));
    const int keep = m->pos;
    m->pos = pos;
    block_front(m, il, 1);
    block_back(m, il, 1);
    m->pos = keep;
    CK(cudaStreamSynchronize(m->st));
    CK(cudaMemcpy(h_out, m->h, D * 4, cudaMemcpyDeviceToHost));
    return 0;
}

std::unique_ptr<Recipe> inkling2_recipe() { return std::make_unique<IkRecipe>(); }
