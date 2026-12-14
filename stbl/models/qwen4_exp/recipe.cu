// The Qwen3.8-Flash-Next recipe (core/recipe.h), text only, greedy, for both checkpoints of model_type qwen4_exp: the 4-bit one
// (local-inference-lab/Qwen3.8-Flash-Next-NVFP4 @ 7c4f1bc, its arithmetic the vLLM build it is served with: vLLM b40673cd0,
// b12x 1.3.0) and the official BF16 one (Qwen/Qwen3.8-Flash-Next @ 812d96e, its arithmetic Transformers' modeling_qwen4_exp.py).
// One class for both (the registry's factory sees no checkpoint): load decides QwState::kind at LoadStep::kConfig.
// A layer (vLLM models/qwen3_8_flash_next/model.py:249-300): the previous layer's MoE output written back into the 4 streams,
// fused with this layer's attention-side Gated Residual norm (back does it); on the PLE layer the write-back alone, then the
// n-gram update (layer_input), then the norm; the attention-side mix (sublayer input x, coefficients inj); GDN (36 layers) or
// QSA with its indexer (12 layers); the write-back fused with the MoE-side norm; the MoE-side mix; the MoE (the core's router,
// 512 routed experts, top 10, the shared expert with its sigmoid gate). After the last layer the final mixer gives the output
// head's input (no final norm). The draft head is the MTP layer (models/qwen4_exp/mtp.cu).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace (core/parts.h STBL_PART_RECIPE). No writable
// namespace-scope variables in this compile unit's files (the recipe's state is QwState, on the heap).

class QwRecipe final : public Recipe {
   public:
    explicit QwRecipe(const char *t, int hnorm = 1, std::vector<const char *> on = {}) : type(t), mtp_hnorm_bf16(hnorm), bf16_on(std::move(on)) {}
    const char *name() const override { return type; }  // the registry's model_type (core/derived_store.cu checks copies against it)
    // the quantization records (quantization_config, top level of config.json) next to text_config's records
    void meta(CkptMeta &g, const std::string &dir) const override;
    void load(stbl_model *m, const CkptMeta &g, LoadStep step) override;  // load.cu
    void close(stbl_model *m) override { stbl_qv_mm_forget(m); }  // the model's images (vision_mm.cpp), its forwards over
    RouterSpec router(const CkptMeta &g) const override;
    // a forward (layer.cu)
    void begin(stbl_model *m, const int *tokens, int n) override;
    void layer_input(stbl_model *m, int il, int n) override;
    bool dump_before_input() const override { return true; }  // the stream before the PLE update is the reference's layer output
    void front(stbl_model *m, int il, int n, int part) override;
    bool lookahead(const stbl_model *m) const override;
    const float *lookahead_input(stbl_model *m, int il, const float *res, int n) override;
    void shared_ffn(stbl_model *m, int il, const float *x, int n) override;
    const ExpertOp &expert_op(int il) const override;
    // STBL_QW_XQ_DIRECT: the experts read m->xn itself (qw_nvfp4_gemv), so the core's copy into m->moe_xq is skipped; STBL_QW_XIN_EARLY:
    // shared_ffn queued that copy already
    bool expert_input_ready(const stbl_model *m, int il) const override { return qw_of(m)->xsw.xq_direct || qw_of(m)->xin_early; }
    void back(stbl_model *m, int il, int n) override;
    void final_hidden(stbl_model *m, int n) override;
    bool guesses() const override { return guess_ok; }
    void guess_back(stbl_model *m, int il, const float *sum, int n) override;
    void guess_front(stbl_model *m, int t, int n) override;
    void state(stbl_model *m, StateList &s) const override;
    void state_fold(stbl_model *m) override;
    // the layer-wise prefill (prefill.cu)
    void pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) override;
    void pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) override;
    void pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) override;
    void pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) override;
    void pf_final(stbl_model *m, PfState &p, int j) override;
    void pf_end(stbl_model *m, PfState &p, bool ok) override;
    std::unique_ptr<Drafter> drafter(stbl_model *m, const CkptMeta &g, uint64_t slot) override;  // mtp.cu
    QwKind kind = QwKind::kNvfp4;  // QwState::kind, for expert_op (set at LoadStep::kConfig)
    bool x_fuse = false;           // QwXSw::fuse, for expert_op (likewise)
    bool guess_ok = true;          // the stall-time guess: on the 4-bit checkpoint only with STBL_SPEC_PF set (likewise)
    bool x_sum_g = false;          // QwState::round->moe_sum == kQwSumGrouped, for expert_op (likewise)
    int x_old = 7;                 // QwState::x_old, for expert_op (likewise)
    bool torch_ranks = false;      // RouterSpec::rank_rule kTorchSorted: the BF16 checkpoint unless STBL_QW_TIES_LOW=1 (likewise)
    bool tree_sum = false;         // RouterSpec::sum_rule kRankTree: the BF16 checkpoint unless STBL_QW_SUM_SEQ=1 (likewise)
    const char *type;              // qwen4_exp (Qwen3.8-Flash-Next) or qwen4_moe (Qwen4-35B-A3B: the same classes at other sizes)
    int mtp_hnorm_bf16;            // STBL_QW_MTP_HNORM where unset on the BF16 checkpoint (QwState::mtp_hnorm_def; the factory's)
    std::vector<const char *> bf16_on;  // switches "1" where unset on the BF16 checkpoint (load.cu qw_config; the factory's)
};

void QwRecipe::meta(CkptMeta &g, const std::string &dir) const {
    g.add_json(dir + "/config.json", "quantization_config", "quantization_config.");
}

// The router (Qwen3NextSparseMoeBlock's gate, BF16 weights and logits): softmax over the 512 logits rounded to BF16, top 10,
// w = p / (sum of the 10) with renormalize (norm_topk_prob). The core has no softmax score; the rule is declared kSigmoid and
// the ops layer's router hook (ops/router_softmax.cu, stbl_router_softmax_set on the model's stream at LoadStep::kWeights; its variant per pass by the
// pass's rows, qw_route_variant) computes the softmax in its place. sum_rule: the denominator's order: the BF16 checkpoint's as torch's
// router_top_value.sum(dim=-1) adds it on the GPU (kRankTree); the 4-bit checkpoint's one by one in rank order (kRank) until the probe
// of vLLM's topk_softmax settles it. rank_rule: the BF16 checkpoint's ranks as Transformers' torch.topk(router_probs, 10) (sorted)
// hands them to the experts' sum (equal probabilities in the order its sort leaves them); the 4-bit checkpoint's ties to the lower
// expert.
RouterSpec QwRecipe::router(const CkptMeta &g) const {
    RouterSpec r;
    r.fn = ScoreFn::kSigmoid;  // a softmax in fact: overridden in the ops layer (above)
    r.norm = NormRule::kSum, r.at = WeightAt::kOnOutput;
    r.sum_rule = tree_sum ? SumRule::kRankTree : SumRule::kRank;
    r.scale = 1.f;
    r.rank_rule = torch_ranks ? RankRule::kTorchSorted : RankRule::kLowerFirst;
    return r;
}

const ExpertOp &QwRecipe::expert_op(int il) const {
    if (kind != QwKind::kNvfp4) return kQwXopBf16;
    if (!x_fuse && x_old != 7 && !(x_old & kQwXOldTail)) return x_sum_g ? kQwXopNvfp4GO : kQwXopNvfp4O;  // the official FC1 tail
    return x_sum_g ? (x_fuse ? kQwXopNvfp4FG : kQwXopNvfp4G) : (x_fuse ? kQwXopNvfp4F : kQwXopNvfp4);
}

// Every GDN layer's recurrent state (kRecurrent: one row per value head) and convolution input ring; every QSA layer's k and v
// rows, the indexer's raw keys and pooled group keys (ratio positions per row); the PLE layer's convolution ring; the token
// history (the n-gram context). A guess writes no GDN state, no ring row and no PLE row.
void QwRecipe::state(stbl_model *m, StateList &s) const {
    QwState &y = *qw_of(m);
    const QwCfg &h = y.c;
    const size_t QKV = 2 * h.lk_heads * h.lhd + h.lv_heads * h.lhd, H = (size_t)m->c.hc * m->c.dim;
    const size_t kv = (size_t)h.kv_heads * h.hd * (y.round->kv_fp8 ? 1 : 2) / 4, ik = (size_t)h.idx_dim * (y.round->idx_key ? 1 : 2) / 4;
    for (int il = 0; il < m->c.layers; il++) {
        const QwLayer &W = y.layer[il];
        if (W.qsa) {
            s.e.push_back({StateKind::kAppend, il, (float *)W.kc, kv, m->ctx});
            s.e.push_back({StateKind::kAppend, il, (float *)W.vc, kv, m->ctx});
            s.e.push_back({StateKind::kAppend, il, (float *)W.ik, ik, m->ctx});
            s.e.push_back({StateKind::kAppend, il, W.gk, (size_t)h.idx_dim, m->ctx / h.idx_ratio + 1, h.idx_ratio});
        } else {
            StateEntry r{StateKind::kRecurrent, il, W.S, (size_t)h.lhd * h.lhd, h.lv_heads};
            r.written = false;
            s.e.push_back(r);
            StateEntry ring{StateKind::kRing, il, W.ring, QKV, h.ring};
            ring.written = false;
            s.e.push_back(ring);
        }
        if (W.ple) {
            StateEntry pr{StateKind::kRing, il, W.ple_ring, H, h.ple_ring};
            pr.written = false;
            s.e.push_back(pr);
        }
    }
    s.hist = &y.hist;
}

// The kept positions of the last forward folded into every GDN layer's committed state (before a session save).
void QwRecipe::state_fold(stbl_model *m) {
    QwState &s = *qw_of(m);
    for (const QwLayer &W : s.layer)
        if (!W.qsa)
            stbl_qw_gdn_rec(W.S, s.rec[m->rec_par] + (size_t)W.gidx * s.rec_layer, m->rec_pend, nullptr, nullptr, nullptr, 0, 0, 1, s.c.lv_heads,
                            s.fma_gdn(), m->st);
}

std::unique_ptr<Drafter> qw_mtp_make(stbl_model *m, const CkptMeta &g, uint64_t slot);  // mtp.cu

std::unique_ptr<Recipe> qwen4_exp_recipe() { return std::make_unique<QwRecipe>("qwen4_exp"); }
// Qwen4-35B-A3B: the draft head's pre_fc_norm_hidden as one group by default (STBL_QW_MTP_HNORM 0; the draft head only decides what is
// guessed, the outputs are the same either way); on by default, each where its own condition holds (the outputs are the same): the
// Gated Residual's kernel picked by n at the load (STBL_QW_GR_SEL), the attention's F11 projections of one input in one launch
// (STBL_QW_F11_MERGE) and the shared expert's gate and up in one (STBL_QW_SHGU), where the forms take them (qw_fold_report's lines)
std::unique_ptr<Recipe> qwen4_moe_recipe() {  // models/qwen4_moe/model.cuh
    return std::make_unique<QwRecipe>("qwen4_moe", 0, std::vector<const char *>{"STBL_QW_GR_SEL", "STBL_QW_F11_MERGE", "STBL_QW_SHGU"});
}
