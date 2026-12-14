// GLM-5.3-Flash state: the fields of stbl_model, Cfg and Layer that only this model has, behind the core's recipe pointers
// (core/engine_types.h RecipeState): stbl_model::rs is the GlmState (made at LoadStep::kConfig), Cfg::rc its GlmCfg, Layer::rl a
// GlmLayer; glm_of gives each typed (models/glm5_next/access.h). Not a compile unit: stbl/model.cu includes it inside the
// anonymous namespace, after core/recipe.h.

// A linear layer: FP8 e4m3 codes with 128 x 128 block scales (fp32 weight_scale_inv), W8A8 with per-128 dynamic activation
// quantization (ops/gemv_fp8_b128.cu); or BF16.
struct GLinear {
    bool fp8 = false;
    void *w = nullptr;
    float *ws = nullptr;
    int rows = 0, k = 0;
};

struct GlmCfg {
    int kda_heads = 0, kda_hd = 0, conv_kw = 0;  // linear_attn_config num_heads, head_dim, short_conv_kernel_size
    float lower = 0;                               // gate_lower_bound
    int heads = 0, q_rank = 0, kv_rank = 0, nope = 0, vdim = 0;  // MLA (qk_rope_head_dim 0: NoPE)
    int idx_heads = 0, idx_dim = 0, idx_topk = 0, kpool = 0;     // the DSA k-pool indexer
    bool idx_tail = true;                                        // index_kpool_always_select_tail
    int dense_inter = 0;                                         // intermediate_size (the dense layers)
    float hc_eps = 0;
    int sinkhorn = 0;                                            // hc_sinkhorn_iters
    int mtp = 0;                                                 // num_nextn_predict_layers
    std::vector<char> kda;    // per layer: linear_attention
    std::vector<char> dense;  // per layer: mlp_layer_types "dense"
    int ring = 0;             // the convolution input ring's rows: kw - 1 + kMaxPos
    int iring = 0;            // the index keys' and gate scores' ring rows: kpool - 1 + kMaxPos (a group is pooled once whole)
};

struct GlmLayer {
    bool kda = false, dense = false;
    void *hc_fn[2] = {};                            // [0] attention, [1] ffn: BF16 [(2 + hc) hc][hc dim]
    float *hc_scale[2] = {}, *hc_base[2] = {};      // F32 [3], [(2 + hc) hc]
    float *in_norm = nullptr, *post_norm = nullptr;  // input_layernorm, post_attention_layernorm
    // KDA (BF16 projections)
    GLinear q, k, v, fa, fb, ga, gb, b, o;
    float *conv_w = nullptr;                         // [3 heads hd][kw] fp32: q_conv1d, k_conv1d, v_conv1d one after another
    float *A_log = nullptr, *dt = nullptr, *o_norm = nullptr;
    int kidx = -1;                                   // its place among the KDA layers (record buffers)
    float *S = nullptr;                              // committed recurrent state [heads][hd][hd] (kRecurrent)
    float *ring = nullptr;                           // convolution inputs [ring][3 heads hd] (kRing)
    // MLA (FP8 q_a, q_b, kv_a, o; BF16 kv_b) and its indexer (BF16)
    GLinear q_a, q_b, kv_a, kv_b, o_mla;
    float *q_a_norm = nullptr, *kv_a_norm = nullptr;
    GLinear wq_b, wk, wproj, kgate;
    float *k_norm_w = nullptr, *k_norm_b = nullptr, *ape = nullptr;
    uint16_t *kv = nullptr;                          // latent rows [ctx][kv_rank] BF16 (kAppend)
    uint16_t *tk = nullptr, *tg = nullptr;           // index keys, gate scores [iring][idx_dim] BF16 (kRing, position p in
                                                     // row p % iring)
    float *gk = nullptr;                             // pooled keys [ctx / kpool + 1][idx_dim] (kAppend, kpool per row)
    int *picks = nullptr;                            // [kMaxPos][idx_topk / kpool] pools of the positions that pick
    bool picked[kMaxPos] = {};
    // dense FFN (layers 0 .. 2) and shared expert (FP8)
    GLinear d_gate, d_up, d_down, sh_gate, sh_up, sh_down;
};

// The layer-wise prefill's buffers (GlmRecipe::pf_alloc): per position of a pass and per sub-chunk; models/glm5_next/prefill.cu.
struct GlmPf {
    float *S = nullptr;                                   // [cap][hc dim]: the pass's streams
    float *post = nullptr, *comb = nullptr;               // [cap][hc], [cap][hc hc]: ffn_hc's of the layer (pf_back)
    float *pre = nullptr, *apost = nullptr, *acomb = nullptr, *part = nullptr;  // per sub-chunk: attn_hc's, mixes
    float *hcin = nullptr, *x = nullptr, *att = nullptr;  // [sub][dim]
    float *qkv_raw = nullptr, *qkv = nullptr;             // [3][sub][heads hd], [sub][3 heads hd]
    float *fa = nullptr, *fb = nullptr, *ga = nullptr, *gb = nullptr, *bb = nullptr;
    float *rec = nullptr, *qn = nullptr, *o = nullptr, *on = nullptr;
    float *qa = nullptr;                                  // QA128 scratch [sub][qa floats of the widest input]
    float *g = nullptr, *u = nullptr, *mid = nullptr;     // [sub][dense inter]
    float *dout = nullptr;                                // [pairs][dim]: the experts' down outputs
    std::vector<int> tokens;                              // the pass's tokens (the draft head's prefill)
    int n = 0;
};

struct GlmState : RecipeState {
    GlmCfg c;
    std::vector<GlmLayer> layer;
    int nkda = 0;
    // per position [kMaxPos][...]: mHC coefficients ([0] attention, [1] ffn) and mixes
    float *pre[2] = {}, *post[2] = {}, *comb[2] = {}, *part = nullptr;
    float *hcin = nullptr, *x = nullptr;                  // the sublayer input before / after its norm [dim]
    float *qa = nullptr, *qa2 = nullptr;                  // QA128 scratch
    // KDA
    float *qkv_raw = nullptr, *qkv = nullptr, *fa = nullptr, *fb = nullptr, *ga = nullptr, *gb = nullptr, *bb = nullptr;
    float *qn = nullptr, *o = nullptr, *on = nullptr;
    float *rec[2] = {};      // by parity: [kda layer][kMaxPos][heads][rec row] (kRecurrent's records)
    float *rec_guess = nullptr;  // a guess's records [kMaxPos][heads][rec row]
    size_t rec_layer = 0;    // floats of a layer's records
    // MLA
    float *mq_a = nullptr, *mq_r = nullptr, *mq = nullptr, *kvl = nullptr, *qab = nullptr, *scores = nullptr, *olat = nullptr, *ao = nullptr;
    uint16_t *kvs = nullptr;
    size_t lds = 0;
    float *iq = nullptr, *iw = nullptr, *ik = nullptr, *ig = nullptr, *gscore = nullptr;
    size_t glds = 0;
    // FFN
    float *dg = nullptr, *du = nullptr, *mid = nullptr;
    // the stall-time guess's own (its front half must not touch what the waiting layer's back half reads)
    float *sp_pre[2] = {}, *sp_post[2] = {}, *sp_comb[2] = {}, *sp_res = nullptr, *sp_sub = nullptr;
    // the look-ahead lens (STBL_LENS, default on): layer il + 1's router input from layer il's stream after its attention
    bool lens = false;
    float *lens_pre = nullptr, *lens_part = nullptr, *lens_t0 = nullptr, *lens_xn = nullptr;
    std::vector<int> tokens;  // the last forward's tokens (the draft head's inputs)
    GlmPf pf;
    // STBL_GLM_LEAF (core/leaf.h; load.cu glm_leaf_open, attn.cu glm_leaf_mid, mtp.cu glm_leaf_adopt): this forward's leaf, its column
    // (the last; -1: none) and depth (its position m->pos + lf_dep), set at begin; the leaf's own path: the convolution input
    // [3][heads hd], records [kMaxPos][heads][rec row], queries and outputs [kMaxPos][heads hd], latent rows [kMaxPos][kv_rank] BF16
    int lf_col = -1, lf_dep = 0;
    float *lf_x = nullptr, *lf_rec = nullptr, *lf_qn = nullptr, *lf_o = nullptr;
    uint16_t *lf_kvs = nullptr;
    // the sequence's images (models/qwen4_exp/vision.h stbl_qv_mm_*; null: none ever registered for this model), looked up at each
    // forward's start (begin, pf_begin): their features in place of the placeholders' embeddings (the positions stay 1-D)
    QvMm *mm = nullptr;  // (last: the members before it keep their offsets)
};
