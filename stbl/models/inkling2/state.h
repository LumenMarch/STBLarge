// Inkling 2's state: the fields of stbl_model, Cfg and Layer that only this model has, behind the core's recipe pointers
// (core/engine_types.h RecipeState): stbl_model::rs is the IkState (made at LoadStep::kConfig), Cfg::rc its IkCfg, Layer::rl an
// IkLayer; ik_of gives each typed (models/inkling2/access.h). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace, after core/recipe.h.

// The order arms of the kernels whose official order is the GPU library's (models/inkling2/kernels.h; the S3 kernel checks pick
// them): attention scores and weighted sum, the block residual's two products, the static convolution's multiply-add, the
// dynamic convolution's sum, the relative bias table, the L2 clip's multiply-add and reciprocal, the routed experts' products,
// the k / v / relative-bias projections' order, the block residual's one-position trees.
struct IkArms {
    int qk = 3, pv = 3, bar_qk = 2, bar_pv = 0, sconv_fma = 1, dconv_pair = 0, relbias = 1, l2_fma = 1, l2_recip = 1, exp = 3, proj = 1, bar_pos = 2;
};

struct IkCfg {
    IkDims d{};             // sizes, constants and arms for kernels_layer.cu
    int blk = 0;            // n_layers_per_attn_res_block
    int nblocks = 0;        // the block states after the last layer
    float cap_gate = 0, cap_up = 0;  // mlp_gate_softcap, mlp_up_softcap
    float cap_final = 0;             // final_logit_softcapping (0: none)
    std::vector<char> sliding;       // per layer: a sliding-window layer (local_layer_ids)
    int kv_ring = 0;                 // the sliding layers' key / value rows: window + kMaxPos - 1
    int conv_rows = 0;               // the convolutions' input rows: K - 1 + kMaxPos
    int sk_cap = 0;                  // the most keys a query sees (the context)
    int wide_heads = 0, wide_kvh = 0, wide_hd = 0, wide_dr = 0;  // the widest layer's, for the scratch
};

struct IkLayer {
    IkLayerW w{};
    IkLayerS s{};
    bool fp4 = false;  // the routed experts are NVFP4 (else MXFP8)
};

struct IkState : RecipeState {
    IkCfg c;
    std::vector<IkLayer> layer;
    float *scr = nullptr;      // kernels_layer.cu's scratch (stbl_ik_scratch_floats)
    float *blk = nullptr;      // the block states [nblocks][kMaxPos][dim]
    float *emb = nullptr;      // the embedding rows [kMaxPos][dim] before their norm
    float *embed_norm = nullptr, *out_query = nullptr;
    const void *hook_head = nullptr;  // the output head's entry in ops/head_bf16.cu (order 1, the final softcap)
    bool env_screen = false;          // STBL_HEAD_SCREEN=1 set for the load (ik_config), unset at LoadStep::kLookahead
    // the look-ahead lens (STBL_LENS=1, default off): layer il + 1's router input from layer il's stream after its attention
    bool lens = false;
    float *lens_xn = nullptr;  // [kMaxPos][dim]
    ~IkState() override {
        if (env_screen) unsetenv("STBL_HEAD_SCREEN");  // a load that threw before LoadStep::kLookahead
        if (hook_head) stbl_hb_close(hook_head);
    }
};
