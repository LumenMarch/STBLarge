// split_engine.py: stbl/model.cu lines 240-287, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

struct DsCfg;  // models/deepseek_v41/state.h
struct DsLayer;
struct DsState;
class Recipe;  // core/recipe.h

// generic: mixed
struct Cfg {
    int vocab, dim, inter, layers, experts, topk;
    int hc;  // copies of the residual stream (hc_mult)
    float eps, swiglu_limit;
    int scratch = 0;  // the widest row of the recipe's steps in the shared scratch m->xq / m->t0 (DeepSeek: heads x head_dim)
    int xw = 0;  // the routed experts' width, their input and output (Recipe::expert_width: the model width but for LatentMoE)
    RouterSpec router;  // the routing rule (core/router.h), from the recipe
    DsCfg *ds = nullptr;  // the DeepSeek-V4.1 fields (&stbl_model::ds->c)
};

struct Linear {  // FP8 weight with E8M0 32x32 block scales, BF16 or F32
    uint32_t type = 0;
    void *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};

// A layer's FFN (design 3.2 ModelDesc::kind): routed experts (the core's MoE), or the recipe's dense FFN (Hy4-flash's layer 0,
// GLM-5.3's layers 0 .. 2).
enum class LayerKind : uint8_t { kMoE, kDense };

// generic: mixed
struct Layer {
    float *gate_w, *gate_b;
    void *gate16 = nullptr;  // the router in BF16 (its checkpoint dtype); gate_w stays null
    std::vector<float> bias_h;  // gate_b on the host
    Linear sh_w1, sh_w2, sh_w3;
    ExpertLayout xs;  // the routed experts' segment table (core/expert_store.h)
    const ExpertOp *xop = nullptr;  // the routed experts' arithmetic (core/expert_store.h), from the recipe
    DsLayer *ds = nullptr;  // the DeepSeek-V4.1 fields (in stbl_model::ds->layer_ds / draft_ds)
    LayerKind kind = LayerKind::kMoE;  // from the recipe (Recipe::layer_kind)
};

constexpr int kMaxPos = 8;  // positions per forward
constexpr double kTurboBaseGiB = 4.0, kHostPerPos = 4096;  // the default expert cache headroom (see load; serve11: fastest)
constexpr int kScreenCap = 4096;  // STBL_HEAD_SCREEN: candidate rows per position before the full head

enum TimeCat { T_HC, T_ENGRAM, T_ATTN, T_ROUTER, T_READ, T_EXPERT, T_SHARED, T_HEAD, T_ATTN_POS, T_N };
