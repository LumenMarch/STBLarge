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
    RouterSpec router;  // the routing rule (core/router.h), from the recipe
    DsCfg *ds = nullptr;  // the DeepSeek-V4.1 fields (&stbl_model::ds->c)
};

struct Linear {  // FP8 weight with E8M0 32x32 block scales, BF16 or F32
    uint32_t type = 0;
    void *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};

// generic: mixed
struct Layer {
    float *gate_w, *gate_b;
    void *gate16 = nullptr;  // the router in BF16 (its checkpoint dtype); gate_w stays null
    std::vector<float> bias_h;  // gate_b on the host
    Linear sh_w1, sh_w2, sh_w3;
    struct ExpSrc {
        int shard;
        uint64_t w, s;  // file offsets of the packed FP4 codes and of their E8M0 scales
    };
    std::vector<ExpSrc> exp_src[3];  // per routed expert: gate (w1), up (w3), down (w2)
    uint64_t exp_bytes[3];           // in the cache slot: 17 bytes per 32 values (16 of codes, then the scales)
    DsLayer *ds = nullptr;  // the DeepSeek-V4.1 fields (in stbl_model::ds->layer_ds / draft_ds)
};

constexpr int kMaxPos = 8;  // positions per forward
constexpr double kTurboBaseGiB = 4.0, kHostPerPos = 4096;  // the default expert cache headroom (see load; serve11: fastest)
constexpr int kScreenCap = 4096;  // STBL_HEAD_SCREEN: candidate rows per position before the full head

enum TimeCat { T_HC, T_ENGRAM, T_ATTN, T_ROUTER, T_READ, T_EXPERT, T_SHARED, T_HEAD, T_ATTN_POS, T_N };
