// split_engine.py: stbl/model.cu lines 240-287, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

struct DsCfg;  // models/deepseek_v41/state.h
struct DsLayer;
struct DsState;

// generic: mixed
struct Cfg {
    int vocab, dim, inter, layers, heads, head_dim, rope, q_rank, o_rank, o_groups, experts, topk, window;
    int ih, idim, index_topk, cand_layer, cand_blocks, cand_block, hc, sinkhorn;
    float eps, hc_eps, swiglu_limit, route_scale;
    std::vector<int> ratio, kv_source, index_source;
    DsCfg *ds = nullptr;  // the DeepSeek-V4.1 fields (&stbl_model::ds->c)
};

struct Linear {  // FP8 weight with E8M0 32x32 block scales, BF16 or F32
    uint32_t type = 0;
    void *w = nullptr, *s = nullptr;
    int rows = 0, k = 0;
};

// generic: mixed
struct Layer {
    void *wo_a8 = nullptr, *wo_a8s = nullptr;  // wo_a in its checkpoint FP8 (STBL_WOA8, default on; 0: wo_a in BF16)
    float *hc_fn[2], *hc_scale[2], *hc_base[2], *norm[2];  // [0] attention, [1] ffn
    float *sinks, *q_norm, *kv_norm;
    Linear wq_a, wq_b, wkv, wo_a, wo_b;
    Linear comp_wkv, comp_gate, idx_wk, idx_wq_b, idx_proj;
    float *comp_norm = nullptr, *idx_k_norm = nullptr;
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
    Linear eng_kv;
    float *eng_q = nullptr, *eng_k = nullptr;
    uint64_t eng_rows_off = 0, eng_scale_off = 0;  // the table's E4M3 rows (256 bytes) and E8M0 scales (8 bytes)
    int eng_fd[2] = {-1, -1};
    int eng_shard[2] = {-1, -1}, eng_dfd[2] = {-1, -1};  // the rows' and scales' shards; STBL_ENG_DIRECT: their O_DIRECT descriptors
    int engram = -1;
    bool kv_source = false, index_source = false;
    float *win_kv;                                          // [window][head_dim]
    float *comp_kv = nullptr, *idx_k = nullptr;             // kv sources: [ctx/ratio][head_dim], [ctx/ratio][idim]
    float *comp_state_kv = nullptr, *comp_state_sc = nullptr;  // ratio > 1: [ratio][head_dim]
    DsLayer *ds = nullptr;  // the DeepSeek-V4.1 fields (in stbl_model::ds->layer_ds / draft_ds)
};

constexpr int kMaxPos = 8;  // positions per forward
constexpr double kTurboBaseGiB = 4.0, kHostPerPos = 4096;  // the default expert cache headroom (see load; serve11: fastest)
constexpr int kScreenCap = 4096;  // STBL_HEAD_SCREEN: candidate rows per position before the full head

enum TimeCat { T_HC, T_ENGRAM, T_ATTN, T_ROUTER, T_READ, T_EXPERT, T_SHARED, T_HEAD, T_ATTN_POS, T_N };
