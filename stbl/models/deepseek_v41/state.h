// DeepSeek-V4.1 state (S2 of the generic-engine migration): the fields of stbl_model, Cfg and Layer that only this
// model has. The core structures point here: stbl_model::ds (made at the start of load), Cfg::ds (= &ds->c) and
// Layer::ds (main layers: &ds->layer_ds[il], draft blocks: &ds->draft_ds[s]). Not a compile unit: stbl/model.cu includes
// it inside the anonymous namespace, after core/moe_sched.h.

struct DsCfg {
    int heads, head_dim, rope, q_rank, o_rank, o_groups, window;
    int ih, idim, index_topk, cand_layer, cand_blocks, cand_block, sinkhorn;
    float hc_eps;
    std::vector<int> ratio, kv_source, index_source;
};

struct DsLayer {
    void *wo_a8 = nullptr, *wo_a8s = nullptr;  // wo_a in its checkpoint FP8 (STBL_WOA8, default on; 0: wo_a in BF16)
    float *hc_fn[2], *hc_scale[2], *hc_base[2], *norm[2];  // [0] attention, [1] ffn
    float *sinks, *q_norm, *kv_norm;
    Linear wq_a, wq_b, wkv, wo_a, wo_b;
    Linear comp_wkv, comp_gate, idx_wk, idx_wq_b, idx_proj;
    float *comp_norm = nullptr, *idx_k_norm = nullptr;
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
};

struct DsState {
    DsCfg c;
    std::vector<DsLayer> layer_ds, draft_ds;  // per main layer and per draft block; sized once, Layer::ds points into them
};
