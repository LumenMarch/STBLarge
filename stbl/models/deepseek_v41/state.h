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
};

struct DsState {
    DsCfg c;
    std::vector<DsLayer> layer_ds, draft_ds;  // per main layer and per draft block; sized once, Layer::ds points into them
};
