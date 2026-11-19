// split_engine.py: stbl/prefill.cuh lines 46-90, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, at file scope.

struct PfState {
    int cap = 0, sub = 256, pool_n = 1024, tr = 2, min_n = 64, keep = 64, all_n = 0, retain = 1, lazy = 1, ahead = 512;
    int timing = 0;
    int par = 8;                   // STBL_PF_PAR: threads for the routing on the host
    int ncap = 0;                  // positions the buffers of this prefill hold (min(prompt, cap))
    int slot0 = -1, nslots = 0;    // the borrowed cache slots holding the device buffers
    std::vector<void *> pinned;    // the pinned host buffers of this prefill
    FILE *dump = nullptr;
    // per position of a pass
    __nv_bfloat16 *hb = nullptr, *eo = nullptr;  // [cap][hc * dim] residual stream, [cap][topk][dim] expert outputs
    float *xq = nullptr, *shared = nullptr;      // [cap][dim]: MoE input (FP8-quantized), shared expert output
    float *pre_mix = nullptr, *pre_ffn = nullptr, *post2 = nullptr, *comb2 = nullptr;  // [cap][hc], [cap][hc * hc]
    float *kvs = nullptr, *compk = nullptr, *compg = nullptr;  // [cap (+ 8 leading rows)][head_dim]
    int *picks = nullptr;                                      // [cap][index_topk]
    float *scores_h = nullptr, *scores2_h = nullptr;           // pinned [cap][experts]: router, next layer's router
    // per sub-chunk
    float *h = nullptr, *res = nullptr, *t0 = nullptr, *xn = nullptr, *xqs = nullptr, *qr = nullptr, *q = nullptr, *o = nullptr;
    float *low = nullptr, *sub_out = nullptr, *idx_q = nullptr, *idx_w = nullptr, *part = nullptr, *pre_attn = nullptr;
    float *post = nullptr, *comb = nullptr, *router = nullptr, *router2 = nullptr, *attn_sc = nullptr, *iscore = nullptr;
    float *lat = nullptr, *keys = nullptr, *moe_mid_s = nullptr, *moe_g_s = nullptr, *moe_u_s = nullptr;
    float *eng_vals = nullptr, *eng_kv = nullptr;
    uint8_t *eng_raw = nullptr, *eng_stage = nullptr;  // device [sub][rows][264]; pinned [layer][cap][rows][264]
    uint16_t *emb_stage = nullptr;                     // pinned [sub][dim]
    void *emb_dev = nullptr;                           // [sub][dim] bf16
    int *tok_dev = nullptr, *nq_dev = nullptr, *nq_h = nullptr, *nm_dev = nullptr, *nm_h = nullptr;
    // candidate blocks (positions past cand_blocks * cand_block): kept blocks per position [cap][ldk]; scratch per query group
    uint8_t *ckeep = nullptr;
    size_t ldk = 0;
    float *cbs = nullptr;
    int *cnb = nullptr, *cpicks = nullptr;
    float *mh = nullptr;  // DSpark: [128][3][dim], the last positions' target-layer inputs
    // routed experts: pair buffers
    int pairs_cap = 8192;
    float *g = nullptr, *u = nullptr, *mid = nullptr, *wts = nullptr;
    int *xi = nullptr, *yi = nullptr;
    float *wts_h = nullptr;
    int *xi_h = nullptr, *yi_h = nullptr;
    // tree GEMM records: pinned ring copied to the device range at the same offset; reset at host syncs
    int mats_cap = 16384, mats_used = 0;
    uint8_t *mats_h = nullptr, *mats_d = nullptr;
    size_t bytes = 0;
    double t[8] = {};
    double read_wait = 0;  // STBL_PF_TIMING: host time waiting for expert reads before a group's GEMMs
};
