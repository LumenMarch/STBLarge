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
    // engram
    std::vector<int> eng_layers;
    std::vector<uint64_t> token_map, primes, mult;
    int eng_pad = 0, eng_heads = 0, eng_ngram = 0;
    std::vector<int64_t> history;
    uint8_t *eng_stage = nullptr;  // [engram layer][64 rows][264 bytes]
    std::future<void> eng_read;     // this token's rows of every engram layer, read at the token's start
    std::unique_ptr<Uring> eur;     // STBL_ENGRAM_URING: the Engram reads' ring (only the ring fields are used)
    std::vector<int> eng_left;      // per engram layer: reads not yet reaped
    unsigned eng_inflight = 0;
    bool eng_bad = false;
    // STBL_ENG_DIRECT & 2: per ring read, the 2 * dio_align bytes its O_DIRECT read lands in, and where its bytes go
    struct EngCopy {
        uint8_t *dst;
        const uint8_t *src;
        uint32_t len, need;  // need: the bytes the read must return to cover them
        int fd;              // the buffered descriptor, for reading them again
        uint64_t off;
    };
    uint8_t *eng_dio = nullptr;
    std::vector<EngCopy> eng_cp;
    uint8_t *eng_raw = nullptr;  // [kMaxPos][64 rows][264 bytes] on the device
    float *eng_vals, *eng_kv;    // [kMaxPos][...] per position
    // STBL_ENG_DIRECT (default 3; 0: off), bit 1: the layer-wise prefill reads the Engram rows (256 bytes) and their scales (8 bytes) through
    // the shards' O_DIRECT descriptors instead of the page cache (a 16k-position pass reads about 0.8 M of each, nearly all
    // on pages of their own: some GiB of page cache in a few seconds, which the kernel reclaims partly from this process);
    // bit 2: the forwards' Engram ring reads (STBL_ENGRAM_URING) likewise (through the page cache they piled up about
    // 0.2 - 0.3 MiB per generated token, some GiB over a long generation, until reclaim swapped this process out)
    int eng_direct = 3;
};
