// DeepSeek-V4.1 state (S2 of the generic-engine migration): the fields of stbl_model, Cfg and Layer that only this
// model has. The core's recipe pointers hold them (core/engine_types.h RecipeState): stbl_model::rs is the DsState (made at
// LoadStep::kConfig), Cfg::rc its DsCfg c, Layer::rl a DsLayer (main layers: layer_ds[il], draft blocks: draft_ds[s]); ds_of
// gives each typed (models/deepseek_v41/access.h). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace, after core/recipe.h.

constexpr size_t kDsCompKvFp4Floats = 72;  // 288 B = 256 B E2M1 + 32 B E4M3 scales (head_dim=512, block=16)
constexpr size_t kDsCompKvFp4Bytes = 288;
constexpr size_t kDsIdxKFp4Floats = 17;    // 68 B = 64 B E2M1 + 4 B UE8M0 scales (idim=128, block=32)
constexpr size_t kDsIdxKFp4Bytes = 68;

struct DsCfg {
    int heads, head_dim, rope, q_rank, o_rank, o_groups, window;
    int ih, idim, index_topk, cand_layer, cand_blocks, cand_block, sinkhorn;
    float hc_eps;
    std::vector<int> ratio, kv_source, index_source;
};

// The DSpark draft head's shape, from config.json (ds_draft_cfg in models/deepseek_v41/dspark_load.cu).
struct DsDraftCfg {
    int block = 0;             // dspark_block_size: positions of a draft block (the token and block - 1 noise tokens)
    int noise = 0;             // dspark_noise_token_id
    std::vector<int> targets;  // dspark_target_layer_ids: the main layers whose attention inputs it reads
    int experts = 0, topk = 0; // dspark_n_routed_experts, dspark_num_experts_per_tok
    int blocks = 0;            // num_nextn_predict_layers: its blocks (mtp.0 .. mtp.blocks - 1)
    int rank = 0;              // dspark_markov_rank: the markov head's embedding width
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
    RowTable eng_rows;  // the table (core/row_table.h): E4M3 rows (256 bytes) with E8M0 scales (8 bytes); STBL_ENG_DIRECT: dfd
    int engram = -1;
    bool kv_source = false, index_source = false;
    float *win_kv;                                          // [window][head_dim]
    float *comp_kv = nullptr, *idx_k = nullptr;             // kv sources: [ctx/ratio][head_dim], [ctx/ratio][idim]
    uint16_t *idx_page_c = nullptr;                         // STBL_IDX_PRUNE: [max_pages][128] BF16 page centroids
    void *idx_page_r = nullptr;                             // STBL_IDX_PRUNE: [max_pages] float2 (R_lo, R_hi) Higham radii
    int idx_pages_cap = 0, idx_pages_built = 0, idx_page_last_pos = -1;
    uint64_t idx_page_epoch = 0;
    float *comp_state_kv = nullptr, *comp_state_sc = nullptr;  // ratio > 1: [ratio][head_dim]
    float *undo_win = nullptr;  // STBL_ATTN_BATCH: the window ring's undo rows [kMaxPos][head_dim] (the core's: state_place_undo)
    std::vector<float> bias_vl_h;  // optional vision-token MoE routing bias (ffn.gate.bias_vl, host-side)
};

// The layer-wise prefill's buffers of DeepSeek-V4.1's dense part (allocated by DsRecipe::pf_alloc in the prefill's memory,
// core/prefill.h PfAlloc; per position of a pass or per sub-chunk).
struct DsPf {
    // per position of a pass
    uint16_t *hb = nullptr;  // [cap][hc * dim] bf16: the residual stream
    float *pre_mix = nullptr, *pre_ffn = nullptr, *post2 = nullptr, *comb2 = nullptr;  // [cap][hc], [cap][hc * hc]
    float *kvs = nullptr, *compk = nullptr, *compg = nullptr;  // [cap (+ 8 leading rows)][head_dim]
    int *picks = nullptr;                                      // [cap][index_topk]
    // per sub-chunk
    float *h = nullptr, *res = nullptr, *t0 = nullptr, *qr = nullptr, *q = nullptr, *o = nullptr;
    float *low = nullptr, *idx_q = nullptr, *idx_w = nullptr, *part = nullptr, *pre_attn = nullptr;
    float *post = nullptr, *comb = nullptr, *attn_sc = nullptr, *iscore = nullptr;
    float *lat = nullptr, *keys = nullptr, *moe_mid_s = nullptr, *moe_g_s = nullptr, *moe_u_s = nullptr;
    float *eng_vals = nullptr, *eng_kv = nullptr;
    uint8_t *eng_raw = nullptr, *eng_stage = nullptr;  // device [sub][rows][264]; pinned [layer][cap][rows][264]
    uint8_t *eng_dedup_stage = nullptr;                // pinned [sub][rows][264] for exact N-gram prefill dedup
    int *eng_kv_map = nullptr, *eng_kv_map_h = nullptr;  // device [sub], pinned [cap]: pos -> unique row index
    int *nq_dev = nullptr, *nq_h = nullptr, *nm_dev = nullptr, *nm_h = nullptr;
    // candidate blocks (positions past cand_blocks * cand_block): kept blocks per position [cap][ldk]; scratch per query group
    uint8_t *ckeep = nullptr;
    size_t ldk = 0;
    float *cbs = nullptr;
    int *cnb = nullptr, *cpicks = nullptr;
    float *mh = nullptr;  // DSpark: [128][targets][dim], the last positions' target-layer inputs
    uint8_t *pf_raw_s = nullptr;  // STBL_SCALE_COMP=1: unpacked UE8M0 scratch [64][3 mats] for prefill MMA
    size_t pf_raw_s_cap = 0;
    // the pass's Engram rows, read in the background (pf_begin .. pf_end): eng_done[layer * n + j] 1 once in, 2 failed
    std::unique_ptr<std::atomic<uint8_t>[]> eng_done;
    std::future<void> eng_read;
};

struct DsState : RecipeState {
    DsCfg c;
    std::vector<DsLayer> layer_ds, draft_ds;  // per main layer and per draft block; sized once, Layer::ds points into them
    // engram
    std::vector<int> eng_layers;
    std::vector<uint64_t> token_map, primes, mult;
    int eng_pad = 0, eng_heads = 0, eng_ngram = 0;
    std::vector<int64_t> history;
    uint8_t *eng_stage = nullptr;  // [engram layer][64 rows][264 bytes]
    std::future<void> eng_read;     // this token's rows of every engram layer, read at the token's start
    // STBL_ENGRAM_URING: the Engram reads' ring (eng_ring.ur), a group per engram layer; STBL_ENG_DIRECT & 2: its O_DIRECT
    // read slots (eng_ring.dio)
    RowRing eng_ring;
    EngramCache eng_cache;          // STBL_ENGRAM_CACHE_MIB: position-independent 264 B Engram RAM hot cache
    NvmeKeepalive nvme_ka;          // STBL_NVME_APST_MS: periodic 4 KiB O_DIRECT heartbeat against Samsung NVMe APST cliff
    CpuDmaLatency dma_lat;          // STBL_CPU_DMA_LATENCY: best-effort /dev/cpu_dma_latency=0 pin
    bool eng_draft_pf = false;      // STBL_ENGRAM_DRAFT_PF: start Engram io_uring reads during drafting
    bool eng_dedup = true;          // STBL_ENGRAM_DEDUP (default 1; 0 off): exact N-gram prefill Engram WKV dedup
    cudaEvent_t eng_dedup_ev = nullptr;
    bool eng_dedup_ev_armed = false;
    uint64_t eng_dedup_total = 0, eng_dedup_saved = 0;
    L20Pruner l20;                  // STBL_L20_PRUNE / STBL_L20_DUMP: Layer-20 strictly causal CED suffix pruner
    float *l20_emb = nullptr;       // [kMaxPos][dim] raw embeddings saved in DsRecipe::begin() when l20.active()
    int eng_pf_pos = -1, eng_pf_n = 0, eng_pf_hlen = 0;
    int64_t eng_pf_toks[kMaxPos] = {};
    int64_t eng_pf_hist[4] = {};
    size_t eng_pf_slot = 0;         // next row slot in eng_ring.cp/dio for incremental draft prefetch + forward tail
    uint8_t *eng_raw = nullptr;  // [kMaxPos][64 rows][264 bytes] on the device
    float *eng_vals, *eng_kv;    // [kMaxPos][...] per position
    // STBL_KV_FP4 (default 1 when head_dim==512 && idim==128; 0: FP32): native compact NVFP4 comp_kv (288 B/row) & MXFP4 idx_k (68 B/row)
    bool kv_fp4 = false;
    float *lat_tmp = nullptr, *key_tmp = nullptr;  // decode scratch [head_dim], [idim] for pack-on-write when kv_fp4=true
    // STBL_ENG_DIRECT (default 3; 0: off), bit 1: the layer-wise prefill reads the Engram rows (256 bytes) and their scales (8 bytes) through
    // the shards' O_DIRECT descriptors instead of the page cache (a 16k-position pass reads about 0.8 M of each, nearly all
    // on pages of their own: some GiB of page cache in a few seconds, which the kernel reclaims partly from this process);
    // bit 2: the forwards' Engram ring reads (STBL_ENGRAM_URING) likewise (through the page cache they piled up about
    // 0.2 - 0.3 MiB per generated token, some GiB over a long generation, until reclaim swapped this process out)
    int eng_direct = 3;
    // DSpark draft head (STBL_DSPARK, the checkpoint's mtp.*): layers, resident experts [3][128][slot] (STBL_DRAFT_RESIDENT=1;
    // else they live in the expert cache, and ds_hits / ds_misses count their lookups), main_x inputs mh
    // [kMaxPos][targets][dim] of the last forward, draft windows filled through ds_pos
    bool dspark = false;
    DsDraftCfg dc;  // its shape (config.json)
    std::vector<Layer> D;
    uint8_t *ds_exp = nullptr;
    uint64_t ds_hits = 0, ds_misses = 0;
    // STBL_DS_NOWAIT (the core's nowait / nw_on / nw_have): per block, experts left out, experts over K waited for, background
    // reads issued, misses read at once, in-flight waits; drafts that left experts out
    uint64_t ds_nw[3][5] = {}, ds_nw_drafts = 0;
    Linear ds_proj;
    float *ds_main_norm = nullptr, *ds_norm = nullptr, *mh = nullptr, *ds_mx = nullptr, *ds_emb = nullptr, *ds_bias = nullptr;
    void *ds_mk_embd = nullptr, *ds_mk_head = nullptr;
    std::vector<float> ds_conf;
    std::vector<float> xk;  // a draft's block outputs before the norm [n][dim] on the host (the confidence head's input)
    int ds_pos = 0;
    // rope tables [ctx][rope/2][cos, sin]
    float *rope_plain = nullptr, *rope_comp = nullptr;
    // activations: the mHC coefficients
    float *pre_mix, *pre_attn, *pre_ffn, *post, *comb;
    // activations: [kMaxPos][...] per position, except idx_score (used one position at a time)
    float *qr, *q, *o, *low, *idx_q, *idx_w, *idx_score, *kvs, *compk, *compg;
    int *attn_idx;
    // per position: the latest index source layer's picks ([kMaxPos][index_topk] on the device) and their count
    int *picks = nullptr;
    int npick[kMaxPos] = {};
    // STBL_LENS: the lens's mHC coefficients (post / comb unused), hc_pre and its normed row (router2's input)
    bool lens = true;
    float *lens_pre = nullptr, *lens_post = nullptr, *lens_comb = nullptr, *lens_t0 = nullptr, *lens_xn = nullptr;
    float *b_in = nullptr, *b_out = nullptr;  // the back half's hc_post buffers
    bool attn_batch = true;  // STBL_ATTN_BATCH
    // STBL_IDX_BATCH: scores [kMaxPos][ctx + 8]; key / candidate counts per index source layer [layers][2][kMaxPos]
    // (pinned, and on the device); candidate blocks kept per query [kMaxPos][ib_ldk] and stbl_pf_cand's scratch
    bool idx_batch = true;
    bool idx_cand = true;  // STBL_IDX_CAND
    bool idx_share = true;  // STBL_IDX_SHARE (0: off): index_batch's scores of several positions in one pass over the keys
    bool idx_prune = true;  // STBL_IDX_PRUNE (default 1 when kv_fp4; 0: off): Higham-certified 0-ULP sub-page pruning
    float *idx_prune_ub = nullptr;              // [64][idx_prune_ldp] certified page upper bounds
    uint8_t *idx_prune_mask = nullptr;          // [64][idx_prune_ldp] page state (0=pruned, 1=seed, 2=surviving)
    size_t idx_prune_ldp = 0;
    unsigned long long *idx_prune_stats = nullptr;  // [2]: {pruned_pages, total_pages}
    float *ib_score = nullptr, *ib_bs = nullptr;
    int *ib_nh = nullptr, *ib_nd = nullptr, *ib_nb = nullptr, *ib_cpicks = nullptr;
    uint8_t *ib_keep = nullptr;
    size_t ib_ldk = 0;
    // STBL_FUSE (stbl_model::fuse): fuse_skip, xq_attn and xq2
    int fuse_skip = 0;  // STBL_FUSE_SKIP (debug): bit-1 parts left plain: 1 attn norm, 2 q norm, 4 kv, 8 index q, 16 output, 32 ffn / output norm; 64: hc_pre on its own before the fused norm
    bool xq_attn = false;
    float *xq2 = nullptr;
    // STBL_HC_FUSE (default 1, =0 off): a layer half's hc_dot_pos + hc_mixes + hc_pre_norm in one launch (stbl_hc_fused, bit for bit)
    bool hc_fuse = true;
    // STBL_HC_RIDE=mask (default 254: 2..8 positions; 0: off; bit n - 1: forwards of n positions): a layer half's hc dot products + Sinkhorn
    // (stbl_hc_fused's blocks writing pre / post / comb) ride in front of a later GEMV's grid, attention: wq_b, ffn: the shared
    // expert's w1 + w3 (stbl_gemv_*_hc, bit for bit); stbl_hc_pre_norm alone stays in place. ride: queued by that GEMV.
    // STBL_KOLD (the earlier kernels) implies 0 unless STBL_HC_RIDE is set; both non-zero is refused at load.
    int hc_ride = 254;
    StblHcRide ride = {};
    bool ride_on = false;
    float *pre_mix0 = nullptr, *h0 = nullptr;  // STBL_GRAPH: the buffers pre_mix and h start a forward in (gkey)
    // STBL_SPEC_LOG / STBL_SPEC_CHECK / STBL_SPEC_PF: the guess's front half (spec_front) scratch, the save area of the
    // attention's cache writes
    float *sp_res = nullptr, *sp_sub = nullptr;
    float *sp_pre_attn = nullptr, *sp_pre_ffn = nullptr, *sp_post = nullptr, *sp_comb = nullptr;
    int *sp_picks = nullptr;
    std::vector<std::vector<char>> cand = std::vector<std::vector<char>>(kMaxPos);  // per position
    DsPf pf;  // the layer-wise prefill's buffers of the dense part
    int ced_w = 0;      // STBL_DS_CED: 0 off, 1 -> window (128), or >= window (e.g. 128, 2668)
    int ced_layer = -1; // first full-resolution KV source layer after compressed encoder (20 for V4.1-Flash)
    DsVisionCfg vis_cfg;          // vision_config from config.json (enabled when present and STBL_VISION != 0)
    DsVision *vision = nullptr;   // lazily created on first stbl_dsv_encode (or eager if STBL_VISION=1)
    bool scale_comp = false;      // STBL_SCALE_COMP (default 1; 0: off): resident lossless 1/2-bit row-delta UE8M0 scales
    Mxfp4CScaleStore cscale;      // resident compressed UE8M0 scales (~2.77 GiB GPU blob for all 15,744 experts)
    // STBL_PREFIX_RESUME: exact donor comp_kv/idx_k rows valid up to cone_donor_to (0 = inactive).
    int cone_donor_to = 0;
    // STBL_DS_LEAF (core/leaf.h): runner-up Y-tree leaf column of the verify forward (0-ULP exact on leaf's own path).
    int lf_col = -1, lf_dep = 0, lf_tok = -1;
    int lf_npick = 0;
    bool lf_has_kv[8] = {};       // per kv_source index k: leaf completed a comp_kv/idx_k row at lf_kv_row[k]
    int lf_kv_row[8] = {};
    float *lf_win = nullptr;      // [c.layers][head_dim] leaf's exact kvs row per layer
    uint8_t *lf_comp_kv = nullptr;// [8][comp_row_bytes] leaf's exact comp_kv row per kv_source layer
    uint8_t *lf_idx_k = nullptr;  // [8][idx_row_bytes] leaf's exact idx_k row per kv_source layer
    float *lf_cstate_kv = nullptr, *lf_cstate_sc = nullptr; // [8][head_dim] leaf's compk/compg per kv_source layer
    uint8_t *lf_save_kv = nullptr, *lf_save_ik = nullptr;   // 1-row temp backup during leaf attention
    float *lf_c2_kv = nullptr, *lf_c2_sc = nullptr;         // [2][head_dim] temp pair (d-1, L) for ratio>1 pool
    float *lf_kvs = nullptr;      // [kMaxPos][head_dim] temp [0..d-1, L] window kvs for stbl_sparse_attn_one
    int *lf_picks = nullptr;      // [index_topk] leaf's shared picks
    int *lf_nd = nullptr, *lf_nh = nullptr; // [2] device/pinned {n, m} counts for 1-row leaf index_batch
    uint8_t *lf_ib_keep = nullptr;// [ib_ldk] leaf's candidate mask past 32K
    std::vector<char> lf_cand;    // host fallback candidate mask
};
