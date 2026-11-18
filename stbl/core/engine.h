// split_engine.py: stbl/model.cu lines 402-817, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, at file scope.

struct PfState;  // prefill.cuh

// generic: mixed
struct stbl_model {
    StDir f;        // the checkpoint's shards
    Cfg c;
    std::vector<Layer> L;
    void *embed = nullptr, *head = nullptr;  // embed: the table, or with emb_fd >= 0 the rows of this forward [kMaxPos][dim]
    int emb_fd = -1;                          // the table's shard (buffered); emb_off its data, emb_stage pinned rows
    uint64_t emb_off = 0;
    uint8_t *emb_stage = nullptr;
    float *out_norm = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 0, pos = 0;
    std::string err;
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
    // rope tables [ctx][rope/2][cos, sin]
    float *rope_plain = nullptr, *rope_comp = nullptr;
    // activations
    float *h, *h2, *res, *xn, *sub, *xq, *pre_mix, *pre_attn, *pre_ffn, *post, *comb;
    // activations: [kMaxPos][...] per position, except idx_score (used one position at a time)
    float *t0, *qr, *q, *o, *low, *idx_q, *idx_w, *idx_score, *kvs, *compk, *compg;
    uint8_t *eng_raw = nullptr;  // [kMaxPos][64 rows][264 bytes] on the device
    float *router, *moe_xq, *moe_g, *moe_u, *moe_mid, *moe_out, *moe_eo, *eng_vals, *eng_kv, *logits;
    int *attn_idx;
    ExpertCache ec;
    // expert readers: one pinned stage and copy stream each; rfd: the shards' O_DIRECT descriptors when direct,
    // else f.fd (buffered)
    std::vector<int> rfd;
    bool direct = false;
    std::vector<uint8_t *> rstage;
    std::vector<cudaStream_t> rstream;
    // per position: the latest index source layer's picks ([kMaxPos][index_topk] on the device) and their count
    int *picks = nullptr;
    int npick[kMaxPos] = {};
    std::vector<int> last_route;
    // STBL_LOOKAHEAD: guessed experts of layer pred_layer, and whether each was uncached when guessed;
    // la = {uncached guesses, of them routed, misses at guessed layers, of them guessed}
    int ahead = 0, pred_layer = -1;
    float *router2 = nullptr;
    // STBL_LENS: the lens's mHC coefficients (post / comb unused), hc_pre and its normed row (router2's input)
    bool lens = true;
    cudaEvent_t route2_ev[2] = {};  // by layer parity: the lens scores are in lens_h[parity]
    float *lens_h[2] = {};           // pinned: the lens scores [kMaxPos][experts] by layer parity
    bool lens_now[2] = {};           // by layer parity: moe_front queued the lens (block_front; not stbl_block_test)
    float *lens_pre = nullptr, *lens_post = nullptr, *lens_comb = nullptr, *lens_t0 = nullptr, *lens_xn = nullptr;
    std::vector<int> pred;
    std::vector<char> pred_cold;
    uint64_t la[4] = {};
    // STBL_DSGUESS: per layer, the draft positions' guesses; per layer {guesses, of them routed, routed,
    // stale-router guesses, of them routed, routed covered by either}
    int dsguess = 0;
    FILE *costlog = nullptr;  // STBL_COSTLOG
    bool cost_ready = false;
    float cost_pred[kMaxPos] = {};
    int cost_act[kMaxPos] = {};
    std::vector<std::vector<std::vector<int>>> dsg_pred;
    std::vector<uint64_t> dsg;
    // STBL_PREFETCH: jobs stay in pf_jobs until their layer consumes them or the slot is evicted; slots
    // come from next_slot (never used), free_slots (cancelled prefetches) or the LRU end
    int prefetch = 0, prefetch2 = 0, next_slot = 0, pf_verify = 0, pf_demote = 0;
    float pf_thresh = 0.f;
    // STBL_EVICT_TAIL (default 1024): evict the lowest decayed use count among this many least recently used (0: LRU).
    // The decay clock is ev_clock() = pos + ev_off: the position within one sequence, and it carries on across
    // stbl_reset / stbl_state_load (ev_off grows by the positions left behind), so it never runs backwards between sequences
    int ev_tail = 0;
    int64_t ev_pos0 = 0, ev_off = 0;
    double ev_half = 128;
    // STBL_EVICT_LONG=G[,TAIL[,HALF]] (default 1024; 0: off): once G positions have followed the last layer-wise prefill (or the
    // sequence's start), the eviction takes the lowest decayed use count among TAIL (default 4096) least recently used with
    // half-life HALF (default 256) positions instead (long outputs: the cache is full and most misses are experts it evicted);
    // the counts are first decayed to the switch with the old half-life. A prefill, stbl_reset or stbl_state_load switches
    // back the same way. In that mode the tail scan looks a slot's prefetch job up only when its count would win.
    int ev_long = 0, ev_long_tail = 4096, ev_tail0 = 0;
    double ev_long_half = 256, ev_half0 = 128;
    int64_t ev_long_from = 0;
    bool ev_long_on = false;
    uint64_t ev_long_switches = 0;
    double ev_scan_ms = 0;               // take_slot: host time in the tail scan, scans, slots looked at
    uint64_t ev_scans = 0, ev_seen = 0;
    std::vector<double> ev_freq;
    // STBL_HEAT_SOFT=RHO[,K] (default 0.5,12; =0 off): in decoding, the unrouted experts at rank r = 7..K (default 12) of a
    // position's ranking also add RHO^(r - 6) uses to the decayed use counts (the largest over the forward's positions)
    double ev_soft = 0.5;
    int ev_soft_k = 12;
    float *router3 = nullptr;
    float *route_h = nullptr;  // pinned: router, router2, router3 scores ([kMaxPos][experts] each)
    cudaEvent_t route_ev[2] = {};  // by layer parity: the next layer's front half may be queued before this one is read
    // early fronts: each layer's front half (block_front) is queued on s2 one layer ahead, behind a flag that the
    // back half of the layer before writes on st (tick + layer + 1); front_ev[parity] marks a front half's end
    cudaStream_t s2 = nullptr;
    cudaEvent_t front_ev[2] = {};
    CUdeviceptr flag = 0;
    uint32_t tick = 0;
    bool early_on = false;  // STBL_EARLY=1 (off by default: the per-kernel gaps are on the GPU side, early1 -1.2%)
    bool etrace = false;   // STBL_EARLY_TRACE: host progress of the layer halves on stderr
    float *b_in = nullptr, *b_out = nullptr;  // the back half's hc_post buffers
    // STBL_GRAPH: graph_now in a forward that replays them; d_pos its first position; gexec by gkey()
    bool graphs = true, graph_now = false, capturing = false;
    bool attn_batch = true;  // STBL_ATTN_BATCH
    // STBL_IDX_BATCH: scores [kMaxPos][ctx + 8]; key / candidate counts per index source layer [layers][2][kMaxPos]
    // (pinned, and on the device); candidate blocks kept per query [kMaxPos][ib_ldk] and stbl_pf_cand's scratch
    bool idx_batch = true;
    bool idx_cand = true;  // STBL_IDX_CAND
    bool idx_share = true;  // STBL_IDX_SHARE (0: off): index_batch's scores of several positions in one pass over the keys
    float *ib_score = nullptr, *ib_bs = nullptr;
    int *ib_nh = nullptr, *ib_nd = nullptr, *ib_nb = nullptr, *ib_cpicks = nullptr;
    uint8_t *ib_keep = nullptr;
    size_t ib_ldk = 0;
    // STBL_FUSE bits (default 3, =0 the plain kernels): 1 the attention side's small kernels fused (hc_pre + norm + quantization, q / kv norms with their
    // quantization and RoPE, the output RoPE + quantization), 2 the FFN side's (the routed experts' input quantized by the
    // ffn norm for the shared and the routed experts, SwiGLU + quantization). fuse_xq: bit 2 in this forward (not with
    // early fronts, which would overwrite moe_xq before the back half reads it); xq_attn: m->xq holds x's quantization
    // for attention part 0 (block_front); xq2: q_norm's quantization.
    int fuse = 3, fuse_skip = 0;  // STBL_FUSE_SKIP (debug): bit-1 parts left plain: 1 attn norm, 2 q norm, 4 kv, 8 index q, 16 output, 32 ffn / output norm; 64: hc_pre on its own before the fused norm
    bool fuse_xq = false, xq_attn = false;
    // STBL_GEMV_MERGE bits: GEMVs that read the same input in one launch (stbl_gemv_multi, bit for bit the separate ones):
    // 1 the router with the look-ahead routers, 2 the shared expert's w1 + w3, 4 wq_a + wkv, 8 the compressor's wkv + wgate
    int gmerge = 15;
    // STBL_HC_FUSE (default 1, =0 off): a layer half's hc_dot_pos + hc_mixes + hc_pre_norm in one launch (stbl_hc_fused, bit for bit)
    bool hc_fuse = true;
    // STBL_HC_RIDE=mask (default 254: 2..8 positions; 0: off; bit n - 1: forwards of n positions): a layer half's hc dot products + Sinkhorn
    // (stbl_hc_fused's blocks writing pre / post / comb) ride in front of a later GEMV's grid, attention: wq_b, ffn: the shared
    // expert's w1 + w3 (stbl_gemv_*_hc, bit for bit); stbl_hc_pre_norm alone stays in place. ride: queued by that GEMV.
    int hc_ride = 254;
    StblHcRide ride = {};
    bool ride_on = false;
    float *xq2 = nullptr;
    CUdeviceptr d_pos = 0;
    float *pre_mix0 = nullptr, *h0 = nullptr;
    std::unordered_map<uint64_t, cudaGraphExec_t> gexec;
    Predictor pr[3];  // by ahead
    float *pr_one = nullptr, *pr_xs = nullptr, *pr_h = nullptr;
    // STBL_SPEC_LOG / STBL_SPEC_CHECK (spec 1 / 2): scratch stream and buffers, the save area of the attention's cache
    // writes, the guess (sp_rh, pinned) for layer sp_layer with the uncached set and stale scores at guess time
    int spec = 0, sp_layer = -1, sp_nmiss = 0;
    FILE *spec_log = nullptr;
    FILE *guess_log = nullptr;  // STBL_GUESS_LOG
    float *sp_h = nullptr, *sp_res = nullptr, *sp_sub = nullptr, *sp_sub0 = nullptr, *sp_xn = nullptr;
    float *sp_pre_attn = nullptr, *sp_pre_ffn = nullptr, *sp_post = nullptr, *sp_comb = nullptr, *sp_router = nullptr;
    float *sp_rh = nullptr, *sp_save = nullptr;
    int *sp_picks = nullptr;
    size_t sp_cap = 0, sp_used = 0;
    std::vector<std::tuple<float *, float *, size_t>> sp_keep;
    std::vector<char> sp_cold;
    std::vector<float> sp_stale;
    float sp_wfrac = 0.f, sp_err = 0.f;
    bool sp_ran = false;
    cudaEvent_t sp_t0 = nullptr, sp_t1 = nullptr;
    double sp_ms = 0;
    uint64_t sp_runs = 0, sp_check[2] = {};
    int spec_pf = 4, spec_stale = 0;  // STBL_SPEC_PF, STBL_SPEC_STALE
    int spec_rule = 1, spec_topk = 6;  // STBL_SPEC_RULE, STBL_SPEC_TOPK
    cudaStream_t sp_st = nullptr;
    cudaEvent_t sp_ready = nullptr;
    // STBL_WAVE (default 1, 0: off): the next layer's cached experts for the stall's exact positions (wave_launch); wave_st: launches,
    // pairs computed, pairs used, row differed, position 0 blocked, weight differed, experts skipped, experts computed
    int wave = 0, wave_layer = -1, wave_rows = 0;
    std::vector<std::tuple<int, int, float>> wave_cols;  // pair p (output wave_eo + p * dim): position, expert, weight
    std::vector<uint64_t> wave_pin;                      // keys take_slot skips (pf_mu)
    float *wave_x = nullptr, *wave_xq = nullptr, *wave_g = nullptr, *wave_u = nullptr, *wave_mid = nullptr, *wave_eo = nullptr;
    int *wave_eq = nullptr;  // pinned
    cudaEvent_t wave_ev = nullptr;
    uint64_t wave_st[8] = {};
    uint64_t sp_pf[3] = {};  // guesses on time, late, issued reads
    int spec_min = 1;        // STBL_SPEC_MIN
    float spec_wait = 0.f;   // STBL_SPEC_WAIT
    bool spec_wait_auto = false;
    int spec_cap = 32, spec_late = 1, spec_poll = 1, spec_hold = 1, spec_stats = 0;  // STBL_SPEC_CAP / LATE / POLL / HOLD / STATS
    // STBL_SPEC_STATS, by n > 1 and gate (0 last layer, 1 nothing to read, 2 under STBL_SPEC_MIN, 3 under STBL_SPEC_WAIT,
    // 4 guessed): layers, those whose wait (W -> X) took over 0.05 ms, the waits in ms
    uint64_t sp_gate[2][5] = {}, sp_gstall[2][5] = {}, sp_drop = 0, sp_gpu_n = 0;
    double sp_gms[2][5] = {}, sp_host_ms = 0, sp_gpu_ms = 0;  // on-time guesses: queued -> issued (host); all: sp_t0 -> sp_t1
    // STBL_SPEC_LOG, two layers ahead (by target parity): guess and stale scores (pinned), uncached set, layer
    float *sp_router2 = nullptr, *sp_rh2[2] = {}, *sp_st2h[2] = {};
    std::vector<char> sp2_cold[2];
    int sp2_layer[2] = {-1, -1}, sp2_nmiss[2] = {};
    float sp2_wfrac[2] = {};
    uint64_t sp_use[5] = {};  // guessed reads at their layer: routed and landed, routed not landed, unrouted read,
                              // unrouted cancelled; stale-router reads cancelled by the guess
    std::vector<int> free_slots;
    std::unordered_map<uint64_t, std::shared_ptr<PfJob>> pf_jobs;
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_queue;  // (job, piece), best guesses first
    std::deque<std::pair<std::shared_ptr<PfJob>, int>> pf_bg;     // STBL_PF_BG background pieces
    int pf_early = 0, pf_bgn = 0;
    int pf_refine = 0;              // STBL_PF_REFINE: drop the next layer's earlier prefetches its new guess leaves out
    uint64_t pf_refined = 0;
    int pf_abandon = 1;             // STBL_PF_ABANDON: stop the reads of a layer's unrouted prefetches at its routing
    uint64_t pf_piece = 0;          // STBL_PF_PIECE: FP4 code bytes per prefetch piece (0: kPiece)
    std::vector<int> pf_free;       // STBL_PF_ABANDON: slots of abandoned prefetches whose last piece has landed (pf_mu)
    uint64_t pf_abandoned = 0;
    int pf2_bg = 0;                  // STBL_PF2_BG
    int pf_dem = 1;                  // STBL_PF_PROMOTE
    int pf_defer = 0;                // STBL_PF_DEFER
    int pf_defer_from = 0;           // STBL_PF_DEFER_FROM
    std::atomic<int> gpu_wait{0};    // STBL_PF_DEFER: the host waits for reads; the GPU is idle once idle_ev has passed
    cudaEvent_t idle_ev = nullptr;
    uint64_t pf_staged = 0, pf_unused = 0, pf_idle_copied = 0;  // staged pieces, dropped unused, copied while the GPU waited
    uint64_t pf_promoted = 0;
    int pf_adapt = 0;                // STBL_PF_ADAPT
    static constexpr int kPaB = 3 * 6 * 2;  // buckets: source x rank band x positions
    // per bucket, totals: issued, on time, late, taken, unrouted read, useful pieces, white pieces, white in flight at routing,
    // polluting misses, held back
    uint64_t pa_cnt[kPaB][10] = {};
    double pa_dec[kPaB][5] = {};     // decayed: issued, useful pieces, white pieces, white in flight, polluting misses
    uint32_t pa_tick[kPaB] = {};
    bool pa_off[kPaB] = {};          // STBL_PF_OFF
    // STBL_PA_CAL (with STBL_PF_ADAPT): fit f (+0 / 1 / 2 / 3) of the read wait gives beta / gamma: 0 y ~ [1 x z]; 1 [1 s x z] (s:
    // several positions); 2 [1 s xd xp z] (x split into demand pieces and the rest of the prefetches being read; beta from xd);
    // 3 [1 x z3], z3 = max(0, z - 3) (the drive serves about 3 pieces ahead of a demand read for free), and each guess's white
    // pieces in flight count by the routing's share above 3. +4: a useful guess's pieces still in flight at its routing count
    // half; +8: not at all (only landed pieces are useful); +16: gamma 0 (a white read costs only its bandwidth). All four fits
    // run and print at close.
    int pa_cal = 0;
    double pa_g[4][6][7] = {};       // the fits' decayed normal equations [features | y]
    double pa_fb[4][2] = {{0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}, {0.15, 0.12}};  // the fits' beta, gamma
    uint64_t pa_fly[kPaB] = {};      // per bucket: useful pieces still in flight at the routing
    double pa_beta = 0.15, pa_gamma = 0.12, pa_bw = 0.03;  // ms: per demand piece, per white piece ahead, per white piece's bandwidth
    uint64_t pa_waits = 0;
    int pa_by = -1;                  // the bucket whose prefetch is taking a slot
    std::unordered_map<uint64_t, std::pair<int, uint64_t>> pa_evicted;  // experts evicted for a prefetch's slot -> its bucket, pa_evn then
    uint64_t pa_evn = 0;             // evictions so far
    float pf_prob = 0.f, pf2_prob = 0.f;  // STBL_PF_PROB / STBL_PF2_PROB
    uint32_t hr[2][16][4][2] = {};   // hit counts of uncached guesses: source (next layer, after next), best rank, positions: routed, all
    std::vector<std::vector<std::pair<int, int>>> hr_cand[2];  // per target layer: its uncached guesses (expert, best rank)
    std::vector<int> hr_n[2];        // and the positions of that forward
    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    std::vector<std::thread> pf_threads;
    std::unique_ptr<Uring> ur;  // STBL_URING
    std::atomic<int> demand{0};  // demand reads in flight; prefetch readers wait while it is non-zero
    uint64_t pf[4] = {};         // issued, routed and landed, routed and still reading, cancelled
    std::vector<std::vector<char>> cand = std::vector<std::vector<char>>(kMaxPos);  // per position
    // the last forward's positions, and the log of the slots it overwrote (position j, saved copy)
    struct UndoRec {
        float *dst, *saved;
        size_t n;
        int j;
    };
    int batch_pos0 = 0, batch_n = 0;
    std::vector<UndoRec> undo;
    float *undo_mem = nullptr;
    size_t undo_cap = 0, undo_used = 0;
    float *undo_win = nullptr;  // STBL_ATTN_BATCH: the window slots' saved rows [layer][kMaxPos][head_dim]
    // DSpark draft head (STBL_DSPARK, the checkpoint's mtp.*): layers, resident experts [3][128][slot] (STBL_DRAFT_RESIDENT=1;
    // else they live in the expert cache, and ds_hits / ds_misses count their lookups), main_x inputs mh
    // [kMaxPos][3 targets][dim] of the last forward, draft windows filled through ds_pos
    bool dspark = false;
    std::vector<Layer> D;
    uint8_t *ds_exp = nullptr;
    uint64_t ds_hits = 0, ds_misses = 0;
    // STBL_DS_NOWAIT: block mask and K; on for the current draft; its start's snapshot [block][expert] of cached experts;
    // per block: experts left out, experts over K waited for, background reads issued, misses read at once, in-flight waits
    int ds_nowait = 7, ds_nowait_k = 0;
    bool ds_nw_on = false;
    std::vector<char> ds_have;
    uint64_t ds_nw[3][5] = {}, ds_nw_drafts = 0;
    Linear ds_proj;
    float *ds_main_norm = nullptr, *ds_norm = nullptr, *mh = nullptr, *ds_mx = nullptr, *ds_emb = nullptr, *ds_bias = nullptr;
    void *ds_mk_embd = nullptr, *ds_mk_head = nullptr;
    float *ds_embs = nullptr, *ds_pv = nullptr, *ds_pv2 = nullptr;  // markov embeddings of the drafts; argmax scratch
    float *ds_top2 = nullptr;  // per draft: the top two of logits + markov bias
    uint8_t *ds_head8 = nullptr, *ds_head8_s = nullptr;  // STBL_DS_HEAD8: FP8 copy of the output head for the drafts
    // STBL_DS_SCREEN: MXFP4 copy of ds_head8 (codes, scales), its row bounds, the drafts' input norms, scratch, candidate
    // counts per position (device), and per screened draft its count
    uint8_t *ds_q4 = nullptr, *ds_q4_s = nullptr;
    float *ds_cb = nullptr, *ds_xnorm = nullptr, ds_screen_c = 0.1f;  // and STBL_DS_SCREEN_C, the window factor
    void *ds_scr = nullptr;
    int *ds_cnt = nullptr;
    std::vector<int> dss_counts;
    uint64_t dss_full = 0, dss_bad = 0;
    float *ds_chk = nullptr;  // =2: the full head's logits [kMaxPos][vocab], its pick {id, -, top, second}
    int *ds_chk_id = nullptr;
    int *ds_ids = nullptr, *ds_pi = nullptr;
    // STBL_HEAD_SCREEN: the FP8 head copy (ds_head8's or its own), per-row bounds, scratch, results [kMaxPos][4]; the
    // last screened forward's top logits (top1_n positions, -1: none); candidate counts per position, fallbacks, and
    // (=2) positions where screening and the full head disagree
    int head_screen = 0, top1_n = -1;
    uint8_t *head8 = nullptr, *head8_s = nullptr;
    uint8_t *head6 = nullptr;  // STBL_HEAD_MX6: the MXFP6 copy the screen reads instead of head8
    uint8_t *ds_head6 = nullptr;  // STBL_HEAD_MX6=2: head6, read by the draft's head in place of ds_head8
    float *hs_c = nullptr;
    void *hs_scr = nullptr;
    int *hs_dev = nullptr;
    float top1[kMaxPos] = {};
    std::vector<int> hs_counts;
    uint64_t hs_fallback = 0, hs_bad = 0;
    bool draft_alt = false, draft_lazy = false;  // STBL_DRAFT_LAZY
    // STBL_CONF_PRICE / STBL_CONF_MARGIN: seconds of the draft's blocks, of the first draft's step (output head + markov)
    // and of a later markov step (moving averages), the rounds' tokens and seconds (decaying sums) and the open round's start
    int conf_price = 1, draft_vocab = 0;  // and STBL_DRAFT_VOCAB
    bool conf_margin = true;
    double dc_b = 0.0065, dc_hm = 0.0035, dc_m = 0.0004, rt_tok = 3.2, rt_sec = 0.22, fit_a = 0, fit_s = 0;  // + the caller's last fit
    uint64_t conf_rounds = 0;
    bool round_open = false;
    std::chrono::steady_clock::time_point round_t0;
    bool draft_ext = true, ext_next = false;  // STBL_DRAFT_EXT; the next draft takes the long block
    int ext_nv = 0;  // drafts the last stbl_draft_auto gave
    FILE *conf_log = nullptr;  // STBL_CONF_LOG
    std::vector<int> conf_force, conf_force_blk;  // STBL_CONF_FORCE: the draft count and block of round i (-1 / 0: the rule's)
    int alt[kMaxPos] = {};  // STBL_DRAFT_ALT: runner-up of each draft
    FILE *draft_topk = nullptr;  // STBL_DRAFT_TOPK
    FILE *draft_ext_log = nullptr;  // STBL_DRAFT_EXT_LOG
    FILE *hd_draft = nullptr, *hd_main = nullptr;  // STBL_HEAD_DUMP: output head inputs of the drafts / screened forwards
    std::vector<float> ds_conf;
    int ds_pos = 0;
    FILE *dump = nullptr, *dump_routes = nullptr, *dump_moe = nullptr;
    FILE *dump_attn = nullptr;  // STBL_DUMP_ATTN: each layer's attention input (hc_pre, before the norm), as dump_moe
    // STBL_ORACLE: the route dump (STBL_DUMP_ROUTES) of an identical earlier run; this forward's records start at or_base
    std::vector<int> oracle;
    size_t or_base = 0, or_next = 0;
    // STBL_TRACE: events (ms, kind, layer, expert), appended under tr_mu (the reader thread adds L)
    struct TraceEv {
        double t;
        char k;
        int16_t layer, e;
    };
    bool trace = false;
    std::string trace_path;
    std::mutex tr_mu;
    std::vector<TraceEv> tr;
    std::chrono::steady_clock::time_point tr0 = std::chrono::steady_clock::now();
    // STBL_TIMING
    int timing = 0;
    std::vector<cudaEvent_t> tev;  // STBL_TIMING=2: this forward's section events and their sections
    std::vector<int> tev_cat;
    size_t tev_n = 0;
    int tcat = T_HC;
    double tsum[T_N] = {};
    std::chrono::steady_clock::time_point tlast;
    PfState *lwp = nullptr;  // layer-wise prefill, unless STBL_PREFILL_LAYERWISE=0 (prefill.cuh)
    // STBL_NURSERY=<slots> (default 0: off; 64 as measured): experts read from the drive land in pinned nursery slots (cudaMallocHost in chunks, counted against
    // the cache's memory) and the expert kernels read them there; while the host waits for reads with the GPU idle, the oldest
    // nursery experts used at least nur_promote times are copied into cache slots (promoted) and the others dropped, so that
    // nur_keep slots stay free. STBL_NURSERY_PF=0: demand reads only; STBL_NURSERY_PROMOTE (1), STBL_NURSERY_FREE (slots / 8),
    // STBL_NURSERY_IDLE=0: promote without waiting for an idle GPU.
    int nur_n = 0, nur_promote = 1, nur_keep = 0;
    bool nur_pf = true, nur_idle = true;
    int expert_early = 2;  // STBL_EXPERT_EARLY
    // STBL_DIRECT_SLOT (default on; STBL_DIRECT_SLOT=0 turns it off): the expert cache is host NUMA memory (cuMemCreate, mapped for the GPU and the CPU)
    // and the drive reads experts straight into their slots (O_DIRECT; per range the dio_align-aligned middle in place, the
    // unaligned head and tail blocks through the stage, copied by the CPU); a piece has landed at its last completion. The
    // prefill buffers get device memory of their own (pf_dev) instead of borrowed slots. Checked at load (O_DIRECT memory
    // alignment <= 4, every expert's codes and scales at the slot's phase mod 4, MX split layout, no nursery); else off.
    bool dslot = false;
    uint64_t dio_align = 512;
    // STBL_ENG_DIRECT (default 3; 0: off), bit 1: the layer-wise prefill reads the Engram rows (256 bytes) and their scales (8 bytes) through
    // the shards' O_DIRECT descriptors instead of the page cache (a 16k-position pass reads about 0.8 M of each, nearly all
    // on pages of their own: some GiB of page cache in a few seconds, which the kernel reclaims partly from this process);
    // bit 2: the forwards' Engram ring reads (STBL_ENGRAM_URING) likewise (through the page cache they piled up about
    // 0.2 - 0.3 MiB per generated token, some GiB over a long generation, until reclaim swapped this process out)
    int eng_direct = 3;
    uint8_t *pf_dev = nullptr;
    uint64_t pf_dev_bytes = 0;
    uint64_t nur_slot_bytes = 0;
    std::vector<std::pair<uint8_t *, size_t>> nur_chunk;  // the pinned chunks (16 slots each)
    std::vector<NurSlot> nur;
    std::unordered_map<uint64_t, int> nur_where;
    std::unordered_map<const void *, const uint8_t *> nur_sc;  // codes of a nursery expert's matrix -> its scales
    std::vector<int> nur_free;
    std::deque<std::pair<int, uint32_t>> nur_age;  // (slot, gen) in the order filled
    std::vector<int> nur_freed;  // pf_mu: slots of abandoned nursery prefetches whose last piece has landed
    std::vector<int> nur_hold;   // promoted experts that this moe() call routed (its kernels may read them): free at the next
    uint32_t nur_tick = 0;
    // STBL_DIRECT_SLOT: per cache slot, the ds_tick of the last moe() / ds_moe() call whose kernels read it; take_slot
    // skips a slot of the current call (its kernels may still be queued: a direct read is outside the stream order)
    std::vector<uint32_t> ds_use;
    uint32_t ds_tick = 1;
    uint64_t ds_skip = 0;                   // take_slot: candidates skipped as read by the current call
    std::unordered_map<int, int> cc_fd;     // STBL_CACHE_CHECK=1: O_DIRECT descriptor -> buffered one
    std::atomic<uint64_t> cc_n{0}, cc_bad{0};  // STBL_CACHE_CHECK: direct pieces compared, differing
    int nur_copying = -1;  // the slot whose promotion copy is queued on nur_st (one at a time)
    cudaStream_t nur_st = nullptr;
    cudaEvent_t nur_ev = nullptr, nur_cev = nullptr;  // the GPU's work before a read wait; the promotion copy's end
    // demand reads, prefetch reads into the nursery, nursery hits, promoted, dropped unused, dropped below nur_promote, reads
    // that found no free slot (to the cache), promoted at a prefill's start
    uint64_t nur_stat[8] = {};
    bool mx_split = true;    // experts in the checkpoint's layout (STBL_MX_PACK=1: false, 17-byte blocks)
    // the DeepSeek-V4.1 fields (models/deepseek_v41/state.h), made at the start of load; the last member, so the first
    // destroyed (its Engram read future waits while the rest is still there)
    std::unique_ptr<DsState> ds;
};

// The eviction decay clock (see ev_off).
inline int64_t ev_clock(const stbl_model *m) { return m->pos + m->ev_off; }

// STBL_EVICT_LONG: switches the eviction parameters (on: the long-output ones), the counts first decayed to the current clock
// with the half-life in force, so that the uses before and after the switch stay comparable.
void ev_long_set(stbl_model *m, bool on) {
    if (m->ev_long <= 0 || m->ev_long_on == on) return;
    const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
    for (double &v : m->ev_freq) v *= f;
    m->ev_pos0 = ev_clock(m);
    m->ev_long_on = on;
    m->ev_tail = on ? m->ev_long_tail : m->ev_tail0;
    m->ev_half = on ? m->ev_long_half : m->ev_half0;
    m->ev_long_switches += on;
}
