// Qwen3.8-Flash-Next state: the fields of stbl_model, Cfg and Layer that only this model has, behind the core's recipe pointers
// (core/engine_types.h RecipeState): stbl_model::rs is the QwState (made at LoadStep::kConfig), Cfg::rc its QwCfg, Layer::rl a
// QwLayer; qw_of gives each typed (models/qwen4_exp/access.h). Every buffer here is fp32 holding BF16 values unless it says
// otherwise. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after qw_api.h and qround.h.

constexpr int kQwSelCap = KQ_SEL_CAP;  // a QSA selection row (kq_dense.h): 512 groups of 4 + a tail of 3, + the draft head's steps
static_assert(kQwSelCap >= 512 * 4 + 3 + (kMaxPos - 2), "the draft head's last step past its anchor's selection");
constexpr int kQwSplitRows = 128;  // (position, split) pairs of a split QSA call: kMaxPos x 16 (forward, prefill) or 1 x 64 (draft)

struct QwCfg {
    // GDN (linear_attention layers)
    int lk_heads = 0, lv_heads = 0, lhd = 0, conv_kw = 0;  // linear_num_key_heads, linear_num_value_heads, linear_*_head_dim (128)
    // QSA (full_attention layers)
    int heads = 0, kv_heads = 0, hd = 0, rot = 0;  // num_attention_heads, num_key_value_heads, head_dim, rotary dims (partial 0.25)
    double rope_theta = 0;
    int idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_ratio = 0;  // indexer_n_heads, _head_dim, _budget (tokens), _compress_ratio
    int hc_lowrank = 0;     // the Gated Residual's low rank (320)
    int shared_inter = 0;   // shared_expert_intermediate_size
    // PLE: the layers (0-based; config.json's ple_layer_ids are 1-based), its convolution, the n-gram hash
    std::vector<int> ple_layers;
    int ple_kw = 0, ple_dil = 0;  // ple_conv_kernel_size; the dilation = ngram_size (the modeling's conv_dilation)
    int ngram = 0, ngram_heads = 0, ngram_parts = 0, ngram_hd = 0;  // ngram_size, heads_per_ngram, split_ngram_parts, values a row
    int64_t ngram_part_rows = 0;  // rows of each n-gram table part (shard_k)
    int eos = 0;                  // the token that resets the n-gram context (text_config.eos_token_id)
    int mtp = 0;                  // mtp_num_hidden_layers
    std::vector<char> qsa;        // per layer: full_attention
    int ring = 0;                 // the GDN convolution input ring's rows: conv_kw - 1 + kMaxPos
    int ple_ring = 0;             // the PLE convolution ring's rows: (ple_kw - 1) ple_dil + kMaxPos
};

// One site's Gated Residual (attention side, MoE side, the final mixers): its grouped norm and low-rank gate, and the inject
// projection that gives the write-back coefficients (none in a final mixer).
struct QwGr {
    const uint16_t *norm = nullptr;  // hc_norm.weight [hc dim]
    QwLinear down, up, inject;       // input_mix_weight_down [lowrank][hc dim], _up [hc dim][lowrank], block_inject_weight [hc][hc dim]
};

struct QwLayer {
    bool qsa = false, ple = false;
    int gidx = -1, qidx = -1;  // its place among the GDN layers (record buffers) / the QSA layers
    QwGr gr[2];                // [0] attention side, [1] MoE side
    // GDN
    QwLinear qkv, z, a, b, out;  // in_proj_qkv [10240][dim], in_proj_z [6144][dim], in_proj_a / _b [48][dim], out_proj [dim][6144]
    const uint16_t *conv_w = nullptr, *A_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr;  // conv1d [10240][4], [48], [48], norm [128]
    float *S = nullptr;     // committed recurrent state [48][128][128] fp32 (kRecurrent)
    float *ring = nullptr;  // convolution inputs [ring][10240] (kRing)
    // QSA and its indexer
    QwLinear q, k, v, o, idx_qk;  // q_proj [heads 2 hd][dim], k / v_proj [kv_heads hd][dim], o_proj [dim][heads hd], index_qk_proj
    const uint16_t *q_norm = nullptr, *k_norm = nullptr, *idx_qn = nullptr, *idx_kn = nullptr;
    void *kc = nullptr, *vc = nullptr;  // [ctx][kv_heads][hd]: FP8 E4M3 or BF16 (QwRound::kv_fp8) (kAppend)
    void *ik = nullptr;                 // the indexer's raw keys [ctx][idx_dim] (QwRound::idx_key) (kAppend)
    float *gk = nullptr;                // pooled group keys [ctx / ratio + 1][idx_dim] fp32 (kAppend, ratio per row)
    // MoE: the shared expert and its gate (the router is the core's Layer::gate16)
    QwLinear sh_gate, sh_up, sh_down, sh_g;  // shared_expert.* [inter][dim] / [dim][inter], shared_expert_gate [1][dim]
    // PLE (ple): the projections, norms and dilated convolution, the n-gram table (one RowTable per part)
    QwLinear key, value;  // key_proj [hc dim][dim], value_proj [dim][dim]
    const uint16_t *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr, *ple_conv = nullptr;  // [hc dim], conv [hc dim][4]
    float *ple_ring = nullptr;  // the normed values U [ple_ring][hc dim] (kRing; not reset at eos)
    std::vector<RowTable> ng;   // the parts' rows (4-bit: 80 code bytes + a companion of 10 scale bytes; BF16: 320 bytes)
    float ng_scale2 = 0;        // 4-bit: the table's weight_scale_2
    std::vector<int64_t> ng_mult, ng_off, ng_vsz;  // layer_multipliers [ngram], ngram_heads_offsets / _vocab_sizes [heads]
};

// The layer-wise prefill's buffers (QwRecipe::pf_alloc): per position of a pass and per sub-chunk; models/qwen4_exp/prefill.cu.
struct QwPf {
    float *X = nullptr;                    // [cap][hc dim]: the pass's streams
    float *N = nullptr, *G = nullptr;      // [sub][hc dim]: the grouped norm, the gate
    float *lr = nullptr, *lra = nullptr;   // [sub][lowrank]
    float *injl = nullptr;                 // [sub][hc]
    float *inj = nullptr;                  // [cap][2][hc]: each row's coefficients, attention / MoE side (pf_back reads the MoE side's)
    float *x = nullptr, *att = nullptr;    // [sub][dim]
    float *qkv = nullptr, *qkvc = nullptr, *z = nullptr, *a = nullptr, *b = nullptr;  // GDN
    float *rec = nullptr, *qn = nullptr, *o = nullptr, *go = nullptr;
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr, *q = nullptr, *gate = nullptr, *kk = nullptr;  // QSA
    float *iqk = nullptr, *iq = nullptr;
    int *sel = nullptr, *nsel = nullptr;
    float *sg = nullptr, *su = nullptr, *smid = nullptr, *sgate = nullptr;  // shared expert
    float *e = nullptr, *key = nullptr, *val = nullptr;                      // PLE
    uint8_t *ng_stage = nullptr;  // pinned [cap][16][row bytes]: the pass's n-gram rows
    void *ng_dev = nullptr;
    void *lin_ws = nullptr;       // qw_lin's scratch at the sub-chunk's width
    std::vector<int> tokens;      // the pass's tokens (the draft head's prefill)
    int n = 0;
};

// The forward's engineering switches (the environment, read once at LoadStep::kConfig: 0 off, 1 on; unset, on for the 4-bit
// checkpoint and off for the BF16 one, load.cu qw_switch_def).
// Each changes only how the work is launched: every output is bit for bit the switch-off path's.
struct QwEng {
    bool preread = false;  // STBL_QW_PREREAD: the A16 projections read their first weight tile before waiting for the previous kernel
    bool merge = false;    // STBL_QW_MERGE: projections of one input in one launch, A16's split-K parts added inside its kernel
    bool fuse = false;     // STBL_QW_FUSE: GDN's convolution with its prep; the shared expert's activation and gate in its projections
    bool embed1 = false;   // STBL_QW_EMBED1: a forward's embeddings in one launch
};

// The routed experts' engineering switches (STBL_QW_*, read once at load on the 4-bit checkpoint, load.cu qw_x_switches; unset,
// xq_direct, preread, fuse and sched on where their prerequisites hold; all false on the BF16 checkpoint). xq_direct (STBL_QW_XQ_DIRECT): the main model's experts read their input rows from the
// FFN input m->xn, without the copy into m->moe_xq (expert_input_ready). preread (STBL_QW_X_PREREAD): the expert kernels (NVFP4
// and the draft head's W4A16) prefetch their first weight lines before they wait for the kernel before them (kQwXPre). fuse
// (STBL_QW_X_FUSE): the main model's SwiGLU in FC2's kernel (kQwXSwiglu; the ExpertOp kQwXopNvfp4F, whose act2 queues nothing).
// sched (STBL_QW_X_SCHED, needs fuse): a main-model layer's expert matrices launched kMxBatch at a time (QwXRun).
struct QwXSw {
    bool xq_direct = false, preread = false, fuse = false, sched = false;
};

// STBL_QW_X_SCHED: the expert matrices of the forward's current layer held back until its last pair (experts_nvfp4.cu
// qw_nvfp4_gemv): each with its columns' input and output rows (the inputs as the kernels read them).
struct QwXRec {
    const void *w;
    int nc;
    const float *x[8];
    float *y[8];
};
struct QwXRun {
    std::vector<QwXRec> fc1, fc2;
    size_t gbase = 0, cur = 0;  // the next free pair row of moe_g; the first row of the last FC1 batch held
    int pairs = 0;              // the pairs whose FC2 is held
};

struct QwState : RecipeState {
    QwCfg c;
    QwKind kind = QwKind::kNvfp4;
    QwRole role = QwRole::kDecode;            // the arithmetic role of what runs now (pf_begin / pf_end set and reset it)
    const QwRound *round = &kQwRoundVllm;     // QwState::kind's table (qround.h)
    std::vector<QwLayer> layer;
    int ngdn = 0, nqsa = 0;
    QwGr mixer;                               // hyper_connection_mixer (no inject)
    const float *cs = nullptr;                // the RoPE cos / sin table [rope rows][rot] (built at load)
    // per position [kMaxPos][...]
    float *N = nullptr, *G = nullptr;         // [hc dim]: the grouped norm of the stream for the next module (back writes it), the gate
    float *lr = nullptr, *lra = nullptr;      // [lowrank]
    float *injl = nullptr;                    // [hc]
    float *inj[2] = {};                       // [hc]: the write-back coefficients of the attention / MoE side
    float *x = nullptr, *att = nullptr;       // [dim]: the sublayer input, the attention's output (o_proj)
    void *lin_ws = nullptr;                   // qw_lin's MXFP8 scratch (kMaxPos columns)
    // GDN
    float *qkv = nullptr, *qkvc = nullptr, *z = nullptr, *a = nullptr, *b = nullptr;  // [10240], [10240], [6144], [48], [48]
    float *qn = nullptr, *o = nullptr, *go = nullptr;                                 // [16 128], [6144], [6144]
    float *rec[2] = {};       // by parity: [gdn layer][kMaxPos][kQwRecPos] (kRecurrent's records)
    float *rec_guess = nullptr;
    size_t rec_layer = 0;     // floats of a layer's records
    // QSA
    float *qraw = nullptr, *kraw = nullptr, *vraw = nullptr;  // [heads 2 hd], [kv_heads hd], [kv_heads hd]
    float *q = nullptr, *gate = nullptr, *kk = nullptr;       // [heads hd], [heads hd], [kv_heads hd]
    float *iqk = nullptr, *iq = nullptr;                      // [idx_heads idx_dim + idx_dim], [idx_heads idx_dim]
    int *sel = nullptr, *nsel = nullptr;                      // [kMaxPos][kQwSelCap], [kMaxPos]
    float *score = nullptr;                                   // [kMaxPos][gcap]: the selection's group scores (also the draft head's)
    int gcap = 0;                                             // ctx / idx_ratio + 1
    // the shared expert
    float *sg = nullptr, *su = nullptr, *smid = nullptr, *sgate = nullptr;  // [inter], [inter], [inter], [1]
    // PLE: the rows of this forward (pinned stage [kMaxPos][16][row bytes] and its device copy), their ring reads, the history
    float *e = nullptr, *key = nullptr, *val = nullptr;  // [dim], [hc dim], [dim]
    uint8_t *ng_stage = nullptr;
    void *ng_dev = nullptr;
    uint32_t ng_row = 0;                  // bytes a row stages (code bytes + companion bytes)
    RowRing ng_ring;                      // the rows' io_uring ring (STBL_ENGRAM_URING's rule; empty: a pool of threads)
    std::future<void> ng_read;            // the pool's read of this forward's rows
    std::vector<int64_t> hist;            // the tokens of every position (StateList::hist: saved, cut back by a rollback)
    // the draft head's input: the streams after the last layer's write-back, before the final mixer [kMaxPos][hc dim]
    float *hfin4 = nullptr;
    std::vector<int> tokens;              // the last forward's tokens
    // the stall-time guess's own (its front half must not touch what the waiting layer's back half reads)
    float *sp_N = nullptr, *sp_inj = nullptr, *sp_att = nullptr;
    // the look-ahead lens (STBL_LENS): layer il + 1's router input from layer il's stream after its attention
    bool lens = false;
    float *lens_N = nullptr, *lens_xn = nullptr;
    QwPf pf;
    // this model's entries of the ops layer's hooks (ops/router_softmax.cu by its stream, ops/head_bf16.cu by its head)
    cudaStream_t hook_st = nullptr;
    bool hook_rs = false;
    const void *hook_head = nullptr;
    QwEng eng;
    QwXSw xsw;
    QwXRun xrun;
    // the QSA split form (STBL_QW_QSA_SPLIT, 4-bit checkpoint only; 0 off): b12x's tiles, splits by role (forward 16, prefill
    // passes over 64 positions 1, the draft head 64), 1 a block per query head, 2 a block per kv head (its 12 query heads share
    // the K / V reads; the same values); its scratch [kQwSplitRows][heads][hd + 1]
    int qsa_split = 0;
    float *qsa_ws = nullptr;
    bool qsa_idx = false;  // STBL_QW_QSA_IDX (4-bit checkpoint only): the indexer's group scores by b12x's BF16 MMAs
    std::vector<std::string> env_set;  // the environment's defaults this load set (load.cu qw_env_default), unset after it
    // The CuTe-derived kernels' multiply-add contraction (load.cu qw_fma_switches): -1 the table's (QwRound::cnorm_fma / gdn_fma),
    // else 0 / 1 as STBL_QW_CNORM_FMA / STBL_QW_GDN_FMA (or STBL_QW_FMA, both at once) set it. fma_cnorm / fma_gdn: the value the
    // kernels take.
    int8_t cnorm_fma = -1, gdn_fma = -1;
    int fma_cnorm() const { return cnorm_fma < 0 ? round->cnorm_fma : cnorm_fma; }
    int fma_gdn() const { return gdn_fma < 0 ? round->gdn_fma : gdn_fma; }
    // the draft rule's host-side defaults this load set (load.cu qw_rule_defaults), kept while the model is loaded; the bytes a
    // draft step reads (mtp.cu QwMtp::alloc), for the rule's draft-step price
    std::vector<std::string> env_keep;
    double mtp_step_bytes = 0;
    // The 4-bit checkpoint's table as the load composes it (load.cu qw_off_rules): kQwRoundVllm with the official
    // implementation's value put in rule by rule, each rule with a switch back to the old value; round points here.
    QwRound round_own = kQwRoundVllm;
    // The MXFP8 projections quantize their activations (MXFP8, every 32 values) at every row count, as the checkpoint's
    // quantization_config has them (input_activations dynamic); STBL_QW_A16=1 (the old value): BF16 activations up to 8 rows.
    bool mx_qact = false;
    // STBL_QW_X_PIPE (needs STBL_QW_X_SCHED; load.cu qw_x_switches): 0 off, 1 a held layer's experts in one launch in the official
    // arithmetic (experts_nvfp4.cu qw_x_flush, kernels_xpipe.cu), 2 .. 9 the same with sum-order variant 1 .. 8 (the kernel probe's),
    // 10 with variant 0 (the engine's before variant 7)
    int x_pipe = 0;
    // STBL_QW_A16_PIPE (load.cu qw_x_switches): 0 off, 1 the merged MXFP8 projections (layer.cu qw_a16_multi) in the official
    // arithmetic (the inputs quantized to MXFP8 at every row count), the weights streamed (kernels_mxpipe.cu)
    int a16_pipe = 0;
    // STBL_QW_W4A16_PIPE (load.cu qw_x_switches): 0 off, 1 the draft head's W4A16 experts with the weights streamed (experts_nvfp4.cu
    // qw_w4a16_gemv, kernels_w4pipe.cu; the same outputs)
    int w4a16_pipe = 0;
    // With mx_qact, the quantization and the W8A8 product in modelopt's arithmetic (kernels_mxpipe.cu stbl_qw_mxfp8_w8a8_multi: one
    // quantization of the input for the matrices that read it, the same outputs at any row count); STBL_QW_VLLM_MXQ=1 (the old
    // value): kernels_mxfp8.cu stbl_qw_mxfp8_w8a8 (b12x's quantization)
    bool mx_off = false;
    // The routed experts' rules 3, 4, 6 (load.cu qw_off_rules): kQwXOld* bits of the ones at the b12x kernels' value. Under 7 the b12x
    // kernels compute the experts; else the official kernels (kernels_xpipe.cu) with those bits, in every path (experts_nvfp4.cu qw_x_gemv)
    int x_old = 7;
    // STBL_QW_BF_PIPE (load.cu qw_x_switches): bits of the BF16 matrices whose weights stream through kernels_bfpipe.cu, the same
    // outputs (layer.cu qw_bf_pipe): 1 the Gated Residual's down and inject, 2 its up, 4 the others
    int bf_pipe = 0;
    // STBL_QW_SH_PIPE (load.cu qw_x_switches): 1 the shared expert under mx_off at n <= kMaxPos in one launch, its gate included
    // (layer.cu shared_ffn, kernels_shpipe.cu; the separate launches' outputs)
    int sh_pipe = 0;
    // STBL_QW_HEAD_PIPE (load.cu qw_x_switches): 1 the draft head's 4-bit screening copy of the output head with the weights streamed
    // (kernels_q4pipe.cu, taken at ops/expert_cols.cu stbl_gemv_mxfp4_cols_split; the same outputs)
    int head_pipe = 0;
    // STBL_QW_GR_SEL (load.cu qw_x_switches, on by default on the 4-bit checkpoint; qw_gr_switches on the BF16 one, where it needs
    // STBL_QW_GR_BF16): 1 the Gated Residual's down and inject in the streamed kernel at the n whose bit gr_new
    // holds (bit n), the core's GEMV at the others, both timed at the load (layer.cu qw_gr_tune); gr_force (the timing's): -1 none,
    // 0 the core's GEMV, 1 the streamed kernel at every n
    int gr_sel = 0;
    unsigned gr_new = 0;
    int gr_force = -1;
    // STBL_QW_NG_EARLY (needs the ring; ngram.cu qw_ng_early): 1 the next forward's n-gram rows queued on the ring while the draft round
    // picks its tokens (QwMtp::ctx_token, then each drafted id as the host gets it), slot j for its position ng_pre_pos + j; qw_ng_read
    // queues only the positions past the slots whose rows match. ng_pre_pos -1: no slots; ng_pre_tok / ng_pre_rows: each slot's token
    // and table rows ((ngram - 1) heads = 16, load.cu checks the config).
    int ng_early = 0;
    int64_t ng_pre_pos = -1;
    int ng_pre_n = 0;
    int64_t ng_pre_tok[kMaxPos] = {};
    int64_t ng_pre_rows[kMaxPos][16] = {};
    // STBL_QW_LEAF (core/leaf.h; load.cu, mtp.cu qw_leaf_adopt): this forward's leaf, its column (the last; -1: none) and depth (its
    // position m->pos + lf_dep), set at begin
    int lf_col = -1, lf_dep = 0;
    // STBL_QW_GUESS_RS: the router's softmax hook on the stall-time guess's stream too (ops/router_softmax.cu); null: not set
    cudaStream_t hook_sp = nullptr;
    // STBL_F11_RES: the BF16 decode of the largest F11 block, for qw_lin's n > kMaxPos (null: no F11 block)
    uint16_t *f11_ws = nullptr;
    // STBL_QW_GR_BF16 (the BF16 checkpoint; load.cu qw_gr_switches): 1 the Gated Residual's down and inject resident in their BF16 form
    // (their STBL_F12_RES blocks not read), the two in one launch (layer.cu qw_gr_mix); the same outputs
    int gr_bf16 = 0;
    ~QwState() override;  // waits for the n-gram reads (models/qwen4_exp/ngram.cu)
    // The BF16 checkpoint's launch folds (load.cu qw_fold_switches; kernels_zfold.cu; the same outputs), each 0 / 1: shgu the shared
    // expert's gate and up in one launch (layer.cu shared_ffn), upmix the Gated Residual's up with its mix (layer.cu qw_gr_up_mix),
    // mix_plain the mix as a plain launch
    int shgu = 0, upmix = 0, mix_plain = 0;
    // STBL_QW_F11_ROWRD (load.cu qw_f11rd_switch; kernels_zzf11rd.cu; the same outputs), 0 / 1 (unset with STBL_F11 on: 1): the routed
    // experts' F11 launches read a segment's code bytes once
    int f11rd = 0;
    // STBL_QW_XIN_EARLY (the BF16 checkpoint; load.cu qw_xin_early_switch): 1 shared_ffn queues the routed experts' input copy (the
    // layer's ExpertOp::in_quant into m->moe_xq) ahead of the shared expert and expert_input_ready tells the core it is there. The
    // same copy of the same rows, earlier on the same stream.
    int xin_early = 0;
    // STBL_QW_F11_MERGE (the BF16 checkpoint; load.cu qw_f11m_switches): 1 the attention's F11 projections of one input in one launch
    // (layer.cu qw_attn_pre: GDN qkv, z, a, b; QSA q, k, v, idx_qk); STBL_QW_F11_XS: 1 every F11 W launch through kernels_zwm.cu's
    // kernel with a stage's x in shared memory. The same outputs.
    int f11m = 0, f11xs = 0;
    // The load's fit (load.cu qw_fit, the BF16 checkpoint): resident, every routed expert in the cache (warmed at load; prefetch,
    // look-ahead and the stall's waves off by default); ng_mem, the n-gram table in device memory (all parts back to back, row r of
    // the hash at ng_mem + r * hidden / 16 values), hashed and gathered on the GPU (kernels_engram.cu) instead of read from the
    // drive; ng_hash, the hash's constants for that kernel
    bool resident = false;
    uint16_t *ng_mem = nullptr;
    size_t ng_mem_bytes = 0;
    KqNgHash ng_hash = {};
    // STBL_QW_MTP_HNORM where unset (mtp.cu QwMtp::alloc): the recipe's on the BF16 checkpoint (QwRecipe::mtp_hnorm_bf16), 1 on the 4-bit one
    int mtp_hnorm_def = 1;
    // the sequence's images (vision.h stbl_qv_mm_*; null: none ever registered for this model), looked up at each forward's start
    // (begin, pf_begin): their 3-D RoPE rows (qw_cs) and the features in place of their placeholders' embeddings
    QvMm *mm = nullptr;  // (last: the members before it keep their offsets)
};
