// Qwen3.8-Flash-Next's routed experts of the BF16 checkpoint (core/expert_store.h ExpertOp): BF16 (kQwXopBf16) and its f12 form
// (kQwXopF12, kQwXopBf16.f12), their segment table (qw_layout_bf16).
// Reference: Transformers modeling_qwen4_exp.py @ 812d96e, Qwen4ExpTextExperts (gate_up_proj [experts][2 inter][hidden], down_proj
// [experts][hidden][inter]): per expert gate, up = linear(x, gate_up).chunk(2) (one BF16 output), act_fn(gate) * up (SiLU of a BF16
// tensor rounded to BF16, then the product rounded), linear(., down) (BF16), the routing weights on the outputs
// (WeightAt::kOnOutput) in the recipe's sum (qw_bf16_sum below: Transformers' default experts path, grouped_mm).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

// The experts' input: the FFN input as it is (BF16 values; nothing to quantize).
void qw_bf16_in(float *dst, const float *x, int count, cudaStream_t st) {
    if (dst != x) CK(cudaMemcpyAsync(dst, x, (size_t)count * sizeof(float), cudaMemcpyDeviceToDevice, st));
}

// STBL_F12 (core/f12_store.cu): the same products on f12 blocks, each column bit for bit qw_bf16_gemv's on the decoded matrix; the
// kernel covers both expert shapes of the checkpoint (the converter takes no other). STBL_F11 (core/f11_store.cu, m->f12->f11): on
// F11 blocks, stbl_f11_cols (ops/gemv_f11.cu), likewise bit for bit (STBL_QW_F11_ROWRD: kernels_zzf11rd.cu's copy).
void qw_f12_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                 int rows, int k) {
    if (m->f12->f11) {
        const uint8_t *esc = reinterpret_cast<const uint8_t *>(m->f12->esc);
        if (!(qw_of(m)->f11rd ? stbl_qw_f11rd_cols(w.data(), nc, x, y, n, rows, k, esc, 1, m->st)
                              : stbl_f11_cols(w.data(), nc, x, y, n, rows, k, esc, 1, m->st)))
            throw std::runtime_error("STBL_F11: the F11 expert kernel does not cover " + std::to_string(rows) + " x " + std::to_string(k));
        return;
    }
    if (!stbl_qw_expert_f12_gemv(w.data(), nc, x, y, n, rows, k, m->f12->esc, 1, m->st))
        throw std::runtime_error("STBL_F12: the qwen4_exp f12 kernel does not cover " + std::to_string(rows) + " x " + std::to_string(k));
}

// n matrices of rows x k at w[j], matrix j with nc[j] columns, each rounded to BF16 (Transformers' linear output dtype). With
// STBL_F12 every expert group of this recipe holds f12 blocks (the main layers: the core's f12_open; the draft head's: qw_layout_bf16
// below), so the draft head's table (kQwXopBf16, which the core does not swap) reads them as kQwXopF12 does.
void qw_bf16_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                  int rows, int k) {
    if (m->f12) return qw_f12_gemv(m, w, nc, x, y, n, rows, k);
    if (!stbl_qw_expert_bf16_gemv(w.data(), nc, x, y, n, rows, k, 1, m->st))
        throw std::runtime_error("qwen4_exp: the BF16 expert kernels do not cover " + std::to_string(rows) + " x " + std::to_string(k));
}
void qw_bf16_mid(float *mid, int count, cudaStream_t st) {}  // nothing to quantize
// matrices 2: the merged gate / up rows of cnt pairs -> bf(bf(silu(g)) * u) (ops/swiglu_bf16.cu: silu as aten's x / (1 + exp(-x))
// in fp32 with expf; no clamp: limit 0); kOnOutput, no weights here.
void qw_bf16_act2(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_swiglu2_bf16(mid, gu, cnt, inter, 0.f, st);
}
// The routed sum as Transformers' default experts path computes it. from_pretrained without experts_implementation takes
// "grouped_mm" (modeling_utils.py get_correct_experts_implementation; its dispatch check only asks for the class's
// @use_experts_implementation, modeling_qwen4_exp.py:1029), whose sum is integrations/moe.py _weighted_sum (:122-148) whatever GEMM
// runs: rows in the order torch.topk(sorted=True) hands them over (the core's rank order: best first, equal scores in torch's
// order, RankRule::kTorchSorted), rows * weights a BF16
// product (the weights rounded to BF16 at modeling_qwen4_exp.py:1085), .sum(dim=1) in fp32, .to(bf16); then expert_output + shared
// in BF16 (:1107). The core's stbl_moe_sum_wx (ops/moe_sum_w.cu) with flags 1 | 2 is that arithmetic, in the 4 accumulators of
// torch's reduce kernel (term t into t % 4, then in order; measured for BF16 terms on GLM-5.3-Flash; test_qwen_bf16.py checks it at
// K = 10 against torch). (The eager loop, 1052-1064, adds by expert id in BF16: kq_dense.h stbl_qw_moe_sum's form 1.)
constexpr int kQwSumLanes = 4;
void qw_bf16_sumx(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, int n, int K, int dim, cudaStream_t st) {
    std::vector<int> r((size_t)n * K);
    for (size_t i = 0; i < r.size(); i++) r[i] = (int)(i % K);
    stbl_moe_sum_wx(out, eo, eo16, shared, w, r.data(), n, K, dim, kQwSumLanes, 3, st);
}
void qw_bf16_sum(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    qw_bf16_sumx(out, eo, nullptr, shared, w, n, K, dim, st);
}
// the layer-wise prefill's form: PfState is complete only at STBL_PART_PREFILL (experts_bf16_pf.cu)
void qw_bf16_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
void qw_bf16_pf_sum(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    qw_bf16_sumx(out, nullptr, (const uint16_t *)eo, shared, w, n, K, dim, st);
}

// early_ok: gate_up (matrix 0, segment 0) may run once its pieces are in, down once all are (STBL_EXPERT_EARLY; each kernel reads
// only its own matrix); sum_ids false: the sum goes by rank, not by expert id.
const ExpertOp kQwXopF12 = {2,          WeightAt::kOnOutput, true, false, qw_bf16_in, qw_f12_gemv, nullptr, qw_bf16_mid,
                            qw_bf16_act2, qw_bf16_sum,       qw_bf16_batch, qw_bf16_pf_sum, SumOrder::kRecipe};
const ExpertOp kQwXopBf16 = {2,          WeightAt::kOnOutput, true, false, qw_bf16_in, qw_bf16_gemv, nullptr, qw_bf16_mid,
                             qw_bf16_act2, qw_bf16_sum,       qw_bf16_batch, qw_bf16_pf_sum, SumOrder::kRecipe, 1, 0, &kQwXopF12};

// STBL_F12, the draft head's group (its table is built after f12_open, which turned only the model's layers): the f12 directory's
// layer whose blocks are prefix + gate_up_proj and prefix + down_proj (f12conv numbers the draft head's patterns after the model's
// layers; f12_open checked that layer's tensors, shapes, blocks and file, and opened the file after the MoE layers'), xs turned
// to its blocks as f12_open turns a layer's. Throws when the directory has no such layer (made without the draft head's patterns).
void qw_f12_group(stbl_model *m, const std::string &prefix, int experts, ExpertLayout &xs) {
    const F12Store &s = *m->f12;
    std::ifstream in(s.dir + (s.f11 ? "/f11.manifest" : "/f12.manifest"));  // STBL_F11: its manifest, the same lines
    std::map<int, std::string> file;                                      // layer -> its file
    std::map<int, std::map<int, std::vector<std::string>>> src;           // layer -> block -> tensor, rows, k, at
    uint64_t xbytes = 0;
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "expert_bytes") {
            ls >> xbytes;
        } else if (key == "layer") {
            int L;
            std::string f;
            ls >> L >> f;
            file[L] = f;
        } else if (key == "src") {
            int L, p;
            std::string tensor, shard, off, rows, k, at, bytes;
            ls >> L >> p >> tensor >> shard >> off >> rows >> k >> at >> bytes;
            src[L][p] = {tensor, rows, k, at};
        }
    }
    const std::string names[2] = {prefix + "gate_up_proj", prefix + "down_proj"};
    for (const auto &[L, blocks] : src) {
        if (blocks.size() != 2 || !blocks.count(0) || !blocks.count(1) || blocks.at(0)[0] != names[0] || blocks.at(1)[0] != names[1]) continue;
        const std::string path = s.dir + "/" + file[L];
        const auto it = std::find(s.paths.begin(), s.paths.end(), path);
        if (it == s.paths.end() || !xbytes) break;
        const int shard = s.shard0 + (int)(it - s.paths.begin());
        for (int p = 0; p < 2; p++) {
            const auto &q = blocks.at(p);
            const int rows = std::stoi(q[1]), k = std::stoi(q[2]);
            const uint64_t at = std::stoull(q[3]),
                           bytes = s.f11 ? f11::expert_block_bytes(rows, k) : ((uint64_t)rows * k / 2 * 3 + (uint64_t)rows * 16 + 4095) / 4096 * 4096;
            if (xs.seg[p].bytes != (uint64_t)rows * k * 2)  // (its block's bytes core/f12_format.h block_bytes / f11's, as f12_open / f11_open checked them)
                throw std::runtime_error("STBL_F12: " + s.dir + ": " + q[0] + " is not the checkpoint's " + std::to_string(xs.seg[p].bytes) + " bytes an expert");
            xs.seg[p].at = at, xs.seg[p].bytes = bytes;
            xs.mat_at[p] = at;
            xs.src[p].resize(experts);
            for (int e = 0; e < experts; e++) xs.src[p][e] = {shard, (uint64_t)e * xbytes + at, 0};
        }
        xs.slot = xbytes;
        xs.piece_read = kPiece;
        return;
    }
    throw std::runtime_error("STBL_F12: " + s.dir + " has no f12 blocks of " + names[0] + " / " + names[1] +
                             " (made without the draft head's expert tensors: make it again with the recipe's expert_tensors)");
}

// The segment table: gate_up [experts][1280][2560] and down [experts][2560][640] are one 3-D BF16 tensor each (in shards of their
// own); expert e's slices lie at the tensors' data offsets + e times their size. Two segments without scales; a cache slot holds
// gate_up (6,553,600 B, matrix 0) then down (3,276,800 B, matrix 1). With STBL_F12 set when it is called (the draft head's group,
// after f12_open), the f12 blocks instead (qw_f12_group): 4,935,680 + 2,498,560 B. Returns the slot's bytes.
uint64_t qw_layout_bf16(stbl_model *m, const std::string &prefix, int experts, ExpertLayout &xs) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    const StTensor &gu = need(f, prefix + "gate_up_proj"), &dn = need(f, prefix + "down_proj");
    if (gu.type != DT_BF16 || dn.type != DT_BF16 || gu.dims.size() != 3 || dn.dims.size() != 3 || gu.dims[2] != (uint64_t)experts ||
        dn.dims[2] != (uint64_t)experts || gu.dims[1] != 2 * (uint64_t)c.inter || gu.dims[0] != (uint64_t)c.dim ||
        dn.dims[1] != (uint64_t)c.dim || dn.dims[0] != (uint64_t)c.inter)
        throw std::runtime_error("unexpected expert tensors " + prefix + "{gate_up,down}_proj");
    const uint64_t sg = gu.nbytes / experts, sd = dn.nbytes / experts;
    xs.nseg = xs.matrices = 2;
    xs.seg[0] = {0, sg, 0, 0, 0};
    xs.seg[1] = {sg, sd, 0, 0, 1};
    for (int p = 0; p < 2; p++) xs.src[p].resize(experts);
    for (int e = 0; e < experts; e++) {
        xs.src[0][e] = {gu.shard, gu.offset + (uint64_t)e * sg, 0};
        xs.src[1][e] = {dn.shard, dn.offset + (uint64_t)e * sd, 0};
    }
    xs.mat_at[0] = 0, xs.mat_at[1] = sg;
    xs.slot = sg + sd;
    xs.piece_read = kPiece;
    if (m->f12) qw_f12_group(m, prefix, experts, xs);
    return xs.slot;
}
