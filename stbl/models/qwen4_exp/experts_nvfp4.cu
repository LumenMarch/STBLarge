// Qwen3.8-Flash-Next's routed experts of the 4-bit checkpoint (core/expert_store.h ExpertOp): the main model's NVFP4 W4A4 experts
// (kQwXopNvfp4; kQwXopNvfp4F with STBL_QW_X_FUSE) and the draft head's W4A16 ones (kQwXopW4a16), their segment table and
// companion scalars (qw_layout_nvfp4).
// Reference: the vLLM build's b12x MoE (kq_nvfp4.h): the experts' input goes in as it is (each kernel quantizes its columns by the
// expert's a_gs), FC1 gate then up in one matrix of 1280 rows (fp32, alpha applied), the SwiGLU into BF16, FC2 by its 5 slices,
// the routing weights on the outputs (WeightAt::kOnOutput) in the recipe's sum (kq_dense.h stbl_qw_moe_sum, QwRound::moe_sum).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace.

void qw_nvfp4_in(float *dst, const float *x, int count, cudaStream_t st) {
    if (dst != x) CK(cudaMemcpyAsync(dst, x, (size_t)count * sizeof(float), cudaMemcpyDeviceToDevice, st));
}
// STBL_QW_XQ_DIRECT (QwRecipe::expert_input_ready true): the core's input rows m->moe_xq + j xw (never written then) read as the
// same rows of m->xn, the FFN input the MoE-side mix wrote in the layer's second graph segment. Nothing writes xn again before
// the layer's experts have run on m->st: the next writer is the next layer's front; the core's guesses, the look-ahead lens and
// the stall-time waves have buffers of their own (sp_xn, lens_xn, wave_xq), the draft head copies its input into moe_xq itself.
const float *qw_xin(const stbl_model *m, const float *p) {
    const float *q = m->moe_xq;
    return qw_of(m)->xsw.xq_direct && p >= q && p < q + (size_t)kMaxPos * m->c.xw ? m->xn + (p - q) : p;
}

// STBL_QW_X_FUSE: FC2's input row of pair q in the core's loops (the SwiGLU's row moe_mid + q inter, or the stall-time waves'
// wave_mid + q inter) as that pair's FC1 output row (moe_g / wave_g + q 2 inter), the kernel taking the SwiGLU (kQwXSwiglu);
// null for any other row (the layer-wise prefill's p.mid: its own act2 ran).
const float *qw_gu_row(const stbl_model *m, const float *mid) {
    const size_t I = m->c.inter, P = (size_t)kMaxPos * m->c.topk;
    for (auto [mb, gb] : {std::pair<const float *, const float *>{m->moe_mid, m->moe_g}, {m->wave_mid, m->wave_g}})
        if (mb && mid >= mb && mid < mb + P * I && (mid - mb) % I == 0) return gb + (size_t)(mid - mb) / I * 2 * I;
    return nullptr;
}

// The main model's expert matrices (ExpertOp::gemv's shape): with any of the official rules 3, 4, 6 in (QwState::x_old not 7) the
// official kernels (kernels_xpipe.cu, the units of the one-launch layer: the same bits at any position count, path and switch), else
// the b12x kernels.
void qw_x_gemv(const stbl_model *m, const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int fl) {
    const QwState &s = *qw_of(m);
    if (s.x_old == 7) return stbl_qw_nvfp4_gemv_x(w, nc, x, y, n, rows, k, fl, m->st);
    if (!stbl_qw_xpipe_mats(w, nc, x, y, n, rows, k, fl, std::max(1, s.x_pipe), s.x_old, m->st))
        throw std::runtime_error("qwen4_exp: the official experts' kernel declined a call (the official rules have no other form)");
}

// STBL_QW_X_SCHED: launch the held matrices, every FC1 then every FC2, kMxBatch a launch (fl: kQwXPre or not). STBL_QW_X_PIPE: the
// layer in one launch in the official arithmetic (kernels_xpipe.cu) when it takes it; off (0), nothing else runs here.
static_assert(sizeof(QwXRec) == sizeof(QwXMat) && offsetof(QwXRec, nc) == offsetof(QwXMat, nc) && offsetof(QwXRec, x) == offsetof(QwXMat, x) &&
                  offsetof(QwXRec, y) == offsetof(QwXMat, y),
              "QwXRec is passed as QwXMat");
void qw_x_flush(const stbl_model *m, QwXRun &r, int fl) {
    if (const int pm = qw_of(m)->x_pipe; pm && stbl_qw_xpipe_flush((const QwXMat *)r.fc1.data(), (int)r.fc1.size(), (const QwXMat *)r.fc2.data(),
                                                                   (int)r.fc2.size(), pm, fl, qw_of(m)->x_old, m->st)) {
        r = QwXRun();
        return;
    }
    for (const bool fc2 : {false, true}) {
        const std::vector<QwXRec> &v = fc2 ? r.fc2 : r.fc1;
        for (size_t j0 = 0; j0 < v.size(); j0 += kMxBatch) {
            const int nm = (int)std::min<size_t>(kMxBatch, v.size() - j0);
            const void *w[kMxBatch];
            int nc[kMxBatch];
            const float *x[kMxBatch * 8] = {};
            float *y[kMxBatch * 8] = {};
            for (int j = 0; j < nm; j++) {
                const QwXRec &e = v[j0 + j];
                w[j] = e.w, nc[j] = e.nc;
                for (int c = 0; c < e.nc; c++) x[j * 8 + c] = e.x[c], y[j * 8 + c] = e.y[c];
            }
            qw_x_gemv(m, w, nc, x, y, nm, fc2 ? 2560 : 1280, fc2 ? 640 : 2560, fl | (fc2 ? kQwXSwiglu : 0));
        }
    }
    r = QwXRun();
}

// STBL_QW_X_SCHED: the core's moe() launches a layer's experts kMxBatch / 2 at a time (FC1, the SwiGLU, FC2; then the next ones,
// each batch's pairs from row 0 of moe_g) and sums them after the last batch, every pair (m->batch_n * topk) computed by then.
// On the model's stream the matrices of the forward's layer are held instead (x: the rows the kernels read) and launched once the
// last pair's FC2 is held: every FC1, then every FC2 (qw_x_flush). Each FC1 batch's rows of moe_g move to rows of their own and its
// FC2 reads them there; every column is the kernel's same column, the sum's inputs (moe_eo) the same rows. False: not held.
bool qw_x_hold(const stbl_model *m, QwState &s, const void *const *w, const int *nc, const float *const *x, float *const *y, int n,
               bool fc2, int fl) {
    const size_t GI = 2 * (size_t)m->c.inter, P = (size_t)kMaxPos * m->c.topk;
    float *g = m->moe_g;
    if (!s.xsw.sched || m->st != s.hook_st || m->batch_n < 1 || n < 1) return false;
    for (int j = 0; j < n; j++)  // a matrix without columns (a core path that left pairs out): never launched ahead of its FC1
        if (nc[j] < 1 || !y[j * 8]) throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED: an expert matrix without columns");
    if (fc2 ? !(y[0] >= m->moe_eo && y[0] < m->moe_eo + P * m->c.xw) : !(y[0] >= g && y[0] < g + P * GI)) return false;
    QwXRun &r = s.xrun;
    const size_t sh = (fc2 ? r.cur : r.gbase) * GI;  // the batch's rows of moe_g moved by sh floats
    size_t span = 0;
    for (int j = 0; j < n; j++) {
        QwXRec e{w[j], nc[j], {}, {}};
        for (int c = 0; c < nc[j]; c++) {
            e.x[c] = fc2 ? x[j * 8 + c] + sh : x[j * 8 + c];
            e.y[c] = fc2 ? y[j * 8 + c] : y[j * 8 + c] + sh;
            const float *row = fc2 ? e.x[c] : e.y[c];
            if (row < g || row >= g + P * GI || (row - g) % GI) throw std::runtime_error("qwen4_exp: STBL_QW_X_SCHED: a pair row outside moe_g");
            span = std::max(span, (size_t)(row - g) / GI + 1);
        }
        (fc2 ? r.fc2 : r.fc1).push_back(e);
        if (fc2) r.pairs += nc[j];
    }
    if (!fc2) {
        r.cur = r.gbase, r.gbase = span;
    } else if (r.pairs == m->batch_n * m->c.topk) {
        qw_x_flush(m, r, fl & kQwXPre);
    }
    return true;
}

void qw_nvfp4_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                   int rows, int k) {
    QwState &s = *qw_of(m);
    const QwXSw &o = s.xsw;
    int fl = o.preread ? kQwXPre : 0;
    const bool fc2 = rows == 2560;
    if (!(fc2 ? o.fuse : o.xq_direct || o.sched)) return qw_x_gemv(m, w.data(), nc, x, y, n, rows, k, fl);
    std::vector<const float *> xi(x, x + (size_t)n * 8);
    if (!fc2) {
        for (const float *&p : xi) p = p ? qw_xin(m, p) : p;
    } else if (n > 0 && qw_gu_row(m, x[0])) {  // the core's pairs: every column's FC1 row, the SwiGLU in the kernel
        for (int j = 0; j < n; j++)
            for (int c = 0; c < nc[j]; c++)
                if (!(xi[j * 8 + c] = qw_gu_row(m, x[j * 8 + c])))
                    throw std::runtime_error("qwen4_exp: STBL_QW_X_FUSE: an FC2 input row that is no pair's SwiGLU row");
        fl |= kQwXSwiglu;
    }
    if ((!fc2 || (fl & kQwXSwiglu)) && qw_x_hold(m, s, w.data(), nc, xi.data(), y, n, fc2, fl)) return;
    qw_x_gemv(m, w.data(), nc, xi.data(), y, n, rows, k, fl);
}
void qw_w4a16_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y, int n,
                   int rows, int k) {
    if (qw_of(m)->w4a16_pipe && stbl_qw_w4a16_pipe(w.data(), nc, x, y, n, rows, k, 0, m->st)) return;  // STBL_QW_W4A16_PIPE: the same outputs
    stbl_qw_w4a16_gemv_x(w.data(), nc, x, y, n, rows, k, qw_of(m)->xsw.preread ? kQwXPre : 0, m->st);
}
void qw_nvfp4_mid(float *mid, int count, cudaStream_t st) {}  // FC2 quantizes its input in the kernel (by a2_gs)
// kOnOutput: no weights here; no clamp (the checkpoint's experts have no swiglu_limit)
void qw_nvfp4_act2(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_qw_nvfp4_act2(mid, gu, cnt, inter, st);
}
// the official FC1 tail (QwState::x_old without kQwXOldTail; recipe.cu expert_op): Transformers' rounding points
void qw_nvfp4_act2o(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {
    stbl_qw_xpipe_act2(mid, gu, cnt, inter, st);
}
// STBL_QW_X_FUSE: FC2 takes the SwiGLU of the FC1 rows itself (qw_nvfp4_gemv), nothing reads mid
void qw_nvfp4_act2_none(float *mid, const float *gu, const float *w, int cnt, float limit, int inter, bool q, cudaStream_t st) {}
// STBL_QW_VLLM_XSUM=1 (the old rule): the experts sum as the vLLM build does (kQwRoundVllm.moe_sum): y_e (FC2's slices added in slice order)
// times the pair's weight, added in rank order in BF16, then the shared expert's output.
void qw_nvfp4_sum(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    stbl_qw_moe_sum(out, eo, nullptr, shared, w, ids, n, K, dim, kQwRoundVllm.moe_sum, st);
}
// the layer-wise prefill's form: PfState is complete only at STBL_PART_PREFILL (experts_nvfp4_pf.cu)
void qw_nvfp4_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
void qw_w4a16_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);
void qw_nvfp4_pf_sum(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    stbl_qw_moe_sum(out, nullptr, (const uint16_t *)eo, shared, w, ids, n, K, dim, kQwRoundVllm.moe_sum, st);
}

// QwRound::moe_sum kQwSumGrouped (the official rule; load.cu qw_off_rules): Transformers' grouped_mm sum, the BF16 experts' own
void qw_bf16_sumx(float *out, const float *eo, const uint16_t *eo16, const float *shared, const float *w, int n, int K, int dim, cudaStream_t st);
void qw_nvfp4_sumg(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    qw_bf16_sumx(out, eo, nullptr, shared, w, n, K, dim, st);
}
void qw_nvfp4_pf_sumg(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim, cudaStream_t st) {
    qw_bf16_sumx(out, nullptr, (const uint16_t *)eo, shared, w, n, K, dim, st);
}

const ExpertOp kQwXopNvfp4 = {2,          WeightAt::kOnOutput, false, false, qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                              qw_nvfp4_act2, qw_nvfp4_sum,      qw_nvfp4_batch, qw_nvfp4_pf_sum, SumOrder::kRecipe};
const ExpertOp kQwXopNvfp4F = {2,           WeightAt::kOnOutput, false, false,  qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                               qw_nvfp4_act2_none, qw_nvfp4_sum, qw_nvfp4_batch, qw_nvfp4_pf_sum, SumOrder::kRecipe};
const ExpertOp kQwXopNvfp4G = {2,           WeightAt::kOnOutput, false, false, qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                               qw_nvfp4_act2, qw_nvfp4_sumg,     qw_nvfp4_batch, qw_nvfp4_pf_sumg, SumOrder::kRecipe};
const ExpertOp kQwXopNvfp4FG = {2,           WeightAt::kOnOutput, false, false,  qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                                qw_nvfp4_act2_none, qw_nvfp4_sumg, qw_nvfp4_batch, qw_nvfp4_pf_sumg, SumOrder::kRecipe};
const ExpertOp kQwXopNvfp4O = {2,          WeightAt::kOnOutput, false, false, qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                               qw_nvfp4_act2o, qw_nvfp4_sum,      qw_nvfp4_batch, qw_nvfp4_pf_sum, SumOrder::kRecipe};
const ExpertOp kQwXopNvfp4GO = {2,          WeightAt::kOnOutput, false, false, qw_nvfp4_in, qw_nvfp4_gemv, nullptr, qw_nvfp4_mid,
                                qw_nvfp4_act2o, qw_nvfp4_sumg,     qw_nvfp4_batch, qw_nvfp4_pf_sumg, SumOrder::kRecipe};
const ExpertOp kQwXopW4a16 = {2,          WeightAt::kOnOutput, false, false, qw_nvfp4_in, qw_w4a16_gemv, nullptr, qw_nvfp4_mid,
                              qw_nvfp4_act2, qw_nvfp4_sum,      qw_w4a16_batch, qw_nvfp4_pf_sum, SumOrder::kRecipe};

// The segment table (kq_nvfp4.h kQwSlot*): six segments without scales read along (sdiv 0), the checkpoint's bytes as they are:
// gate and up codes (U8 [640][1280] each, together FC1's [1280][1280]), their E4M3 block scales ([640][160] each), down's codes
// (U8 [2560][320]) and block scales ([2560][40]); matrix 0 FC1, matrix 1 FC2 (mat_at {0, kQwSlotFc2}). The companion scalars
// {a1_gs, alpha1, a2_gs, alpha2} ride on segment 0 (ExpSeg::cs_*) from a pinned host table, computed here in IEEE single
// precision in the vLLM build's order: in_g = max(gate's, up's input_scale) (vLLM b12x_moe.py _per_expert_scale: amax over the
// two), a1_gs = 1 / in_g, a2_gs = 1 / down's input_scale (fused_moe/b12x.py: 1.0 / input_scale), alpha = weight_scale_2 / a_gs
// (b12x fused_moe/_impl.py: torch.div(w_scale, a_gscale)), with FC1's weight_scale_2 the gate's (modelopt.py:
// w13_weight_scale_2[:, 0]). Derived from the checkpoint's scalars; no weight changes. The draft head's W4A16 experts (w4a16)
// have no input_scale: their table holds {0, gate's weight_scale_2, 0, down's weight_scale_2} (alpha's places).
uint64_t qw_layout_nvfp4(stbl_model *m, const std::string &prefix, int experts, bool w4a16, ExpertLayout &xs) {
    const StDir &f = m->f;
    struct Seg {
        const char *mat, *ten;
        uint64_t at, inner, outer;
        uint32_t type;
        int8_t mi;
    };
    constexpr uint32_t kU8 = ~0u;  // safetensors U8 is not one of the engine's dtypes (StTensor::type ~0u): checked by shape
    static const Seg segs[6] = {
        {"gate_proj", "weight", kQwSlotGate, 1280, 640, kU8, 0},          {"up_proj", "weight", kQwSlotUp, 1280, 640, kU8, 0},
        {"gate_proj", "weight_scale", kQwSlotGateS, 160, 640, DT_F8_E4M3, 0}, {"up_proj", "weight_scale", kQwSlotUpS, 160, 640, DT_F8_E4M3, 0},
        {"down_proj", "weight", kQwSlotFc2, 320, 2560, kU8, 1},           {"down_proj", "weight_scale", kQwSlotDownS, 40, 2560, DT_F8_E4M3, 1},
    };
    xs.nseg = 6, xs.matrices = 2;
    xs.mat_at[0] = kQwSlotGate, xs.mat_at[1] = kQwSlotFc2;
    for (int p = 0; p < 6; p++) {
        const Seg &s = segs[p];
        xs.seg[p] = {s.at, s.inner * s.outer, 0, 0, s.mi, p == 0 ? (uint64_t)kQwSlotScalars : 0, p == 0 ? (uint32_t)(kQwXScalars * sizeof(float)) : 0u};
        xs.src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = prefix + std::to_string(e) + "." + s.mat + "." + s.ten;
            const StTensor &t = need(f, n);
            if (t.type != s.type || t.dims.size() != 2 || t.dims[0] != s.inner || t.dims[1] != s.outer || t.nbytes != s.inner * s.outer)
                throw std::runtime_error("unexpected expert tensor " + n);
            xs.src[p][e] = {t.shard, t.offset, 0};
        }
    }
    auto scalar = [&](const std::string &n) {
        const std::vector<float> v = host_f32(f, n);
        if (v.size() != 1) throw std::runtime_error(n + ": not one value");
        return v[0];
    };
    // then the official scalars (kernels_xpipe.cu, floats 4 .. 9): per projection input_scale and alpha = input_scale *
    // weight_scale_2 (IEEE single precision), gate, up, down; 0 for the draft head
    float *tab;
    CK(cudaMallocHost(&tab, (size_t)experts * kQwXScalars * sizeof(float)));
    for (int e = 0; e < experts; e++) {
        const std::string b = prefix + std::to_string(e) + ".";
        const float ws2_g = scalar(b + "gate_proj.weight_scale_2"), ws2_d = scalar(b + "down_proj.weight_scale_2");
        float *c = tab + (size_t)e * kQwXScalars;
        for (int i = 4; i < kQwXScalars; i++) c[i] = 0.f;
        if (w4a16) {
            c[0] = 0.f, c[1] = ws2_g, c[2] = 0.f, c[3] = ws2_d;
        } else {
            const float is_g = scalar(b + "gate_proj.input_scale"), is_u = scalar(b + "up_proj.input_scale"), is_d = scalar(b + "down_proj.input_scale");
            const float in_g = std::max(is_g, is_u);
            c[0] = 1.0f / in_g;
            c[1] = ws2_g / c[0];
            c[2] = 1.0f / is_d;
            c[3] = ws2_d / c[2];
            c[4] = is_g, c[5] = is_g * ws2_g;
            c[6] = is_u, c[7] = is_u * scalar(b + "up_proj.weight_scale_2");
            c[8] = is_d, c[9] = is_d * ws2_d;
        }
    }
    xs.cs_host[0] = (const uint8_t *)tab;
    xs.slot = kQwSlotBytes;
    xs.piece_read = 819200;  // the largest segment (every segment is one piece)
    return xs.slot;
}
