// split_engine.py: stbl/model.cu lines 4174-4193, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// The routed experts' SwiGLU (gate clamped above, up both ways at swiglu_limit) times their routing weights, quantized to
// FP8 per 32 for the down projection in the same launch when q.
void ds_expert_act(float *mid, const float *g, const float *u, const float *w, int cnt, float limit, int inter, bool q,
                   cudaStream_t st) {
    if (q) stbl_swiglu_q_batch(nullptr, mid, g, u, w, cnt, limit, inter, st);
    else stbl_swiglu_batch(mid, g, u, w, cnt, limit, inter, st);
}

// O(1) lookup of resident compressed UE8M0 scale pointer for an expert slot pointer `w_ptr` (cache slot or ds_exp).
static inline const uint8_t *ds_cscale_for_slot(const stbl_model *m, const void *w_ptr, int mat) {
    const uint8_t *p = (const uint8_t *)w_ptr;
    if (m->slot_key && m->ec.mem && m->ec.slot_bytes &&
        p >= m->ec.mem && p < m->ec.mem + (uint64_t)m->ec.slots * m->ec.slot_bytes) {
        const size_t slot = (size_t)((p - m->ec.mem) / m->ec.slot_bytes);
        const uint64_t key = m->slot_key[slot].load(std::memory_order_acquire);
        return ds_of(m)->cscale.mat_ptr((int)(key >> 32), (int)(uint32_t)key, mat);
    }
    const DsState *ds = ds_of(m);
    const uint64_t slot_sz = m->L[0].xs.slot;
    if (ds->ds_exp && slot_sz && ds->dc.blocks > 0 && ds->dc.experts > 0) {
        const uint64_t total = (uint64_t)ds->dc.blocks * ds->dc.experts * slot_sz;
        if (p >= ds->ds_exp && p < ds->ds_exp + total) {
            const size_t idx = (size_t)((p - ds->ds_exp) / slot_sz);
            const int blk = (int)(idx / ds->dc.experts), ex = (int)(idx % ds->dc.experts);
            return ds->cscale.mat_ptr(m->c.layers + blk, ex, mat);
        }
    }
    return nullptr;
}

// The routed experts' products of a launch: n matrices w[j] of rows x k (each its region of a cache slot), as
// stbl_gemv_mxfp4_cols takes them, in the cache's layout. STBL_NURSERY: a nursery expert's scales are elsewhere, and matrices
// whose codes are not 16-byte aligned (the slower loads) get their own launch.
void ds_expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x,
                    float *const *y, int n, int rows, int k) {
    if (ds_of(m)->cscale.active) {
        const ExpertLayout &xs = m->L[0].xs;
        const uint64_t slot_sz = xs.slot;
        std::vector<const void *> cs(n);
        for (int j = 0; j < n; j++) {
            const uint8_t *p = (const uint8_t *)w[j];
            uint64_t in_slot = 0;
            if (m->ec.mem && p >= m->ec.mem && p < m->ec.mem + (uint64_t)m->ec.slots * m->ec.slot_bytes)
                in_slot = (uint64_t)(p - m->ec.mem) % m->ec.slot_bytes;
            else if (ds_of(m)->ds_exp && slot_sz)
                in_slot = (uint64_t)(p - ds_of(m)->ds_exp) % slot_sz;
            const int mat = (in_slot == xs.mat_at[0]) ? 0 : (in_slot == xs.mat_at[1]) ? 1 : 2;
            cs[j] = ds_cscale_for_slot(m, w[j], mat);
        }
        return stbl_gemv_mxfp4_cols_cscale(w.data(), cs.data(), nc, x, y, n, rows, k, m->st);
    }
    std::vector<const void *> s(n);
    int odd = 0;
    for (int j = 0; j < n; j++) {
        s[j] = (const uint8_t *)w[j] + (size_t)rows * k / 2;
        if (!m->nur_n) continue;
        if (const uint8_t *ns = nur_scales(m, w[j])) s[j] = ns;
        odd += ((uintptr_t)w[j] & 15) != 0;
    }
    if (odd == 0 || odd == n) return stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc, x, y, n, rows, k, m->st);
    for (int a = 0; a < 2; a++) {  // the aligned ones, then the others
        std::vector<const void *> w2, s2;
        std::vector<int> nc2;
        std::vector<const float *> x2;
        std::vector<float *> y2;
        for (int j = 0; j < n; j++) {
            if ((((uintptr_t)w[j] & 15) != 0) != (a == 1)) continue;
            w2.push_back(w[j]), s2.push_back(s[j]), nc2.push_back(nc[j]);
            x2.insert(x2.end(), x + (size_t)j * 8, x + (size_t)j * 8 + 8);
            y2.insert(y2.end(), y + (size_t)j * 8, y + (size_t)j * 8 + 8);
        }
        stbl_gemv_mxfp4_cols_split(w2.data(), s2.data(), nc2.data(), x2.data(), y2.data(), (int)w2.size(), rows, k, m->st);
    }
}

// The kernels' C entry points behind C++ functions (the table holds C++ function pointers).
void ds_expert_in(float *dst, const float *x, int count, cudaStream_t st) { stbl_act_quant_fp8_to(dst, x, count, st); }
void ds_expert_mid(float *mid, int count, cudaStream_t st) { stbl_act_quant_fp8(mid, count, st); }
void ds_expert_sum(float *out, const float *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                   cudaStream_t st) {
    stbl_moe_sum(out, eo, shared, n, K, dim, st);
}

void ds_expert_pf_sum(float *out, const void *eo, const float *shared, const float *w, const int *ids, int n, int K, int dim,
                      cudaStream_t st) {
    stbl_pf_moe_sum(out, eo, shared, n, K, dim, st);
}
void ds_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st);  // prefill_dense.cu

// MXFP4 experts (the multi-column MXFP4 kernels), FP8 inputs, weights in the SwiGLU, fp32 sum in rank order; in the prefill
// the tree GEMM's MXFP4 form.
const ExpertOp kDsExpertOp = {3, WeightAt::kInAct, true, false, ds_expert_in, ds_expert_gemv, ds_expert_act, ds_expert_mid, nullptr,
                              ds_expert_sum, ds_expert_batch, ds_expert_pf_sum};

// The routed experts' segment table (core/expert_store.h) from the checkpoint under `pre` (layers.L. / mtp.S.): gate w1,
// up w3, down w2, each FP4 codes (I8 [rows][cols / 2], value 2i in the low nibble) and E8M0 scales ([rows][cols / 32]) in
// one shard: three segments with scales (16 code bytes per scale byte). A cache slot holds each matrix as its codes, then
// its scales; returns the slot bytes.
uint64_t expert_srcs(stbl_model *m, const StDir &f, Layer &l, const std::string &pre, int experts, int group_idx) {
    const char *w[3] = {"w1", "w3", "w2"};
    const bool sc_comp = ds_of(m)->scale_comp;
    ExpertLayout &xs = l.xs;
    xs.nseg = xs.matrices = 3;
    std::vector<Mxfp4CScaleStore::Src> gsrcs;
    if (sc_comp) gsrcs.resize((size_t)experts * 3);
    uint64_t at = 0;
    for (int p = 0; p < 3; p++) {
        ExpSeg &g = xs.seg[p];
        xs.src[p].resize(experts);
        for (int e = 0; e < experts; e++) {
            const std::string n = pre + "ffn.experts." + std::to_string(e) + "." + w[p];
            const StTensor *t = f.tensor(n + ".weight"), *s = f.tensor(n + ".scale");
            if (!t || !s || t->type != DT_I8 || s->type != DT_F8_E8M0 || t->nbytes != s->nbytes * 16 ||
                t->shard != s->shard || (e && t->nbytes != g.bytes) || s->dims.size() != 2)
                throw std::runtime_error("unexpected expert tensor " + n);
            xs.src[p][e] = {t->shard, t->offset, sc_comp ? 0ULL : s->offset};
            if (sc_comp) {
                const int s_nblk = (int)s->dims[0], s_rows = (int)s->dims[1];  // StTensor::dims is innermost first
                gsrcs[(size_t)e * 3 + p] = {s->shard, s->offset, s_rows, s_nblk};
            }
            g.bytes = t->nbytes;
        }
        if (sc_comp) {
            g.at = at, g.scale_at = 0, g.sdiv = 0, g.mat = (int8_t)p;
            xs.mat_at[p] = at;
            at += g.bytes;
        } else {
            g.at = at, g.scale_at = at + g.bytes, g.sdiv = 16, g.mat = (int8_t)p;
            xs.mat_at[p] = at;
            at += g.bytes + g.bytes / 16;
        }
    }
    if (sc_comp) ds_of(m)->cscale.add_group(group_idx, experts, gsrcs);
    xs.slot = at;
    xs.piece_read = sc_comp ? kPiece : (kPiece + kPiece / 16);
    return xs.slot;
}
