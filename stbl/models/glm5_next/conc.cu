// GLM-5.3-Flash's part of concurrency (core/conc.cu, core/conc_types.h ConcOps): a sequence slot's buffers (every KDA layer's recurrent
// state and convolution input ring, every MLA layer's latent rows, index key and gate score rings and pooled keys, the KDA records; the
// draft head's caches, final hidden states and carry) and the steps of a batched verify forward that depend on the sequence: KDA's and
// MLA's middle (front part 1) per sequence, each the call the single-sequence forward makes (attn.cu glm_attn_mid) with that sequence's
// state, records and first position, the scratch buffers taken from its first column. The front halves' graph segments (parts 0 and 2)
// read no position (MLA is NoPE), so they run once over every column, as the embedding, the mHC mixes, the FFNs and the head do.
// KDA's projections are laid out [3][n][heads hd] (q, then k, then v of every column): a sequence's columns of the three are gathered
// into [3][its n][heads hd] before its convolution, its own forward's layout. The experts are read as a forward of that many positions of
// one sequence reads them (the union of the columns', each once); no stall-time guess in a batched forward (core/conc.cu), no leaf.
// Every buffer of a slot that grows with its context or holds its sequence is listed once, in glm_conc_arrays: what a slot allocates,
// what it costs, what save / load exchange.
// Not a compile unit: stbl/model.cu includes it last, inside the anonymous namespace (core/parts.h STBL_PART_CONC).

// A slot's per-layer buffers (GlmLayer's sequence fields) and the draft head's (GlmMtp's).
struct GlmSeqLayer {
    float *S = nullptr, *ring = nullptr, *gk = nullptr;
    uint16_t *kv = nullptr, *tk = nullptr, *tg = nullptr;
};

struct GlmSeq {
    std::unique_ptr<GlmSeqLayer[]> L;
    float *rec[2] = {};
    std::vector<int> tokens;
    // the draft head's (GlmMtp): its MLA layer's caches, the last forward's final hidden states and the carry, the pending positions
    GlmSeqLayer d;
    float *hfin = nullptr, *carry = nullptr;
    int pend_p0 = 0, pend_n = 0, carry_pos = -1;
    bool carry_done = false;
    std::vector<int> pend_tok;
};

// The part's scratch: KDA's projections of one sequence's columns, gathered ([3][kMaxPos][heads hd]).
struct GlmConc {
    float *qkv_g = nullptr;
};

GlmMtp *glm_conc_mtp(stbl_model *m) { return m->drafter ? static_cast<GlmMtp *>(m->drafter.get()) : nullptr; }

// Every array of a slot: visit(where it is kept in the slot, floats) for each, in one place (ctx positions; the load's own sizes,
// load.cu glm_mla_cache / GlmRecipe::load kWeights / kScratch, mtp.cu GlmRecipe::drafter).
template <typename F>
void glm_conc_arrays(const stbl_model *m, GlmSeq &q, int ctx, F visit) {
    const GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    const size_t HD = (size_t)h.kda_heads * h.kda_hd;
    auto mla = [&](GlmSeqLayer &y) {
        visit((float **)&y.kv, (size_t)ctx * h.kv_rank / 2);
        visit((float **)&y.tk, (size_t)h.iring * h.idx_dim / 2);
        visit((float **)&y.tg, (size_t)h.iring * h.idx_dim / 2);
        visit(&y.gk, ((size_t)ctx / h.kpool + 1) * h.idx_dim);
    };
    for (int il = 0; il < m->c.layers; il++) {
        GlmSeqLayer &y = q.L[il];
        if (s.layer[il].kda) {
            visit(&y.S, (size_t)h.kda_heads * h.kda_hd * h.kda_hd);
            visit(&y.ring, (size_t)h.ring * 3 * HD);
        } else {
            mla(y);
        }
    }
    for (int p = 0; p < 2; p++) visit(&q.rec[p], std::max(1, s.nkda) * s.rec_layer);
    if (m->drafter) {
        mla(q.d);
        visit(&q.hfin, (size_t)kMaxPos * m->c.dim);
        visit(&q.carry, (size_t)m->c.dim);
    }
}

const char *glm_conc_refuse(stbl_model *m) {
    // (the stall-time guess: none in a batched forward, core/conc.cu; the look-ahead lens reads every column's streams only)
    return nullptr;
}

void *glm_conc_open(stbl_model *m) {
    const GlmCfg &h = glm_of(m)->c;
    auto c = std::make_unique<GlmConc>();  // (an allocation that throws leaves no host object behind; the device's: the ledger's)
    c->qkv_g = dalloc((size_t)kMaxPos * 3 * h.kda_heads * h.kda_hd);
    return c.release();
}

size_t glm_conc_bytes(const stbl_model *m, int ctx) {
    GlmSeq q;
    q.L.reset(new GlmSeqLayer[m->c.layers]);
    size_t f = 0;
    glm_conc_arrays(m, q, ctx, [&](float **, size_t n) { f += n; });
    return f * 4;
}

void *glm_conc_seq_own(stbl_model *m) {
    GlmSeq *q = new GlmSeq();
    q->L.reset(new GlmSeqLayer[m->c.layers]);
    return q;  // its fields come from the first save
}

void *glm_conc_seq_new(stbl_model *m, int ctx) {
    auto q = std::make_unique<GlmSeq>();  // (as glm_conc_open)
    q->L.reset(new GlmSeqLayer[m->c.layers]);
    glm_conc_arrays(m, *q, ctx, [&](float **p, size_t n) { *p = dalloc(n); });  // zeroed: a sequence at its start
    return q.release();
}

// The live fields (GlmLayer, GlmState, GlmMtp) and a slot's, exchanged: save keeps the live values in the slot, load puts the slot's in
// place.
void glm_conc_swap(stbl_model *m, GlmSeq &q, bool to_slot) {
    GlmState &s = *glm_of(m);
    auto lay = [&](GlmLayer &W, GlmSeqLayer &y) {
        if (to_slot) y.S = W.S, y.ring = W.ring, y.kv = W.kv, y.tk = W.tk, y.tg = W.tg, y.gk = W.gk;
        else W.S = y.S, W.ring = y.ring, W.kv = y.kv, W.tk = y.tk, W.tg = y.tg, W.gk = y.gk;
    };
    for (int il = 0; il < m->c.layers; il++) lay(s.layer[il], q.L[il]);
    if (to_slot) q.rec[0] = s.rec[0], q.rec[1] = s.rec[1];
    else s.rec[0] = q.rec[0], s.rec[1] = q.rec[1];
    std::swap(s.tokens, q.tokens);
    if (GlmMtp *d = glm_conc_mtp(m)) {
        lay(d->at, q.d);
        if (to_slot) {
            q.hfin = d->hfin, q.carry = d->carry;
            q.pend_p0 = d->pend_p0, q.pend_n = d->pend_n, q.carry_pos = d->carry_pos, q.carry_done = d->carry_done;
        } else {
            d->hfin = q.hfin, d->carry = q.carry;
            d->pend_p0 = q.pend_p0, d->pend_n = q.pend_n, d->carry_pos = q.carry_pos, d->carry_done = q.carry_done;
            d->anchor = -1;  // a round's own (the first draft step's keys): the next round sets it again
        }
        std::swap(d->pend_tok, q.pend_tok);
    }
    if (!to_slot) s.lf_col = -1, s.lf_dep = 0;  // a round's leaf belongs to the sequence that hung it
}

void glm_conc_save(stbl_model *m, void *seq) { glm_conc_swap(m, *(GlmSeq *)seq, true); }
void glm_conc_load(stbl_model *m, void *seq) { glm_conc_swap(m, *(GlmSeq *)seq, false); }

// The forward's start (GlmRecipe::begin per sequence): no leaf; each slot's tokens (its draft head's inputs); the embeddings of every
// column (column-wise). Refused while the model's image set holds an image: it is one sequence's (vision_mm.cpp), not a slot's.
void glm_conc_begin(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    if (stbl_qv_mm_count(m) > 0) throw std::runtime_error("glm5_next: batched forwards do not take images (the image set is one sequence's)");
    const Cfg &c = m->c;
    GlmState &s = *glm_of(m);
    s.lf_col = -1, s.lf_dep = 0;
    s.mm = nullptr;
    for (int i = 0; i < b.R; i++) {
        const int *t = b.tokens + b.col[i];
        ((GlmSeq *)seqs[i])->tokens.assign(t, t + b.n[i]);
    }
    const size_t H = (size_t)c.hc * c.dim;
    embed_rows(m, b.tokens, b.N);
    for (int j = 0; j < b.N; j++) stbl_embed(m->h + j * H, m->embed, m->emb.fd[0] >= 0 ? j : b.tokens[j], c.dim, c.hc, m->st);
}

void glm_conc_layer_input(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {}

// Front part 1 (GlmRecipe::front, glm_attn_mid) per sequence: its layer state, records, pending count and first position; the scratch
// buffers from its first column (each [n][width] as load.cu allocates it, KDA's projections gathered into [3][n][heads hd]); the
// buffers put back after each sequence (part 2's graph segment reads them from column 0).
void glm_conc_mid(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {
    GlmState &s = *glm_of(m);
    const GlmCfg &h = s.c;
    GlmLayer &W = s.layer[il];
    const GlmConc &cc = *(const GlmConc *)ctx;
    const size_t HD = (size_t)h.kda_heads * h.kda_hd, H = h.heads, kr = h.kv_rank, D = h.idx_dim;
    struct {  // the scratch pointers at column 0, put back after each sequence
        float *qkv_raw, *qkv, *fb, *bb, *qn, *o, *kvl, *ik, *ig, *iq, *iw, *gscore, *qab, *scores, *olat;
        uint16_t *kvs;
    } base = {s.qkv_raw, s.qkv, s.fb, s.bb, s.qn, s.o, s.kvl, s.ik, s.ig, s.iq, s.iw, s.gscore, s.qab, s.scores, s.olat, s.kvs};
    auto put_back = [&] {
        s.qkv_raw = base.qkv_raw, s.qkv = base.qkv, s.fb = base.fb, s.bb = base.bb, s.qn = base.qn, s.o = base.o;
        s.kvl = base.kvl, s.kvs = base.kvs, s.ik = base.ik, s.ig = base.ig, s.iq = base.iq, s.iw = base.iw, s.gscore = base.gscore;
        s.qab = base.qab, s.scores = base.scores, s.olat = base.olat;
    };
    for (int i = 0; i < b.R; i++) {
        const GlmSeq &q = *(const GlmSeq *)seqs[i];
        const GlmSeqLayer &y = q.L[il];
        const size_t c = (size_t)b.col[i], n = (size_t)b.n[i];
        W.S = y.S, W.ring = y.ring, W.kv = y.kv, W.tk = y.tk, W.tg = y.tg, W.gk = y.gk;
        s.rec[0] = q.rec[0], s.rec[1] = q.rec[1];
        m->rec_par = b.rec_par[i], m->rec_pend = b.rec_pend[i];
        if (W.kda) {
            CK(cudaMemcpy2DAsync(cc.qkv_g, n * HD * 4, base.qkv_raw + c * HD, (size_t)b.N * HD * 4, n * HD * 4, 3, cudaMemcpyDeviceToDevice,
                                 m->st));
            s.qkv_raw = cc.qkv_g, s.qkv = base.qkv + c * 3 * HD, s.fb = base.fb + c * HD, s.bb = base.bb + c * h.kda_heads;
            s.qn = base.qn + c * HD, s.o = base.o + c * HD;
        } else {
            s.kvl = base.kvl + c * kr, s.kvs = base.kvs + c * kr, s.ik = base.ik + c * D, s.ig = base.ig + c * D;
            s.iq = base.iq + c * h.idx_heads * D, s.iw = base.iw + c * h.idx_heads, s.gscore = base.gscore + c * s.glds;
            s.qab = base.qab + c * H * kr, s.scores = base.scores + c * H * s.lds, s.olat = base.olat + c * H * kr;
        }
        try {
            glm_attn_mid(m, W, b.n[i], b.pos[i], false);
        } catch (...) {
            put_back();
            throw;
        }
        put_back();
    }
}

// (each slot's rows of xn reach its draft head's on_final_hidden through the core: core/conc.cu)
void glm_conc_end(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {}

void glm_conc_round(stbl_model *m, void *ctx, bool batched) {}

// stbl_close: the host objects (the device buffers are the ledger's).
void glm_conc_seq_free(void *seq) { delete (GlmSeq *)seq; }
void glm_conc_close(void *ctx) { delete (GlmConc *)ctx; }

const ConcOps kGlmConcOps = {glm_conc_refuse, glm_conc_open, glm_conc_seq_own, glm_conc_seq_new, glm_conc_bytes, glm_conc_save,
                             glm_conc_load, glm_conc_begin, glm_conc_layer_input, glm_conc_mid, glm_conc_end, glm_conc_round,
                             glm_conc_seq_free, glm_conc_close};
