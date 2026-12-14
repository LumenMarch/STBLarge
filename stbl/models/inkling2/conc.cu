// Inkling 2's part of concurrency (core/conc.cu, core/conc_types.h ConcOps): a sequence slot's buffers (every layer's keys and values,
// a full-attention layer's by position, a sliding layer's ring, and its four convolutions' input rings) and the steps of a batched
// verify forward that depend on the sequence: the front half (front part 1: the projections, convolutions and attention at the
// sequence's positions over its own keys) and the back half (the post-MLP convolution on its own ring), each the call the
// single-sequence forward makes with that slot's state, its first position and its columns' rows. The rest is a function of each
// column alone and runs once over every column: the embedding and its norm, the block states (one row a column), the routers, the
// routed experts, the look-ahead lens, the final block residual and norm, the output head.
// The arrays that grow with a slot's context (the full-attention layers' keys and values) are one allocation (ik_conc_ctx_floats,
// ik_conc_seq_new): a slot's context made dynamic later changes that one place. The rest of a slot is fixed by the model.
// Not a compile unit: stbl/model.cu includes it last, inside the anonymous namespace (core/parts.h STBL_PART_CONC).

struct IkSeq {
    std::vector<IkLayerS> L;  // per layer: the state's buffers (IkLayer::s), the live ones while the slot is bound
};

// The part's scratch: the batched forward running (begin to end), for the back halves (IkState::conc_back).
struct IkConc {
    const ConcBatch *b = nullptr;
    void *const *seqs = nullptr;
};

const char *ik_conc_refuse(stbl_model *m) {
    if (m->drafter) return "inkling2: batched forwards keep no draft head's state per slot yet";
    return nullptr;
}

void *ik_conc_open(stbl_model *m) { return new IkConc(); }

// The floats a slot holds that grow with its context ctx: every full-attention layer's keys and values, ctx rows each.
size_t ik_conc_ctx_floats(const stbl_model *m, int ctx) {
    size_t f = 0;
    for (const IkLayer &y : ik_of(m)->layer)
        if (!y.s.kv_ring) f += 2 * (size_t)ctx * y.w.kvh * y.w.hd;
    return f;
}

// The floats of a slot that its context does not change: the sliding layers' key / value rings, every layer's convolution rings.
size_t ik_conc_fixed_floats(const stbl_model *m) {
    const size_t D = m->c.dim;
    size_t f = 0;
    for (const IkLayer &y : ik_of(m)->layer) {
        const size_t KV = (size_t)y.w.kvh * y.w.hd;
        if (y.s.kv_ring) f += 2 * (size_t)y.s.kv_ring * KV;
        f += (size_t)y.s.conv_rows * (2 * KV + 2 * D);
    }
    return f;
}

size_t ik_conc_bytes(const stbl_model *m, int ctx) { return (ik_conc_ctx_floats(m, ctx) + ik_conc_fixed_floats(m)) * 4; }

void *ik_conc_seq_own(stbl_model *m) {
    IkSeq *q = new IkSeq();
    q->L.resize(m->c.layers);
    return q;  // its fields come from the first save
}

// A new slot of ctx positions, zeroed (dalloc): the context's arrays in one allocation, the fixed ones in another, laid out as load.cu
// lays out the load's (rows of kvh hd floats; position p at row p, or p % kv_ring in a sliding layer).
void *ik_conc_seq_new(stbl_model *m, int ctx) {
    const IkState &s = *ik_of(m);
    const size_t D = m->c.dim;
    IkSeq *q = new IkSeq();
    q->L.resize(m->c.layers);
    float *grow = dalloc(ik_conc_ctx_floats(m, ctx)), *fixed = dalloc(ik_conc_fixed_floats(m));
    for (int il = 0; il < m->c.layers; il++) {
        const IkLayer &y = s.layer[il];
        IkLayerS &L = q->L[il];
        const size_t KV = (size_t)y.w.kvh * y.w.hd;
        L.kv_ring = y.s.kv_ring, L.conv_rows = y.s.conv_rows;
        float *&kv = L.kv_ring ? fixed : grow;
        const size_t rows = L.kv_ring ? (size_t)L.kv_ring : (size_t)ctx;
        L.kc = kv, kv += rows * KV;
        L.vc = kv, kv += rows * KV;
        const size_t cw[4] = {KV, KV, D, D};
        for (int i = 0; i < 4; i++) L.conv[i] = fixed, fixed += (size_t)L.conv_rows * cw[i];
    }
    return q;
}

void ik_conc_save(stbl_model *m, void *seq) {
    IkSeq &q = *(IkSeq *)seq;
    const IkState &s = *ik_of(m);
    for (int il = 0; il < m->c.layers; il++) q.L[il] = s.layer[il].s;
}

void ik_conc_load(stbl_model *m, void *seq) {
    const IkSeq &q = *(const IkSeq *)seq;
    IkState &s = *ik_of(m);
    for (int il = 0; il < m->c.layers; il++) s.layer[il].s = q.L[il];
}

// The back half of layer il per sequence (IkRecipe::back while a batched forward runs): stbl_ik_back on the slot's rings from its first
// position, its columns' rows of sub, res and h.
void ik_conc_back(stbl_model *m, int il) {
    IkState &s = *ik_of(m);
    const IkConc &cc = *(const IkConc *)s.conc_run;
    const ConcBatch &b = *cc.b;
    const IkLayer &y = s.layer[il];
    const size_t D = m->c.dim;
    for (int i = 0; i < b.R; i++) {
        const size_t c0 = (size_t)b.col[i] * D;
        stbl_ik_back(&y.w, &s.c.d, &((const IkSeq *)cc.seqs[i])->L[il], s.scr, m->sub + c0, m->res + c0, m->h + c0, b.n[i], b.pos[i], m->st);
    }
}

// The forward's start: the embeddings and their norm over every column (IkRecipe::begin, which also ends any batched forward left by
// one that threw), then the back halves turned to the sequences' own (ik_conc_back) until end.
void ik_conc_begin(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    m->recipe->begin(m, b.tokens, b.N);
    IkState &s = *ik_of(m);
    IkConc &cc = *(IkConc *)ctx;
    cc.b = &b, cc.seqs = seqs;
    s.conc_run = &cc, s.conc_back = ik_conc_back;
}

void ik_conc_layer_input(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {}

// Front part 1 (IkRecipe::front) per sequence: stbl_ik_front on the slot's keys, values and rings from its first position, its columns'
// rows of h, the block states, res and xn.
void ik_conc_mid(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b) {
    IkState &s = *ik_of(m);
    const IkLayer &y = s.layer[il];
    const size_t D = m->c.dim;
    const int nb = ik_blocks_before(s.c, il);
    for (int i = 0; i < b.R; i++) {
        const size_t c0 = (size_t)b.col[i] * D;
        stbl_ik_front(&y.w, &s.c.d, &((const IkSeq *)seqs[i])->L[il], s.scr, s.c.sk_cap, m->h + c0, s.blk + c0, nb, m->res + c0, m->xn + c0,
                      b.n[i], b.pos[i], m->st);
    }
}

void ik_conc_end(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b) {
    IkState &s = *ik_of(m);
    s.conc_back = nullptr, s.conc_run = nullptr;
}

void ik_conc_round(stbl_model *m, void *ctx, bool batched) {}

// stbl_close (core/conc.cu conc_free): the host objects seq_own / seq_new / open made; their device buffers are the model's in the
// ledger (core/close_ledger.h), freed after this.
void ik_conc_seq_free(void *seq) { delete (IkSeq *)seq; }
void ik_conc_close(void *ctx) { delete (IkConc *)ctx; }

const ConcOps kIkConcOps = {ik_conc_refuse, ik_conc_open, ik_conc_seq_own, ik_conc_seq_new, ik_conc_bytes, ik_conc_save, ik_conc_load,
                            ik_conc_begin, ik_conc_layer_input, ik_conc_mid, ik_conc_end, ik_conc_round, ik_conc_seq_free, ik_conc_close};
