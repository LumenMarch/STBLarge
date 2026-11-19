// split_engine.py: stbl/model.cu lines 4194-4205, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// STBL_HEAD_MX6 at least `level`: the MXFP6 copy of the output head (made once; false when off or the shape is not covered).
bool head6_make(stbl_model *m, int level) {
    const Cfg &c = m->c;
    const char *e = getenv("STBL_HEAD_MX6");
    if ((e && e[0] ? atoi(e) : 2) < level || c.dim % 512) return false;
    if (!m->head6) {
        CK(cudaMalloc(&m->head6, stbl_mx6_bytes(c.vocab, c.dim)));
        stbl_quant_mx6(m->head6, m->head, c.vocab, c.dim, m->st);
    }
    return true;
}

// The draft output head (core/drafter.h DraftHead) for the loaded drafter: the picks' buffers; the output head's FP8 copy
// (STBL_DS_HEAD8, default on; =0: the BF16 head itself) or with STBL_HEAD_MX6=2 the MXFP6 copy instead; STBL_DS_SCREEN=1
// (default): the drafts' head scored by an MXFP4 copy of that copy, exact on the rows within STBL_DS_SCREEN_C (default: the
// drafter's calibration, 0.1) times their error bound of the top two; =2 also counts the drafts where the full copy picks
// otherwise.
void draft_head_init(stbl_model *m) {
    const Cfg &c = m->c;
    DraftHead &dh = m->dh;
    dh.ctxs = dalloc((size_t)kMaxPos * std::max(1, m->drafter->ctx_dim())), dh.pv = dalloc(256), dh.pv2 = dalloc(256);
    dh.top2 = dalloc(2 * kMaxPos);
    CK(cudaMalloc(&dh.ids, kMaxPos * sizeof(int)));
    CK(cudaMalloc(&dh.pi, 256 * sizeof(int)));
    dh.screen_c = m->drafter->cal.screen_c;
    if (const char *h8 = getenv("STBL_DS_HEAD8"); !h8 || !h8[0] || atoi(h8)) {  // the draft's output head in FP8 (=0: BF16)
        if (head6_make(m, 2)) {  // STBL_HEAD_MX6=2: MXFP6 instead
            dh.head6 = m->head6;
        } else {
            CK(cudaMalloc(&dh.head8, (size_t)c.vocab * c.dim));
            CK(cudaMalloc(&dh.head8_s, (size_t)c.vocab / 32 * (c.dim / 32)));
            stbl_quant_fp8_tiles(dh.head8, dh.head8_s, m->head, c.vocab, c.dim, m->st);
        }
        CK(cudaStreamSynchronize(m->st));
        const char *dse = getenv("STBL_DS_SCREEN");
        if (const int ds = dse && dse[0] ? atoi(dse) : 1; ds) {
            if (const char *sc = getenv("STBL_DS_SCREEN_C"); sc && sc[0]) dh.screen_c = (float)atof(sc);
            CK(cudaMalloc(&dh.q4, (size_t)c.vocab * c.dim / 2));
            CK(cudaMalloc(&dh.q4_s, (size_t)c.vocab * (c.dim / 32)));
            dh.cb = dalloc(c.vocab), dh.xnorm = dalloc(kMaxPos);
            CK(cudaMalloc(&dh.scr, stbl_ds_screen_scratch(kScreenCap)));
            CK(cudaMalloc(&dh.cnt, kMaxPos * sizeof(int)));
            const void *hq = dh.head6 ? (const void *)dh.head6 : dh.head8, *hs = dh.head6 ? nullptr : dh.head8_s;
            stbl_quant_mx4(dh.q4, dh.q4_s, hq, hs, c.vocab, c.dim, m->st);
            stbl_ds_bound(dh.cb, hq, hs, dh.q4, dh.q4_s, c.vocab, c.dim, m->st);
            if (ds == 2) {
                dh.chk = dalloc((size_t)kMaxPos * c.vocab);
                CK(cudaMalloc(&dh.chk_id, 4 * sizeof(int)));
            }
            CK(cudaStreamSynchronize(m->st));
        }
    }
}
