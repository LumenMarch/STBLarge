// split_engine.py: stbl/model.cu lines 4557-4576, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// generic: mixed
// STBL_HEAD_SCREEN: the FP8 copy of the output head (the draft's if loaded), or with STBL_HEAD_MX6 an MXFP6 copy, and
// each row's bound.
void head_screen_init(stbl_model *m) {
    const Cfg &c = m->c;
    m->hs_c = dalloc(c.vocab);
    if (head6_make(m, 1)) {
        stbl_head_bound_mx6(m->hs_c, m->head, m->head6, c.vocab, c.dim, m->st);
    } else if (m->ds->ds_head8) {
        m->head8 = m->ds->ds_head8, m->head8_s = m->ds->ds_head8_s;
    } else {
        CK(cudaMalloc(&m->head8, (size_t)c.vocab * c.dim));
        CK(cudaMalloc(&m->head8_s, (size_t)c.vocab / 32 * (c.dim / 32)));
        stbl_quant_fp8_tiles(m->head8, m->head8_s, m->head, c.vocab, c.dim, m->st);
    }
    if (!m->head6) stbl_head_bound(m->hs_c, m->head, m->head8, m->head8_s, c.vocab, c.dim, m->st);
    CK(cudaMalloc(&m->hs_scr, stbl_head_screen_scratch(kMaxPos, kScreenCap)));
    CK(cudaMalloc(&m->hs_dev, kMaxPos * 4 * sizeof(int)));
    CK(cudaStreamSynchronize(m->st));
}
