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
