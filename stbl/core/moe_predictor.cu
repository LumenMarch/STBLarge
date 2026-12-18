// split_engine.py: stbl/model.cu lines 4144-4173, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// generic: experimental
// STBL_PREDICTOR (core/experimental.cu)
void load_predictor(stbl_model *m, const std::string &path) {
    const Cfg &c = m->c;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open STBL_PREDICTOR " + path);
    char magic[4];
    int h[6];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "STBP", 4) || fread(h, 4, 6, f) != 6 || h[0] != 1 ||
        h[1] != c.layers || h[2] < 1 || h[2] > 2 || h[3] < 1 || h[4] != c.dim || h[5] != c.experts) {
        fclose(f);
        throw std::runtime_error("bad STBL_PREDICTOR " + path);
    }
    Predictor &p = m->pr[h[2]];
    p.ahead = h[2], p.rank = h[3];
    p.alpha.assign(c.layers, 0.f);
    std::vector<float> U((size_t)c.layers * c.experts * p.rank, 0.f), V((size_t)c.layers * p.rank * c.dim, 0.f);
    bool ok = true;
    for (int t = p.ahead; t < c.layers && ok; t++) {
        float ab[2];
        ok = fread(ab, 4, 2, f) == 2 &&
             fread(V.data() + (size_t)t * p.rank * c.dim, 4, (size_t)p.rank * c.dim, f) == (size_t)p.rank * c.dim &&
             fread(U.data() + (size_t)t * c.experts * p.rank, 4, (size_t)c.experts * p.rank, f) == (size_t)c.experts * p.rank;
        p.alpha[t] = ab[0];
    }
    fclose(f);
    if (!ok) throw std::runtime_error("short STBL_PREDICTOR " + path);
    p.V = dalloc(V.size()), p.U = dalloc(U.size()), p.d = dalloc((size_t)kMaxPos * c.experts);
    CK(cudaMallocHost(&p.d_h, (size_t)kMaxPos * c.experts * sizeof(float)));
    CK(cudaMemcpy(p.V, V.data(), V.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.U, U.data(), U.size() * 4, cudaMemcpyHostToDevice));
}
