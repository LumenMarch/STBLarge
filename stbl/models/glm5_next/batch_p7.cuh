// Same batch traversal for both slot formats; the includer binds the GEMV statically.
void glm_expert_batch_p7(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
#ifdef STBL_KC11_BATCH
    if (!m->cc_fd.empty() && b.ne > 0) {
        static const bool traced = [] { fputs("kc10: layer-wise prefill entered glm_expert_batch_10\n",stderr); return true; }();
        (void)traced;
    }
#endif
    const Cfg &c = m->c;
    GlmPf &f = glm_of(m)->pf;
    const int D = c.dim, I = c.inter;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) glm_expert_gemv_p7(m, w, nc.data(), x.data(), y.data(), (int)w.size(), rows, k);
            w.clear(), nc.clear(), x.clear(), y.clear();
        };
        for (int g = 0; g < b.ne; g++)
            for (int a0 = 0; a0 < b.cnt[g]; a0 += 8) {
                const int cn = std::min(8, b.cnt[g] - a0);
                w.push_back(b.slot[g] + at), nc.push_back(cn);
                for (int cc = 0; cc < 8; cc++) {
                    const int q = b.q0[g] + a0 + std::min(cc, cn - 1);
                    x.push_back(xof(q)), y.push_back(yof(q));
                }
                if ((int)w.size() == kMxBatch) flush();
            }
        flush();
    };
    auto xin = [&](int q) { return (const float *)p.xq + (size_t)p.xi_h[q] * D; };
    cols(xs.mat_at[0], I, D, xin, [&](int q) { return p.g + (size_t)q * I; });
    cols(xs.mat_at[1], I, D, xin, [&](int q) { return p.u + (size_t)q * I; });
    stbl_glm_swiglu_q(p.mid, p.g, p.u, I, b.q, I, limit, st);
    cols(xs.mat_at[2], D, I, [&](int q) { return (const float *)p.mid + (size_t)q * I; }, [&](int q) { return f.dout + (size_t)q * D; });
    stbl_glm_scatter_bf16(p.eo, f.dout, p.yi, b.q, D, st);
}
