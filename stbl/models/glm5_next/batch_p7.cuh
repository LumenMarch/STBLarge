// Private kc10 prefill implementation. Included only by kc10_engine.cu.
void batch(const Batch &b, float limit, cudaStream_t main, cudaStream_t st, bool check) {
    if (check && b.ne > 0) {
        static const bool traced = [] { fputs("kc10: layer-wise prefill entered glm_expert_batch_10\n",stderr); return true; }();
        (void)traced;
    }
    const int D = b.dim, I = b.inter;
    auto cols = [&](uint64_t at, int rows, int k, auto xof, auto yof) {
        std::vector<const void *> w;
        std::vector<int> nc;
        std::vector<const float *> x;
        std::vector<float *> y;
        auto flush = [&] {
            if (!w.empty()) gemv(w.data(), nc.data(), x.data(), y.data(), (int)w.size(), rows, k, main);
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
    auto xin = [&](int q) { return (const float *)b.xq + (size_t)b.xi_h[q] * D; };
    cols(b.mat_at[0], I, D, xin, [&](int q) { return b.g + (size_t)q * I; });
    cols(b.mat_at[1], I, D, xin, [&](int q) { return b.u + (size_t)q * I; });
    stbl_glm_swiglu_q(b.mid, b.g, b.u, I, b.q, I, limit, st);
    cols(b.mat_at[2], D, I, [&](int q) { return (const float *)b.mid + (size_t)q * I; }, [&](int q) { return b.dout + (size_t)q * D; });
    stbl_glm_scatter_bf16(b.eo, b.dout, b.yi, b.q, D, st);
}
