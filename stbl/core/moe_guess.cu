// split_engine.py: stbl/model.cu lines 3541-3680, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Layer t's front half for the n positions on the guessed stream sp_h (Recipe::guess_front, into sp_xn), then its router; the
// scores go to sp_rh (spec 1: also layer t + 1's router on it, into sp_rh2).
void spec_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    const int E = c.experts;
    CK(cudaEventRecord(m->sp_t0, m->st));
    m->recipe->guess_front(m, t, n);
    router_gemv(m->L[t], m->sp_router, m->sp_xn, E, c.dim, n, m->st);
    route_scores(c.router, m->sp_router, n * E, m->st);
    CK(cudaMemcpyAsync(m->sp_rh, m->sp_router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    if (m->spec == 1 && t + 1 < c.layers) {
        router_gemv(m->L[t + 1], m->sp_router2, m->sp_xn, E, c.dim, n, m->st);
        route_scores(c.router, m->sp_router2, n * E, m->st);
        CK(cudaMemcpyAsync(m->sp_rh2[(t + 1) & 1], m->sp_router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(cudaEventRecord(m->sp_t1, m->st));
    m->sp_ran = true;
}

// In layer il's back half once its cached experts are queued: layer il + 1's uncached set and stale-router scores now,
// the cached share of il's routing weights; spec 1: the stream without the missing experts' outputs (their output
// rows zeroed, the missing experts write them later) and the guess on it. wk: kOnOutput's routing weights [n][K] (else null).
void spec_guess(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                const std::vector<int> &routed_all, const std::vector<char> &missing, const float *wk) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, t = il + 1;
    m->sp_cold.assign(E, 0);
    for (int e = 0; e < E; e++) m->sp_cold[e] = !resident(m, (uint64_t)t << 32 | (uint32_t)e);
    m->sp_stale.assign((size_t)n * E, 0.f);
    const float *st = m->lens_now[il & 1] ? m->lens_h[il & 1] : m->route_h + (size_t)kMaxPos * E;  // STBL_LENS: the lens
    if (m->ahead > 0)
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) m->sp_stale[(size_t)j * E + e] = st[(size_t)j * E + e] + m->L[t].bias_h[e];
    auto miss = [&](int e) { return (bool)missing[std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin()]; };
    double wf = 0;
    for (int j = 0; j < n; j++) {
        double a = 0, b = 0;
        for (int i = 0; i < K; i++) {
            const float w = sc[(size_t)j * E + order[j][i]];
            b += w, a += miss(order[j][i]) ? 0 : w;
        }
        wf += a / std::max(b, 1e-20);
    }
    m->sp_wfrac = (float)(wf / n);
    m->sp_nmiss = 0;
    for (char x : missing) m->sp_nmiss += x;
    m->sp_layer = t, m->sp_ran = false, m->sp_err = 0.f;
    if (m->spec != 1) return;
    if (const int t2 = t + 1; t2 < c.layers) {  // two ahead: uncached set now, its router on this layer's FFN input
        std::vector<char> &cold2 = m->sp2_cold[t2 & 1];
        cold2.assign(E, 0);
        for (int e = 0; e < E; e++) cold2[e] = !resident(m, (uint64_t)t2 << 32 | (uint32_t)e);
        router_gemv(m->L[t2], m->sp_router2, m->xn, E, c.dim, n, m->st);
        route_scores(c.router, m->sp_router2, n * E, m->st);
        CK(cudaMemcpyAsync(m->sp_st2h[t2 & 1], m->sp_router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        m->sp2_layer[t2 & 1] = t2, m->sp2_nmiss[t2 & 1] = m->sp_nmiss, m->sp2_wfrac[t2 & 1] = m->sp_wfrac;
    }
    for (int j = 0; j < n; j++)
        for (int i = 0; i < K; i++)
            if (miss(order[j][i])) CK(cudaMemsetAsync(m->moe_eo + ((size_t)j * K + i) * c.xw, 0, (size_t)c.xw * 4, m->st));
    const std::vector<int> ids = sum_ids(m->L[il], order);
    moe_sum(m, il, m->sp_sub0, wk, ids.empty() ? nullptr : ids.data(), n);
    m->recipe->guess_back(m, il, m->sp_sub0, n);
    spec_front(m, t, n);
}

// STBL_SPEC_PF: the stream without layer il's missing experts on the main stream, then the guess for il + 1 on sp_st
// (its kernels run beside the missing experts; it reads no buffer they write). wk as spec_guess.
void spec_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order,
                 const std::vector<int> &routed_all, const std::vector<char> &missing, const float *wk) {
    const Cfg &c = m->c;
    const int K = c.topk;
    for (int j = 0; j < n; j++)
        for (int i = 0; i < K; i++)
            if (missing[std::find(routed_all.begin(), routed_all.end(), order[j][i]) - routed_all.begin()])
                CK(cudaMemsetAsync(m->moe_eo + ((size_t)j * K + i) * c.xw, 0, (size_t)c.xw * 4, m->st));
    const std::vector<int> ids = sum_ids(m->L[il], order);
    moe_sum(m, il, m->sp_sub0, wk, ids.empty() ? nullptr : ids.data(), n);
    m->recipe->guess_back(m, il, m->sp_sub0, n);
    CK(cudaEventRecord(m->sp_ready, m->st));
    cudaStream_t main = m->st;
    m->st = m->sp_st;
    CK(cudaStreamWaitEvent(m->st, m->sp_ready));
    spec_front(m, il + 1, n);
    m->st = main;
}

// Layer t's uncached (or still being prefetched) experts among the positions' top max(kRankMax, 2 topk) under the guess (sp_rh + bias),
// in each position's rank among all experts, interleaved by rank (interleave_topk; a softmax over the uncached ones only
// would put a position's 7th or 8th expert first whenever its top-k are all cached).
std::vector<int> spec_rank(const stbl_model *m, int t, int n) {
    const int E = m->c.experts;
    const std::vector<float> s(m->sp_rh, m->sp_rh + (size_t)n * E);
    std::vector<int> out;
    for (int e : interleave_topk(s, m->L[t].bias_h, n, E, std::min(E, m->spec_rule ? m->spec_topk : std::max(kRankMax, 2 * m->c.topk)))) {
        const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
        auto jb = m->pf_jobs.find(key);
        if (!resident(m, key) || (jb != m->pf_jobs.end() && jb->second->state.load() < 2)) out.push_back(e);
    }
    return out;
}

// After layer il's sum (out): spec 1: the approximate sum's relative error; spec 2: the guess on the exact stream.
void spec_after(stbl_model *m, int il, int n, const float *out) {
    const Cfg &c = m->c;
    if (m->spec == 2) {
        m->recipe->guess_back(m, il, out, n);
        spec_front(m, il + 1, n);
        return;
    }
    const std::vector<float> a = to_host(m, m->sp_sub0, n * c.dim), b = to_host(m, out, n * c.dim);
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) d += (double)(a[i] - b[i]) * (a[i] - b[i]), s += (double)b[i] * b[i];
    m->sp_err = (float)sqrt(d / std::max(s, 1e-30));
}

// At layer il's routing (sc, order): the record of the guess made for it.
void spec_record(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order) {
    if (m->spec_log && m->sp2_layer[il & 1] == il) {  // the two-ahead guess made two layers back (the stream is past it)
        m->sp2_layer[il & 1] = -1;
        const int E = m->c.experts, K = m->c.topk;
        std::vector<float> st((size_t)n * E), gs((size_t)n * E);
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) {
                st[(size_t)j * E + e] = m->sp_st2h[il & 1][(size_t)j * E + e] + m->L[il].bias_h[e];
                gs[(size_t)j * E + e] = m->sp_rh2[il & 1][(size_t)j * E + e] + m->L[il].bias_h[e];
            }
        const int hdr[6] = {il, n, m->pos, m->sp2_nmiss[il & 1], 0, 3};
        const float f[2] = {m->sp2_wfrac[il & 1], 0.f};
        fwrite(hdr, 4, 6, m->spec_log);
        fwrite(f, 4, 2, m->spec_log);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->spec_log);
        fwrite(m->sp2_cold[il & 1].data(), 1, E, m->spec_log);
        fwrite(st.data(), 4, (size_t)n * E, m->spec_log);
        fwrite(gs.data(), 4, (size_t)n * E, m->spec_log);
    }
    if (m->sp_layer != il) return;
    m->sp_layer = -1;
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk;
    std::vector<float> guess((size_t)n * E, 0.f);
    if (m->sp_ran) {
        float ms = 0;
        CK(cudaEventSynchronize(m->sp_t1));
        CK(cudaEventElapsedTime(&ms, m->sp_t0, m->sp_t1));
        m->sp_ms += ms, m->sp_runs++;
        if (m->spec == 2) m->sp_check[0]++, m->sp_check[1] += !memcmp(m->sp_rh, sc.data(), (size_t)n * E * 4);
        for (int j = 0; j < n; j++)
            for (int e = 0; e < E; e++) guess[(size_t)j * E + e] = m->sp_rh[(size_t)j * E + e] + m->L[il].bias_h[e];
    }
    if (!m->spec_log) return;
    const int hdr[6] = {il, n, m->pos, m->sp_nmiss, 0, m->spec};
    const float f[2] = {m->sp_wfrac, m->sp_err};
    fwrite(hdr, 4, 6, m->spec_log);
    fwrite(f, 4, 2, m->spec_log);
    for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->spec_log);
    fwrite(m->sp_cold.data(), 1, E, m->spec_log);
    fwrite(m->sp_stale.data(), 4, (size_t)n * E, m->spec_log);
    fwrite(guess.data(), 4, (size_t)n * E, m->spec_log);
}
