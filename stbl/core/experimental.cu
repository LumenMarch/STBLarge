// The learned next-layer predictor (STBL_PREDICTOR, STBL_PF_THRESH; files from an offline training script
// --save): default off, kept apart from the core's MoE scheduling until it is decided whether it stays (its loader:
// core/moe_predictor.cu). Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, before
// core/moe_sched.cu.

// generic: experimental
// Queues the learned predictor's correction U V x/rms(x) for target layer t into p.d (pr_xs must hold
// x/rms(x)), on m->st with the router products, so no extra sync is needed.
void learned_queue(stbl_model *m, const Predictor &p, int t, int n) {
    const Cfg &c = m->c;
    stbl_gemv_f32_n(m->pr_h, p.V + (size_t)t * p.rank * c.dim, m->pr_xs, p.rank, c.dim, 0, n, m->st);
    stbl_gemv_f32_n(p.d, p.U + (size_t)t * c.experts * p.rank, m->pr_h, c.experts, p.rank, 0, n, m->st);
    if (p.d_h) CK(cudaMemcpyAsync(p.d_h, p.d, (size_t)n * c.experts * sizeof(float), cudaMemcpyDeviceToHost, m->st));
}

// generic: experimental
// Turns the stale-router scores s [n][E] of target layer t into the learned predictor's ranking scores,
// bias included (rank them with a zero bias); call after route_ev (which follows learned_queue's async D2H copy).
void learned_scores(stbl_model *m, const Predictor &p, int t, int n, std::vector<float> &s) {
    const int E = m->c.experts;
    const float *dp = p.d_h;
    std::vector<float> d_tmp;
    if (!dp) {
        d_tmp = to_host(m, p.d, n * E);
        dp = d_tmp.data();
    }
    const std::vector<float> &bias = m->L[t].bias_h;
    const float a = p.alpha[t];
    for (int j = 0; j < n; j++)
        for (int e = 0; e < E; e++) {
            const size_t i = (size_t)j * E + e;
            s[i] = a * (s[i] + bias[e]) + dp[i];
        }
}

// generic: experimental
// Uncached experts whose probability of being routed by any of the n positions reaches T, most likely first:
// p_j(e) = min(1, topk * softmax(z_j)(e)) with the softmax over all experts (so p follows each position's rank among all of
// them; over the uncached ones only, a position whose top-k are all cached would give its next ones p = 1),
// p(e) = 1 - prod_j (1 - p_j(e)), z the learned scores (bias in).
std::vector<int> likely(const stbl_model *m, int t, const std::vector<float> &z, int n, int E, int topk, float T) {
    std::vector<char> cold(E);
    for (int e = 0; e < E; e++) cold[e] = !resident(m, (uint64_t)t << 32 | (uint32_t)e);
    std::vector<double> miss(E, 1.0);
    for (int j = 0; j < n; j++) {
        const float *r = z.data() + (size_t)j * E;
        float mx = -INFINITY;
        for (int e = 0; e < E; e++) mx = std::max(mx, r[e]);
        double sum = 0;
        for (int e = 0; e < E; e++) sum += exp((double)r[e] - mx);
        for (int e = 0; e < E; e++)
            if (cold[e]) miss[e] *= 1.0 - std::min(1.0, topk * exp((double)r[e] - mx) / sum);
    }
    std::vector<int> out;
    for (int e = 0; e < E; e++)
        if (cold[e] && 1.0 - miss[e] >= T) out.push_back(e);
    std::sort(out.begin(), out.end(), [&](int a, int b) { return miss[a] < miss[b]; });
    return out;
}
