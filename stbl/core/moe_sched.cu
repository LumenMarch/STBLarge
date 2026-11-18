// split_engine.py: stbl/model.cu lines 2044-3035, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Stable top-k of s + bias (ties to the lower index), as the router and the guesses sort.
std::vector<int> top_k(const float *s, const std::vector<float> &bias, int n, int k) {
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) {
        const float va = s[a] + bias[a], vb = s[b] + bias[b];
        return va > vb || (va == vb && a < b);
    });
    o.resize(k);
    return o;
}

// ---- MoE ------------------------------------------------------------------------------------------

// Queues the learned predictor's correction U V x/rms(x) for target layer t into p.d (pr_xs must hold
// x/rms(x)), on m->st with the router products, so no extra sync is needed.
void learned_queue(stbl_model *m, const Predictor &p, int t, int n) {
    const Cfg &c = m->c;
    stbl_gemv_f32_n(m->pr_h, p.V + (size_t)t * p.rank * c.dim, m->pr_xs, p.rank, c.dim, 0, n, m->st);
    stbl_gemv_f32_n(p.d, p.U + (size_t)t * c.experts * p.rank, m->pr_h, c.experts, p.rank, 0, n, m->st);
}

// Turns the stale-router scores s [n][E] of target layer t into the learned predictor's ranking scores,
// bias included (rank them with a zero bias); call after the stream has passed learned_queue.
void learned_scores(stbl_model *m, const Predictor &p, int t, int n, std::vector<float> &s) {
    const int E = m->c.experts;
    const std::vector<float> d = to_host(m, p.d, n * E);
    const std::vector<float> &bias = m->L[t].bias_h;
    for (int j = 0; j < n; j++)
        for (int e = 0; e < E; e++)
            s[(size_t)j * E + e] = p.alpha[t] * (s[(size_t)j * E + e] + bias[e]) + d[(size_t)j * E + e];
}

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

// Each position's top k by s (+ bias), merged by rank: every position's best, then every second best, ...
std::vector<int> interleave_topk(const std::vector<float> &s, const std::vector<float> &bias, int n, int E, int k) {
    std::vector<std::vector<int>> g(n);
    for (int j = 0; j < n; j++) g[j] = top_k(s.data() + (size_t)j * E, bias, E, k);
    std::vector<int> out;
    for (int r = 0; r < k; r++)
        for (int j = 0; j < n; j++)
            if (std::find(out.begin(), out.end(), g[j][r]) == out.end()) out.push_back(g[j][r]);
    return out;
}

// STBL_PF_PROB: the experts of layer t not cached (or only being prefetched) among some position's top kRankMax of s
// (+ bias), with their best rank.
constexpr int kRankMax = 16;
std::vector<std::pair<int, int>> best_ranks(const stbl_model *m, int t, const std::vector<float> &s, int n) {
    const int E = m->c.experts;
    std::vector<int> best(E, kRankMax);
    for (int j = 0; j < n; j++) {
        const std::vector<int> o = top_k(s.data() + (size_t)j * E, m->L[t].bias_h, E, kRankMax);
        for (int r = 0; r < kRankMax; r++) best[o[r]] = std::min(best[o[r]], r);
    }
    std::vector<std::pair<int, int>> out;
    for (int e = 0; e < E; e++) {
        const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
        if (best[e] < kRankMax && (!resident(m, key) || m->pf_jobs.count(key))) out.push_back({e, best[e]});
    }
    return out;
}

// The online hit rate of a guess of source src (0: next layer, 1: layer after next) at best rank r with n positions.
float hit_rate(const stbl_model *m, int src, int r, int n) {
    const uint32_t *h = m->hr[src][r][std::min(n, 4) - 1];
    return h[1] >= 32 ? (float)h[0] / (float)h[1] : 1.f / (1 + r);
}

// STBL_PF_PROB / STBL_PF2_PROB: the guesses for layer t whose hit rate reaches T, most likely first (kept for the counts).
std::vector<int> prob_guess(stbl_model *m, int src, int t, const std::vector<float> &s, int n, float T) {
    m->hr_cand[src][t] = best_ranks(m, t, s, n);
    m->hr_n[src][t] = n;
    std::vector<std::pair<float, int>> g;
    for (auto [e, r] : m->hr_cand[src][t]) {
        const float p = hit_rate(m, src, r, n);
        if (p >= T) g.push_back({-p, e});
    }
    std::sort(g.begin(), g.end());
    std::vector<int> out;
    for (auto &x : g) out.push_back(x.second);
    return out;
}

// STBL_ORACLE: the experts layer t routes in this forward (distinct, by position then rank), from the dump.
std::vector<int> oracle_set(const stbl_model *m, int t, int n) {
    const size_t K = m->c.topk, at = m->or_base + (size_t)t * n * K;
    std::vector<int> s;
    for (size_t i = at; i < at + n * K && i < m->oracle.size(); i++)
        if (std::find(s.begin(), s.end(), m->oracle[i]) == s.end()) s.push_back(m->oracle[i]);
    return s;
}

// generic: deepseek
// STBL_LENS: layer il + 1's router input from res, the stream after layer il's attention, into lens_xn.
void lens_input(stbl_model *m, int il, const float *res, int n) {
    const Cfg &c = m->c;
    const Layer &t = m->L[il + 1];
    if (!stbl_lens_pre(m->ds->lens_pre, res, t.ds->hc_fn[0], t.ds->hc_scale[0], t.ds->hc_base[0], c.hc, c.dim, c.eps, c.ds->hc_eps, n, m->st))
        stbl_hc_mixes_n(m->ds->lens_pre, m->ds->lens_post, m->ds->lens_comb, res, t.ds->hc_fn[0], t.ds->hc_scale[0], t.ds->hc_base[0], c.hc, c.dim,
                        c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
    if (!stbl_hc_pre_norm(m->ds->lens_xn, nullptr, m->ds->lens_t0, res, m->ds->lens_pre, t.ds->norm[1], c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->ds->lens_t0, res, m->ds->lens_pre, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->ds->lens_xn, m->ds->lens_t0, t.ds->norm[1], n, c.dim, c.eps, m->st);
    }
}

// generic: deepseek
// STBL_HC_RIDE: the pending hc blocks on their own when the GEMV meant to carry them did not
void ride_flush(stbl_model *m, int n) {
    if (!m->ds->ride_on) return;
    m->ds->ride_on = false;
    if (!stbl_hc_ride_alone(&m->ds->ride, n, m->st)) throw std::runtime_error("STBL_HC_RIDE: hc shape not covered");
}
// generic: deepseek
// STBL_HC_RIDE: whether this layer half's hc blocks ride (then pending in m->ride)
bool ride_set(stbl_model *m, int n, float *pre, const float *x, const float *fn, const float *scale, const float *base) {
    const Cfg &c = m->c;
    if (!(m->ds->hc_ride >> (n - 1) & 1) || !stbl_hc_ride_ok(c.hc, c.dim, x, fn, n)) return false;
    m->ds->ride = {pre, m->ds->post, m->ds->comb, scale, base, x, fn, c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps};
    m->ds->ride_on = true;
    return true;
}

// generic: mixed
// The front half of the MoE: the routers, their scores to the host behind route_ev[il & 1], the shared expert.
// res (STBL_LENS): the stream after layer il's attention, for the next layer's router.
void moe_front(stbl_model *m, int il, const float *x, int n, const float *res = nullptr) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts;
    mark(m, T_ROUTER);
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    const bool lens = ahead && res && m->ds->lens;
    const bool a1 = ahead && !lens;  // router2 with the others (STBL_LENS: after route_ev, on the lens)
    if (!res) m->lens_now[il & 1] = false;  // stbl_block_test (block_front sets it, outside its graph)
    // STBL_FUSE bit 2: router, router2, router3 are consecutive [kMaxPos][E] blocks (as in route_h): the routers' scores
    // in one sqrt_softplus and one copy to the host over the span from router to the last one's n rows (the rows past n
    // of the blocks before are scratch nobody reads)
    const int nr = 1 + a1 + ahead2;
    const bool rjoin = (m->fuse & 2) && !learned1 && !learned2 && (nr == 1 || a1) &&
                       m->router2 == m->router + (size_t)kMaxPos * E && m->router3 == m->router2 + (size_t)kMaxPos * E;
    const size_t rspan = (size_t)(nr - 1) * kMaxPos * E + (size_t)n * E;
    bool rm = false;  // STBL_GEMV_MERGE bit 1: the routers in one launch
    if ((m->gmerge & 1) && nr > 1) {
        float *ry[3];
        const void *rw[3];
        const int rr[3] = {E, E, E}, r0[3] = {0, 0, 0};
        int nm = 0;
        ry[nm] = m->router, rw[nm++] = l.gate16;
        if (a1) ry[nm] = m->router2, rw[nm++] = m->L[il + 1].gate16;
        if (ahead2) ry[nm] = m->router3, rw[nm++] = m->L[il + 2].gate16;
        rm = std::all_of(rw, rw + nm, [](const void *p) { return p != nullptr; }) &&
             stbl_gemv_multi(0, nm, ry, rw, nullptr, rr, r0, x, (size_t)c.dim, c.dim, n, m->st);
    }
    if (!rm) router_gemv(l, m->router, x, E, c.dim, n, m->st);
    if (!rjoin) stbl_sqrt_softplus(m->router, n * E, m->st);
    if (a1) {
        if (!rm) router_gemv(m->L[il + 1], m->router2, x, E, c.dim, n, m->st);
        if (!rjoin) stbl_sqrt_softplus(m->router2, n * E, m->st);
    }
    if (ahead2) {
        if (!rm) router_gemv(m->L[il + 2], m->router3, x, E, c.dim, n, m->st);
        if (!rjoin) stbl_sqrt_softplus(m->router3, n * E, m->st);
    }
    // with rjoin the scores go straight into route_h (pinned, device-accessible): no copy node (its ~7 us seam on each side)
    if (rjoin) stbl_sqrt_softplus_to(m->route_h, m->router, (int)rspan, m->st);
    if (learned1 || learned2) stbl_rms_norm(m->pr_xs, x, m->pr_one, n, c.dim, 1e-6f, m->st);
    if (learned1) learned_queue(m, m->pr[1], il + 1, n);
    if (learned2) learned_queue(m, m->pr[2], il + 2, n);
    // the router scores come back behind route_ev; the shared expert queued after it runs while the host routes
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    if (!rjoin) {
        CK(cudaMemcpyAsync(rh, m->router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (a1) CK(cudaMemcpyAsync(rh + RS, m->router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
        if (ahead2) CK(cudaMemcpyAsync(rh + 2 * RS, m->router3, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(m->capturing ? cudaEventRecordWithFlags(m->route_ev[il & 1], m->st, cudaEventRecordExternal)
                    : cudaEventRecord(m->route_ev[il & 1], m->st));
    if (lens) {
        lens_input(m, il, res, n);
        router_gemv(m->L[il + 1], m->router2, m->ds->lens_xn, E, c.dim, n, m->st);
        stbl_sqrt_softplus_to(m->lens_h[il & 1], m->router2, n * E, m->st);
        CK(m->capturing ? cudaEventRecordWithFlags(m->route2_ev[il & 1], m->st, cudaEventRecordExternal)
                        : cudaEventRecord(m->route2_ev[il & 1], m->st));
    }
    mark(m, T_SHARED);
    // STBL_GEMV_MERGE bit 2: w1 and w3 in one launch (x quantized first, as gemv_n would)
    const bool sm = (m->gmerge & 2) && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3 && l.sh_w1.k == l.sh_w3.k;
    const float *sxq = moe_xq_early(m, l) ? m->moe_xq : nullptr;  // STBL_FUSE bit 2: x's quantization is in moe_xq
    if (!sxq && sm) {
        stbl_act_quant_fp8_to(m->xq, x, n * l.sh_w1.k, m->st);
        sxq = m->xq;
    }
    if (sxq) {
        float *sy[2] = {m->moe_g, m->moe_u};
        const void *sw[2] = {l.sh_w1.w, l.sh_w3.w}, *ss[2] = {l.sh_w1.s, l.sh_w3.s};
        const int sr[2] = {l.sh_w1.rows, l.sh_w3.rows}, s1[2] = {1, 1};
        if (sm && m->ds->ride_on && stbl_gemv_multi_hc(&m->ds->ride, 2, sy, sw, ss, sr, s1, sxq, l.sh_w1.k, n, m->st)) {
            m->ds->ride_on = false;
        } else if (!sm || !stbl_gemv_multi(1, 2, sy, sw, ss, sr, s1, sxq, 0, l.sh_w1.k, n, m->st)) {
            stbl_gemv_fp8_n(m->moe_g, l.sh_w1.w, l.sh_w1.s, sxq, l.sh_w1.rows, l.sh_w1.k, 1, n, m->st);
            stbl_gemv_fp8_n(m->moe_u, l.sh_w3.w, l.sh_w3.s, sxq, l.sh_w3.rows, l.sh_w3.k, 1, n, m->st);
        }
    } else {
        gemv_n(m, l.sh_w1, m->moe_g, x, n, true);
        gemv_n(m, l.sh_w3, m->moe_u, x, n, true, l.sh_w1.type == DT_F8_E4M3);
    }
    ride_flush(m, n);
    const float one = 1.f;
    if ((m->fuse & 2) && l.sh_w2.type == DT_F8_E4M3 &&
        stbl_swiglu_q_batch(nullptr, m->xq, m->moe_g, m->moe_u, &one, 1, c.swiglu_limit, n * c.inter, m->st))
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true, true);
    else {
        stbl_swiglu(m->moe_mid, m->moe_g, m->moe_u, 1.f, c.swiglu_limit, n * c.inter, m->st);
        gemv_n(m, l.sh_w2, m->moe_out, m->moe_mid, n, true);
    }
}

// STBL_SPEC (defined after engram()).
void spec_guess(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order,
                const std::vector<int> &routed_all, const std::vector<char> &missing);
void spec_after(stbl_model *m, int il, int n, const float *out);
void spec_record(stbl_model *m, int il, int n, const std::vector<float> &sc, const std::vector<std::vector<int>> &order);
void spec_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order,
                 const std::vector<int> &routed_all, const std::vector<char> &missing);
std::vector<int> spec_rank(const stbl_model *m, int t, int n);

// The back half: routing on the host, the routed experts (reading the missing ones), the sum into out.
// STBL_WAVE: in layer il's stall once the guess is in. The positions before the first one with a missing expert have their
// exact stream, so (checked in moe(il + 1): wave_eq) their exact layer il + 1 FFN input; layer il + 1's cached experts the
// guess routes them to are computed now on sp_st into wave_eo, each column as moe() would (input row, routing weight). Their
// cache slots stay pinned (take_slot skips them) until moe(il + 1) has waited for wave_ev.
void wave_unpin(stbl_model *m) {
    std::lock_guard<std::mutex> lk(m->pf_mu);
    m->wave_pin.clear();
}

// generic: mixed
void wave_launch(stbl_model *m, int il, int n, const std::vector<std::vector<int>> &order, const std::vector<int> &routed_all,
                 const std::vector<char> &missing) {
    const Cfg &c = m->c;
    const int E = c.experts, K = c.topk, t = il + 1;
    Layer &l = m->L[t];
    if (m->wave_layer >= 0) CK(cudaEventSynchronize(m->wave_ev));
    m->wave_layer = -1, m->wave_cols.clear();
    wave_unpin(m);
    int P = 0;
    for (; P < n; P++) {
        bool blk = false;
        for (int e : order[P]) blk = blk || missing[std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin()];
        if (blk) break;
    }
    if (!P) {
        m->wave_st[4]++;
        return;
    }
    std::vector<int> es;
    std::vector<std::vector<std::pair<int, float>>> by(E);
    std::vector<const uint8_t *> ptr(E, nullptr);
    {
        std::lock_guard<std::mutex> lk(m->pf_mu);
        for (int j = 0; j < P; j++) {
            const float *s = m->sp_rh + (size_t)j * E;
            const std::vector<int> o = top_k(s, l.bias_h, E, K);
            float sum = 0.f;
            for (int e : o) sum += s[e];
            for (int e : o) {
                const uint64_t key = (uint64_t)t << 32 | (uint32_t)e;
                auto it = m->ec.where.find(key);
                if (it == m->ec.where.end()) continue;
                if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end() && jb->second->state.load() < 2) continue;
                float wt = s[e];
                wt /= sum + 1e-20f;
                wt *= c.route_scale;
                if (by[e].empty()) {
                    es.push_back(e), m->wave_pin.push_back(key);
                    ptr[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                }
                by[e].emplace_back(j, wt);
            }
        }
    }
    if (es.empty()) return;
    const uint64_t up = l.exp_bytes[0], down = l.exp_bytes[0] + l.exp_bytes[1];
    const bool fq = (m->fuse & 2) && c.inter % 32 == 0;
    cudaStream_t main = m->st;
    m->st = m->sp_st;
    CK(cudaMemcpyAsync(m->wave_x, m->sp_xn, (size_t)P * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
    stbl_act_quant_fp8_to(m->wave_xq, m->sp_xn, P * c.dim, m->st);
    int q = 0;
    for (size_t u0 = 0; u0 < es.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, es.size() - u0), q0 = q;
        std::vector<const void *> w(2 * ne), wd(ne);
        std::vector<int> nc(2 * ne);
        std::vector<const float *> x(2 * ne * 8), xd(ne * 8);
        std::vector<float *> y(2 * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        for (int g = 0; g < ne; g++) {
            const int e = es[u0 + g];
            w[g] = ptr[e], w[ne + g] = ptr[e] + up, wd[g] = ptr[e] + down;
            int col = 0;
            for (auto [j, wt] : by[e]) {
                ws.push_back(wt);
                x[g * 8 + col] = x[(ne + g) * 8 + col] = m->wave_xq + (size_t)j * c.dim;
                y[g * 8 + col] = m->wave_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->wave_u + (size_t)q * c.inter;
                xd[g * 8 + col] = m->wave_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->wave_eo + (size_t)q * c.dim;
                m->wave_cols.emplace_back(j, e, wt);
                col++, q++;
            }
            nc[g] = nc[ne + g] = col;
        }
        expert_gemv(m, w, nc.data(), x.data(), y.data(), 2 * ne, c.inter, c.dim);
        for (int a = q0; a < q; a += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - a);
            float *mid = m->wave_mid + (size_t)a * c.inter;
            const float *g = m->wave_g + (size_t)a * c.inter, *u = m->wave_u + (size_t)a * c.inter;
            if (fq) stbl_swiglu_q_batch(nullptr, mid, g, u, ws.data() + (a - q0), cnt, c.swiglu_limit, c.inter, m->st);
            else stbl_swiglu_batch(mid, g, u, ws.data() + (a - q0), cnt, c.swiglu_limit, c.inter, m->st);
        }
        if (!fq) stbl_act_quant_fp8(m->wave_mid + (size_t)q0 * c.inter, (q - q0) * c.inter, m->st);
        expert_gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
    }
    CK(cudaEventRecord(m->wave_ev, m->st));
    m->st = main;
    m->wave_layer = t, m->wave_rows = P;
    m->wave_st[0]++, m->wave_st[1] += q, m->wave_st[7] += es.size();
}

// generic: mixed
void moe(stbl_model *m, int il, const float *x, float *out, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int E = c.experts, K = c.topk;
    const bool ahead = m->ahead > 0 && il + 1 < c.layers, ahead2 = (m->prefetch2 > 0 || m->guess_log) && il + 2 < c.layers;
    const bool learned1 = ahead && m->pr[1].rank > 0, learned2 = ahead2 && m->pr[2].rank > 0;
    float *rh = m->route_h;
    const size_t RS = (size_t)kMaxPos * E;
    CK(cudaEventSynchronize(m->route_ev[il & 1]));
    m->ds_tick++;  // STBL_DIRECT_SLOT: the kernels of the calls before have run
    if (m->etrace) fprintf(stderr, "early: routed %d\n", il);
    const bool wv = m->wave_layer == il;  // STBL_WAVE: compare the stall's rows with this layer's input while the host routes
    if (wv) {
        stbl_rows_eq(m->wave_eq, m->wave_x, x, m->wave_rows, c.dim, m->sp_st);
        CK(cudaEventRecord(m->wave_ev, m->sp_st));
    } else if (m->wave_layer >= 0) {
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
    }
    if (m->nur_n) {  // the experts the layers before routed are no longer read (STBL_NURSERY)
        m->nur_tick++;
        m->nur_free.insert(m->nur_free.end(), m->nur_hold.begin(), m->nur_hold.end());
        m->nur_hold.clear();
        nur_service(m, nullptr);
        std::lock_guard<std::mutex> lk(m->pf_mu);
        m->nur_free.insert(m->nur_free.end(), m->nur_freed.begin(), m->nur_freed.end());
        m->nur_freed.clear();
    }
    const std::vector<float> sc(rh, rh + (size_t)n * E);
    trace_ev(m, 'R', il, n);
    std::vector<float> s3 = ahead2 ? std::vector<float>(rh + 2 * RS, rh + 2 * RS + (size_t)n * E) : std::vector<float>();
    const std::vector<float> zero(E, 0.f);
    if (learned2) learned_scores(m, m->pr[2], il + 2, n, s3);
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f);
    std::vector<int> routed_all;  // distinct experts of all positions, by position then rank
    for (int j = 0; j < n; j++) {
        order[j] = top_k(sc.data() + (size_t)j * E, l.bias_h, E, K);
        for (int i = 0; i < K; i++) sum[j] += sc[(size_t)j * E + order[j][i]];
        for (int e : order[j])
            if (std::find(routed_all.begin(), routed_all.end(), e) == routed_all.end()) routed_all.push_back(e);
    }
    m->last_route = order[n - 1];
    if (m->spec) spec_record(m, il, n, sc, order);
    if (m->cost_ready && n > 1) {  // STBL_COSTLOG: uncached experts each position adds
        std::vector<int> seen;
        for (int j = 0; j < n; j++)
            for (int e : order[j]) {
                if (std::find(seen.begin(), seen.end(), e) != seen.end()) continue;
                seen.push_back(e);
                if (!resident(m, (uint64_t)il << 32 | (uint32_t)e)) m->cost_act[j]++;
            }
    }
    auto routed = [&](int e) { return std::find(routed_all.begin(), routed_all.end(), e) != routed_all.end(); };
    if (m->dsguess > 0 && n > 1 && (int)m->dsg_pred.size() > il && !m->dsg_pred[il].empty()) {
        std::vector<int> g;
        for (int j = 0; j < std::min<int>(n, (int)m->dsg_pred[il].size()); j++)
            for (int e : m->dsg_pred[il][j])
                if (std::find(g.begin(), g.end(), e) == g.end()) g.push_back(e);
        const bool stale = m->pred_layer == il;
        uint64_t *d = &m->dsg[(size_t)il * 6];
        d[0] += g.size(), d[2] += routed_all.size();
        for (int e : g) d[1] += routed(e);
        if (stale) {
            d[3] += m->pred.size();
            for (int e : m->pred) d[4] += routed(e);
        }
        for (int e : routed_all)
            d[5] += std::find(g.begin(), g.end(), e) != g.end() ||
                    (stale && std::find(m->pred.begin(), m->pred.end(), e) != m->pred.end());
        m->dsg_pred[il].clear();
    }
    if (m->pred_layer == il && n == 1) {
        for (size_t i = 0; i < m->pred.size(); i++)
            if (m->pred_cold[i]) m->la[0]++, m->la[1] += routed(m->pred[i]);
        for (int i = 0; i < K; i++)
            if (!resident(m, (uint64_t)il << 32 | (uint32_t)order[0][i]))
                m->la[2]++, m->la[3] += std::find(m->pred.begin(), m->pred.end(), order[0][i]) != m->pred.end();
    }
    for (int src = 0; src < 2; src++) {  // STBL_PF_PROB / STBL_PF2_PROB: this layer's guesses' hits
        if ((int)m->hr_cand[src].size() <= il) continue;
        const int nb = std::min(m->hr_n[src][il], 4) - 1;
        for (auto [e, r] : m->hr_cand[src][il]) {
            m->hr[src][r][nb][0] += routed(e);
            m->hr[src][r][nb][1]++;
        }
        m->hr_cand[src][il].clear();
    }
    // STBL_LENS: the guess is made when first needed (its scores come behind route2_ev)
    bool pred_due = ahead && m->lens_now[il & 1];
    const float *s2h = pred_due ? m->lens_h[il & 1] : rh + RS;
    auto make_pred = [&] {  // the guesses of every position, interleaved by rank
        if (pred_due) CK(cudaEventSynchronize(m->route2_ev[il & 1]));
        pred_due = false;
        std::vector<float> s2(s2h, s2h + (size_t)n * E);
        if (learned1) learned_scores(m, m->pr[1], il + 1, n, s2);
        m->pred = learned1 && m->pf_thresh > 0 ? likely(m, il + 1, s2, n, E, K, m->pf_thresh)
                  : m->pf_prob > 0             ? prob_guess(m, 0, il + 1, s2, n, m->pf_prob)
                                               : interleave_topk(s2, learned1 ? zero : m->L[il + 1].bias_h, n, E, std::min(m->ahead, E));
        if (!m->oracle.empty()) m->pred = oracle_set(m, il + 1, n);
        m->pred_cold.assign(m->pred.size(), 0);
        for (size_t i = 0; i < m->pred.size(); i++)
            m->pred_cold[i] = !resident(m, (uint64_t)(il + 1) << 32 | (uint32_t)m->pred[i]);
        m->pred_layer = il + 1;
    };
    if (ahead && !pred_due) make_pred();
    if (m->guess_log) {  // STBL_GUESS_LOG
        if (pred_due) make_pred();
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->guess_log);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->guess_log);
        std::vector<uint8_t> cold(2 * E, 0);
        for (int d = 1; d <= 2; d++)
            for (int e = 0; e < E && il + d < c.layers; e++)
                cold[(d - 1) * E + e] = !resident(m, (uint64_t)(il + d) << 32 | (uint32_t)e);
        fwrite(cold.data(), 1, cold.size(), m->guess_log);
        const std::vector<float> z((size_t)n * E, 0.f);
        fwrite(ahead ? s2h : z.data(), 4, (size_t)n * E, m->guess_log);
        fwrite(ahead2 ? rh + 2 * RS : z.data(), 4, (size_t)n * E, m->guess_log);
    }
    if (m->dump_routes)
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_routes);
    if (m->dump_moe) {
        const int hdr[3] = {il, n, m->pos};
        fwrite(hdr, 4, 3, m->dump_moe);
        for (int j = 0; j < n; j++) fwrite(order[j].data(), 4, K, m->dump_moe);
        const std::vector<float> xh = to_host(m, x, n * c.dim);
        std::vector<uint16_t> xb(xh.size());
        for (size_t i = 0; i < xh.size(); i++) {
            uint32_t u;
            memcpy(&u, &xh[i], 4);
            xb[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        }
        fwrite(xb.data(), 2, xb.size(), m->dump_moe);
    }
    if (m->spec_pf > 0)
        for (auto &kv : m->pf_jobs) {
            PfJob &jb = *kv.second;
            if (jb.layer != il || !jb.spec) continue;
            jb.spec = false;
            const int st = jb.state.load();
            m->sp_use[routed(jb.e) ? (st == 2 ? 0 : 1) : (st == 0 ? 3 : 2)]++;
        }
    int pa_ahead = 0;  // STBL_PF_ADAPT: white pieces in flight at this routing
    std::vector<std::pair<int, int>> pa_ahead_bk;  // STBL_PA_CAL fit 3: per guess, its bucket and white pieces in flight
    if (m->prefetch > 0) {  // this layer's unrouted guesses: cancel the ones not started; forget landed older ones
        std::unique_lock<std::mutex> plk(m->pf_mu, std::defer_lock);
        if (m->pf_abandon) {
            plk.lock();
            m->free_slots.insert(m->free_slots.end(), m->pf_free.begin(), m->pf_free.end());
            m->pf_free.clear();
        }
        if (m->pf_adapt)  // STBL_PF_ADAPT: this layer's guesses, each counted once, at its routing
            for (auto &kv : m->pf_jobs) {
                PfJob &jb = *kv.second;
                if (jb.layer != il || jb.seen || jb.bg || jb.bk < 0) continue;
                jb.seen = true;
                const int st = jb.state.load(), fly = m->pf_abandon ? jb.inflight : 0, go = jb.done.load() + fly;  // pieces started
                const bool r = routed(jb.e), w = !r && (st == 1 || st == 2);
                uint64_t *k = m->pa_cnt[jb.bk];
                if (r && st <= 2) k[st == 2 ? 1 : st == 1 ? 2 : 3]++;
                else if (w) k[4]++;
                const int use = r && st <= 2 ? go : 0, white = w ? go : 0, ahead = w && st == 1 ? fly : 0;
                k[5] += use, k[6] += white, k[7] += ahead;
                pa_ahead += ahead;
                const int ufly = r && st == 1 ? fly : 0;  // useful pieces still in flight
                m->pa_fly[jb.bk] += ufly;
                pa_note(m, jb.bk, 1, use - (m->pa_cal & 8 ? ufly : m->pa_cal & 4 ? 0.5 * ufly : 0), white,
                        (m->pa_cal & 3) == 3 ? 0 : ahead, 0);
                if ((m->pa_cal & 3) == 3 && ahead) pa_ahead_bk.emplace_back(jb.bk, ahead);
            }
        if (pa_ahead > 3)  // STBL_PA_CAL fit 3: the white pieces in flight above 3, shared out over the guesses
            for (auto [bk, a] : pa_ahead_bk) m->pa_dec[bk][3] += a * (pa_ahead - 3.0) / pa_ahead;
        // STBL_PF_REFINE: the next layer's prefetches issued a layer earlier (STBL_PREFETCH2) that its guess made now
        // leaves out are dropped like a routed layer's unrouted ones
        std::vector<int> keep;
        if (pred_due && m->pf_refine) make_pred();
        const bool refine = m->pf_refine && ahead && m->pred_layer == il + 1;
        if (refine) {
            const bool all = (m->pr[1].rank > 0 && m->pf_thresh > 0) || m->pf_prob > 0 || !m->oracle.empty() || (n > 1 && m->pf_verify <= 0);
            const int cap1 = all ? (int)m->pred.size() : n == 1 ? m->prefetch : m->pf_verify;
            keep.assign(m->pred.begin(), m->pred.begin() + std::min<int>(cap1, (int)m->pred.size()));
        }
        auto drop = [&](const PfJob &jb) {
            if (jb.layer == il) return !routed(jb.e);
            return refine && jb.layer == il + 1 && std::find(keep.begin(), keep.end(), jb.e) == keep.end();
        };
        for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
            PfJob &jb = *it->second;
            int state = 0;
            if (m->pf_abandon && drop(jb) && (state = 1, jb.state.compare_exchange_strong(state, 6))) {
                // partly read: its other pieces are skipped; the slot is freed once the pieces being read have landed
                job_unmap(m, it->first, jb, jb.inflight == 0);
                m->pf_abandoned++;
                m->pf_refined += jb.layer != il;
                trace_ev(m, 'K', jb.layer, jb.e);
                it = m->pf_jobs.erase(it);
                continue;
            }
            state = 0;
            if (drop(jb) && jb.state.compare_exchange_strong(state, 3)) {
                job_unmap(m, it->first, jb, true);
                m->pf[3]++;
                m->pf_refined += jb.layer != il;
                it = m->pf_jobs.erase(it);
            } else if (jb.nur && jb.layer == il && !routed(jb.e) && state == 2) {  // landed unused: dropped, never copied
                m->nur_stat[4]++;
                trace_ev(m, 'd', jb.layer, jb.e);
                job_unmap(m, it->first, jb, true);
                it = m->pf_jobs.erase(it);
            } else if (m->pf_demote && !jb.nur && jb.layer == il && !routed(jb.e) && (state == 1 || state == 2)) {
                m->ec.lru.splice(m->ec.lru.end(), m->ec.lru, m->ec.where.find(it->first)->second.second);
                ++it;
            } else if (jb.layer < il && jb.state.load() == 2) {
                it = m->pf_jobs.erase(it);
            } else {
                ++it;
            }
        }
    }
    // the GPU has passed route_ev (the shared expert after it reads no slot), so evicted slots are no longer
    // read by earlier kernels.
    // Cached experts of this layer are touched first so that a miss cannot evict one of them.
    for (int e : routed_all) {
        auto it = m->ec.where.find((uint64_t)il << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) {
            m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
            if (m->dslot) m->ds_use[it->second.first] = m->ds_tick;
        } else if (auto nt = m->nur_where.find((uint64_t)il << 32 | (uint32_t)e); nt != m->nur_where.end()) m->nur[nt->second].tick = m->nur_tick;
    }
    if (m->ev_long > 0 && !m->ev_long_on && m->pos - m->ev_long_from >= m->ev_long) ev_long_set(m, true);
    if (m->ev_tail > 0) {  // decayed use counts, each use weighted exp((clock - ev_pos0) / ev_half)
        if ((ev_clock(m) - m->ev_pos0) / m->ev_half > 600) {
            const double f = exp(-(ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (double &v : m->ev_freq) v *= f;
            m->ev_pos0 = ev_clock(m);
        }
        for (int e : routed_all) m->ev_freq[(size_t)il * E + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
        if (m->ev_soft > 0 && m->ev_soft_k > K) {  // STBL_HEAT_SOFT
            std::vector<std::pair<int, double>> soft;
            for (int j = 0; j < n; j++) {
                const std::vector<int> o = top_k(sc.data() + (size_t)j * E, l.bias_h, E, m->ev_soft_k);
                double v = 1;
                for (int i = K; i < m->ev_soft_k; i++) {
                    v *= m->ev_soft;
                    if (routed(o[i])) continue;
                    auto it = std::find_if(soft.begin(), soft.end(), [&](const std::pair<int, double> &q) { return q.first == o[i]; });
                    if (it == soft.end()) soft.emplace_back(o[i], v);
                    else it->second = std::max(it->second, v);
                }
            }
            const double w = exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
            for (auto [e, v] : soft) m->ev_freq[(size_t)il * E + e] += v * w;
        }
    }
    std::vector<Piece> ps;
    const int U = (int)routed_all.size();
    std::vector<const uint8_t *> ew(U);
    std::vector<char> missing(U);
    std::vector<std::shared_ptr<PfJob>> pending(U);
    std::vector<size_t> pfrom(U + 1, 0);  // STBL_EXPERT_EARLY: expert u's demand pieces are ps[pfrom[u] .. pfrom[u + 1])
    for (int u = 0; u < U; u++) {
        pfrom[u] = ps.size();
        missing[u] = expert(m, il, routed_all[u], ps, &ew[u], &pending[u], true) != 0;
    }
    pfrom[U] = ps.size();
    if (!moe_xq_early(m, l)) stbl_act_quant_fp8_to(m->moe_xq, x, n * c.dim, m->st);
    const uint64_t up = l.exp_bytes[0], down = l.exp_bytes[0] + l.exp_bytes[1];
    // the experts with missing == want, each taking its (position j, rank i) pairs as columns: gate and up
    // of up to kMxBatch / 2 experts per launch, then SwiGLU and quantization of their pairs, then down;
    // pair (j, i) lands in moe_eo[j][i] and the outputs are added in top-k order at the end, so the
    // grouping does not change the sums (each column is computed as a one-position call would)
    // phase 1: gate + up, SwiGLU and its quantization; 2: down. qb (STBL_EXPERT_EARLY): expert u's pairs at qb[u] (fixed, so that
    // its SwiGLU outputs wait for its down launch untouched), else from 0 in each launch
    std::vector<char> wskip((size_t)n * K, 0), wdone(U, 0);  // STBL_WAVE: pairs taken from the stall; experts with none left
    auto run_set = [&](const std::vector<int> &us, int phase = 3, const std::vector<int> *qb = nullptr) {
        for (size_t u0 = 0; u0 < us.size(); u0 += kMxBatch / 2) {
            const int ne = (int)std::min<size_t>(kMxBatch / 2, us.size() - u0);
            std::vector<const void *> w(2 * ne), wd(ne);
            std::vector<int> nc(2 * ne);
            std::vector<const float *> x(2 * ne * 8), xd(ne * 8);
            std::vector<float *> y(2 * ne * 8), yd(ne * 8);
            std::vector<float> ws;
            std::vector<std::pair<int, int>> seg;  // qb: each expert's first pair and its pairs
            int q = 0;
            for (int g = 0; g < ne; g++) {
                const int u = us[u0 + g];
                if (qb) q = (*qb)[u];
                seg.emplace_back(q, 0);
                const uint8_t *we = ew[u];
                w[g] = we, w[ne + g] = we + up, wd[g] = we + down;
                int col = 0;
                for (int j = 0; j < n; j++)
                    for (int i = 0; i < K; i++) {
                        if (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]) continue;
                        float wt = sc[(size_t)j * E + order[j][i]];
                        wt /= sum[j] + 1e-20f;
                        wt *= c.route_scale;
                        ws.push_back(wt);
                        x[g * 8 + col] = x[(ne + g) * 8 + col] = m->moe_xq + (size_t)j * c.dim;
                        y[g * 8 + col] = m->moe_g + (size_t)q * c.inter, y[(ne + g) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                        xd[g * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[g * 8 + col] = m->moe_eo + ((size_t)j * K + i) * c.dim;
                        col++, q++;
                    }
                nc[g] = nc[ne + g] = col;
                seg.back().second = col;
            }
            const bool fq = (m->fuse & 2) && c.inter % 32 == 0;  // STBL_FUSE bit 2: SwiGLU and its quantization in one
            if (phase & 1) {
                expert_gemv(m, w, nc.data(), x.data(), y.data(), 2 * ne, c.inter, c.dim);
                if (!qb) {
                    for (int q0 = 0; q0 < q; q0 += kMxBatch) {
                        const int cnt = std::min<int>(kMxBatch, q - q0);
                        float *mid = m->moe_mid + (size_t)q0 * c.inter;
                        const float *g = m->moe_g + (size_t)q0 * c.inter, *u = m->moe_u + (size_t)q0 * c.inter;
                        if (fq) stbl_swiglu_q_batch(nullptr, mid, g, u, ws.data() + q0, cnt, c.swiglu_limit, c.inter, m->st);
                        else stbl_swiglu_batch(mid, g, u, ws.data() + q0, cnt, c.swiglu_limit, c.inter, m->st);
                    }
                    if (!fq) stbl_act_quant_fp8(m->moe_mid, q * c.inter, m->st);
                } else {
                    for (size_t g = 0, wi = 0; g < seg.size(); wi += seg[g++].second) {  // each expert's pairs (at most 8 <= kMxBatch)
                        const auto [q0, cnt] = seg[g];
                        float *mid = m->moe_mid + (size_t)q0 * c.inter;
                        const float *gg = m->moe_g + (size_t)q0 * c.inter, *uu = m->moe_u + (size_t)q0 * c.inter;
                        if (fq) stbl_swiglu_q_batch(nullptr, mid, gg, uu, ws.data() + wi, cnt, c.swiglu_limit, c.inter, m->st);
                        else stbl_swiglu_batch(mid, gg, uu, ws.data() + wi, cnt, c.swiglu_limit, c.inter, m->st);
                        if (!fq) stbl_act_quant_fp8(mid, cnt * c.inter, m->st);
                    }
                }
            }
            if (phase & 2) expert_gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, c.dim, c.inter);
        }
    };
    std::vector<char> launched(U, 0);  // STBL_EXPERT_EARLY: missing experts' phases queued (bit 1 gate / up, bit 2 down)
    const int xe = m->ur ? m->expert_early : 0;
    std::vector<int> qb(U, 0);  // STBL_EXPERT_EARLY: each missing expert's first (position, rank) pair
    for (int u = 0, q = 0; u < U; u++) {
        qb[u] = q;
        if (!missing[u]) continue;
        for (int j = 0; j < n; j++) q += (int)std::count(order[j].begin(), order[j].end(), routed_all[u]);
    }
    auto run_experts = [&](bool want) {
        if (want && xe) {  // the rest of the missing experts, at their fixed pairs
            std::vector<int> both, dn;
            for (int u = 0; u < U; u++)
                if (missing[u] && launched[u] != 3) (launched[u] & 1 ? dn : both).push_back(u);
            run_set(dn, 2, &qb);
            run_set(both, 3, &qb);
            return;
        }
        std::vector<int> us;
        for (int u = 0; u < U; u++)
            if ((bool)missing[u] == want && !wdone[u]) us.push_back(u);
        run_set(us);
    };
    std::unique_ptr<std::atomic<int>[]> eleft(xe ? new std::atomic<int>[2 * U] : nullptr);  // pieces, gate / up pieces not landed
    std::vector<std::atomic<int> *> per, per3;
    if (xe) {
        per.resize(ps.size()), per3.resize(ps.size(), nullptr);
        for (int u = 0; u < U; u++) {
            eleft[u] = (int)(pfrom[u + 1] - pfrom[u]);
            eleft[U + u] = 0;
            for (size_t i = pfrom[u]; i < pfrom[u + 1]; i++) {
                per[i] = &eleft[u];
                if (ps[i].mat < 2) per3[i] = &eleft[U + u], eleft[U + u]++;
            }
        }
    }
    auto launch_ready = [&] {  // STBL_EXPERT_EARLY: the missing experts (=2: their gate / up, then down) whose pieces have landed
        if (!xe) return;
        for (int u = 0; u < U; u++) {
            if (!missing[u] || launched[u] == 3) continue;
            const PfJob *jb = pending[u].get();
            const bool all = jb ? jb->state.load() == 2 : eleft[u].load() == 0;
            if (xe == 1) {
                if (!all) continue;
                launched[u] = 3;
                trace_ev(m, 'O', il, routed_all[u]);
                run_set(std::vector<int>{u}, 3, &qb);
                continue;
            }
            if (!(launched[u] & 1)) {
                int gu = 0;
                if (jb)
                    for (const Piece &pc : jb->ps) gu += pc.mat < 2;
                if (!(all || (jb ? jb->state.load() == 1 && jb->gu_done.load() >= gu : eleft[U + u].load() == 0))) continue;
                launched[u] |= 1;
                trace_ev(m, 'O', il, routed_all[u]);
                run_set(std::vector<int>{u}, 1, &qb);
            }
            if (all && !(launched[u] & 2)) {
                launched[u] |= 2;
                run_set(std::vector<int>{u}, 2, &qb);
            }
        }
    };
    if (wv) {  // STBL_WAVE: the pairs whose input row and routing weight match take the stall's outputs
        CK(cudaEventSynchronize(m->wave_ev));
        m->wave_layer = -1;
        wave_unpin(m);
        std::vector<int> d, s;
        for (size_t p = 0; p < m->wave_cols.size(); p++) {
            const auto [j, e, wt] = m->wave_cols[p];
            const int i = (int)(std::find(order[j].begin(), order[j].end(), e) - order[j].begin());
            const int u = (int)(std::find(routed_all.begin(), routed_all.end(), e) - routed_all.begin());
            if (i == K || missing[u]) continue;
            float w = sc[(size_t)j * E + e];
            w /= sum[j] + 1e-20f;
            w *= c.route_scale;
            if (!m->wave_eq[j]) {
                m->wave_st[3]++;
                continue;
            }
            if (w != wt) {
                m->wave_st[5]++;
                continue;
            }
            wskip[(size_t)j * K + i] = 1, d.push_back(j * K + i), s.push_back((int)p);
        }
        m->wave_st[2] += d.size();
        for (int u = 0; u < U; u++) {
            if (missing[u]) continue;
            bool all = true;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) all = all && (order[j][i] != routed_all[u] || wskip[(size_t)j * K + i]);
            wdone[u] = all, m->wave_st[6] += all;
        }
        if (!d.empty()) {
            CK(cudaStreamWaitEvent(m->st, m->wave_ev));
            stbl_rows_copy(m->moe_eo, m->wave_eo, d.data(), s.data(), (int)d.size(), c.dim, m->st);
        }
    }
    mark(m, T_EXPERT);
    run_experts(false);
    if (m->spec && il + 1 < c.layers) {
        if (pred_due) make_pred();
        spec_guess(m, il, n, sc, order, routed_all, missing);
    }
    auto read_ms = [&] {  // STBL_SPEC_WAIT: the reads this layer waits for at the device rate
        size_t pcs = ps.size();
        for (auto &jb : pending)
            if (jb) pcs += jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load());
        return (double)pcs * (kPiece + kPiece / 16) / 12.3e6;
    };
    const int nmiss = (int)std::count(missing.begin(), missing.end(), 1);
    const int gate = il + 1 >= c.layers ? 0 : !nmiss ? 1 : nmiss < m->spec_min ? 2 : m->spec_wait > 0 && read_ms() < m->spec_wait ? 3 : 4;
    const bool spf = m->spec_pf > 0 && !m->spec && m->ur && gate == 4;
    // under pf_mu; cls / bk: STBL_PF_ADAPT's guess source and rank bucket (bk < 0: the place in guess / positions)
    auto issue = [&](int layer, const std::vector<int> &guess, int count, int from = 0, bool bg = false, int cls = 0, int bk = -1) {
        for (int i = from; i < std::min<int>(count, (int)guess.size()); i++) {
            const uint64_t key = (uint64_t)layer << 32 | (uint32_t)guess[i];
            if (resident(m, key)) {  // STBL_PF2_BG: a background prefetch this guess also takes becomes a prefetch
                if (auto jt = m->pf_jobs.find(key); !bg && jt != m->pf_jobs.end() && jt->second->bg) pf_promote(m, jt->second, false);
                continue;
            }
            const int rk = bk >= 0 ? bk : i / std::max(n, 1), band = rk < 4 ? rk : rk < 6 ? 4 : 5;
            const int kb = (cls * 6 + band) * 2 + (n > 1);
            if (m->pf_adapt && !bg && !pa_admit(m, kb)) continue;
            auto jb = std::make_shared<PfJob>();
            jb->layer = layer, jb->e = guess[i], jb->bg = bg;
            if (m->pf_adapt && !bg) jb->bk = (int8_t)kb, m->pa_cnt[kb][0]++, m->pa_evicted.erase(key), m->pa_by = kb;
            jb->urgent = i < m->pf_defer_from;  // STBL_PF_DEFER_FROM: the likeliest land at once
            const int ns = m->nur_n && m->nur_pf && nur_fits(m, layer, jb->e) ? nur_take(m) : -1;
            if (ns >= 0) {  // STBL_NURSERY
                jb->nur = true, jb->slot = ns;
                NurSlot &x = nur_assign(m, ns, layer, jb->e, 0);
                expert_pieces(m, layer, jb->e, x.base, jb->ps, m->pf_piece ? m->pf_piece : kPiece, &x);
                m->nur_stat[1]++;
            } else {
                if (m->nur_n && m->nur_pf) m->nur_stat[6]++;
                const int slot = take_slot(m);
                jb->slot = slot;
                expert_pieces(m, layer, jb->e, m->ec.mem + (uint64_t)slot * m->ec.slot_bytes, jb->ps, m->pf_piece ? m->pf_piece : kPiece);
                m->ec.lru.push_front(key);
                m->ec.where[key] = {slot, m->ec.lru.begin()};
            }
            m->pa_by = -1;
            m->pf_jobs[key] = jb;
            for (int pc = 0; pc < (int)jb->ps.size(); pc++) (bg ? m->pf_bg : m->pf_queue).emplace_back(jb, pc);
            m->pf[0]++;
            trace_ev(m, 'P', layer, jb->e);
            if (jb->bk >= 0) trace_ev(m, 'q', layer, jb->bk);
        }
    };
    auto prefetch_next = [&] {
        if (pred_due) make_pred();
        if (m->prefetch > 0 && m->pred_layer == il + 1) {
            std::lock_guard<std::mutex> lk(m->pf_mu);
            const bool thresh1 = (m->pr[1].rank > 0 && m->pf_thresh > 0) || m->pf_prob > 0;
            const int cap1 = thresh1 || !m->oracle.empty() || n > 1 && m->pf_verify <= 0 ? (int)m->pred.size()
                             : n == 1 ? m->prefetch : m->pf_verify;
            issue(il + 1, m->pred, cap1);
            if (m->ur && m->pf_bgn > 0) issue(il + 1, m->pred, cap1 + m->pf_bgn, cap1, true);
            if (ahead2 && m->prefetch2 > 0) {
                const bool thresh2 = (learned2 && m->pf_thresh > 0) || m->pf2_prob > 0;
                const std::vector<int> o3 =
                    !m->oracle.empty() ? oracle_set(m, il + 2, n)
                    : learned2 && m->pf_thresh > 0 ? likely(m, il + 2, s3, n, E, K, m->pf_thresh)
                    : m->pf2_prob > 0 ? prob_guess(m, 1, il + 2, s3, n, m->pf2_prob)
                              : interleave_topk(s3, learned2 ? zero : m->L[il + 2].bias_h, n, E, std::min(m->prefetch2, E));
                issue(il + 2, o3, thresh2 || !m->oracle.empty() || n == 1 || m->pf_verify <= 0 ? (int)o3.size() : m->pf_verify, 0,
                      m->ur && m->pf2_bg, 2);
            }
            m->pf_cv.notify_all();
            if (m->ur) m->ur->cv.notify_all();
        }
    };
    mark(m, T_READ);
    trace_ev(m, 'W', il, 0);
    const auto tw = std::chrono::steady_clock::now();
    double pa_x = 0, pa_xp = 0;  // STBL_PF_ADAPT: pieces this layer waits for (demand, the rest of prefetches)
    if (m->pf_adapt) {
        pa_x = (double)ps.size();
        for (auto &jb : pending)
            if (jb) pa_xp += (double)(jb->ps.size() - std::min<size_t>(jb->ps.size(), (size_t)jb->done.load()));
    }
    if (m->pf_defer) {  // the GPU is idle once the work queued so far is done, until the reads are in
        CK(cudaEventRecord(m->idle_ev, m->st));
        m->gpu_wait = 1;
        m->ur->cv.notify_all();
    }
    const bool early = m->ur && m->pf_early && !spf;
    bool sp_done = false;
    if (m->nur_n) CK(cudaEventRecord(m->nur_ev, m->st));  // the GPU is idle once it has passed
    auto svc = [&] {  // STBL_NURSERY: promotions while the host waits (not while the guess runs)
        if (m->nur_n) nur_service(m, !spf || sp_done ? m->nur_ev : nullptr);
    };
    auto wait_reads = [&](UrWait &w) {
        while (w.left.load()) {
            launch_ready();
            svc();
            std::this_thread::yield();
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    };
    auto spec_issue = [&] {  // the guess's B most likely uncached experts of il + 1, ahead of the stale ones
        sp_done = true;
        if (float ms = 0; m->spec_stats && cudaEventElapsedTime(&ms, m->sp_t0, m->sp_t1) == cudaSuccess) m->sp_gpu_ms += ms, m->sp_gpu_n++;
        std::vector<int> g = spec_rank(m, il + 1, n);
        g.resize(std::min<size_t>(g.size(), m->spec_rule ? m->spec_cap : m->spec_pf));
        std::lock_guard<std::mutex> lk(m->pf_mu);
        if (!m->spec_stale)  // the stale-router guesses of il + 1 not started that this guess does not rank
            for (auto it = m->pf_jobs.begin(); it != m->pf_jobs.end();) {
                PfJob &jb = *it->second;
                int state = 0;
                if (jb.layer == il + 1 && !jb.spec && std::find(g.begin(), g.end(), jb.e) == g.end() &&
                    jb.state.compare_exchange_strong(state, 3)) {
                    job_unmap(m, it->first, jb, true);
                    m->pf[3]++, m->sp_use[4]++;
                    it = m->pf_jobs.erase(it);
                } else {
                    ++it;
                }
            }
        for (size_t gi = 0; gi < g.size(); gi++) {  // a stale-router prefetch of the same expert is adopted
            const int e = g[gi];
            const uint64_t key = (uint64_t)(il + 1) << 32 | (uint32_t)e;
            if (auto jb = m->pf_jobs.find(key); jb != m->pf_jobs.end()) {
                jb->second->spec = true;
                continue;
            }
            if (resident(m, key)) continue;
            issue(il + 1, std::vector<int>{e}, 1, 0, false, 1, (int)gi / std::max(n, 1));
            if (auto jt = m->pf_jobs.find(key); jt != m->pf_jobs.end()) jt->second->spec = true, m->sp_pf[2]++;  // not held back
        }
        m->pf_cv.notify_all();
        m->ur->cv.notify_all();
    };
    std::chrono::steady_clock::time_point q0;
    auto on_time = [&] {  // the guess's scores are in: its prefetches
        if (sp_done || cudaEventQuery(m->sp_t1) != cudaSuccess) return false;
        m->sp_pf[0]++, spec_issue(), trace_ev(m, 'G', il, 1);
        if (m->wave) wave_launch(m, il, n, order, routed_all, missing);
        if (m->spec_stats) m->sp_host_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count();
        if (m->spec_wait_auto) m->spec_wait = std::max(0.5f, m->spec_wait - 0.025f);  // on time: a little lower
        return true;
    };
    if (spf) {  // the demand pieces first; the guess's prefetches as soon as its scores are in
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        q0 = std::chrono::steady_clock::now();
        spec_launch(m, il, n, order, routed_all, missing);
        trace_ev(m, 'S', il, (int)std::min<long>(32767, std::chrono::duration_cast<std::chrono::microseconds>(
                                                               std::chrono::steady_clock::now() - q0).count()));
        while (w.left.load()) {
            if (!on_time()) {
                launch_ready();
                svc();
                std::this_thread::yield();
            }
        }
        if (!w.ok) throw std::runtime_error("expert read failed");
    } else if (early) {  // the demand pieces go first, the next layer's prefetches queue behind them
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        prefetch_next();
        wait_reads(w);
    } else if (m->nur_n) {
        UrWait w;
        uring_submit(m, ps, w, xe ? &per : nullptr, xe ? &per3 : nullptr);
        wait_reads(w);
    } else {
        read_pieces(m, ps);  // the GPU runs the kernels queued above meanwhile
    }
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() == 1)
            if (!(spf && m->spec_poll && on_time())) launch_ready(), svc(), std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    trace_ev(m, 'X', il, 0);
    if (m->pf_adapt && pa_x + pa_xp > 0)
        pa_fit(m, pa_x, pa_xp, pa_ahead, n > 1,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count());
    if (m->spec_stats && m->spec_pf > 0 && !m->spec && m->ur) {
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
        m->sp_gate[n > 1][gate]++, m->sp_gstall[n > 1][gate] += ms > 0.05, m->sp_gms[n > 1][gate] += ms;
    }
    m->gpu_wait = 0;
    const bool hold = spf && !sp_done && m->spec_hold && !m->spec_stale;  // STBL_SPEC_HOLD: the guess's prefetches only
    if (!early && (!spf || m->spec_stale || !sp_done) && !hold) prefetch_next();
    mark(m, T_EXPERT);
    run_experts(true);
    stbl_moe_sum(out, m->moe_eo, m->moe_out, n, K, c.dim, m->st);
    if (spf) {  // the next layer's front half reuses the guess's scratch buffers
        if (!sp_done) {
            if (m->spec_late) {
                CK(cudaEventSynchronize(m->sp_t1));
                m->sp_pf[1]++, spec_issue(), trace_ev(m, 'G', il, 0);
            } else {  // STBL_SPEC_LATE=0
                m->sp_drop++;
                if (hold) prefetch_next();
            }
            if (m->spec_wait_auto) m->spec_wait = std::min(12.f, m->spec_wait + 0.475f);  // late: higher (about 5% late)
        }
        CK(cudaStreamWaitEvent(m->st, m->sp_t1));
    }
    if (m->spec && il + 1 < c.layers) spec_after(m, il, n, out);
    if (pred_due) make_pred();  // a layer that issued only the stall-time guess's prefetches
    mark(m, T_HC);
}
