// A draft head's MoE layer through the core's expert cache (design 3.5 expert groups): GLM-5.3-Flash's MTP layer has the main
// layers' form (the same routing rule, segment table and ExpertOp) under an expert group of its own (layers + block). Its
// routed experts are looked up, read when missing and computed as moe() computes a layer's, the main model's hit and miss
// counts left as they were (the drafter keeps its own). No prefetch, look-ahead or stall-time guess: the draft is serial and
// short. DeepSeek's DSpark keeps its own loop (models/deepseek_v41/dspark.cu ds_moe). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/moe_sched.cu.

// Group g's (Layer l: router gate16 / gate_b / bias_h, segment table xs, ExpertOp xop) routed experts on the FFN input x [n][dim]
// with the shared FFN's output `shared` [n][dim] (the caller's, queued on m->st before) into out [n][dim] (op_sum).
// hits / misses: the group's cache lookups added.
void group_moe(stbl_model *m, int g, const Layer &l, const float *x, const float *shared, float *out, int n, uint64_t &hits,
               uint64_t &misses) {
    const Cfg &c = m->c;
    const int E = m->xg[g].experts, K = c.topk, XW = c.xw;
    if (XW != c.dim) throw std::runtime_error("group_moe: experts at another width than the model's");
    router_gemv(l, m->router, x, E, c.dim, n, m->st);
    route_scores(c.router, m->router, n * E, m->st);
    const std::vector<float> sc = to_host(m, m->router, n * E);  // syncs: no queued kernel still reads a slot a miss evicts
    const ExpertOp &xo = *l.xop;
    const bool two = xo.matrices == 2, onout = xo.at == WeightAt::kOnOutput;
    if (two) throw std::runtime_error("group_moe: two-matrix experts are not supported");
    xo.in_quant(m->moe_xq, x, n * XW, m->st);
    std::vector<std::vector<int>> order(n);
    std::vector<float> sum(n, 0.f), wk((size_t)n * K);
    for (int j = 0; j < n; j++) {
        order[j] = route_topk(c.router, sc.data() + (size_t)j * E, l.bias_h, E, K);
        sum[j] = route_sum(c.router, sc.data() + (size_t)j * E, order[j].data(), K);
        for (int i = 0; i < K; i++) wk[(size_t)j * K + i] = route_weight(c.router, sc[(size_t)j * E + order[j][i]], sum[j]);
    }
    std::vector<int> us;
    for (int j = 0; j < n; j++)
        for (int e : order[j])
            if (std::find(us.begin(), us.end(), e) == us.end()) us.push_back(e);
    std::vector<const uint8_t *> ew(us.size());
    m->ds_tick++;  // a new call: to_host synced the stream, so the slots the calls before read may be evicted again
    const uint64_t h0 = m->ec.hits, m0 = m->ec.misses;
    for (int e : us) {  // touched first so that a miss cannot evict one of them; use counts as moe() keeps them
        auto it = m->ec.where.find((uint64_t)g << 32 | (uint32_t)e);
        if (it != m->ec.where.end()) m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
        if (m->evs && it != m->ec.where.end()) evs_front(m, it->first, it->second.first);
        if (it != m->ec.where.end()) m->ds_use[it->second.first] = m->ds_tick;  // read by this call: take_slot skips it
        if (m->ev_tail > 0) m->ev_freq[(size_t)g * c.experts + e] += exp((ev_clock(m) - m->ev_pos0) / m->ev_half);
    }
    std::vector<Piece> ps;
    std::vector<std::shared_ptr<PfJob>> pending(us.size());
    for (size_t u = 0; u < us.size(); u++) expert(m, g, us[u], ps, &ew[u], &pending[u]);
    read_pieces(m, ps);
    for (auto &jb : pending) {
        if (!jb) continue;
        while (jb->state.load() == 1) std::this_thread::yield();
        if (jb->state.load() == 4) read_pieces(m, jb->ps);
    }
    hits += m->ec.hits - h0, misses += m->ec.misses - m0;
    m->ec.hits = h0, m->ec.misses = m0;
    const uint64_t up = l.xs.mat_at[1], down = l.xs.mat_at[2];
    for (size_t u0 = 0; u0 < us.size(); u0 += kMxBatch / 2) {
        const int ne = (int)std::min<size_t>(kMxBatch / 2, us.size() - u0);
        std::vector<const void *> w(2 * ne), wd(ne);
        std::vector<int> nc(2 * ne);
        std::vector<const float *> xs(2 * ne * 8), xd(ne * 8);
        std::vector<float *> y(2 * ne * 8), yd(ne * 8);
        std::vector<float> ws;
        int q = 0;
        for (int gg = 0; gg < ne; gg++) {
            const uint8_t *we = ew[u0 + gg];
            w[gg] = we, w[ne + gg] = we + up, wd[gg] = we + down;
            int col = 0;
            for (int j = 0; j < n; j++)
                for (int i = 0; i < K; i++) {
                    if (order[j][i] != us[u0 + gg]) continue;
                    ws.push_back(wk[(size_t)j * K + i]);
                    xs[gg * 8 + col] = xs[(ne + gg) * 8 + col] = m->moe_xq + (size_t)j * XW;
                    y[gg * 8 + col] = m->moe_g + (size_t)q * c.inter, y[(ne + gg) * 8 + col] = m->moe_u + (size_t)q * c.inter;
                    xd[gg * 8 + col] = m->moe_mid + (size_t)q * c.inter, yd[gg * 8 + col] = m->moe_eo + ((size_t)j * K + i) * XW;
                    col++, q++;
                }
            nc[gg] = nc[ne + gg] = col;
        }
        xo.gemv(m, w, nc.data(), xs.data(), y.data(), 2 * ne, c.inter, XW);
        for (int q0 = 0; q0 < q; q0 += kMxBatch) {
            const int cnt = std::min<int>(kMxBatch, q - q0);
            xo.act(m->moe_mid + (size_t)q0 * c.inter, m->moe_g + (size_t)q0 * c.inter, m->moe_u + (size_t)q0 * c.inter,
                   onout ? nullptr : ws.data() + q0, cnt, c.swiglu_limit, c.inter, false, m->st);
        }
        xo.mid_quant(m->moe_mid, q * c.inter, m->st);
        xo.gemv(m, wd, nc.data(), xd.data(), yd.data(), ne, XW, c.inter);
    }
    std::vector<int> ids;
    if (xo.sum_ids)
        for (const std::vector<int> &o : order) ids.insert(ids.end(), o.begin(), o.end());
    op_sum(xo, out, m->moe_eo, nullptr, shared, onout ? wk.data() : nullptr, ids.empty() ? nullptr : ids.data(), n, K, XW, m->st);
}
