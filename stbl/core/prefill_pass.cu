// split_engine.py: stbl/prefill.cuh lines 453-1157, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

// STBL_HEAD_SCREEN=1 and no logits asked for: the pass's last position through forward's screened head (the screen's copy,
// stbl_head_screen, the candidates' exact values; a count outside 1 .. the cap: the full head), its counts and top1 as forward's.
// x: the head's input [dim]. Returns the greedy token.
__attribute__((noinline)) int pf_screened(stbl_model *m, const float *x) {
    const Cfg &c = m->c;
    if (m->head6) stbl_gemv_mx6_n(m->logits, m->head6, x, (size_t)c.dim, c.vocab, c.dim, 1, m->st);
    else stbl_gemv_fp8w_n(m->logits, m->head8, m->head8_s, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    stbl_head_screen(m->hs_dev, m->logits, m->hs_c, m->head, x, c.vocab, c.dim, 1, kScreenCap, m->hs_scr, m->st);
    int hs[4];
    CK(cudaMemcpyAsync(hs, m->hs_dev, sizeof hs, cudaMemcpyDeviceToHost, m->st));
    CK(cudaStreamSynchronize(m->st));
    m->hs_counts.push_back(hs[1]);
    m->hs_fwd++;
    m->top1_n = 1;
    if (hs[1] >= 1 && hs[1] <= kScreenCap) {
        memcpy(&m->top1[0], &hs[2], 4);
        return hs[0];
    }
    m->hs_fallback++;
    stbl_gemv_bf16_n(m->logits, m->head, x, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    const std::vector<float> lg = to_host(m, m->logits, c.vocab);
    const int t = (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    m->top1[0] = lg[t];
    return t;
}

// One pass: positions m->pos .. m->pos + n - 1. Returns the greedy token after the last; logits (if given) its logits.
// rem_after / done_before: tokens of the enclosing prefill() call after / before this pass (for CED tail anchoring).
int pf_pass(stbl_model *m, PfState &p, const int *tokens, int n, float *logits_out, int rem_after = 0, int done_before = 0,
            int64_t prog_base = 0) {
    const Cfg &c = m->c;
    const int P0 = m->pos, S = p.sub, E = c.experts, K = c.topk;
    p.t_last = std::chrono::steady_clock::now();
    CK(cudaMemcpyAsync(p.tok_dev, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m->st));
    // a forward that threw left the recipe's host history (Engram) ahead of m->pos: cut it back before this pass appends
    m->recipe->quiesce(m);
    if (m->state.hist && m->state.hist->size() > (size_t)P0) m->state.hist->resize(P0);
    try {  // the stream's initial value, the recipe's row reads started
        m->recipe->pf_begin(m, p, tokens, n);
    } catch (...) {
        m->recipe->pf_end(m, p, false);
        throw;
    }
    // the expert pool: slots borrowed from the cache for the experts this prefill reads
    std::vector<int> pool_free;
    int pool_left = p.lazy ? p.pool_n : 0;  // STBL_PF_LAZY: slots still to take from the cache, one per read that needs it
    if (!p.lazy)
        for (int i = 0; i < p.pool_n; i++) pool_free.push_back(m->sp ? sp_take(m, m->sp->big) : take_slot(m));  // (pools: the largest slots)
    // STBL_PF_RETAIN: released pool slots whose expert is still intact (key, slot), the oldest first; reads take them
    // after the empty ones, and the ones left at the end join the cache (its least recently used end)
    struct Stale {
        uint64_t key;
        int slot;
        double use;  // its decayed use count over the pass (0: read ahead, not routed)
    };
    std::deque<Stale> stale;
    auto avail = [&] { return pool_free.size() + stale.size() + (size_t)pool_left; };
    std::unordered_map<uint64_t, std::pair<int, std::shared_ptr<PfReader::Job>>> pooled;  // key -> (slot, read)
    PfReader rd;
    rd.th = std::thread(pf_reader_loop, m, &rd);
    bool pf_remote = false;  // cluster support: this pass is split, so the worker computes the routed experts it holds
    auto queue_read = [&](int layer, int e, bool ahead) {  // false: no free slot
        const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
        if (pf_remote && cl_owns(m, layer, e)) return true;  // cluster support: the worker computes it
        if (pooled.count(key) || m->ec.where.count(key)) return true;
        if (!avail()) return false;
        int slot;
        if (!pool_free.empty()) {
            slot = pool_free.back();
            pool_free.pop_back();
        } else if (pool_left > 0) {
            slot = m->sp ? sp_take(m, m->sp->big) : take_slot(m);  // STBL_SLOT_POOLS: the largest slots, any expert of the pass fits
            pool_left--;
        } else {
            slot = stale.front().slot;
            stale.pop_front();
        }
        auto j = std::make_shared<PfReader::Job>();
        j->layer = layer, j->e = e, j->dst = m->ec.mem + (uint64_t)slot * m->ec.slot_bytes;
        pooled[key] = {slot, j};
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            (ahead ? rd.qp : rd.q).push_back(j);
        }
        rd.cv.notify_one();
        return true;
    };
    auto finish = [&] {
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            rd.stop = true;
            rd.q.clear(), rd.qp.clear();
        }
        rd.cv.notify_one();
        if (rd.th.joinable()) rd.th.join();
    };
    // STBL_PF_PROTECT: short incremental prefills on a warm cache skip forced keep/retain so tool-result bursts do not
    // evict hot decode experts or overwrite their decayed frequencies.
    const int64_t resident_n = (int64_t)m->ec.where.size();
    const bool pf_prot = p.protect > 0 && n <= p.protect && resident_n >= (int64_t)m->ec.slots * 3 / 4;
    const int eff_keep = pf_prot ? 0 : p.keep;
    const int eff_retain = pf_prot ? 0 : p.retain;
    // experts that stay cached (previous / this layer): 1 the last eff_keep positions route it, 2 STBL_PF_RETAIN picked it
    std::vector<char> keep_prev(E, 0), keep_cur(E, 0);
    std::vector<uint64_t> convert;                     // pooled experts of the previous layer that join the cache
    // STBL_PF_RETAIN: decayed use counts in ev_freq's units (each use weighted exp((pos - ev_pos0) / ev_half)), by expert of
    // the previous / this layer; the cold cached experts (below one use at the pass's first position), coldest first; the
    // slots left to share out; per routed (layer, expert) its last position, for the LRU order at the end
    const int64_t C0 = P0 + m->ev_off;  // the eviction clock at P0
    if (m->ev_tail > 0 && (C0 + n - m->ev_pos0) / m->ev_half > 600) {  // as moe() rebases
        const double f = exp(-(C0 - m->ev_pos0) / m->ev_half);
        for (double &v : m->ev_freq) v *= f;
        m->ev_pos0 = C0;
    }
    std::vector<double> use_prev(E, 0.0), use_cur(E, 0.0);
    std::vector<std::pair<double, uint64_t>> cold;
    size_t cold_next = 0;
    const double thr = exp((C0 - m->ev_pos0) / m->ev_half);
    if (eff_retain && m->ev_tail > 0) {
        for (auto &kv : m->ec.where) {
            const double f = m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first];
            if (f < thr) cold.push_back({f, kv.first});
        }
        std::sort(cold.begin(), cold.end());
    }
    int64_t share = eff_retain ? (int64_t)m->free_slots.size() + (m->ec.slots - m->next_slot) + (int64_t)cold.size() : 0;
    int64_t share0 = share, read_all = 0, kept_all = 0;  // the slots at the start; for the log: the pooled experts, those kept
    std::vector<int> lu_all;  // STBL_PF_RETAIN=2: last positions of the layers' read experts so far
    std::vector<std::pair<int, uint64_t>> last_use;  // (last position, key)
    // a slot without displacing a used expert: free, never used, or a cold expert's (dropped); -1 if none
    auto spare = [&]() -> int {
        if (m->sp) {  // STBL_SLOT_POOLS: the largest slots only (the pool's), free or a cold expert's
            if (const int s = sp_free(m, m->sp->big); s >= 0) return s;
        } else if (!m->free_slots.empty()) {
            const int s = m->free_slots.back();
            m->free_slots.pop_back();
            return s;
        }
        if (m->next_slot < m->ec.slots) return m->next_slot++;
        while (cold_next < cold.size()) {
            const uint64_t key = cold[cold_next++].second;
            auto w = m->ec.where.find(key);
            if (w == m->ec.where.end() || m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] >= thr) continue;  // gone or used
            if (m->sp && m->sp->of_unit(w->second.first) != m->sp->big) continue;  // STBL_SLOT_POOLS: not of the largest slots
            trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
            const int s = w->second.first;
            m->ec.lru.erase(w->second.second);
            m->ec.where.erase(w);
            if (m->evs) evs_drop(m, key);
            return s;
        }
        return -1;
    };
    // a pooled expert joins the cache (its slot leaves the pool; the pool gets a spare slot or, for an expert of the last
    // p.keep positions, one from the cache's least recently used end); `use`: its decayed use count over the pass
    auto adopt = [&](uint64_t key, int how, double use) {
        auto it = pooled.find(key);
        int s = eff_retain ? spare() : -1;
        if (s < 0 && how == 2) return;  // no room: it goes with the pool
        if (s < 0) s = m->sp ? sp_take(m, m->sp->big) : take_slot(m);
        m->ec.lru.push_front(key);
        m->ec.where[key] = {it->second.first, m->ec.lru.begin()};
        if (m->evs) evs_front(m, key, it->second.first);
        if (m->ev_tail > 0)
            m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] += eff_retain ? use : exp((ev_clock(m) + n - m->ev_pos0) / m->ev_half);
        pooled.erase(it);
        pool_free.push_back(s);
    };
    std::vector<float> dbg_x;  // STBL_DUMP_MOE: the layer's router inputs
    int split = n;  // cluster support (core/cluster_pf.cu): rows [split, n) are the worker's
    int last_moe_layer = -1;
    int ced_l = -1, ced_w = 0, ced_floor = 0, ced_j0 = 0;
    bool ced_on = false;
    auto layer_j0 = [&](int layer) { return (ced_on && layer >= ced_l) ? ced_j0 : 0; };
    try {
        split = cl_pf_begin(m, p, n);  // (inside: a link that fails here fails this prefill, not the process)
        pf_remote = split < n;
        ced_l = (split == n && !p.dump && !m->dump_moe && !m->dump_attn) ? m->recipe->pf_ced_layer(m) : -1;
        ced_w = ced_l >= 0 ? m->recipe->pf_ced_window(m) : 0;
        const int n_total = done_before + n + rem_after;
        ced_on = ced_l >= 0 && ced_w > 0 && n_total > ced_w;
        ced_floor = ced_on ? (P0 + n + rem_after - ced_w) : 0;
        ced_j0 = ced_on ? std::max(0, std::min(n, ced_floor - P0)) : 0;
        for (int il = 0; il < c.layers; il++) {
            Layer &l = m->L[il];
            pff_layer(m);  // STBL_PF_FAST
            const int j_begin = layer_j0(il), n_act = n - j_begin;
            const int nx_j0 = (il + 1 < c.layers) ? layer_j0(il + 1) : n;
            p.ced_win_floor = (ced_on && il >= ced_l) ? ced_floor : 0;
            const bool sp = split < n && l.kind == LayerKind::kMoE;
            // ---- stage 1, sub-chunk by sub-chunk: the recipe's front half (the FFN input into p.xn), the routers, its shared FFN
            m->recipe->pf_layer(m, p, il, n);
            if (ced_on && il == ced_l && j_begin > 0) m->recipe->pf_ced_kv(m, p, il, j_begin, n);
            if (n_act == 0) {  // CED encoder-only pass: global KV written, remaining decoder layers skipped
                pf_sync(m, p);
                break;
            }
            if (sp) cl_pf_export(m, p, il, n);
            for (int j0 = j_begin; j0 < n; j0 += S) {
                const int sn = std::min(S, n - j0);
                if (sp && j0 >= split) {  // the worker's rows: only the draft head's view of their input here
                    if (m->drafter && j0 + sn > m->drafter->pf_first_row(n)) {
                        m->recipe->pf_input(m, p, il, j0, sn, n);
                        m->drafter->pf_layer_input(m, p, il, j0, sn, n);
                    }
                    continue;
                }
                m->recipe->pf_input(m, p, il, j0, sn, n);
                if (m->drafter) m->drafter->pf_layer_input(m, p, il, j0, sn, n);
                m->recipe->pf_front(m, p, il, j0, sn, n);
                if (sp) cl_pf_stash(m, p, j0, sn);  // cluster support: the worker's routed experts read this row's input too
                if (l.kind == LayerKind::kDense) {  // its FFN instead of the routers and the shared FFN
                    m->recipe->pf_dense(m, p, il, j0, sn);
                    continue;
                }
                if (m->dump_moe) {
                    const std::vector<float> xh = to_host(m, p.xn, sn * c.dim);
                    dbg_x.insert(dbg_x.end(), xh.begin(), xh.end());
                }
                const bool want_nx = (il + 1 < c.layers && j0 + sn > nx_j0);
                if (want_nx && l.gate16 && m->L[il + 1].gate16 &&
                    stbl_pf_sm121_bf16_gemm2(p.router, l.gate16, p.router2, m->L[il + 1].gate16, p.xn, E, c.dim, sn, m->st)) {
                    route_scores(c.router, p.router, sn * E, m->st);
                    CK(cudaMemcpyAsync(p.scores_h + (size_t)j0 * E, p.router, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                    CK(cudaMemcpyAsync(p.scores2_h + (size_t)j0 * E, p.router2, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                } else {
                    if (l.gate16) {
                        if (!stbl_pf_sm121_bf16_gemm(p.router, l.gate16, p.xn, E, c.dim, sn, m->st))
                            stbl_pf_strided(p.router, l.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    } else {
                        stbl_pf_strided(p.router, l.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    }
                    route_scores(c.router, p.router, sn * E, m->st);
                    CK(cudaMemcpyAsync(p.scores_h + (size_t)j0 * E, p.router, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                    if (want_nx) {  // the next layer's router on this input: which of its experts to read ahead
                        const Layer &nx = m->L[il + 1];
                        if (nx.gate16) {
                            if (!stbl_pf_sm121_bf16_gemm(p.router2, nx.gate16, p.xn, E, c.dim, sn, m->st))
                                stbl_pf_strided(p.router2, nx.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                        } else {
                            stbl_pf_strided(p.router2, nx.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                        }
                        CK(cudaMemcpyAsync(p.scores2_h + (size_t)j0 * E, p.router2, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                    }
                }
                pf_mark(m, p, 9);
                m->recipe->pf_shared(m, p, il, j0, sn);
            }
            if (sp) cl_pf_import(m, p, il, n, split);
            pf_write_state(m, p, il, n, j_begin);
            pf_sync(m, p);  // the router scores are on the host
            m->ds_tick++;  // the kernels of the layers before have run: their cached experts may be evicted again
            pf_mark(m, p, 5);
            if (l.kind == LayerKind::kDense) {  // (only before the first MoE layer: no pooled experts yet) the recipe's back half
                for (int j0 = j_begin; j0 < n; j0 += S) {
                    const int sn = std::min(S, n - j0);
                    CK(cudaMemcpyAsync(p.sub_out, p.shared + (size_t)j0 * c.dim, (size_t)sn * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    m->recipe->pf_back(m, p, il, j0, sn);
                }
                m->recipe->pf_layer_end(m, p, il);
                pf_mark(m, p, 4);
                continue;
            }
            // ---- stage 2: routing, the routed experts by expert, the sum and hc_post
            last_moe_layer = il;
            const Layer &L = l;
            std::vector<std::vector<std::pair<int, int>>> by(E);  // expert -> (position, rank)
            std::vector<int> routes;
            std::vector<int> pids;  // ExpertOp::sum_ids: every position's routed experts [n][K]
            std::vector<float> wpair((size_t)n * K);
            keep_prev.swap(keep_cur);
            std::fill(keep_cur.begin(), keep_cur.end(), 0);
            // STBL_PF_PAR: every position's top k first, on several threads (the same lists)
            const std::vector<float> *bvl = p.vl_mask.empty() ? nullptr : m->recipe->pf_bias_vl(m, il);
            std::vector<int> tops;
            if (p.par > 1 && n_act >= 256) {
                tops.resize((size_t)n_act * K);
                pf_par(p.par, n_act, [&](int k) {
                    const int j = j_begin + k;
                    const std::vector<float> &bh = (bvl && p.vl_mask[j]) ? *bvl : L.bias_h;
                    const std::vector<int> o = route_topk(c.router, p.scores_h + (size_t)j * E, bh, E, K);
                    std::copy(o.begin(), o.end(), tops.begin() + (size_t)k * K);
                });
            }
            for (int j = j_begin; j < n; j++) {
                const float *sc = p.scores_h + (size_t)j * E;
                const std::vector<float> &bh = (bvl && p.vl_mask[j]) ? *bvl : L.bias_h;
                const std::vector<int> order = p.par > 1 && n_act >= 256
                                                   ? std::vector<int>(tops.begin() + (size_t)(j - j_begin) * K, tops.begin() + (size_t)(j - j_begin + 1) * K)
                                                   : route_topk(c.router, sc, bh, E, K);
                if (j >= n - eff_keep)
                    for (int e : order) keep_cur[e] = 1;
                const float sum = route_sum(c.router, sc, order.data(), K);
                if (m->dump_moe) routes.insert(routes.end(), order.begin(), order.end());
                if (L.xop->sum_ids) pids.insert(pids.end(), order.begin(), order.end());
                for (int i = 0; i < K; i++) {
                    wpair[(size_t)j * K + i] = route_weight(c.router, sc[order[i]], sum);
                    by[order[i]].push_back({j, i});
                }
            }
            if (m->dump_moe) {
                pf_dump_bf16(m, m->dump_moe, il, n, P0, nullptr, routes.data(), K, &dbg_x);
                dbg_x.clear();
            }
            use_prev.swap(use_cur);
            for (int e = 0; e < E; e++) {  // one use per 8-position forward of the decode path (positions P0 + 8 f ..)
                use_cur[e] = 0.0;
                for (size_t t = 0, f = ~(size_t)0; t < by[e].size(); t++)
                    if ((size_t)by[e][t].first / kMaxPos != f) {
                        f = by[e][t].first / kMaxPos;
                        use_cur[e] += exp((C0 + (double)f * kMaxPos - m->ev_pos0) / m->ev_half);
                    }
                if (eff_retain && !by[e].empty()) last_use.push_back({by[e].back().first, (uint64_t)il << 32 | (uint32_t)e});
            }
            // the previous layer's pool slots are free (its kernels ran before the sync above), except reads in flight
            convert.clear();
            for (auto it = pooled.begin(); it != pooled.end();) {
                const int layer = (int)(it->first >> 32);
                if (layer == il - 1 && keep_prev[(uint32_t)it->first] && it->second.second->done.load() == 1) {
                    convert.push_back(it->first);
                    ++it;
                } else if (layer < il && it->second.second->done.load() != 0) {
                    if (eff_retain && it->second.second->done.load() == 1)
                        stale.push_back({it->first, it->second.first, layer == il - 1 ? use_prev[(uint32_t)it->first] : 0.0});
                    else pool_free.push_back(it->second.first);
                    it = pooled.erase(it);
                } else {
                    ++it;
                }
            }
            std::vector<int> need;  // routed experts, the most used first
            for (int e = 0; e < E; e++)
                if (!by[e].empty()) need.push_back(e);
            std::stable_sort(need.begin(), need.end(), [&](int a, int b) { return by[a].size() > by[b].size(); });
            std::vector<const uint8_t *> wslot(E, nullptr);
            std::vector<std::shared_ptr<PfReader::Job>> wjob(E);
            std::vector<char> ran(E, 0);  // a short pool's batches: experts already run (and their pool slots freed)
            const ExpertOp &xo = *L.xop;
            // work items: an expert's (position, rank) pairs in slices of at most 2048, so no item outgrows the pair buffers
            const bool async_pipe = stbl_pf_sm121_moe() && strcmp(m->recipe->name(), "deepseek_v41") == 0 && !p.dump;
            cudaEvent_t ev_copy[2] = {nullptr, nullptr};
            if (async_pipe) {
                CK(cudaEventCreateWithFlags(&ev_copy[0], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&ev_copy[1], cudaEventDisableTiming));
            }
            struct EvGuard {
                cudaEvent_t *ev;
                ~EvGuard() {
                    if (ev[0]) cudaEventDestroy(ev[0]);
                    if (ev[1]) cudaEventDestroy(ev[1]);
                }
            } ev_guard{ev_copy};
            int pipe_no = 0;
            auto run = [&](const std::vector<int> &es) {
                std::vector<std::tuple<int, int, int>> items;  // expert, first pair, pairs
                for (int e : es)
                    for (int a0 = 0; a0 < (int)by[e].size(); a0 += 2048) items.emplace_back(e, a0, std::min<int>(2048, (int)by[e].size() - a0));
                for (size_t a = 0; a < items.size();) {
                    std::vector<std::tuple<int, int, int>> grp;
                    int np = 0, widest = 0;
                    while (a < items.size() && grp.size() < 64 && np + std::get<2>(items[a]) <= p.pairs_cap) {
                        np += std::get<2>(items[a]);
                        widest = std::max(widest, std::get<2>(items[a]));
                        grp.push_back(items[a++]);
                    }
                    const auto tw = std::chrono::steady_clock::now();
                    for (auto &it : grp) {
                        const int e = std::get<0>(it);
                        if (wjob[e]) {
                            while (wjob[e]->done.load() == 0) std::this_thread::yield();
                            if (wjob[e]->done.load() == 2) throw std::runtime_error("expert read failed");
                        }
                    }
                    if (p.timing) p.read_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
                    int slot = 0;
                    if (async_pipe) {
                        slot = pipe_no & 1;
                        if (pipe_no >= 2) CK(cudaEventSynchronize(ev_copy[slot]));
                    } else {
                        CK(cudaStreamSynchronize(m->st));  // the pinned pair arrays are rewritten
                        p.mats_used = 0;
                    }
                    int *xi_h = p.xi_h + (size_t)slot * p.pairs_cap;
                    int *yi_h = p.yi_h + (size_t)slot * p.pairs_cap;
                    float *wts_h = p.wts_h + (size_t)slot * p.pairs_cap;
                    // the pairs: input row (position), output row (position * K + rank), routing weight; the ExpertOp's batch
                    std::vector<const uint8_t *> gslot;
                    std::vector<int> gq0, gcnt;
                    int q = 0;
                    for (auto &[e, a0, cnt] : grp) {
                        gslot.push_back(wslot[e]), gq0.push_back(q), gcnt.push_back(cnt);
                        for (int t = a0; t < a0 + cnt; t++) {
                            const auto [j, i] = by[e][t];
                            xi_h[q] = j, yi_h[q] = j * K + i, wts_h[q] = wpair[(size_t)j * K + i];
                            q++;
                        }
                    }
                    CK(cudaMemcpyAsync(p.xi, xi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.yi, yi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.wts, wts_h, q * sizeof(float), cudaMemcpyHostToDevice, m->st));
                    if (async_pipe) {
                        CK(cudaEventRecord(ev_copy[slot], m->st));
                        pipe_no++;
                    }
                    const ExpertBatch b{(int)grp.size(), widest, q, gslot.data(), gq0.data(), gcnt.data()};
                    xo.batch(m, p, L.xs, b, c.swiglu_limit, m->st);
                }
            };
            // the pool cannot take this layer's next missing expert (small caches: pool_n = slots / 4): 1 the previous layer's
            // experts that join the cache join it now (this layer's cached experts touched first: none is evicted), the read-ahead
            // not started is dropped; 2 this layer's experts with a slot are run and their pool slots freed, then the reads in
            // flight are waited for and freed. Slower, and the cache keeps other experts after the prefill than with a large pool.
            auto make_room = [&](int e) {
                p.short_free++;
                for (int x : need)
                    if (auto w = m->ec.where.find((uint64_t)il << 32 | (uint32_t)x); w != m->ec.where.end())
                        m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, w->second.second), m->ds_use[w->second.first] = m->ds_tick;
                if (m->evs)
                    for (int x : need)
                        if (auto w = m->ec.where.find((uint64_t)il << 32 | (uint32_t)x); w != m->ec.where.end()) evs_front(m, w->first, w->second.first);
                for (uint64_t key : convert) {
                    adopt(key, keep_prev[(uint32_t)key], use_prev[(uint32_t)key]);
                    if (auto it = pooled.find(key); it != pooled.end()) {  // no room in the cache: back to the pool (its kernels ran)
                        if (eff_retain) stale.push_back({key, it->second.first, use_prev[(uint32_t)key]});
                        else pool_free.push_back(it->second.first);
                        pooled.erase(it);
                    }
                }
                convert.clear();
                std::deque<std::shared_ptr<PfReader::Job>> qp;
                {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    qp.swap(rd.qp);
                }
                for (auto &j : qp)
                    if (auto it = pooled.find((uint64_t)j->layer << 32 | (uint32_t)j->e); it != pooled.end() && it->second.second == j)
                        pool_free.push_back(it->second.first), pooled.erase(it);
                if (queue_read(il, e, false)) return;
                p.short_batch++;
                std::vector<int> got;
                for (int x : need)
                    if (x != e && wslot[x] && !ran[x]) got.push_back(x);
                run(got);
                CK(cudaStreamSynchronize(m->st));
                for (int x : got) {
                    ran[x] = 1;
                    if (!wjob[x]) continue;  // cached
                    auto it = pooled.find((uint64_t)il << 32 | (uint32_t)x);
                    pool_free.push_back(it->second.first);
                    pooled.erase(it);
                    wjob[x] = nullptr;  // (not kept in the cache)
                }
                for (auto it = pooled.begin(); it != pooled.end();) {  // the other layers' reads: landed or in flight
                    if ((int)(it->first >> 32) == il) {
                        ++it;
                        continue;
                    }
                    while (it->second.second->done.load() == 0) std::this_thread::yield();
                    pool_free.push_back(it->second.first);
                    it = pooled.erase(it);
                }
                if (!queue_read(il, e, false))
                    throw std::runtime_error("prefill expert pool too small: " + std::to_string(p.pool_n) + " slots (a quarter of the expert " +
                                             "cache's " + std::to_string(m->ec.slots) + "); it needs at least 1: a larger " +
                                             "STBL_CACHE_MAX_GIB, or STBL_PREFILL_LAYERWISE=0");
            };
            std::vector<int> rem;  // cluster support: the worker's experts among them
            for (int e : need) {
                const uint64_t key = (uint64_t)il << 32 | (uint32_t)e;
                if (sp && cl_owns(m, il, e)) {
                    rem.push_back(e), ran[e] = 1;
                    continue;
                }
                auto it = m->ec.where.find(key);
                if (it != m->ec.where.end()) {
                    m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
                    if (m->evs) evs_front(m, key, it->second.first);
                    m->ds_use[it->second.first] = m->ds_tick;  // read by this layer's kernels: take_slot skips it (pool, adopt)
                    wslot[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                    m->ec.hits++;
                    if (eff_retain && m->ev_tail > 0) m->ev_freq[(size_t)il * E + e] += use_cur[e];  // (now not cold)
                    continue;
                }
                auto pq = pooled.find(key);  // read ahead and still queued: now a demand read
                if (pq != pooled.end() && pq->second.second->done.load() == 0) {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    auto f = std::find(rd.qp.begin(), rd.qp.end(), pq->second.second);
                    if (f != rd.qp.end()) rd.qp.erase(f), rd.q.push_back(pq->second.second);
                }
                if (!queue_read(il, e, false)) make_room(e);
                auto &pe = pooled[key];
                wslot[e] = m->ec.mem + (uint64_t)pe.first * m->ec.slot_bytes;
                wjob[e] = pe.second;
                m->ec.misses++;
            }
            // after this layer's cached experts were touched: none is evicted
            for (uint64_t key : convert) adopt(key, keep_prev[(uint32_t)key], use_prev[(uint32_t)key]);
            if (eff_retain) {  // this layer's share of the spare slots: its read experts with the highest use counts
                std::vector<int> cand;
                int kept = 0;
                for (int e : need) {
                    if (!wjob[e]) continue;  // cached already
                    if (keep_cur[e]) kept++;
                    else cand.push_back(e);
                }
                const int rest = c.layers - il;  // this layer and the later ones
                read_all += kept + (int64_t)cand.size();
                int64_t take;
                if (eff_retain == 2) {  // by last use over all layers: the newest last uses that the slots hold
                    for (int e : need)
                        if (wjob[e]) lu_all.push_back(by[e].back().first);
                    std::sort(lu_all.begin(), lu_all.end(), std::greater<int>());
                    // the last-use threshold at which the layers so far, scaled to all layers, fill the slots
                    const size_t k = (size_t)((double)share0 * (il + 1) / c.layers);
                    const int T = k < lu_all.size() ? lu_all[k] : -1;  // keep last uses above T
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return by[a].back().first > by[b].back().first; });
                    take = 0;
                    while (take < (int64_t)cand.size() && by[cand[take]].back().first > T) take++;
                    take = std::min<int64_t>(take, std::max<int64_t>(0, share - kept));
                } else {  // an even share of the slots (or what the later layers will not need), by use count
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_cur[a] > use_cur[b]; });
                    const int64_t future = (int64_t)((double)read_all / (il + 1) * (rest - 1));
                    const int64_t quota = std::max<int64_t>(0, std::max(share / rest, share - future) - kept);
                    take = std::min<int64_t>(quota, (int64_t)cand.size());
                }
                for (int i = 0; i < (int)take; i++) keep_cur[cand[i]] = 2;
                share -= kept + take;
                kept_all += kept + take;
            }
            // read ahead: the next layer's experts that its router, on this layer's FFN input, puts in some position's top
            // K, by how many positions do (only while the pool has room for them besides this layer's); in a long pass every
            // uncached expert of the next two layers, while the pool has room
            const int nx_n = n - nx_j0;
            const int nx2_n = (il + 2 < c.layers) ? n - layer_j0(il + 2) : 0;
            if (il + 1 < c.layers && p.ahead > 0 && nx_n >= p.ahead) {
                const int ra_j0 = std::max(j_begin, nx_j0), ra_n = n - ra_j0;
                std::vector<int> cnt(E, 0);
                const std::vector<float> *bvl_nx = p.vl_mask.empty() ? nullptr : m->recipe->pf_bias_vl(m, il + 1);
                const std::vector<float> &nx_bh0 = m->L[il + 1].bias_h;
                if (p.par > 1 && ra_n >= 256) {
                    std::vector<std::atomic<int>> ac(E);
                    pf_par(p.par, ra_n, [&](int k) {
                        const int j = ra_j0 + k;
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, K)) ac[e].fetch_add(1, std::memory_order_relaxed);
                    });
                    for (int e = 0; e < E; e++) cnt[e] = ac[e].load();
                } else {
                    for (int j = ra_j0; j < n; j++) {
                        const std::vector<float> &bh = (bvl_nx && p.vl_mask[j]) ? *bvl_nx : nx_bh0;
                        for (int e : top_k(p.scores2_h + (size_t)j * E, bh, E, K)) cnt[e]++;
                    }
                }
                std::vector<int> o(E);
                std::iota(o.begin(), o.end(), 0);
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                if (p.all_n > 0 && nx_n >= p.all_n) {
                    for (int e : o)
                        if (!avail() || !queue_read(il + 1, e, true)) break;
                    for (int e = 0; e < E && il + 2 < c.layers && nx2_n >= p.all_n; e++)
                        if (!avail() || !queue_read(il + 2, e, true)) break;
                } else {
                    for (int e : o)
                        if (!cnt[e] || (int)avail() <= E || !queue_read(il + 1, e, true)) break;
                }
            }
            pf_mark(m, p, 6);
            if (!rem.empty()) cl_pf_exp_send(m, p, il, split, rem, by, wpair);
            // experts already in place first, then the rest in read order
            std::vector<int> ready, later;
            for (int e : need)
                if (!ran[e]) (wjob[e] && wjob[e]->done.load() == 0 ? later : ready).push_back(e);
            run(ready);
            pf_mark(m, p, 7);
            run(later);
            if (!rem.empty()) cl_pf_exp_recv(m, p, il);
            pf_mark(m, p, 7);
            // the experts' sum with the shared FFN's output, then the recipe's back half (the stream for the next layer)
            for (int j0 = j_begin; j0 < n; j0 += S) {
                const int sn = std::min(S, n - j0);
                const float *wo = L.xop->at == WeightAt::kOnOutput ? wpair.data() + (size_t)j0 * K : nullptr;  // kOnOutput
                const int *ids = pids.empty() ? nullptr : pids.data() + (size_t)j0 * K;
                if (c.xw == c.dim && !wo && !ids &&
                    m->recipe->pf_moe_back(m, p, il, j0, sn, p.eo + (size_t)j0 * K * c.xw, p.shared + (size_t)j0 * c.dim, K)) {
                    continue;
                }
                if (c.xw == c.dim) {
                    op_sum(*l.xop, p.sub_out, nullptr, p.eo + (size_t)j0 * K * c.xw, p.shared + (size_t)j0 * c.dim, wo, ids, sn, K, c.xw, m->st);
                } else {  // LatentMoE: the sum at the experts' width, then the recipe's combine (as moe_sum and expert_combine)
                    op_sum(*l.xop, p.lat, nullptr, p.eo + (size_t)j0 * K * c.xw, nullptr, wo, ids, sn, K, c.xw, m->st);
                    m->recipe->pf_combine(m, p, il, j0, sn);
                }
                m->recipe->pf_back(m, p, il, j0, sn);
            }
            m->recipe->pf_layer_end(m, p, il);
            pf_mark(m, p, 11);
            m->pf_prog.store(prog_base + (int64_t)done_before + (int64_t)n * (il + 1) / c.layers, std::memory_order_relaxed);
        }
        p.ced_win_floor = 0;
    } catch (...) {
        p.ced_win_floor = 0;
        if (split < n) cl_pf_end(m, P0, n, false);
        finish();
        m->recipe->pf_end(m, p, false);
        throw;
    }
    finish();
    m->recipe->pf_end(m, p, true);
    if (last_moe_layer >= 0) {
        for (int e = 0; e < E; e++) {  // the last layer's kept experts
            const uint64_t key = (uint64_t)last_moe_layer << 32 | (uint32_t)e;
            auto it = pooled.find(key);
            if (keep_cur[e] && it != pooled.end() && it->second.second->done.load() == 1) adopt(key, keep_cur[e], use_cur[e]);
        }
    }
    // the pool's slots go back to the cache holding what they hold (the least recently used end), the rest free
    for (auto &kv : pooled) {
        if (kv.second.second->done.load() == 1) {
            m->ec.lru.push_back(kv.first);
            m->ec.where[kv.first] = {kv.second.first, std::prev(m->ec.lru.end())};
            if (m->evs) evs_back(m, kv.first, kv.second.first);
            if (eff_retain && m->ev_tail > 0 && (int)(kv.first >> 32) == last_moe_layer)  // the last layer's: its use counts
                m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first] += use_cur[(uint32_t)kv.first];
        } else {
            m->free_slots.push_back(kv.second.first);
        }
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) {  // the pool's leftovers: the oldest at the very end
        m->ec.lru.push_back(it->key);
        m->ec.where[it->key] = {it->slot, std::prev(m->ec.lru.end())};
        if (m->evs) evs_back(m, it->key, it->slot);
        if (m->ev_tail > 0) m->ev_freq[(size_t)(it->key >> 32) * E + (uint32_t)it->key] += it->use;
    }
    if (eff_retain) {  // the pass's cached experts in the LRU order of their last use (the newest at the front), as the decode path
        std::stable_sort(last_use.begin(), last_use.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (auto &[pos, key] : last_use)
            if (auto w = m->ec.where.find(key); w != m->ec.where.end()) {
                m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, w->second.second);
                if (m->evs) evs_front(m, key, w->second.first);
            }
    }
    for (int s : pool_free) m->free_slots.push_back(s);
    if (p.timing) {
        fprintf(stderr, "stbl: prefill reads %lu experts (%.1f GB), host waits for them %.2fs\n", (unsigned long)rd.reads,
                rd.reads * (double)m->ec.slot_bytes / 1e9, p.read_wait);
        p.read_wait = 0;
    }
    if (eff_retain)
        fprintf(stderr, "stbl: prefill of %d positions keeps %ld of the %ld experts it read (%ld spare slots, %zu of them cold), "
                "%zu more left in the pool\n", n, (long)kept_all, (long)read_all, (long)share0, cold.size(), stale.size());
    else if (pf_prot)
        fprintf(stderr, "stbl: prefill of %d positions: hot cache protected (STBL_PF_PROTECT=%d, %lld resident)\n", n, p.protect,
                (long long)resident_n);
    const int final_n_act = n - layer_j0(c.layers - 1);
    int ret_tok = -1;
    if (final_n_act > 0) {
        // the logits of the last position
        m->recipe->pf_final(m, p, n - 1);  // the output head's input into p.xn
        const int scr = m->head_screen == 1 && !logits_out ? pf_screened(m, p.xn) : -1;  // STBL_HEAD_SCREEN, no logits asked for
        std::vector<float> lg;
        if (scr < 0) {
            stbl_gemv_bf16_n(m->logits, m->head, p.xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
            lg = to_host(m, m->logits, c.vocab);
            if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
        }
        ret_tok = scr >= 0 ? scr : (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    // positions done; the drafter's state of them (DSpark: the draft windows of the last positions)
    m->undo.clear(), m->undo_used = 0, m->batch_n = 0;
    m->rec_pend = 0;  // kRecurrent: the pass folded the last forward's positions and committed its own
    if (m->drafter) m->drafter->pf_end_act(m, p, n, final_n_act);
    if (split < n) cl_pf_end(m, P0, n, true);  // cluster support: the worker's sequence moves with the head's
    m->pos = P0 + n;
    m->batch_pos0 = m->pos;
    return ret_tok;
}

int prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    PfState *p = m->lwp;
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
    const int64_t prog0 = m->pf_prog.load(std::memory_order_relaxed);
    if (!p || n < p->min_n) {  // the decode path, eight positions per forward
        std::vector<float> lg((size_t)kMaxPos * m->c.vocab);
        int next[kMaxPos], last = -1;
        for (int a = 0; a < n; a += kMaxPos) {
            const int cnt = std::min(kMaxPos, n - a);
            forward(m, tokens + a, cnt, a + cnt == n && logits ? lg.data() : nullptr, next);
            m->pf_prog.store(prog0 + a + cnt, std::memory_order_relaxed);
            last = next[cnt - 1];
            if (a + cnt == n && logits) memcpy(logits, lg.data() + (size_t)(cnt - 1) * m->c.vocab, (size_t)m->c.vocab * 4);
        }
        return last;
    }
    if (m->drafter) m->drafter->flush(m);  // the last forward's positions, if any
    pf_settle(m);
    pf_borrow(m, *p, std::min(p->cap, n));
    int last = -1;
    try {
        for (int a = 0; a < n; a += p->cap) {
            const int cnt = std::min(p->cap, n - a);
            last = pf_pass(m, *p, tokens + a, cnt, a + cnt == n ? logits : nullptr, n - (a + cnt), a, prog0);
        }
    } catch (...) {
        pf_return(m, *p);
        throw;
    }
    pf_return(m, *p);
    if (p->keys) pf_keys_line(m, n);  // STBL_PF_KEYS
    if (p->timing) {
        const char *nm[8] = {"engram/hc", "attn products", "compressor/indexer", "sparse attn", "wo/ffn in/shared/moe sum",
                             "sync", "routing/reads queued", "experts"};
        fprintf(stderr, "stbl: prefill %d positions:", n);
        for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.2fs", nm[i], p->t[i]);
        fprintf(stderr, "\n");
        std::fill(p->t, p->t + 8, 0.0);
        const char *nm2[21] = {"hc pre+norm (attn)", "attn products", "compressor/indexer", "sparse attn", "other dense", "sync", "routing/reads queued", "experts", "hb store", "routers", "shared expert", "moe sum/back", "input from hb", "engram", "mixes (attn)", "rope+quant of attn out", "wo_a", "wo_b", "hc_post", "mixes (ffn)", "hc pre+norm (ffn)"};
        fprintf(stderr, "stbl: prefill %d positions, parts:", n);  // a line of its own: the line above is read by scripts
        for (int i = 0; i < 21; i++) fprintf(stderr, " %s %.2fs |", nm2[i], p->t2[i]);
        fprintf(stderr, "\n");
        std::fill(p->t2, p->t2 + 21, 0.0);
    }
    return last;
}

int prefill_vl(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds, const int *img_pos, int n_img,
               float *logits) {
    if (n_img <= 0) return prefill(m, tokens, n, logits);
    if (!img_embeds || !img_pos) throw std::runtime_error("vision prefill: null image buffers");
    PfState *p = m->lwp;
    if (!p) throw std::runtime_error("vision prefill requires layer-wise prefill (STBL_PREFILL_LAYERWISE!=0)");
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
    for (int k = 0; k < n_img; k++) {
        if (img_pos[k] < 0 || img_pos[k] >= n) throw std::runtime_error("vision prefill: img_pos out of range");
        if (k > 0 && img_pos[k] <= img_pos[k - 1]) throw std::runtime_error("vision prefill: img_pos must be strictly ascending");
    }
    if (m->drafter) m->drafter->flush(m);
    pf_settle(m);
    pf_borrow(m, *p, std::min(p->cap, n));
    const int64_t prog0 = m->pf_prog.load(std::memory_order_relaxed);
    int last = -1;
    uint8_t *d_mask = nullptr;
    auto clear_vl = [&] {
        p->vl_embeds = nullptr;
        p->vl_pos = nullptr;
        p->vl_n = 0;
        p->vl_mask.clear();
        p->vl_mask_d = nullptr;
        if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
    };
    try {
        int k = 0;
        for (int a = 0; a < n; a += p->cap) {
            const int cnt = std::min(p->cap, n - a);
            const int k0 = k;
            while (k < n_img && img_pos[k] < a + cnt) k++;
            const int k1 = k;
            std::vector<int> loc_pos;
            if (k1 > k0) {
                loc_pos.resize(k1 - k0);
                p->vl_mask.assign(cnt, 0);
                for (int i = k0; i < k1; i++) {
                    const int lp = img_pos[i] - a;
                    loc_pos[i - k0] = lp;
                    p->vl_mask[lp] = 1;
                }
                if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
                CK(cudaMalloc(&d_mask, (size_t)cnt));
                CK(cudaMemcpyAsync(d_mask, p->vl_mask.data(), (size_t)cnt, cudaMemcpyHostToDevice, m->st));
                p->vl_embeds = img_embeds + (size_t)k0 * m->c.dim;
                p->vl_pos = loc_pos.data();
                p->vl_n = k1 - k0;
                p->vl_mask_d = d_mask;
            } else {
                p->vl_embeds = nullptr;
                p->vl_pos = nullptr;
                p->vl_n = 0;
                p->vl_mask.clear();
                p->vl_mask_d = nullptr;
            }
            last = pf_pass(m, *p, tokens + a, cnt, a + cnt == n ? logits : nullptr, n - (a + cnt), a, prog0);
        }
        clear_vl();
    } catch (...) {
        clear_vl();
        pf_return(m, *p);
        throw;
    }
    pf_return(m, *p);
    if (p->keys) pf_keys_line(m, n);
    if (p->timing) {
        const char *nm[8] = {"engram/hc", "attn products", "compressor/indexer", "sparse attn", "wo/ffn in/shared/moe sum",
                             "sync", "routing/reads queued", "experts"};
        fprintf(stderr, "stbl: prefill_vl %d positions (%d image):", n, n_img);
        for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.2fs", nm[i], p->t[i]);
        fprintf(stderr, "\n");
        std::fill(p->t, p->t + 8, 0.0);
    }
    return last;
}
