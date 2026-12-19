// STBL_SLOT_POOLS (core/slot_pools.h): the load's plan, the takes, the counts. Not a compile unit: stbl/model.cu includes it
// last in its second anonymous namespace, so that the code before keeps its place.

int cache_slots(const stbl_model *m) {
    if (!m->sp) return m->ec.slots;
    int n = 0;
    for (const SlotPool &p : m->sp->p) n += p.n;
    return n;
}

int sp_pool_of(const stbl_model *m, uint64_t key) {
    const size_t g = key >> 32;
    return g < m->sp->of_group.size() ? m->sp->of_group[g] : -1;
}

// A free slot of pool `pool`: off its list held apart, else off stbl_model::free_slots (the stock pool's, and slots freed since
// the last sp_stock), the most recently freed first; -1 if none.
int sp_free(stbl_model *m, int pool) {
    std::vector<int> &h = m->sp->free[pool];
    if (!h.empty()) {
        const int u = h.back();
        h.pop_back();
        return u;
    }
    std::vector<int> &f = m->free_slots;
    for (size_t i = f.size(); i-- > 0;)
        if (m->sp->of_unit(f[i]) == pool) {
            const int u = f[i];
            f.erase(f.begin() + i);
            return u;
        }
    return -1;
}

// expert() for a layer, before anything is taken: stbl_model::free_slots holds the stock pool's free slots only (the next
// layer's pool; the largest when two layers ahead may be prefetched), so take_slot in moe()'s prefetch hands out slots that fit.
void sp_stock(stbl_model *m, int layer) {
    SlotPools &s = *m->sp;
    int want = s.big;
    if (!(m->prefetch2 > 0 || m->guess_log) && layer + 1 < (int)s.of_group.size() && s.of_group[layer + 1] >= 0) want = s.of_group[layer + 1];
    std::vector<int> &f = m->free_slots;
    if (want != s.stock) {
        for (int u : f) s.free[s.of_unit(u)].push_back(u);
        f.clear();
        s.stock = want;
        f.swap(s.free[want]);
        return;
    }
    size_t k = 0;
    for (int u : f) {  // slots of other pools freed since (a cancelled prefetch, the abandoned ones moe() merged): set apart
        const int q = s.of_unit(u);
        if (q == want) f[k++] = u;
        else s.free[q].push_back(u);
    }
    f.resize(k);
}

// The least recently used expert of pool `pool` that may go (as take_slot's eviction, the scan told to look at that pool); -1
// when every slot of it is busy (being read into, pinned, the current call's).
int sp_evict(stbl_model *m, int pool) {
    ExpertCache &ec = m->ec;
    m->sp->cur = pool;
    auto best = evs_scan(m);
    m->sp->cur = -1;
    if (best == ec.lru.end()) return -1;
    const uint64_t key = *best;
    trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
    if (m->pf_adapt && ++m->pa_evn && m->pa_by >= 0) {  // STBL_PF_ADAPT: evicted for a prefetch
        if (m->pa_evicted.size() >= 8192) m->pa_evicted.clear();
        m->pa_evicted[key] = {m->pa_by, m->pa_evn};
    }
    if (auto job = m->pf_jobs.find(key); job != m->pf_jobs.end()) {
        pf_fate(m, *job->second, 2);  // evicted before its layer routed it
        m->pf_jobs.erase(job);
    }
    const int u = ec.where[key].first;
    ec.where.erase(key);
    ec.lru.erase(best);
    return u;
}

// A slot for an expert of pool `pool` (the takes that know their expert; the layer-wise prefill's pool asks for the largest):
// a free one of it, else an eviction in it; when every slot of it is busy, the next larger pool's the same way (a slot larger
// than the expert is only room lost); none left: take_slot's error.
int sp_take(stbl_model *m, int pool) {
    SlotPools &s = *m->sp;
    if (pool < 0) pool = s.big;
    for (int p = pool; p <= s.big; p++)
        if (const int u = sp_free(m, p); u >= 0) return s.p[p].reads++, u;
    for (int p = pool; p <= s.big; p++)
        if (const int u = sp_evict(m, p); u >= 0) return s.p[p].reads++, u;
    throw std::runtime_error("every expert cache slot is being read into: none of the " + std::to_string(cache_slots(m)) + " slots that "
                             "fit can be evicted (STBL_SLOT_POOLS; the current call's experts, STBL_WAVE's pinned next-layer experts, "
                             "prefetches still reading, or lent to the layer-wise prefill); a larger STBL_CACHE_MAX_GIB, or fewer "
                             "prefetches (STBL_PREFETCH, STBL_SPEC_CAP)");
}

// After STBL_DIRECT_SLOT's map (core/io_uring.cu dslot_alloc): it keeps `units` of the plan's (the prefill buffers' room, its
// `take`, comes off the top and goes to device memory of their own). The pools are cut to end there (the last ones lose their
// top slots); a pool left below a forward's need: no pools after all, one slot size over the same bytes (ec as without pools).
// Returns the slots (units with pools) and sets `bytes` to the slot (unit) size.
int sp_trim(stbl_model *m, int units, uint64_t &bytes) {
    SlotPools &s = *m->sp;
    const int need = 2 * std::min(kMaxPos * m->c.topk, m->c.experts) + 1;
    int end = 0;
    for (const SlotPool &x : s.p) end = std::max(end, x.u0 + x.n * x.span);
    if (units >= end) return units;
    bool ok = true;
    for (SlotPool &x : s.p) {
        x.n = std::max(0, std::min(x.n, (units - x.u0) / x.span));
        ok = ok && x.n >= need;
    }
    if (!ok) {
        const uint64_t big = (uint64_t)s.p[s.big].span * bytes, total = (uint64_t)units * bytes;
        fprintf(stderr, "stbl: STBL_SLOT_POOLS off: a pool below a forward's need after the prefill buffers' room; one slot size (%.1f MB)\n",
                big / 1e6);
        delete m->sp;
        m->sp = nullptr;
        m->free_slots.clear();
        m->next_slot = 0;
        bytes = big;
        return (int)(total / big);
    }
    auto cut = [&](std::vector<int> &f) {
        f.erase(std::remove_if(f.begin(), f.end(), [&](int u) {
                    const int q = s.of_unit(u);
                    return q < 0;
                }),
                f.end());
    };
    cut(m->free_slots);
    for (std::vector<int> &f : s.free) cut(f);
    m->next_slot = units;
    fprintf(stderr, "stbl: STBL_SLOT_POOLS: after the prefill buffers' room (%d units):", end - units);
    for (size_t p = 0; p < s.p.size(); p++) fprintf(stderr, " %d slots%s", s.p[p].n, p + 1 < s.p.size() ? "," : "\n");
    return units;
}

// pf_borrow with pools: the run of whole slots of the pool with the most bytes whose experts are the least used (as pf_borrow).
void sp_pf_borrow(stbl_model *m, PfState &p, int N) {
    ExpertCache &ec = m->ec;
    const SlotPools &S = *m->sp;
    const SlotPool &P = S.p[S.main];
    const uint64_t sb = (uint64_t)P.span * ec.slot_bytes;
    const int k = (int)((p.bytes + sb - 1) / sb);
    if (k > P.n / 4) throw std::runtime_error("prefill buffers need more than a quarter of the expert cache's largest pool");
    std::vector<double> cost(P.n, INFINITY);
    std::vector<uint64_t> key_of(P.n, ~0ull);
    for (int u : m->free_slots)
        if (S.of_unit(u) == S.main) cost[(u - P.u0) / P.span] = 0;
    for (int u : S.free[S.main]) cost[(u - P.u0) / P.span] = 0;
    const double ev_scale = m->ev_tail > 0 ? exp(std::max((ev_clock(m) - m->ev_pos0) / m->ev_half, -700.0)) : 1.0;
    for (auto &kv : ec.where) {
        if (S.of_unit(kv.second.first) != S.main) continue;
        const int i = (kv.second.first - P.u0) / P.span;
        const uint64_t key = kv.first;
        key_of[i] = key;
        const double c_val = 1.0 + (m->ev_tail > 0 ? m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key] / ev_scale : 0.0);
        cost[i] = std::isfinite(c_val) ? c_val : 1e300;
    }
    double run = 0, best = INFINITY;
    int a = -1, barred = 0;
    for (int i = P.n - 1; i >= 0; i--) {  // windows [i, i + k) of the pool's slots, the highest first
        if (std::isinf(cost[i])) barred++;
        else run += cost[i];
        if (i + k < P.n) {
            if (std::isinf(cost[i + k])) barred--;
            else run -= cost[i + k];
        }
        if (i + k <= P.n && !barred && run < best) best = run, a = i;
    }
    if (a < 0) throw std::runtime_error("no run of expert cache slots for the prefill buffers");
    const int lo = P.u0 + a * P.span, hi = P.u0 + (a + k) * P.span;
    auto out = [&](std::vector<int> &f) { f.erase(std::remove_if(f.begin(), f.end(), [&](int u) { return u >= lo && u < hi; }), f.end()); };
    out(m->free_slots), out(m->sp->free[S.main]);
    for (int i = a; i < a + k; i++)
        if (key_of[i] != ~0ull) {
            auto w = ec.where.find(key_of[i]);
            trace_ev(m, 'V', (int)(key_of[i] >> 32), (int)(uint32_t)key_of[i]);
            ec.lru.erase(w->second.second);
            ec.where.erase(w);
            if (m->evs) evs_drop(m, key_of[i]);
        }
    p.slot0 = lo, p.nslots = hi - lo;  // units (pf_return gives the slots back by their span)
    pf_alloc(m, p, N, ec.mem + (uint64_t)lo * ec.slot_bytes);
}

// The load (core/engine_load.cu, after the cache's size in slots of the largest expert): pools when the expert groups' sizes
// differ. Returns the units (ec.slots) and sets `bytes` to the unit (ec.slot_bytes); else returns `slots` unchanged.
int sp_plan(stbl_model *m, int slots, uint64_t &bytes, bool fixed) {
    if (const char *e = getenv("STBL_SLOT_POOLS"); e && e[0] && !atoi(e)) return slots;
    std::vector<uint64_t> sz;  // the sizes, smallest first
    for (const ExpertGroup &g : m->xg)
        if (!g.resident && g.xs->slot) sz.push_back(g.xs->slot);  // (a group of no bytes, as Hy4's 512: nothing to cache, not a size)
    std::sort(sz.begin(), sz.end());
    sz.erase(std::unique(sz.begin(), sz.end()), sz.end());
    if (sz.size() < 2) return slots;
    auto on = [](const char *k) {
        const char *v = getenv(k);
        return v && v[0] && atoi(v);
    };
    const char *why = bytes != sz.back() ? "the slots are not the largest expert's size (STBL_GDEC_P7 or the recipe's own)"
                      : fixed                                    ? "a fixed slot count (expert_slots)"
                      : m->nur_n                                 ? "STBL_NURSERY"
                      : m->mg                                    ? "STBL_MEMGUARD"
                      : m->f12                                   ? "STBL_F12"
                      : cband_on()                               ? "STBL_CACHE_BANDS"
                      : on("STBL_PF_DEVTMP")                     ? "STBL_PF_DEVTMP"
                      : on("STBL_EVICT_PHASE")                   ? "STBL_EVICT_PHASE"
                      : on("STBL_DRAFT_RESIDENT")                ? "STBL_DRAFT_RESIDENT"
                      : getenv("STBL_CLUSTER_WORKER") && getenv("STBL_CLUSTER_WORKER")[0] ? "cluster support"
                      : stbl_p7c_layout10()                      ? "STBL_P7C layout 10"
                                                                 : nullptr;
    if (why) {
        fprintf(stderr, "stbl: STBL_SLOT_POOLS off: %s; one slot size (%.1f MB)\n", why, bytes / 1e6);
        return slots;
    }
    // each group as many experts: a group's weight is its experts' size
    std::vector<int> groups(sz.size(), 0), experts(sz.size(), 0);
    double wsum = 0;
    std::vector<int8_t> of(m->xg.size(), -1);
    for (size_t g = 0; g < m->xg.size(); g++) {
        if (m->xg[g].resident || !m->xg[g].xs->slot) continue;
        const int p = (int)(std::lower_bound(sz.begin(), sz.end(), m->xg[g].xs->slot) - sz.begin());
        of[g] = (int8_t)p, groups[p]++, experts[p] += m->xg[g].experts, wsum += (double)sz[p];
    }
    // the unit: the largest power of two from 2 MiB down to 64 KiB that rounds the slots up by at most 0.5% of the bytes
    uint64_t U = 2ull << 20;
    for (; U > (64ull << 10); U /= 2) {
        double lost = 0;
        for (size_t p = 0; p < sz.size(); p++) lost += groups[p] * (double)((sz[p] + U - 1) / U * U - sz[p]);
        if (lost <= 0.005 * wsum) break;
    }
    const double room = (double)slots * (double)bytes;
    SlotPools *s = new SlotPools();
    s->p.resize(sz.size());
    int u = 0;
    const int need = 2 * std::min(kMaxPos * m->c.topk, m->c.experts) + 1;  // a forward's slots at once (STBL_WAVE's two layers)
    for (size_t p = 0; p < sz.size(); p++) {
        SlotPool &x = s->p[p];
        x.bytes = sz[p], x.span = (int)((sz[p] + U - 1) / U), x.u0 = u;
        x.n = (int)std::min<double>(experts[p], room * groups[p] * (double)sz[p] / wsum / ((double)x.span * U));
        if (x.n < need) {
            fprintf(stderr, "stbl: STBL_SLOT_POOLS off: the pool of %.1f MB slots would hold %d, a forward needs %d; one slot size\n",
                    sz[p] / 1e6, x.n, need);
            delete s;
            return slots;
        }
        u += x.n * x.span;
    }
    s->of_group = of;
    s->big = (int)sz.size() - 1;
    for (size_t p = 1; p < sz.size(); p++)
        if ((uint64_t)s->p[p].n * s->p[p].span > (uint64_t)s->p[s->main].n * s->p[s->main].span) s->main = (int)p;
    m->sp = s;
    s->free.resize(sz.size());
    for (size_t p = 0; p < sz.size(); p++)  // every slot free (the lowest of each pool taken first); the largest slots in stock
        for (int i = s->p[p].n - 1; i >= 0; i--) s->free[p].push_back(s->p[p].u0 + i * s->p[p].span);
    s->stock = s->big;
    m->free_slots.swap(s->free[s->big]);
    m->next_slot = u;  // take_slot never hands out a unit by next_slot: its free list, then the scan
    bytes = U;
    fprintf(stderr, "stbl: STBL_SLOT_POOLS: expert cache in %zu pools of %.0f KiB units (%d units, %.1f GiB):", sz.size(), U / 1024.0, u,
            (double)u * U / (1ull << 30));
    for (size_t p = 0; p < sz.size(); p++)
        fprintf(stderr, " %d slots of %.1f MB (%d groups)%s", s->p[p].n, (double)s->p[p].span * U / 1e6, groups[p],
                p + 1 < sz.size() ? "," : "\n");
    return u;
}
