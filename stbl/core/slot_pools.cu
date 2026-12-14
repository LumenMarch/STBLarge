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

// A free slot of pool `pool` off the free list (the most recently freed first), or -1.
int sp_free(stbl_model *m, int pool) {
    std::vector<int> &f = m->free_slots;
    for (size_t i = f.size(); i-- > 0;)
        if (m->sp->of_unit(f[i]) == pool) {
            const int s = f[i];
            f.erase(f.begin() + i);
            return s;
        }
    return -1;
}

int take_slot_one(stbl_model *m);

// take_slot with pools: the pool of sp_key's expert when it is one about to be read (not cached, no prefetch of it), else
// the largest slots. A free slot of it, else the eviction scan over its slots (take_slot_one with the free list set aside:
// next_slot is past the end with pools, so it goes to the scan); when every slot of it is busy (being read into, pinned, the
// current call's), the next larger pool's the same way (a slot larger than the expert is only room lost), and only when
// none is left the error take_slot_one gives (as with one size: never more often than with the largest pool alone).
int sp_take(stbl_model *m) {
    SlotPools &s = *m->sp;
    const uint64_t key = m->sp_key;
    m->sp_key = ~0ull;
    int p0 = s.big;
    if (key != ~0ull && !m->ec.where.count(key) && !m->pf_jobs.count(key) && sp_pool_of(m, key) >= 0) p0 = sp_pool_of(m, key);
    else s.unsized++;
    for (int p = p0; p <= s.big; p++)
        if (const int u = sp_free(m, p); u >= 0) return s.p[p].reads++, u;
    struct Scope {  // restored on any way out
        stbl_model *m;
        std::vector<int> keep;
        ~Scope() { m->free_slots.swap(keep), m->sp->cur = -1; }
    } sc{m, {}};
    sc.keep.swap(m->free_slots);
    for (int p = p0;; p++) {
        s.cur = p;
        try {
            const int u = take_slot_one(m);
            s.p[p].reads++;
            return u;
        } catch (const std::runtime_error &) {  // its slots all busy (the scan changed nothing it found)
            if (p == s.big) throw;
        }
    }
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
    for (auto &kv : ec.where) {
        if (S.of_unit(kv.second.first) != S.main) continue;
        const int i = (kv.second.first - P.u0) / P.span;
        const uint64_t key = kv.first;
        key_of[i] = key;
        cost[i] = 1 + (m->ev_tail > 0 ? m->ev_freq[(size_t)(key >> 32) * m->c.experts + (uint32_t)key] /
                                            exp((ev_clock(m) - m->ev_pos0) / m->ev_half) : 0.0);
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
    m->free_slots.erase(std::remove_if(m->free_slots.begin(), m->free_slots.end(), [&](int u) { return u >= lo && u < hi; }),
                        m->free_slots.end());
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
        if (!g.resident) sz.push_back(g.xs->slot);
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
        if (m->xg[g].resident) continue;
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
    for (int p = (int)sz.size() - 1; p >= 0; p--)  // every slot free; the lowest of each pool taken first
        for (int i = s->p[p].n - 1; i >= 0; i--) m->free_slots.push_back(s->p[p].u0 + i * s->p[p].span);
    m->next_slot = u;
    bytes = U;
    fprintf(stderr, "stbl: STBL_SLOT_POOLS: expert cache in %zu pools of %.0f KiB units (%d units, %.1f GiB):", sz.size(), U / 1024.0, u,
            (double)u * U / (1ull << 30));
    for (size_t p = 0; p < sz.size(); p++)
        fprintf(stderr, " %d slots of %.1f MB (%d groups)%s", s->p[p].n, (double)s->p[p].span * U / 1e6, groups[p],
                p + 1 < sz.size() ? "," : "\n");
    return u;
}
