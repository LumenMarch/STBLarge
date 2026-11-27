// take_slot's tail scan over a contiguous copy of the LRU order. Not a compile unit: model.cu includes it at the end of its
// anonymous namespace (declarations in core/evict_scan.h).
//
// The copy: ent[lo, hi) holds the cached experts in the list's order from its back (the least recently used) to its front, an
// erased place a tombstone (key kEvTomb; no key has layer 0xffffffff). Every change of ec.lru is followed at once by
// evs_front / evs_back / evs_drop (the list's push_front or splice to the front, push_back or splice to the back, erase), so
// that, tombstones aside, the copy is the list read backwards. It is built from the list at the first scan (the hooks do
// nothing before), compacted (live entries moved to the middle, in order) when an end is reached or the tombstones exceed a
// quarter of the live entries (+ 64): the scan passes over the tombstones in its part.
//
// The scan is take_slot's (core/expert_store.cu), condition for condition and in the same order: each live entry from lo
// up, its slot read from the entry (not where), and the WAVE-pin and pf_jobs look-ups made only for entries stamped at the
// scan's start: every key of wave_pin and of pf_jobs that is in the copy gets mt = tick, so an unstamped entry is in
// neither and those two steps could not skip it. The counts (ds_skip, ev_scans, ev_seen, ev_scan_ms with the stamping) are
// kept as take_slot keeps them.
//
// STBL_CACHE_CHECK: every scan is also made by a verbatim copy of the loop take_slot ran over the list (its counts
// local), before; the pick, the slots looked at and the skips must agree. A job may land between the two (the reader
// thread), so a disagreement is re-judged by the list's loop once more after; still different: a throw. Every 64th scan the
// whole copy is compared with the list (order, slots, positions).
//
// Plain arrays, own loops: no standard-library instance the original code uses gets another caller here, apart from the
// ones it already calls in many places (where.find, pf_jobs.find, the list's and pf_jobs' iteration).

constexpr uint64_t kEvTomb = ~0ull;

// EvEnt, EvScan: core/engine.h (stbl_model::evs is declared at the global scope).

// A message of at most 255 bytes (snprintf: no std::string here).
__attribute__((noinline, noreturn, format(printf, 1, 2))) void evs_throw(const char *fmt, ...) {
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    throw std::runtime_error(b);
}

__attribute__((noinline)) size_t evs_idx(const EvScan &v, uint64_t key) {
    const size_t k = (size_t)(key >> 32) * v.E + (uint32_t)key;
    if ((uint32_t)key >= v.E || k >= v.npos) throw std::runtime_error("evict scan copy: expert key out of range");
    return k;
}

__attribute__((noinline)) void evs_compact(EvScan &v) {
    if (2 * v.live + 64 > v.cap) {  // (the slots are fixed at the load; only a list longer than at the build gets here)
        const int cap = 4 * v.live + 256;
        EvEnt *e = (EvEnt *)malloc(sizeof(EvEnt) * cap), *t = (EvEnt *)malloc(sizeof(EvEnt) * cap);
        if (!e || !t) throw std::runtime_error("evict scan copy: out of memory");
        free(v.tmp);
        v.tmp = e;
        int j = (cap - v.live) / 2;
        const int lo = j;
        for (int i = v.lo; i < v.hi; i++)
            if (v.ent[i].key != kEvTomb) v.tmp[j] = v.ent[i], v.pos[evs_idx(v, v.ent[i].key)] = j, j++;
        free(v.ent);
        v.ent = v.tmp, v.tmp = t, v.cap = cap, v.lo = lo, v.hi = j;
        v.compactions++;
        return;
    }
    int j = (v.cap - v.live) / 2;
    const int lo = j;
    for (int i = v.lo; i < v.hi; i++)
        if (v.ent[i].key != kEvTomb) v.tmp[j] = v.ent[i], v.pos[evs_idx(v, v.ent[i].key)] = j, j++;
    EvEnt *x = v.ent;
    v.ent = v.tmp, v.tmp = x, v.lo = lo, v.hi = j;
    v.compactions++;
}

// The copy from the list (the first scan).
__attribute__((noinline)) void evs_build(stbl_model *m) {
    EvScan &v = *m->evs;
    ExpertCache &ec = m->ec;
    const int n = (int)ec.lru.size();
    v.E = (uint64_t)m->c.experts;
    v.npos = m->xg.size() * (size_t)m->c.experts;  // as ev_freq (every expert group's, the draft head's too)
    v.cap = 4 * (ec.slots > n ? ec.slots : n) + 256;
    v.ent = (EvEnt *)malloc(sizeof(EvEnt) * v.cap), v.tmp = (EvEnt *)malloc(sizeof(EvEnt) * v.cap);
    v.pos = (int32_t *)malloc(sizeof(int32_t) * (v.npos ? v.npos : 1));
    if (!v.ent || !v.tmp || !v.pos) throw std::runtime_error("evict scan copy: out of memory");
    for (size_t k = 0; k < v.npos; k++) v.pos[k] = -1;
    v.lo = v.hi = (v.cap - n) / 2;
    for (auto it = ec.lru.end(); it != ec.lru.begin();) {
        --it;
        const uint64_t key = *it;
        v.ent[v.hi] = {key, (int32_t)ec.where.find(key)->second.first, 0};
        v.pos[evs_idx(v, key)] = v.hi++;
    }
    v.live = n, v.tick = 0, v.built = true, v.check = !m->cc_fd.empty();
    v.builds++;
}

__attribute__((noinline)) void evs_tidy(EvScan &v) {
    if (v.hi - v.lo - v.live > v.live / 4 + 64) evs_compact(v);
}

void evs_front(stbl_model *m, uint64_t key, int slot) {
    EvScan &v = *m->evs;
    if (!v.built) return;
    v.hooks++;
    const size_t k = evs_idx(v, key);
    if (v.pos[k] >= 0) v.ent[v.pos[k]].key = kEvTomb, v.pos[k] = -1, v.live--;
    if (v.hi == v.cap) evs_compact(v);
    v.ent[v.hi] = {key, (int32_t)slot, 0};
    v.pos[k] = v.hi++;
    v.live++;
    evs_tidy(v);
}

void evs_back(stbl_model *m, uint64_t key, int slot) {
    EvScan &v = *m->evs;
    if (!v.built) return;
    v.hooks++;
    const size_t k = evs_idx(v, key);
    if (v.pos[k] >= 0) v.ent[v.pos[k]].key = kEvTomb, v.pos[k] = -1, v.live--;
    if (v.lo == 0) evs_compact(v);
    v.ent[--v.lo] = {key, (int32_t)slot, 0};
    v.pos[k] = v.lo;
    v.live++;
    evs_tidy(v);
}

void evs_drop(stbl_model *m, uint64_t key) {
    EvScan &v = *m->evs;
    if (!v.built) return;
    v.hooks++;
    const size_t k = evs_idx(v, key);
    if (v.pos[k] >= 0) v.ent[v.pos[k]].key = kEvTomb, v.pos[k] = -1, v.live--;
    evs_tidy(v);
}

__attribute__((noinline)) bool evs_pinned(const stbl_model *m, uint64_t key) {  // take_slot's WAVE-pin step
    const uint64_t *p = m->wave_pin.data();
    for (size_t i = 0, n = m->wave_pin.size(); i < n; i++)
        if (p[i] == key) return true;
    return false;
}

__attribute__((noinline)) bool evs_busy(stbl_model *m, uint64_t key) {  // take_slot's prefetch step: queued or being read
    auto job = m->pf_jobs.find(key);
    return job != m->pf_jobs.end() && job->second->state.load() < 2;
}

// The loop take_slot ran over the list before this copy, verbatim but for the counts, which are its own, and the WAVE-pin
// look-up (evs_pinned, not std::find): the check's reference. Nothing of the state changes.
__attribute__((noinline)) std::list<uint64_t>::iterator evs_ref(stbl_model *m, int &seen_out, uint64_t &skip_out) {
    ExpertCache &ec = m->ec;
    auto best = ec.lru.end();
    double best_f = 0;
    int seen = 0;
    uint64_t ds_skip = 0;
    for (auto it = ec.lru.end(); it != ec.lru.begin();) {
        --it;
        if (!m->wave_pin.empty() && evs_pinned(m, *it)) continue;
        if (m->ds_use[ec.where.find(*it)->second.first] == m->ds_tick) {  // read by the current call's kernels
            ds_skip++;
            continue;
        }
        if (m->ev_long_on) {  // STBL_EVICT_LONG: the job lookup only for a slot whose count would win
            const double f = m->ev_freq[(size_t)(*it >> 32) * m->c.experts + (uint32_t)*it];
            if (best != ec.lru.end() && f >= best_f) {
                if (++seen >= m->ev_tail) break;
                continue;
            }
            auto job = m->pf_jobs.find(*it);
            if (job != m->pf_jobs.end() && job->second->state.load() < 2) continue;
            best = it, best_f = f;
            if (++seen >= m->ev_tail || f == 0.0) break;
            continue;
        }
        auto job = m->pf_jobs.find(*it);
        if (job != m->pf_jobs.end() && job->second->state.load() < 2) continue;
        const double f = m->ev_tail > 0 ? m->ev_freq[(size_t)(*it >> 32) * m->c.experts + (uint32_t)*it] : 0.0;
        if (best == ec.lru.end() || f < best_f) best = it, best_f = f;
        if (++seen >= m->ev_tail || f == 0.0) break;
    }
    seen_out = seen, skip_out = ds_skip;
    return best;
}

// STBL_CACHE_CHECK: the whole copy against the list.
__attribute__((noinline)) void evs_full_check(stbl_model *m) {
    EvScan &v = *m->evs;
    ExpertCache &ec = m->ec;
    int i = v.lo, n = 0;
    for (auto it = ec.lru.end(); it != ec.lru.begin();) {
        --it;
        while (i < v.hi && v.ent[i].key == kEvTomb) i++;
        if (i >= v.hi || v.ent[i].key != *it || v.ent[i].slot != ec.where.find(*it)->second.first || v.pos[evs_idx(v, *it)] != i)
            evs_throw("evict scan check: the copy differs from the LRU list at its entry %d", n);
        i++, n++;
    }
    while (i < v.hi && v.ent[i].key == kEvTomb) i++;
    if (i != v.hi || n != v.live) throw std::runtime_error("evict scan check: the copy holds more than the LRU list");
    v.chk_full++;
}

std::list<uint64_t>::iterator evs_scan(stbl_model *m) {
    EvScan &v = *m->evs;
    ExpertCache &ec = m->ec;
    const bool check = v.built ? v.check : !m->cc_fd.empty();
    int ref_seen = 0;
    uint64_t ref_skip = 0;
    auto ref = check ? evs_ref(m, ref_seen, ref_skip) : ec.lru.end();
    const auto t0 = std::chrono::steady_clock::now();
    if (!v.built) evs_build(m);
    if (++v.tick == 0) {  // wrapped: no entry may keep an old stamp equal to a new tick
        for (int i = 0; i < v.cap; i++) v.ent[i].mt = 0;
        v.tick = 1;
    }
    const uint32_t t = v.tick;
    for (size_t i = 0, n = m->wave_pin.size(); i < n; i++)
        if (const int32_t p = v.pos[evs_idx(v, m->wave_pin[i])]; p >= 0) v.ent[p].mt = t;
    for (auto &kv : m->pf_jobs)
        if (const int32_t p = v.pos[evs_idx(v, kv.first)]; p >= 0) v.ent[p].mt = t;
    const bool lng = m->ev_long_on;
    const int tail = m->ev_tail;
    const double *fr = m->ev_freq.data();
    const uint32_t *use = m->ds_use.data(), dt = m->ds_tick;
    const uint64_t E = v.E;
    int best = -1, seen = 0;
    double best_f = 0;
    uint64_t skip = 0, tomb = 0;
    for (int i = v.lo; i < v.hi; i++) {
        const EvEnt &x = v.ent[i];
        if (x.key == kEvTomb) {
            tomb++;
            continue;
        }
        if (x.mt == t && evs_pinned(m, x.key)) continue;
        if (use[x.slot] == dt) {  // read by the current call's kernels
            skip++;
            continue;
        }
        if (lng) {  // STBL_EVICT_LONG: the job lookup only for a slot whose count would win
            const double f = fr[(x.key >> 32) * E + (uint32_t)x.key];
            if (best >= 0 && f >= best_f) {
                if (++seen >= tail) break;
                continue;
            }
            if (x.mt == t && evs_busy(m, x.key)) continue;
            best = i, best_f = f;
            if (++seen >= tail || f == 0.0) break;
            continue;
        }
        if (x.mt == t && evs_busy(m, x.key)) continue;
        const double f = tail > 0 ? fr[(x.key >> 32) * E + (uint32_t)x.key] : 0.0;
        if (best < 0 || f < best_f) best = i, best_f = f;
        if (++seen >= tail || f == 0.0) break;
    }
    m->ds_skip += skip;
    m->ev_scan_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    m->ev_scans++, m->ev_seen += seen;
    v.scans++, v.tombs += tomb;
    const uint64_t key = best >= 0 ? v.ent[best].key : kEvTomb;
    if (check) {
        auto same = [&](std::list<uint64_t>::iterator r, int rs, uint64_t rk) {
            return (r == ec.lru.end() ? kEvTomb : *r) == key && rs == seen && rk == skip;
        };
        v.chk++;
        if (!same(ref, ref_seen, ref_skip)) {
            int s2 = 0;
            uint64_t k2 = 0;
            auto r2 = evs_ref(m, s2, k2);
            if (!same(r2, s2, k2)) {
                v.chk_bad++;
                evs_throw("evict scan check: scan %llu picked %llx (%d looked at, %llu skipped), take_slot's loop %llx (%d, %llu)",
                          (unsigned long long)v.scans, (unsigned long long)key, seen, (unsigned long long)skip,
                          (unsigned long long)(r2 == ec.lru.end() ? kEvTomb : *r2), s2, (unsigned long long)k2);
            }
            v.chk_rejudge++;
        }
        if (v.chk % 64 == 0) evs_full_check(m);
    }
    if (best < 0) return ec.lru.end();
    v.ent[best].key = kEvTomb, v.pos[evs_idx(v, key)] = -1, v.live--;  // take_slot erases it from the list next
    return ec.where.find(key)->second.second;
}

void evs_open(stbl_model *m) { m->evs = new EvScan(); }

void evs_close(stbl_model *m) {
    EvScan *v = m->evs;
    fprintf(stderr, "stbl: evict scan copy: %llu scans, %llu builds, %llu compactions, %llu hooks, %.1f tombstones passed each; check %llu "
            "scans compared, %llu differ, %llu re-judged after a job landed, %llu full-order checks\n", (unsigned long long)v->scans,
            (unsigned long long)v->builds, (unsigned long long)v->compactions, (unsigned long long)v->hooks,
            v->scans ? (double)v->tombs / v->scans : 0.0, (unsigned long long)v->chk, (unsigned long long)v->chk_bad,
            (unsigned long long)v->chk_rejudge, (unsigned long long)v->chk_full);
    free(v->ent), free(v->tmp), free(v->pos);
    delete v;
    m->evs = nullptr;
}
