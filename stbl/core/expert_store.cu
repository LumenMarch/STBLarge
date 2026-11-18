// split_engine.py: stbl/model.cu lines 1582-2013, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// A slot to fill: never used, freed by a cancelled prefetch, or the least recently used one that no
// prefetch is still reading into.
int take_slot(stbl_model *m) {
    ExpertCache &ec = m->ec;
    if (!m->free_slots.empty()) {
        const int s = m->free_slots.back();
        m->free_slots.pop_back();
        return s;
    }
    if (m->next_slot < ec.slots) return m->next_slot++;
    auto best = ec.lru.end();  // STBL_EVICT_TAIL: the lowest decayed use count of the tail (never used: at once)
    double best_f = 0;
    int seen = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (auto it = ec.lru.end(); it != ec.lru.begin();) {
        --it;
        if (!m->wave_pin.empty() && std::find(m->wave_pin.begin(), m->wave_pin.end(), *it) != m->wave_pin.end()) continue;
        if (m->dslot && m->ds_use[ec.where.find(*it)->second.first] == m->ds_tick) {  // STBL_DIRECT_SLOT: still read
            m->ds_skip++;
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
    m->ev_scan_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    m->ev_scans++, m->ev_seen += seen;
    if (best == ec.lru.end()) throw std::runtime_error("every expert cache slot is being read into");
    const uint64_t key = *best;
    trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
    if (m->pf_adapt && ++m->pa_evn && m->pa_by >= 0) {  // STBL_PF_ADAPT: evicted for a prefetch
        if (m->pa_evicted.size() >= 8192) m->pa_evicted.clear();
        m->pa_evicted[key] = {m->pa_by, m->pa_evn};
    }
    if (auto job = m->pf_jobs.find(key); job != m->pf_jobs.end()) m->pf_jobs.erase(job);
    const int s = ec.where[key].first;
    ec.where.erase(key);
    ec.lru.erase(best);
    return s;
}

// Whether two layers' experts have the same segments (the file offsets aside).
bool same_layout(const ExpertLayout &a, const ExpertLayout &b) {
    if (a.nseg != b.nseg || a.matrices != b.matrices || a.slot != b.slot) return false;
    for (int p = 0; p < a.nseg; p++) {
        const ExpSeg &x = a.seg[p], &y = b.seg[p];
        if (x.at != y.at || x.bytes != y.bytes || x.scale_at != y.scale_at || x.sdiv != y.sdiv || x.mat != y.mat) return false;
    }
    return true;
}

// The checks the core makes of a recipe's segment table: segments that fit the slot and the reader's stage.
void check_layout(const ExpertLayout &xs, const std::string &what) {
    bool ok = xs.nseg > 0 && xs.nseg <= kExpSegs && xs.matrices > 0 && xs.matrices <= 3;
    for (int p = 0; ok && p < xs.nseg; p++) {
        const ExpSeg &g = xs.seg[p];
        ok = (g.sdiv == 0 || (g.sdiv >= 16 && g.bytes % g.sdiv == 0)) && g.at + g.bytes <= xs.slot &&
             (!g.sdiv || g.scale_at + g.bytes / g.sdiv <= xs.slot) && g.mat >= 0 && g.mat < xs.matrices;
    }
    if (!ok) throw std::runtime_error(what + ": unexpected expert segment table");
}

// generic: mixed
// Appends the reads of expert e of a layer to `ps`, landing at dst, segment by segment (its segment table, Layer::xs): runs
// of at most `piece` code bytes, each with its codes' scales when the segment has them (DeepSeek: at most piece / 16
// blocks of 32 values, each its FP4 codes and their scales; a matrix's region of the slot holds its codes, then its scales).
// STBL_NURSERY (ns): dst is ns->base, the scales go to ns->scale.
void expert_pieces(const stbl_model *m, int layer, int e, uint8_t *dst, std::vector<Piece> &ps, uint64_t piece = kPiece,
                   const NurSlot *ns = nullptr) {
    const Layer &l = layer < m->c.layers ? m->L[layer] : m->ds->D[layer - m->c.layers];  // the draft blocks follow the layers
    const ExpertLayout &xs = l.xs;
    const bool dir = m->dslot && !ns && dst >= m->ec.mem && dst < m->ec.mem + (uint64_t)m->ec.slots * m->ec.slot_bytes;
    for (int p = 0; p < xs.nseg; p++) {
        const ExpSeg &g = xs.seg[p];
        const ExpSrc &x = xs.src[p][e];
        const uint64_t u = g.sdiv ? g.sdiv : 1, units = g.bytes / u, step = piece / u;  // units: scale bytes (or bytes)
        for (uint64_t b = 0; b < units; b += step) {
            const uint64_t nb = std::min(step, units - b);
            ps.push_back({dst + g.at + b * u, m->rfd[x.shard], x.w + b * u, nb * u, g.sdiv ? x.s + b : 0, (int16_t)layer,
                          (int16_t)e, !g.sdiv ? nullptr : ns ? ns->scale[p] + b : dst + g.scale_at + b, ns != nullptr, g.mat,
                          dir, g.sdiv ? nb : 0});
        }
    }
}

// ---- STBL_NURSERY ---------------------------------------------------------------------------------
// Slots are filled only from moe(), after its cudaEventSynchronize(route_ev): every kernel of the layers before has run, so
// a slot whose expert this call has not routed (tick) is read by no queued kernel, except through a promotion copy (cslot).

bool resident(const stbl_model *m, uint64_t key) { return m->ec.where.count(key) || m->nur_where.count(key); }

// The expert leaves the nursery's map; its slot is free once nur_free has it.
void nur_unmap(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    if (x.key == ~0ull) return;
    m->nur_where.erase(x.key);
    for (int p = 0; p < 3; p++) m->nur_sc.erase(x.base + m->L[0].xs.seg[p].at);
    x.key = ~0ull, x.cslot = -1;
}

// A prefetch's expert leaves the cache or the nursery, its slot free now or (abandoned reads) once its pieces have landed.
void job_unmap(stbl_model *m, uint64_t key, const PfJob &jb, bool now) {
    if (jb.nur) {
        nur_unmap(m, jb.slot);
        if (now) m->nur_free.push_back(jb.slot);
        return;
    }
    auto w = m->ec.where.find(key);
    if (now) m->free_slots.push_back(w->second.first);
    m->ec.lru.erase(w->second.second);
    m->ec.where.erase(w);
}

// Expert e of a main layer goes into free nursery slot s (its three matrices' codes must share their place within a page).
bool nur_fits(const stbl_model *m, int layer, int e) {
    const Layer &l = m->L[layer];
    const uint64_t ph = l.xs.src[0][e].w & (kAlign - 1);
    return !(ph & 7) && (l.xs.src[1][e].w & (kAlign - 1)) == ph && (l.xs.src[2][e].w & (kAlign - 1)) == ph;
}

NurSlot &nur_assign(stbl_model *m, int s, int layer, int e, int uses) {
    const Layer &l = m->L[layer];
    NurSlot &x = m->nur[s];
    x.key = (uint64_t)layer << 32 | (uint32_t)e, x.uses = uses, x.tick = m->nur_tick, x.gen++, x.cslot = -1;
    x.base = x.start + (l.xs.src[0][e].w & (kAlign - 1));
    uint8_t *area = x.start + l.xs.slot + kAlign;
    for (int p = 0; p < 3; p++) {  // three matrices with their scales (load checks the layout)
        const ExpSeg &g = l.xs.seg[p];
        x.scale[p] = area + (l.xs.src[p][e].s & (kAlign - 1));
        area += (g.bytes / g.sdiv + 2 * kAlign - 1) & ~(kAlign - 1);
        m->nur_sc[x.base + g.at] = x.scale[p];
    }
    m->nur_where[x.key] = s;
    m->nur_age.emplace_back(s, x.gen);
    return x;
}

// The oldest nursery expert that nothing reads or holds (no prefetch job, not routed by this call, not being copied).
std::deque<std::pair<int, uint32_t>>::iterator nur_oldest(stbl_model *m, bool promotable) {
    for (auto it = m->nur_age.begin(); it != m->nur_age.end();) {
        const NurSlot &x = m->nur[it->first];
        if (x.gen != it->second || x.key == ~0ull) {  // stale
            it = m->nur_age.erase(it);
            continue;
        }
        if (x.tick != m->nur_tick && x.cslot < 0 && !m->pf_jobs.count(x.key) && (promotable || x.uses < m->nur_promote)) return it;
        ++it;
    }
    return m->nur_age.end();
}

// A slot for a read: a free one, else the oldest expert below the promotion count is dropped; -1: none (the read goes to the
// cache, as without the nursery).
int nur_take(stbl_model *m) {
    if (m->nur_free.empty()) {
        auto it = nur_oldest(m, false);
        if (it == m->nur_age.end()) return -1;
        const int s = it->first;
        m->nur_stat[m->nur[s].uses ? 5 : 4]++;
        trace_ev(m, 'd', (int)(m->nur[s].key >> 32), (int)(uint32_t)m->nur[s].key);
        nur_unmap(m, s);
        m->nur_age.erase(it);
        return s;
    }
    const int s = m->nur_free.back();
    m->nur_free.pop_back();
    return s;
}

// Queues the copy of nursery slot s into a cache slot on nur_st.
void nur_copy(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    const Layer &l = m->L[x.key >> 32];
    x.cslot = take_slot(m);
    uint8_t *dst = m->ec.mem + (uint64_t)x.cslot * m->ec.slot_bytes;
    for (int p = 0; p < 3; p++) {
        const ExpSeg &g = l.xs.seg[p];
        CK(cudaMemcpyAsync(dst + g.at, x.base + g.at, g.bytes, cudaMemcpyHostToDevice, m->nur_st));
        CK(cudaMemcpyAsync(dst + g.scale_at, x.scale[p], g.bytes / g.sdiv, cudaMemcpyHostToDevice, m->nur_st));
    }
    CK(cudaEventRecord(m->nur_cev, m->nur_st));
    trace_ev(m, 'p', (int)(x.key >> 32), (int)(uint32_t)x.key);
}

// The copied expert joins the cache; its nursery slot is free.
void nur_commit(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    m->ec.lru.push_front(x.key);
    m->ec.where[x.key] = {x.cslot, m->ec.lru.begin()};
    m->nur_stat[3]++;
    trace_ev(m, 'c', (int)(x.key >> 32), (int)(uint32_t)x.key);
    (x.tick == m->nur_tick ? m->nur_hold : m->nur_free).push_back(s);
    nur_unmap(m, s);
}

// While the host waits for reads: a finished promotion copy is committed; once the GPU is idle (event `idle` has passed; or
// STBL_NURSERY_IDLE=0), the oldest experts are dropped (below the promotion count) or one is copied, until nur_keep slots are
// free.
void nur_service(stbl_model *m, cudaEvent_t idle) {
    if (m->nur_copying >= 0) {
        if (cudaEventQuery(m->nur_cev) != cudaSuccess) return;
        nur_commit(m, m->nur_copying);
        m->nur_copying = -1;
    }
    if ((int)m->nur_free.size() >= m->nur_keep || (m->nur_idle && (!idle || cudaEventQuery(idle) != cudaSuccess))) return;
    while ((int)m->nur_free.size() < m->nur_keep) {
        auto it = nur_oldest(m, true);
        if (it == m->nur_age.end()) return;
        const int s = it->first;
        m->nur_age.erase(it);
        if (m->nur[s].uses < m->nur_promote) {
            m->nur_stat[m->nur[s].uses ? 5 : 4]++;
            trace_ev(m, 'd', (int)(m->nur[s].key >> 32), (int)(uint32_t)m->nur[s].key);
            nur_unmap(m, s);
            m->nur_free.push_back(s);
            continue;
        }
        nur_copy(m, s);
        m->nur_copying = s;
        return;
    }
}

// Before a prefill: the nursery empties into the cache (the experts used at least nur_promote times, copied one after another
// while the GPU is idle) or is dropped, so that the prefill and its retention see only the cache.
void nur_flush(stbl_model *m) {
    if (!m->nur_n) return;
    if (m->nur_copying >= 0) {
        CK(cudaEventSynchronize(m->nur_cev));
        nur_commit(m, m->nur_copying);
        m->nur_copying = -1;
    }
    m->nur_tick++;
    m->nur_free.insert(m->nur_free.end(), m->nur_hold.begin(), m->nur_hold.end());
    m->nur_hold.clear();
    for (const auto &[s, gen] : std::vector<std::pair<int, uint32_t>>(m->nur_age.begin(), m->nur_age.end())) {
        NurSlot &x = m->nur[s];
        if (x.gen != gen || x.key == ~0ull) continue;
        if (x.uses >= m->nur_promote) {
            nur_copy(m, s);
            CK(cudaEventSynchronize(m->nur_cev));
            m->nur_stat[7]++;
            nur_commit(m, s);
        } else {
            m->nur_stat[x.uses ? 5 : 4]++;
            nur_unmap(m, s);
            m->nur_free.push_back(s);
        }
    }
    m->nur_age.clear();
}

// generic: mixed
// The routed experts' products of a launch: n matrices w[j] of rows x k (each its region of a cache slot), as
// stbl_gemv_mxfp4_cols takes them, in the cache's layout. STBL_NURSERY: a nursery expert's scales are elsewhere, and matrices
// whose codes are not 16-byte aligned (the slower loads) get their own launch.
void expert_gemv(const stbl_model *m, const std::vector<const void *> &w, const int *nc, const float *const *x, float *const *y,
                 int n, int rows, int k) {
    std::vector<const void *> s(n);
    int odd = 0;
    for (int j = 0; j < n; j++) {
        s[j] = (const uint8_t *)w[j] + (size_t)rows * k / 2;
        if (!m->nur_n) continue;
        if (auto f = m->nur_sc.find(w[j]); f != m->nur_sc.end()) s[j] = f->second;
        odd += ((uintptr_t)w[j] & 15) != 0;
    }
    if (odd == 0 || odd == n) return stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc, x, y, n, rows, k, m->st);
    for (int a = 0; a < 2; a++) {  // the aligned ones, then the others
        std::vector<const void *> w2, s2;
        std::vector<int> nc2;
        std::vector<const float *> x2;
        std::vector<float *> y2;
        for (int j = 0; j < n; j++) {
            if ((((uintptr_t)w[j] & 15) != 0) != (a == 1)) continue;
            w2.push_back(w[j]), s2.push_back(s[j]), nc2.push_back(nc[j]);
            x2.insert(x2.end(), x + (size_t)j * 8, x + (size_t)j * 8 + 8);
            y2.insert(y2.end(), y + (size_t)j * 8, y + (size_t)j * 8 + 8);
        }
        stbl_gemv_mxfp4_cols_split(w2.data(), s2.data(), nc2.data(), x2.data(), y2.data(), (int)w2.size(), rows, k, m->st);
    }
}

// STBL_PF_ADAPT: a bucket's decayed counts take one more observation (issued, useful pieces, white pieces, white in flight,
// polluting misses).
void pa_note(stbl_model *m, int k, double iss, double use, double white, double ahead, double poll) {
    constexpr double d = 0.99;  // about 70 observations' half-life
    const double x[5] = {iss, use, white, ahead, poll};
    for (int i = 0; i < 5; i++) m->pa_dec[k][i] = m->pa_dec[k][i] * d + x[i];
}

// STBL_PF_ADAPT: a bucket's net value per guess issued (ms, decayed counts, current prices).
double pa_value(const stbl_model *m, int k, bool total = false) {
    const double *q = m->pa_dec[k];
    const double v = q[1] * m->pa_beta - q[2] * m->pa_bw - q[3] * m->pa_gamma - q[4] * 9 * m->pa_beta;
    return total ? v : v / std::max(q[0], 1e-9);
}

// STBL_PF_ADAPT: the read wait of a layer (ms) against its awaited pieces x and the white pieces in flight at its routing z:
// decayed least squares of y ~ a + beta x + gamma z (STBL_PA_CAL: the fit), kept to sane ranges until 200 waits are in.
void pa_fit(stbl_model *m, double xd, double xp, double z, bool sev, double y) {
    constexpr double d = 0.998;
    const double r[4][5] = {{1, xd + xp, z}, {1, (double)sev, xd + xp, z}, {1, (double)sev, xd, xp, z},
                            {1, xd + xp, std::max(0.0, z - 3)}};
    const int K[4] = {3, 4, 5, 3}, bi[4] = {1, 2, 2, 1}, gi[4] = {2, 3, 4, 2};
    ++m->pa_waits;
    for (int f = 0; f < 4; f++) {
        double(*g)[7] = m->pa_g[f];
        const int k = K[f];
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) g[i][j] = g[i][j] * d + r[f][i] * r[f][j];
            g[i][k] = g[i][k] * d + r[f][i] * y;
        }
        if (m->pa_waits < 200) continue;
        double a[6][7];
        memcpy(a, g, sizeof a);
        bool ok = true;
        for (int i = 0; i < k && ok; i++) {
            int pv = i;
            for (int j = i + 1; j < k; j++)
                if (fabs(a[j][i]) > fabs(a[pv][i])) pv = j;
            if (fabs(a[pv][i]) < 1e-9) {
                ok = false;
                break;
            }
            for (int c = 0; c <= k; c++) std::swap(a[i][c], a[pv][c]);
            for (int j = 0; j < k; j++) {
                if (j == i) continue;
                const double fj = a[j][i] / a[i][i];
                for (int c = 0; c <= k; c++) a[j][c] -= fj * a[i][c];
            }
        }
        if (ok) m->pa_fb[f][0] = a[bi[f]][k] / a[bi[f]][bi[f]], m->pa_fb[f][1] = a[gi[f]][k] / a[gi[f]][gi[f]];
    }
    if (m->pa_waits < 200) return;
    const int f = m->pa_cal & 3;
    m->pa_beta = std::min(1.0, std::max(0.02, m->pa_fb[f][0]));
    m->pa_gamma = m->pa_cal & 16 ? 0.0 : std::min(2 * m->pa_beta, std::max(0.0, m->pa_fb[f][1]));
}

// STBL_PF_ADAPT: whether a guess of bucket k is read.
bool pa_admit(stbl_model *m, int k) {
    if (m->pa_off[k]) {
        m->pa_cnt[k][9]++;
        return false;
    }
    if (m->pf_adapt < 2 || m->pa_dec[k][0] < 16 || pa_value(m, k) > 0 || ++m->pa_tick[k] % 16 == 0) return true;
    m->pa_cnt[k][9]++;
    return false;
}

// Cache slot of expert e of a layer, in *ptr. Returns 0 when its bytes are there; 1 when they were
// appended to `ps` (the caller reads them before the slot is used); 2 when a prefetch is still reading
// them (the caller waits for *job, and reads job->ps itself if that read failed). STBL_NURSERY: or its nursery slot (a miss
// with `nursery` goes there when one can be had).
int expert(stbl_model *m, int layer, int e, std::vector<Piece> &ps, const uint8_t **ptr, std::shared_ptr<PfJob> *job,
           bool nursery = false) {
    ExpertCache &ec = m->ec;
    const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
    auto it = ec.where.find(key);
    NurSlot *ns = nullptr;
    if (it == ec.where.end() && m->nur_n)
        if (auto nt = m->nur_where.find(key); nt != m->nur_where.end()) ns = &m->nur[nt->second];
    if (it != ec.where.end() || ns) {
        if (ns) {
            ns->uses++, ns->tick = m->nur_tick;
            *ptr = ns->base;
        } else {
            ec.lru.splice(ec.lru.begin(), ec.lru, it->second.second);
            *ptr = ec.mem + (uint64_t)it->second.first * ec.slot_bytes;
        }
        auto jt = m->pf_jobs.find(key);
        if (jt == m->pf_jobs.end()) {
            ec.hits++;
            m->nur_stat[2] += ns != nullptr;
            trace_ev(m, ns ? 'N' : 'H', layer, e);
            return 0;
        }
        std::shared_ptr<PfJob> jb = jt->second;
        m->pf_jobs.erase(jt);
        int state = 0;
        if (jb->state.compare_exchange_strong(state, 5) || state == 4) {  // not started, or failed
            ps.insert(ps.end(), jb->ps.begin(), jb->ps.end());
            ec.misses++;
            trace_ev(m, 'T', layer, e);
            return 1;
        }
        ec.hits++;
        if (state == 2) {
            m->pf[1]++;
            trace_ev(m, 'A', layer, e);
            return 0;
        }
        m->pf[2]++;
        trace_ev(m, 'I', layer, e);
        if (m->pf_defer) {
            jb->urgent = true;
            m->ur->cv.notify_all();
        }
        if (m->pf_dem && m->ur) {
            pf_demand(m, jb);
        } else if (jb->bg) {
            {
                std::lock_guard<std::mutex> lk(m->pf_mu);
                pf_promote(m, jb, true);
            }
            if (m->ur) m->ur->cv.notify_all();
        }
        *job = jb;
        return 2;
    }
    ec.misses++;
    if (m->pf_adapt)  // STBL_PF_ADAPT: a miss on an expert evicted for a prefetch's slot
        if (auto pt = m->pa_evicted.find(key); pt != m->pa_evicted.end()) {
            const int bb = pt->second.first;
            if (m->pa_evn - pt->second.second <= 8) {
                m->pa_cnt[bb][8]++;
                pa_note(m, bb, 0, 0, 0, 0, 1);
            }
            m->pa_evicted.erase(pt);
        }
    trace_ev(m, 'M', layer, e);
    if (nursery && m->nur_n && nur_fits(m, layer, e)) {
        if (const int s = nur_take(m); s >= 0) {
            NurSlot &x = nur_assign(m, s, layer, e, 1);
            expert_pieces(m, layer, e, x.base, ps, kPiece, &x);
            m->nur_stat[0]++;
            *ptr = x.base;
            return 1;
        }
        m->nur_stat[6]++;
    }
    uint8_t *dst = ec.mem + (uint64_t)take_slot(m) * ec.slot_bytes;
    expert_pieces(m, layer, e, dst, ps);
    ec.lru.push_front(key);
    ec.where[key] = {(int)((dst - ec.mem) / ec.slot_bytes), ec.lru.begin()};
    if (m->dslot) m->ds_use[(dst - ec.mem) / ec.slot_bytes] = m->ds_tick;
    *ptr = dst;
    return 1;
}
