// STBL_NURSERY (generic: experimental, default off; the milestone 13-sample A/B kept it off): pinned host slots that a routed
// expert is read into and computed from in place, promoted into the expert cache once used often enough. All of it is here:
// the slots (nursery_open at load), their bookkeeping and promotion copies, the scales' lookup for the expert kernels
// (nur_scales), the close-time counters; the read and MoE paths (core/io_uring.cu, core/moe_sched.cu, core/expert_store.cu
// expert / expert_pieces) branch on m->nur_n. It needs io_uring, the checkpoint layout of three matrices with scales and
// equal experts in every layer. Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, after
// core/expert_store.cu.

// Slots are filled only from moe(), after its cudaEventSynchronize(route_ev): every kernel of the layers before has run, so
// a slot whose expert this call has not routed (tick) is read by no queued kernel, except through a promotion copy (cslot).

// The expert leaves the nursery's map; its slot is free once nur_free has it.
void nur_unmap(stbl_model *m, int s) {
    NurSlot &x = m->nur[s];
    if (x.key == ~0ull) return;
    m->nur_where.erase(x.key);
    for (int p = 0; p < 3; p++) m->nur_sc.erase(x.base + m->L[0].xs.seg[p].at);
    x.key = ~0ull, x.cslot = -1;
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
    if (m->evs) evs_front(m, x.key, x.cslot);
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

// STBL_NURSERY: where a nursery expert's matrix with codes at w keeps its scales (nullptr: the codes' own slot has them).
const uint8_t *nur_scales(const stbl_model *m, const void *w) {
    if (!m->nur_n) return nullptr;
    auto f = m->nur_sc.find(w);
    return f == m->nur_sc.end() ? nullptr : f->second;
}

// At load, before the expert cache is sized: STBL_NURSERY=N pinned slots in chunks of 16 (large pinned blocks can stall on
// GB10); returns the cache's slots less the bytes they take (slots > 0: a fixed count).
int nursery_open(stbl_model *m, int slots, uint64_t expert_bytes) {
    const Cfg &c = m->c;
    const char *nv = getenv("STBL_NURSERY"), *ur = getenv("STBL_URING");
    const int want = nv && nv[0] ? std::max(0, atoi(nv)) : 0;  // default off (milestone 13-sample A/B); 64: nurs4 / nurs5
    bool same = !ur || !ur[0] || atoi(ur);
    same = same && m->L[0].xs.nseg == 3;  // three matrices with their scales
    for (int p = 0; same && p < 3; p++) same = m->L[0].xs.seg[p].sdiv > 0;
    for (int il = 1; il < c.layers; il++) same = same && same_layout(m->L[il].xs, m->L[0].xs);
    if (want > 0 && !same && nv && nv[0]) fprintf(stderr, "stbl: STBL_NURSERY needs io_uring, the checkpoint layout and equal experts: off\n");
    if (want > 0 && same) {
        const ExpertLayout &xs = m->L[0].xs;
        m->nur_slot_bytes = xs.slot + kAlign;
        for (int p = 0; p < 3; p++) m->nur_slot_bytes += (xs.seg[p].bytes / xs.seg[p].sdiv + 2 * kAlign - 1) & ~(kAlign - 1);
        m->nur.resize(want);
        for (int s0 = 0; s0 < want; s0 += 16) {
            const int k = std::min(16, want - s0);
            uint8_t *chunk;
            CK(cudaMallocHost(&chunk, (size_t)k * m->nur_slot_bytes));
            m->nur_chunk.emplace_back(chunk, (size_t)k * m->nur_slot_bytes);
            if ((uintptr_t)chunk % kAlign) throw std::runtime_error("nursery chunk is not page aligned");
            for (int i = 0; i < k; i++) m->nur[s0 + i].start = chunk + (size_t)i * m->nur_slot_bytes;
        }
        for (int s0 = want - 1; s0 >= 0; s0--) m->nur_free.push_back(s0);
        m->nur_n = want;
        auto env = [](const char *k, int d) {
            const char *v = getenv(k);
            return v && v[0] ? atoi(v) : d;
        };
        m->nur_pf = env("STBL_NURSERY_PF", 1) != 0;
        m->nur_promote = std::max(1, env("STBL_NURSERY_PROMOTE", 1));
        m->nur_keep = std::max(1, std::min(env("STBL_NURSERY_FREE", std::max(8, want / 8)), want));
        m->nur_idle = env("STBL_NURSERY_IDLE", 1) != 0;
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&m->nur_st, cudaStreamNonBlocking, lo));
        CK(cudaEventCreateWithFlags(&m->nur_ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m->nur_cev, cudaEventDisableTiming));
        if (slots > 0) slots = std::max(c.topk, slots - (int)((uint64_t)want * m->nur_slot_bytes / expert_bytes));
        fprintf(stderr, "stbl: nursery %d slots (%.1f GiB pinned), promote at %d uses, %d kept free%s%s\n", want,
                want * (double)m->nur_slot_bytes / (1 << 30), m->nur_promote, m->nur_keep, m->nur_pf ? "" : ", demand reads only",
                m->nur_idle ? "" : ", copies without waiting for an idle GPU");
    }
    return slots;
}

// stbl_close: the nursery's counters.
void nursery_stats(const stbl_model *m) {
    if (!m->nur_n) return;
    fprintf(stderr, "stbl: nursery: demand reads %llu, prefetch reads %llu, hits %llu, promoted %llu (%llu at prefills), dropped "
            "unused %llu, dropped below %d uses %llu, reads to the cache (no free slot) %llu\n", (unsigned long long)m->nur_stat[0],
            (unsigned long long)m->nur_stat[1], (unsigned long long)m->nur_stat[2], (unsigned long long)m->nur_stat[3],
            (unsigned long long)m->nur_stat[7], (unsigned long long)m->nur_stat[4], m->nur_promote,
            (unsigned long long)m->nur_stat[5], (unsigned long long)m->nur_stat[6]);
}
