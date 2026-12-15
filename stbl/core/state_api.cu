// split_engine.py: stbl/session.cuh lines 155-196, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/session.cuh (included by stbl/model.cu) includes it in the original order, inside extern "C".

size_t stbl_state_size(stbl_model *m) { return state_size(m, m->pos); }

int64_t stbl_state_save(stbl_model *m, void *dst, size_t cap) {
    try {
        return (int64_t)state_save(m, dst, cap);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_state_load(stbl_model *m, const void *src, size_t len) {
    try {
        ev_long_set(m, false);  // STBL_EVICT_LONG: the count of positions restarts at the loaded state
        state_load(m, src, len);
        m->ev_long_from = m->pos;
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_pos(const stbl_model *m) { return m->pos; }

int64_t stbl_prefill_progress(const stbl_model *m) { return m->pf_prog.load(std::memory_order_relaxed); }

void stbl_prefill_progress_reset(stbl_model *m) { m->pf_prog.store(0, std::memory_order_relaxed); }

int stbl_cache_keys(const stbl_model *m, uint64_t *keys, int cap) {
    const std::vector<uint64_t> k = cache_keys(m);
    if (keys) std::copy(k.begin(), k.begin() + std::min<size_t>(k.size(), (size_t)std::max(cap, 0)), keys);
    return (int)k.size();
}

int stbl_cache_warm(stbl_model *m, const uint64_t *keys, int n) {
    try {
        return cache_warm(m, keys, n);
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}

int stbl_cache_free_slots(const stbl_model *m) { return (int)m->free_slots.size() + (m->ec.slots - m->next_slot); }
