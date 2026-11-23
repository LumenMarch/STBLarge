// The state list's core side (S6 of the generic-engine migration; core/state_list.h). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/engine_multipos.cu.

// The recipe's state list, indexed by layer; at load once the state buffers exist, before the save areas are sized.
void state_build(stbl_model *m) {
    StateList &s = m->state;
    s = StateList();
    m->recipe->state(m, s);
    if (m->drafter) m->drafter->state(m, s);  // the draft head's (layers + block), after the recipe's
    int layers = m->c.layers;
    for (const StateEntry &e : s.e) {
        if (e.kind == StateKind::kRecurrent) {
            if (e.written) throw std::runtime_error("a recurrent state is never written by a stall-time guess (written false)");
            s.recurrent = true;
        }
        layers = std::max(layers, e.layer + 1);
    }
    s.of.assign(layers, {});
    for (size_t i = 0; i < s.e.size(); i++) s.of[s.e[i].layer].push_back((int)i);
}

// Saves n floats at dst into the guess save area; guess_restore puts them back.
void guess_keep(stbl_model *m, float *dst, size_t n) {
    if (m->guess_used + n > m->guess_cap) throw std::runtime_error("spec save area full");
    float *saved = m->guess_mem + m->guess_used;
    CK(cudaMemcpyAsync(saved, dst, n * 4, cudaMemcpyDeviceToDevice, m->st));
    m->guess_keep.emplace_back(dst, saved, n);
    m->guess_used += n;
}

// Before a stall-time guess runs layer il's front half for positions pos .. pos + n - 1 on scratch buffers: saves the rows
// of the layer's state that it writes (rings: each position's row; slots: whole; appended: the rows the positions fall in),
// rings first, then slots, then appended rows.
void guess_save(stbl_model *m, int il, int64_t pos, int n) {
    m->guess_used = 0;
    m->guess_keep.clear();
    const StateList &s = m->state;
    for (StateKind k : {StateKind::kRing, StateKind::kSlot, StateKind::kAppend})
        for (int i : s.of[il]) {
            const StateEntry &e = s.e[i];
            if (e.kind != k || !e.written) continue;
            if (k == StateKind::kRing) {
                for (int j = 0; j < n; j++) guess_keep(m, e.p + (size_t)((pos + j) % e.rows) * e.row, e.row);
            } else if (k == StateKind::kSlot) {
                guess_keep(m, e.p, (size_t)e.rows * e.row);
            } else {
                const int64_t r0 = pos / e.per, r1 = (pos + n - 1) / e.per;
                guess_keep(m, e.p + (size_t)r0 * e.row, (size_t)(r1 - r0 + 1) * e.row);
            }
        }
}

// After the guess: what guess_save saved goes back, the last first.
void guess_restore(stbl_model *m) {
    for (auto it = m->guess_keep.rbegin(); it != m->guess_keep.rend(); ++it)
        CK(cudaMemcpyAsync(std::get<0>(*it), std::get<1>(*it), std::get<2>(*it) * 4, cudaMemcpyDeviceToDevice, m->st));
}

// The guess save area's floats: the most any one layer's guess_save takes for kMaxPos positions.
size_t guess_cap(const stbl_model *m) {
    size_t most = 0;
    for (int il = 0; il < m->c.layers; il++) {
        size_t n = 0;
        for (int i : m->state.of[il]) {
            const StateEntry &e = m->state.e[i];
            if (!e.written || e.kind == StateKind::kRecurrent) continue;
            const size_t rows = e.kind == StateKind::kRing ? kMaxPos : e.kind == StateKind::kSlot ? (size_t)e.rows
                                                                      : (size_t)((kMaxPos - 1 + e.per - 1) / e.per + 1);
            n += rows * e.row;
        }
        most = std::max(most, n);
    }
    return most;
}

// The undo log's floats (kMaxPos rows of every ring and slot of the main layers: what a forward's positions may overwrite)
// and the rings' kernel undo areas (kMaxPos rows of each ring with an undo pointer), from the state list.
void state_undo_sizes(const stbl_model *m, size_t &log, size_t &ring) {
    log = ring = 0;
    for (const StateEntry &e : m->state.e) {
        if (e.layer >= m->c.layers || (e.kind != StateKind::kRing && e.kind != StateKind::kSlot)) continue;
        log += (size_t)kMaxPos * e.row;
        if (e.undo) ring += (size_t)kMaxPos * e.row;
    }
}

// Places the undo log at mem (cap floats) and the rings' kernel undo areas one after another from `ring`, in list order.
void state_place_undo(stbl_model *m, float *mem, size_t cap, float *ring) {
    m->undo_mem = mem, m->undo_cap = cap;
    for (StateEntry &e : m->state.e)
        if (e.undo && e.layer < m->c.layers) {
            *e.undo = ring;
            ring += (size_t)kMaxPos * e.row;
        }
}

// Before position j (pos, absolute) of a multi-position forward overwrites layer il's `kind` rows (a ring's or a slot's row
// pos % rows): logs them for stbl_rollback. by_kernel: the kernel that writes the ring saves the row into the ring's undo
// area itself, so only the record is made.
void state_undo(stbl_model *m, int il, int64_t pos, int j, StateKind kind, bool by_kernel = false) {
    for (int i : m->state.of[il]) {
        const StateEntry &e = m->state.e[i];
        if (e.kind != kind) continue;
        float *row = e.p + (size_t)(pos % e.rows) * e.row;
        if (!by_kernel) undo_save(m, row, e.row, j);
        else if (m->batch_n > 1) m->undo.push_back({row, *e.undo + (size_t)j * e.row, e.row, j});
    }
}
