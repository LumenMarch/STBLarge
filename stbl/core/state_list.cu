// The state list's core side (S6 of the generic-engine migration; core/state_list.h). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, after core/engine_multipos.cu.

// The recipe's state list, indexed by layer; at load once the state buffers exist, before the save areas are sized.
void state_build(stbl_model *m) {
    StateList &s = m->state;
    s = StateList();
    m->recipe->state(m, s);
    int layers = m->c.layers;
    for (const StateEntry &e : s.e) {
        if (e.kind == StateKind::kRecurrent) throw std::runtime_error("recurrent state is not handled by the core yet");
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
            if (!e.written) continue;
            const size_t rows = e.kind == StateKind::kRing ? kMaxPos : e.kind == StateKind::kSlot ? (size_t)e.rows
                                                                      : (size_t)((kMaxPos - 1 + e.per - 1) / e.per + 1);
            n += rows * e.row;
        }
        most = std::max(most, n);
    }
    return most;
}
