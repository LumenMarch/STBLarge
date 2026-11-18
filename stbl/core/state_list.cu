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
