// split_engine.py: stbl/model.cu lines 4577-4590, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Keeps the first `keep` positions of the last forward and drops the rest.
void rollback(stbl_model *m, int keep) {
    if (keep < 0 || keep > m->batch_n) throw std::runtime_error("bad rollback");
    if (!m->undo.empty()) {
        bool any = false;
        for (auto it = m->undo.rbegin(); it != m->undo.rend(); ++it)
            if (it->j >= keep) {
                CK(cudaMemcpyAsync(it->dst, it->saved, it->n * 4, cudaMemcpyDeviceToDevice, m->st));
                any = true;
            }
        if (any) CK(cudaStreamSynchronize(m->st));
    }
    m->pos = m->batch_pos0 + keep;
    m->rec_pend = std::min(m->rec_pend, keep);  // kRecurrent: the dropped positions are never folded (no copy)
    if (m->state.hist) m->state.hist->resize(m->pos);
    m->batch_n = keep;
    m->l20_pruned = false, m->l20_orig_n = 0;
    m->undo.clear(), m->undo_used = 0;
}
