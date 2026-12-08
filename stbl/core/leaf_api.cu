// The leaf's C entry points (core/leaf.h, stbl.h). Not a compile unit: stbl/model.cu includes it last, inside extern "C".

// The leaf the last stbl_draft_auto round hung for the forward at the current position: 1 and its depth (1: the runner-up of
// the first draft) and token; 0: none. The caller verifies [token, drafts, leaf] when there is one.
int stbl_draft_leaf(const stbl_model *m, int *depth, int *token) {
    int p0, d, t, c;
    if (!m->leaf || !stbl_leaf_get(m->leaf, &p0, &d, &t, &c) || p0 != m->pos) return 0;
    *depth = d, *token = t;
    return 1;
}

// The leaf's counts (core/leaf.h stbl_leaf_counts): 11 values into out [n]; 0 without a leaf state.
int stbl_leaf_stats(const stbl_model *m, double *out, int n) { return m->leaf ? stbl_leaf_counts(m->leaf, out, n) : 0; }

// A test's leaf (stbl/test_leaf.py): the next forward from the current position verifies nv drafts and this leaf at depth. 1: hung;
// 0: refused (the recipe's group rule or the width); -1: no leaf state (the recipe's switch is off).
int stbl_leaf_test(stbl_model *m, int nv, int depth, int token) {
    if (!m->leaf) {
        m->err = "no leaf state (the recipe's leaf switch is off)";
        return -1;
    }
    return stbl_leaf_force(m->leaf, m->pos, nv, depth, token);
}

// stbl_rollback after a verify forward, with its outcome: keep positions as stbl_rollback keeps them; leaf 1: the leaf was kept
// (keep = its depth + 1: the drafts before it, then the leaf in the place of draft depth - 1); k the first rejected draft (the
// drafts verified: none) and miss the main model's token there, the label of the leaf's temperature. Without a leaf state,
// stbl_rollback.
int stbl_rollback_path(stbl_model *m, int keep, int leaf, int k, int miss) {
    try {
        StblLeaf *L = m->leaf;
        int p0 = -1, dep = 0, tok = -1, col = -1;
        const bool hung = L && stbl_leaf_get(L, &p0, &dep, &tok, &col) && m->batch_pos0 == p0 && m->batch_n == col + 1;
        if (leaf && (!hung || keep != dep + 1 || k != dep - 1 || miss != tok))
            throw std::runtime_error("stbl_rollback_path: no leaf in the last forward to keep at " + std::to_string(keep) + " positions");
        if (hung && !leaf && keep > col)  // the leaf's column is not a position of the drafts' path
            throw std::runtime_error("stbl_rollback_path: " + std::to_string(keep) + " positions kept past the drafts' " + std::to_string(col));
        if (L) stbl_leaf_label(L, k, miss, leaf, m->st);
        // STBL_DRAFT_CAL (core/draft_cal.h): a kept leaf's round labels its drafts as the drafter's fit does (the drafts before the
        // leaf right, the draft it stands in for wrong), not as the keep - 1 that stbl_rollback would count
        std::unique_ptr<DraftCal> dc;
        const int nv = m->ext_nv;
        const bool rnd = m->round_open;
        if (leaf && m->dcal) dc = std::move(m->dcal);
        const int r = stbl_rollback(m, keep);
        if (dc) {
            m->dcal = std::move(dc);
            if (rnd && r >= 0) draft_cal_learn(m, nv, dep - 1);
        }
        if (r < 0) return -1;
        if (leaf) stbl_leaf_adopt_fn(L)(m, p0, dep, col, tok);
        if (L) stbl_leaf_disarm(L);
        return 0;
    } catch (const std::exception &e) {
        m->err = e.what();
        return -1;
    }
}
