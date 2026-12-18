// split_engine.py: stbl/model.cu lines 3470-3540, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- STBL_SPEC: the next layer's routing, guessed while a layer waits for its reads ---------------------

// Recipe::guess_front: layer t's front half for the n positions on the stream sp_h (Engram, hc, attention, hc, ffn norm) into
// sp_xn, on scratch buffers: the cache rows its attention writes (window slots, compressor state and rows, index keys: the
// core's guess_save from the state list) and the picks are saved first and put back after, its undo records dropped, so the
// real front half finds everything as it was.
void ds_guess_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[t];
    if (ds_of(l)->engram >= 0) {
        float *h = m->h;
        m->h = m->sp_h;
        engram(m, t, n);
        m->h = h;
    }
    stbl_hc_mixes_n(ds_of(m)->sp_pre_attn, ds_of(m)->sp_post, ds_of(m)->sp_comb, m->sp_h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                    ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->sp_h, ds_of(m)->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, ds_of(l)->norm[0], n, c.dim, c.eps, m->st);
    guess_save(m, t, m->pos, n);
    CK(cudaMemcpyAsync(ds_of(m)->sp_picks, ds_of(m)->picks, (size_t)kMaxPos * ds_of(c)->index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    int npick[kMaxPos];
    memcpy(npick, ds_of(m)->npick, sizeof npick);
    const std::vector<std::vector<char>> cand = ds_of(m)->cand;
    const size_t undo_n = m->undo.size(), undo_used = m->undo_used;
    const int saved_lf = ds_of(m)->lf_col;
    ds_of(m)->lf_col = -1;
    if (saved_lf == n - 1 && ds_of(c)->ratio[t]) {
        CK(cudaMemcpyAsync(ds_of(m)->picks + (size_t)(n - 1) * ds_of(c)->index_topk, ds_of(m)->lf_picks,
                           (size_t)ds_of(c)->index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
        ds_of(m)->npick[n - 1] = std::min(ds_of(c)->index_topk, ((int)m->pos + n) / pick_ratio(c, t));
    }
    for (int part = 0; part < 3; part++) attention(m, t, m->sp_xn, ds_of(m)->sp_sub, n, part);
    ds_of(m)->lf_col = saved_lf;
    guess_restore(m);
    CK(cudaMemcpyAsync(ds_of(m)->picks, ds_of(m)->sp_picks, (size_t)kMaxPos * ds_of(c)->index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    memcpy(ds_of(m)->npick, npick, sizeof npick);
    ds_of(m)->cand = cand;
    m->undo.resize(undo_n), m->undo_used = undo_used;
    stbl_hc_post_n(ds_of(m)->sp_res, ds_of(m)->sp_sub, m->sp_h, ds_of(m)->sp_post, ds_of(m)->sp_comb, c.hc, c.dim, n, m->st);
    stbl_hc_mixes_n(ds_of(m)->sp_pre_ffn, ds_of(m)->sp_post, ds_of(m)->sp_comb, ds_of(m)->sp_res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim,
                    ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, ds_of(m)->sp_res, ds_of(m)->sp_pre_attn, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, ds_of(l)->norm[1], n, c.dim, c.eps, m->st);
}
