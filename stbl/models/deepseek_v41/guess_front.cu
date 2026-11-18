// split_engine.py: stbl/model.cu lines 3470-3540, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- STBL_SPEC: the next layer's routing, guessed while a layer waits for its reads ---------------------

// Layer t's front half for the n positions on the stream sp_h (Engram, hc, attention, hc, ffn norm, router), on scratch
// buffers: the cache rows its attention writes (window slots, compressor state and rows, index keys: the core's
// guess_save from the state list) and the picks are saved first and put back after, its undo records dropped, so the real front half finds everything as it was. The
// router scores go to sp_rh.
void spec_front(stbl_model *m, int t, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[t];
    const int E = c.experts;
    CK(cudaEventRecord(m->sp_t0, m->st));
    if (l.ds->engram >= 0) {
        float *h = m->h;
        m->h = m->sp_h;
        engram(m, t, n);
        m->h = h;
    }
    stbl_hc_mixes_n(m->ds->sp_pre_attn, m->ds->sp_post, m->ds->sp_comb, m->sp_h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0], c.hc, c.dim,
                    c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->sp_h, m->ds->pre_mix, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, l.ds->norm[0], n, c.dim, c.eps, m->st);
    guess_save(m, t, m->pos, n);
    CK(cudaMemcpyAsync(m->ds->sp_picks, m->ds->picks, (size_t)kMaxPos * c.ds->index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    int npick[kMaxPos];
    memcpy(npick, m->ds->npick, sizeof npick);
    const std::vector<std::vector<char>> cand = m->ds->cand;
    const size_t undo_n = m->undo.size(), undo_used = m->undo_used;
    for (int part = 0; part < 3; part++) attention(m, t, m->sp_xn, m->ds->sp_sub, n, part);
    guess_restore(m);
    CK(cudaMemcpyAsync(m->ds->picks, m->ds->sp_picks, (size_t)kMaxPos * c.ds->index_topk * 4, cudaMemcpyDeviceToDevice, m->st));
    memcpy(m->ds->npick, npick, sizeof npick);
    m->ds->cand = cand;
    m->undo.resize(undo_n), m->undo_used = undo_used;
    stbl_hc_post_n(m->ds->sp_res, m->ds->sp_sub, m->sp_h, m->ds->sp_post, m->ds->sp_comb, c.hc, c.dim, n, m->st);
    stbl_hc_mixes_n(m->ds->sp_pre_ffn, m->ds->sp_post, m->ds->sp_comb, m->ds->sp_res, l.ds->hc_fn[1], l.ds->hc_scale[1], l.ds->hc_base[1], c.hc, c.dim,
                    c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
    stbl_hc_pre_n(m->t0, m->ds->sp_res, m->ds->sp_pre_attn, c.hc, c.dim, n, m->st);
    stbl_rms_norm(m->sp_xn, m->t0, l.ds->norm[1], n, c.dim, c.eps, m->st);
    router_gemv(l, m->sp_router, m->sp_xn, E, c.dim, n, m->st);
    route_scores(c.router, m->sp_router, n * E, m->st);
    CK(cudaMemcpyAsync(m->sp_rh, m->sp_router, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    if (m->spec == 1 && t + 1 < c.layers) {
        router_gemv(m->L[t + 1], m->sp_router2, m->sp_xn, E, c.dim, n, m->st);
        route_scores(c.router, m->sp_router2, n * E, m->st);
        CK(cudaMemcpyAsync(m->sp_rh2[(t + 1) & 1], m->sp_router2, (size_t)n * E * 4, cudaMemcpyDeviceToHost, m->st));
    }
    CK(cudaEventRecord(m->sp_t1, m->st));
    m->sp_ran = true;
}
