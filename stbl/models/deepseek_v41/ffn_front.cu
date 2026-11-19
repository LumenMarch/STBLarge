// The DeepSeek-V4.1 pieces of a layer's FFN side that the recipe gives the core's moe_front and its own front half (S4 of
// the generic-engine migration; moved from core/moe_sched.cu): the lens (STBL_LENS, Recipe::lookahead_input), the hc
// blocks riding a GEMV (STBL_HC_RIDE) and STBL_FUSE bit 2's early expert input (ds_xq_early). Not a compile unit:
// stbl/model.cu includes it inside the anonymous namespace, before core/moe_sched.cu.

// STBL_FUSE bit 2: the ffn norm writes the experts' FP8 input moe_xq (in the front half's graph), the shared expert reads it.
bool ds_xq_early(const stbl_model *m, const Layer &l) {
    return m->fuse_xq && l.sh_w1.type == DT_F8_E4M3 && l.sh_w3.type == DT_F8_E4M3;
}

// STBL_LENS: layer il + 1's router input from res, the stream after layer il's attention, into lens_xn.
void lens_input(stbl_model *m, int il, const float *res, int n) {
    const Cfg &c = m->c;
    const Layer &t = m->L[il + 1];
    if (!stbl_lens_pre(m->ds->lens_pre, res, t.ds->hc_fn[0], t.ds->hc_scale[0], t.ds->hc_base[0], c.hc, c.dim, c.eps, c.ds->hc_eps, n, m->st))
        stbl_hc_mixes_n(m->ds->lens_pre, m->ds->lens_post, m->ds->lens_comb, res, t.ds->hc_fn[0], t.ds->hc_scale[0], t.ds->hc_base[0], c.hc, c.dim,
                        c.ds->sinkhorn, c.eps, c.ds->hc_eps, n, m->st);
    if (!stbl_hc_pre_norm(m->ds->lens_xn, nullptr, m->ds->lens_t0, res, m->ds->lens_pre, t.ds->norm[1], c.hc, c.dim, c.eps, n, m->st)) {
        stbl_hc_pre_n(m->ds->lens_t0, res, m->ds->lens_pre, c.hc, c.dim, n, m->st);
        stbl_rms_norm(m->ds->lens_xn, m->ds->lens_t0, t.ds->norm[1], n, c.dim, c.eps, m->st);
    }
}

// STBL_HC_RIDE: the pending hc blocks on their own when the GEMV meant to carry them did not
void ride_flush(stbl_model *m, int n) {
    if (!m->ds->ride_on) return;
    m->ds->ride_on = false;
    if (!stbl_hc_ride_alone(&m->ds->ride, n, m->st)) throw std::runtime_error("STBL_HC_RIDE: hc shape not covered");
}
// STBL_HC_RIDE: whether this layer half's hc blocks ride (then pending in m->ride)
bool ride_set(stbl_model *m, int n, float *pre, const float *x, const float *fn, const float *scale, const float *base) {
    const Cfg &c = m->c;
    if (!(m->ds->hc_ride >> (n - 1) & 1) || !stbl_hc_ride_ok(c.hc, c.dim, x, fn, n)) return false;
    m->ds->ride = {pre, m->ds->post, m->ds->comb, scale, base, x, fn, c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps};
    m->ds->ride_on = true;
    return true;
}
