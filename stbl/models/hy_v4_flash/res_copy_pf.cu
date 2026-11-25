// STBL_F12_RES: HyResRecipe's layer-wise prefill front (models/hy_v4_flash/res_copy.cu; checked by scripts/f12/check_res_copy.py).
// Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after models/hy_v4_flash/prefill.cu.

// Copy of HyRecipe::pf_front (prefill.cu): hy_res_attention_at for hy_attention_at.
void HyResRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    HyState &s = *hy_of(m);
    HyPf &f = s.pf;
    const HyLayer &W = s.layer[il];
    const size_t H = (size_t)c.hc * c.dim;
    for (int g = 0; g < sn; g += kMaxPos) {
        const int cnt = std::min(kMaxPos, sn - g), j = j0 + g;
        float *Sg = f.S + j * H;
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[0], W.hc_scale[0], W.hc_base[0], 2 * c.hc, s.c.hc_mag, cnt);
        hy_pre_norm(m, s.x, m->t0, Sg, s.pre, W.in_norm, cnt);
        hy_res_attention_at(m, il, cnt, m->pos + j, m->sub, false, Sg, Sg, s.post);  // and attn_hc's post into Sg
        hy_mixes(m, s.pre, s.post, Sg, W.hc_fn[1], W.hc_scale[1], W.hc_base[1], 2 * c.hc, s.c.hc_mag, cnt);
        HY_RES_CK(cudaMemcpyAsync(f.post + (size_t)j * c.hc, s.post, (size_t)cnt * c.hc * 4, cudaMemcpyDeviceToDevice, m->st));
        hy_pre_norm(m, p.xn + (size_t)g * c.dim, m->t0, Sg, s.pre, W.post_norm, cnt);
    }
}
