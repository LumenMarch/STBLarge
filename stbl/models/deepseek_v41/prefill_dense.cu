// The DeepSeek-V4.1 recipe's part of the layer-wise prefill (S7 of the generic-engine migration; core/prefill_pass.cu runs
// the pass): its buffers (DsPf). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// core/prefill.cu.

// The dense part's buffers of a pass of at most p.ncap positions, in sub-chunks of p.sub.
void DsRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)c.ds->heads * c.ds->head_dim, N = p.ncap, S = std::min(p.sub, p.ncap);
    d.hb = a.dev16(N * H);
    d.pre_mix = a.dev(N * c.hc), d.pre_ffn = a.dev(N * c.hc), d.post2 = a.dev(N * c.hc), d.comb2 = a.dev(N * c.hc * c.hc);
    d.kvs = a.dev(N * c.ds->head_dim), d.compk = a.dev((N + 8) * c.ds->head_dim), d.compg = a.dev((N + 8) * c.ds->head_dim);
    d.picks = a.devi(N * c.ds->index_topk);
    d.h = a.dev(S * H), d.res = a.dev(S * H), d.t0 = a.dev(S * std::max<size_t>(qd, H));
    d.qr = a.dev(S * c.ds->q_rank), d.q = a.dev(S * qd), d.o = a.dev(S * qd), d.low = a.dev(S * c.ds->o_groups * c.ds->o_rank);
    d.idx_q = a.dev(S * c.ds->ih * c.ds->idim), d.idx_w = a.dev(S * c.ds->ih), d.part = a.dev(S * 65);
    d.pre_attn = a.dev(S * c.hc), d.post = a.dev(S * c.hc), d.comb = a.dev(S * c.hc * c.hc);
    d.attn_sc = a.dev(S * stbl_pf_attn_scores_per_query());
    d.iscore = a.dev((size_t)64 * (m->ctx + 8));  // 64 queries at a time
    d.lat = a.dev((N / 1 + 8) * c.ds->head_dim), d.keys = a.dev((N + 8) * c.ds->idim);
    d.moe_g_s = a.dev(S * c.inter), d.moe_u_s = a.dev(S * c.inter), d.moe_mid_s = a.dev(S * c.inter);
    const int rows = (m->ds->eng_ngram - 1) * m->ds->eng_heads, nl = (int)m->ds->eng_layers.size();
    if (nl) {
        d.eng_vals = a.dev(S * rows * 256), d.eng_kv = a.dev(S * (c.hc + 1) * c.dim);
        d.eng_raw = (uint8_t *)a.raw(S * rows * 264);
        a.host(d.eng_stage, (size_t)nl * N * rows * 264);
    }
    d.nq_dev = a.devi(N);  // per position of the pass: a pinned row is never rewritten while queued
    a.host(d.nq_h, N * sizeof(int));
    d.nm_dev = a.devi(N);
    a.host(d.nm_h, N * sizeof(int));
    if (c.ds->cand_layer >= 0 && m->ctx > (int64_t)c.ds->cand_blocks * c.ds->cand_block) {
        d.ldk = (size_t)m->ctx / c.ds->cand_block + 8;
        d.ckeep = (uint8_t *)a.raw(N * d.ldk);
        d.cbs = a.dev((size_t)64 * d.ldk);
        d.cnb = a.devi(64);
        d.cpicks = a.devi((size_t)64 * c.ds->cand_blocks);
    }
    d.mh = a.dev((size_t)128 * 3 * c.dim);
}
