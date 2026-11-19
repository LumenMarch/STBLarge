// split_engine.py: stbl/prefill.cuh lines 405-452, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

// Index picks of queries j0 .. j0 + nq - 1 of the pass (positions P0 + j) at index source layer il, as index_pick: the scores,
// for the queries past cand_blocks * cand_block positions the candidate blocks (chosen at the candidate layer, applied after
// it), the top index_topk.
void pf_index(stbl_model *m, PfState &p, int il, int P0, int j0, int nq) {
    const Cfg &c = m->c;
    DsPf &d = m->ds->pf;
    const Layer &owner = m->L[owner_of(c, il)];
    const int ratio = c.ds->ratio[il];
    for (int g0 = 0; g0 < nq; g0 += 64) {
        const int gn = std::min(64, nq - g0), jg = j0 + g0;
        int maxn = 0, maxm = 0, *nh = d.nq_h + jg, *nd = d.nq_dev + jg, *mh = d.nm_h + jg, *md = d.nm_dev + jg;
        for (int i = 0; i < gn; i++) {
            const int pos = P0 + jg + i;
            nh[i] = (pos + 1) / ratio;
            maxn = std::max(maxn, nh[i]);
            const bool cand = c.ds->cand_layer >= 0 && il >= c.ds->cand_layer && pos + 1 > (int64_t)c.ds->cand_blocks * c.ds->cand_block;
            mh[i] = cand ? nh[i] : 0;
            maxm = std::max(maxm, mh[i]);
        }
        CK(cudaMemcpyAsync(nd, nh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
        const size_t lds = (size_t)m->ctx + 8;
        if (m->ds->idx_cand && maxm > 0 && il > c.ds->cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
            if (!d.ckeep) throw std::runtime_error("prefill: no candidate buffers");
            CK(cudaMemcpyAsync(md, mh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
            int maxl = 0;
            for (int i = 0; i < gn; i++) maxl = std::max(maxl, mh[i] ? std::min(nh[i], c.ds->cand_blocks * c.ds->cand_block) : nh[i]);
            stbl_pf_index_cand(d.picks + (size_t)jg * c.ds->index_topk, c.ds->index_topk, d.iscore, lds,
                               d.idx_q + (size_t)g0 * c.ds->ih * c.ds->idim, owner.ds->idx_k, d.idx_w + (size_t)g0 * c.ds->ih, nd, md,
                               d.ckeep + (size_t)jg * d.ldk, d.ldk, d.cpicks, d.cnb, maxl, gn, c.ds->cand_block, c.ds->cand_blocks, c.ds->ih,
                               c.ds->index_topk, c.ds->window, m->st);
            continue;
        }
        if (maxn > c.ds->index_topk)
            stbl_pf_index_score(d.iscore, lds, d.idx_q + (size_t)g0 * c.ds->ih * c.ds->idim, owner.ds->idx_k, d.idx_w + (size_t)g0 * c.ds->ih,
                                nd, maxn, c.ds->ih, gn, m->st);
        if (maxm > 0) {
            if (!d.ckeep) throw std::runtime_error("prefill: no candidate buffers");
            CK(cudaMemcpyAsync(md, mh, gn * sizeof(int), cudaMemcpyHostToDevice, m->st));
            if (il == c.ds->cand_layer)
                stbl_pf_cand(d.ckeep + (size_t)jg * d.ldk, d.ldk, d.cbs, d.ldk, d.cnb, d.cpicks, d.iscore, lds, md, maxm, gn,
                             c.ds->cand_block, c.ds->cand_blocks, m->st);
            else
                stbl_pf_cand_mask(d.iscore, lds, d.ckeep + (size_t)jg * d.ldk, d.ldk, md, maxm, gn, c.ds->cand_block, m->st);
        }
        stbl_pf_index_topk(d.picks + (size_t)jg * c.ds->index_topk, c.ds->index_topk, d.iscore, lds, nd, gn, c.ds->index_topk, c.ds->window,
                           m->st);
    }
}
