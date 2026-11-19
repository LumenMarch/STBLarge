// split_engine.py: stbl/model.cu lines 3036-3318, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- attention ------------------------------------------------------------------------------------

int owner_of(const Cfg &c, int il) {
    int o = -1;
    for (int s : c.kv_source) if (s <= il) o = s;
    return o;
}

// The compression ratio of the latest index source layer up to il (whose picks layer il reads).
int pick_ratio(const Cfg &c, int il) {
    int r = 0;
    for (int s : c.index_source) if (s <= il) r = c.ratio[s];
    if (!r) throw std::runtime_error("no index source layer before a compressed layer");
    return r;
}

// official select_candidate_blocks for one decode query: blocks scored by their best position, the
// newest (partial) block pinned, top `blocks` blocks kept.
std::vector<char> candidate_mask(const std::vector<float> &s, int n, int blocks, int block) {
    const int nb = (n + block - 1) / block;
    std::vector<float> bs(nb, -INFINITY);
    for (int i = 0; i < n; i++) bs[i / block] = std::max(bs[i / block], s[i]);
    bs[(n - 1) / block] = INFINITY;
    std::vector<int> o(nb);
    std::iota(o.begin(), o.end(), 0);
    const int k = std::min(blocks, nb);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return bs[a] > bs[b] || (bs[a] == bs[b] && a < b); });
    std::vector<char> keep(n, 0);
    for (int j = 0; j < k; j++)
        if (bs[o[j]] > -INFINITY)
            for (int i = o[j] * block; i < std::min(n, (o[j] + 1) * block); i++) keep[i] = 1;
    return keep;
}

// Indexer scores of position j of an index source layer (its idx_q / idx_w already computed): keeps the
// top index_topk compressed positions as that position's shared picks. Up to cand_blocks * cand_block
// positions every candidate block survives (the scores are finite), so the picks are a top-k on the device;
// past that the candidate mask runs on the host.
void index_pick(stbl_model *m, int il, int j, int comp_len) {
    const Cfg &c = m->c;
    const Layer &owner = m->L[owner_of(c, il)];
    const int k = std::min(c.index_topk, comp_len);
    int *picks = m->picks + (size_t)j * c.index_topk;
    m->npick[j] = k;
    const bool host = c.cand_layer >= 0 && m->pos + j + 1 > (int64_t)c.cand_blocks * c.cand_block;
    if (comp_len > k || host)
        stbl_index_score(m->idx_score, m->idx_q + (size_t)j * c.ih * c.idim, owner.idx_k, m->idx_w + (size_t)j * c.ih,
                         comp_len, c.ih, c.idim, m->st);
    if (!host) {
        stbl_index_topk(picks, m->idx_score, comp_len, k, c.window, m->st);
        return;
    }
    std::vector<float> s = to_host(m, m->idx_score, comp_len);
    if (il == c.cand_layer) {
        m->cand[j] = candidate_mask(s, comp_len, c.cand_blocks, c.cand_block);
    } else if (c.cand_layer >= 0 && il > c.cand_layer) {
        for (int i = 0; i < comp_len; i++) if (!m->cand[j][i]) s[i] = -INFINITY;
    }
    std::vector<int> o(comp_len);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    for (int &p : o) p += c.window;  // decode: every pick is < comp_len, so valid
    CK(cudaMemcpyAsync(picks, o.data(), (size_t)k * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
}

// STBL_IDX_BATCH: index_pick for positions 0 .. n - 1 of the forward at index source layer il (its keys and every
// position's idx_q / idx_w in place), as pf_index does it: position j's query reads its (pos + 1) / ratio keys, past
// cand_blocks * cand_block positions with the candidate blocks (chosen at the candidate layer, applied after it).
// The counts' pinned row is the layer's own; a forward ends with a sync before the next one rewrites it.
void index_batch(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    const Layer &owner = m->L[owner_of(c, il)];
    const int ratio = c.ratio[il];
    int *nh = m->ib_nh + (size_t)il * 2 * kMaxPos, *mh = nh + kMaxPos;
    int *nd = m->ib_nd + (size_t)il * 2 * kMaxPos, *md = nd + kMaxPos;
    int maxn = 0, maxm = 0;
    for (int j = 0; j < n; j++) {
        const int64_t pos = m->pos + j;
        nh[j] = (int)((pos + 1) / ratio);
        m->npick[j] = std::min(c.index_topk, nh[j]);
        maxn = std::max(maxn, nh[j]);
        const bool cand = c.cand_layer >= 0 && il >= c.cand_layer && pos + 1 > (int64_t)c.cand_blocks * c.cand_block;
        mh[j] = cand ? nh[j] : 0;
        maxm = std::max(maxm, mh[j]);
    }
    CK(cudaMemcpyAsync(nd, nh, 2 * kMaxPos * sizeof(int), cudaMemcpyHostToDevice, m->st));
    const size_t lds = (size_t)m->ctx + 8;
    if (m->idx_cand && maxm > 0 && il > c.cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
        if (!m->ib_keep) throw std::runtime_error("no candidate buffers");
        int maxl = 0;
        for (int j = 0; j < n; j++) maxl = std::max(maxl, mh[j] ? std::min(nh[j], c.cand_blocks * c.cand_block) : nh[j]);
        stbl_pf_index_cand(m->picks, c.index_topk, m->ib_score, lds, m->idx_q, owner.idx_k, m->idx_w, nd, md, m->ib_keep,
                           m->ib_ldk, m->ib_cpicks, m->ib_nb, maxl, n, c.cand_block, c.cand_blocks, c.ih, c.index_topk, c.window,
                           m->st);
        return;
    }
    if (maxn > c.index_topk)
        (m->idx_share && n > 1 ? stbl_pf_index_score_q : stbl_pf_index_score)(m->ib_score, lds, m->idx_q, owner.idx_k, m->idx_w, nd,
                                                                              maxn, c.ih, n, m->st);
    if (maxm > 0) {
        if (!m->ib_keep) throw std::runtime_error("no candidate buffers");
        if (il == c.cand_layer)
            stbl_pf_cand(m->ib_keep, m->ib_ldk, m->ib_bs, m->ib_ldk, m->ib_nb, m->ib_cpicks, m->ib_score, lds, md, maxm, n,
                         c.cand_block, c.cand_blocks, m->st);
        else
            stbl_pf_cand_mask(m->ib_score, lds, m->ib_keep, m->ib_ldk, md, maxm, n, c.cand_block, m->st);
    }
    stbl_pf_index_topk(m->picks, c.index_topk, m->ib_score, lds, nd, n, c.index_topk, c.window, m->st);
}

// low = wo_a o, grouped (block-diagonal over the o_groups); the exact FP8 copy when there is one.
void wo_a_gemv(stbl_model *m, const Layer &l, int n) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)c.heads * c.head_dim;
    if (l.wo_a8) stbl_gemv_fp8w_n(m->low, l.wo_a8, l.wo_a8s, m->o, qd, c.o_groups * c.o_rank, (int)qd / c.o_groups, 1, c.o_rank, n, m->st);
    else stbl_gemv_bf16_n(m->low, l.wo_a.w, m->o, qd, c.o_groups * c.o_rank, (int)qd / c.o_groups, 1, c.o_rank, n, m->st);
}

// RoPE of the forward's positions pos .. pos + n - 1 (in a graph forward the first one is read from d_pos).
void rope_pos(stbl_model *m, int ratio, float *x, size_t xs, int n, int heads, int width, int inverse) {
    const float *t = ratio ? m->rope_comp : m->rope_plain;
    if (m->graph_now) stbl_rope_n_at(x, xs, t, (const int *)m->d_pos, n, heads, width, m->c.rope, inverse, m->st);
    else stbl_rope_n(x, xs, t + (size_t)m->pos * m->c.rope, n, heads, width, m->c.rope, inverse, m->st);
}

// part 0: the products before the per-position loop (fixed shape), 1: the loop, 2: the output products (fixed shape).
void attention(stbl_model *m, int il, const float *x, float *out, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int ratio = c.ratio[il];
    const size_t qd = (size_t)c.heads * c.head_dim;
    const bool fz = m->fuse & 1;  // STBL_FUSE bit 1
    const float *cs = ratio ? m->rope_comp : m->rope_plain;  // rope_pos's table and first position
    const int *cs_pos = m->graph_now ? (const int *)m->d_pos : nullptr;
    if (!m->graph_now) cs += (size_t)m->pos * c.rope;
    if (part == 0) {
        // STBL_GEMV_MERGE bit 4: wq_a and wkv in one launch, wkv's output in t0 past wq_a's kMaxPos rows
        const bool am = (m->gmerge & 4) && l.wq_a.type == DT_F8_E4M3 && l.wkv.type == DT_F8_E4M3 && l.wq_a.k == l.wkv.k;
        float *kvt = m->t0;
        bool amd = false;
        if (am) {
            if (!m->xq_attn) stbl_act_quant_fp8_to(m->xq, x, n * l.wq_a.k, m->st);
            float *ay[2] = {m->t0, m->t0 + (size_t)kMaxPos * l.wq_a.rows};
            const void *aw[2] = {l.wq_a.w, l.wkv.w}, *as[2] = {l.wq_a.s, l.wkv.s};
            const int ar[2] = {l.wq_a.rows, l.wkv.rows}, a1[2] = {1, 1};
            amd = stbl_gemv_multi(1, 2, ay, aw, as, ar, a1, m->xq, 0, l.wq_a.k, n, m->st);
            if (amd) kvt = ay[1];
        }
        if (!amd) gemv_n(m, l.wq_a, m->t0, x, n, true, (am || m->xq_attn) && l.wq_a.type == DT_F8_E4M3);
        const bool q2 = fz && !(m->fuse_skip & 2) && stbl_norm_q(m->qr, m->xq2, m->t0, l.q_norm, n, c.q_rank, c.eps, nullptr, nullptr, 0, m->st);
        if (!q2) stbl_rms_norm(m->qr, m->t0, l.q_norm, n, c.q_rank, c.eps, m->st);
        if (!amd) gemv_n(m, l.wkv, m->t0, x, n, true, l.wq_a.type == DT_F8_E4M3);  // before wq_b, which requantizes m->xq
        if (!fz || (m->fuse_skip & 4) || !stbl_norm_q(m->kvs, nullptr, kvt, l.kv_norm, n, c.head_dim, c.eps, cs, cs_pos, c.rope, m->st)) {
            stbl_rms_norm(m->kvs, kvt, l.kv_norm, n, c.head_dim, c.eps, m->st);
            rope_pos(m, ratio, m->kvs, c.head_dim, n, 1, c.head_dim, 0);
            stbl_act_quant_fp8(m->kvs, n * c.head_dim, m->st);
        }
        if (q2 && l.wq_b.type == DT_F8_E4M3) {
            if (m->ride_on && stbl_gemv_fp8_n_hc(&m->ride, m->q, l.wq_b.w, l.wq_b.s, m->xq2, l.wq_b.rows, l.wq_b.k, 1, n, m->st))
                m->ride_on = false;
            else stbl_gemv_fp8_n(m->q, l.wq_b.w, l.wq_b.s, m->xq2, l.wq_b.rows, l.wq_b.k, 1, n, m->st);
        } else gemv_n(m, l.wq_b, m->q, m->qr, n, true);
        ride_flush(m, n);
        rope_pos(m, ratio, m->q, qd, n, c.heads, c.head_dim, 0);
        if (ratio) {
            if (l.kv_source) {  // STBL_GEMV_MERGE bit 8: wkv and wgate in one launch
                const bool cm = (m->gmerge & 8) && ratio > 1 && l.comp_wkv.type == DT_BF16 && l.comp_gate.type == DT_BF16 &&
                                l.comp_wkv.k == l.comp_gate.k;
                float *cy[2] = {m->compk, m->compg};
                const void *cw[2] = {l.comp_wkv.w, l.comp_gate.w};
                const int cr[2] = {l.comp_wkv.rows, l.comp_gate.rows}, c0[2] = {0, 0};
                if (!cm || !stbl_gemv_multi(0, 2, cy, cw, nullptr, cr, c0, x, (size_t)l.comp_wkv.k, l.comp_wkv.k, n, m->st)) {
                    gemv_n(m, l.comp_wkv, m->compk, x, n, ratio == 1);
                    if (ratio > 1) gemv_n(m, l.comp_gate, m->compg, x, n, false);
                }
            }
            if (l.index_source) {
                if (q2 && l.idx_wq_b.type == DT_F8_E4M3)
                    stbl_gemv_fp8_n(m->idx_q, l.idx_wq_b.w, l.idx_wq_b.s, m->xq2, l.idx_wq_b.rows, l.idx_wq_b.k, 1, n, m->st);
                else gemv_n(m, l.idx_wq_b, m->idx_q, m->qr, n, true);
                if (!fz || (m->fuse_skip & 8) || !stbl_rope_quant_n(m->idx_q, (size_t)c.ih * c.idim, cs, cs_pos, n, c.ih, c.idim, c.rope, 0, 1, m->st)) {
                    rope_pos(m, ratio, m->idx_q, (size_t)c.ih * c.idim, n, c.ih, c.idim, 0);
                    stbl_act_quant_fp4(m->idx_q, n * c.ih * c.idim, 32, 0, m->st);
                }
                gemv_n(m, l.idx_proj, m->idx_w, x, n, true);
                stbl_scale_bf16(m->idx_w, (float)(1.0 / sqrt((double)c.idim) * (1.0 / sqrt((double)c.ih))), n * c.ih, m->st);
            }
        }
        return;
    }
    if (part == 2) {
        if (m->attn_batch) {  // all positions at once, then their window slots (the loop logged the undo records)
            const int *pd = m->graph_now ? (const int *)m->d_pos : nullptr;
            const int rs = ratio ? pick_ratio(c, il) : 0, last = (int)m->pos + n - 1;
            const int nmax = m->graph_now ? c.window + (ratio ? c.index_topk : 0)
                                          : std::min(c.window, last + 1) + (ratio ? std::min(c.index_topk, (last + 1) / rs) : 0);
            stbl_sparse_attn_n(m->o, m->q, l.win_kv, c.window, ratio ? m->L[owner_of(c, il)].comp_kv : l.win_kv, m->kvs,
                               m->picks, c.index_topk, c.index_topk, rs, pd, (int)m->pos, n, nmax, l.sinks, c.heads,
                               c.head_dim, (float)(1.0 / sqrt((double)c.head_dim)), m->st);
            stbl_win_write(l.win_kv, c.window, m->kvs, m->batch_n > 1 ? m->undo_win + (size_t)il * kMaxPos * c.head_dim : nullptr,
                           pd, (int)m->pos, n, c.head_dim, m->st);
        }
        mark(m, T_ATTN);
        if (!fz || (m->fuse_skip & 16) || !stbl_rope_quant_n(m->o, qd, cs, cs_pos, n, c.heads, c.head_dim, c.rope, 1, 0, m->st)) {
            rope_pos(m, ratio, m->o, qd, n, c.heads, c.head_dim, 1);
            stbl_act_quant_fp8(m->o, n * (int)qd, m->st);
        }
        wo_a_gemv(m, l, n);
        gemv_n(m, l.wo_b, out, m->low, n, true);
        return;
    }
    const float *comp_kv = ratio ? m->L[owner_of(c, il)].comp_kv : nullptr;
    // STBL_IDX_BATCH: the keys of all positions first (a query reads none of the later ones), then index_batch
    const bool ib = ratio && l.index_source && m->idx_batch && m->attn_batch;
    mark(m, T_ATTN_POS);
    for (int j = 0; j < n; j++) {
        const int pos = m->pos + j;
        float *slot_kv = l.win_kv + (size_t)(pos % c.window) * c.head_dim;
        if (!m->attn_batch) {
            undo_save(m, slot_kv, c.head_dim, j);
            CK(cudaMemcpyAsync(slot_kv, m->kvs + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
        } else if (m->batch_n > 1) {  // part 2 saves the slot there before writing it
            m->undo.push_back({slot_kv, m->undo_win + ((size_t)il * kMaxPos + j) * c.head_dim, (size_t)c.head_dim, j});
        }
        const int nwin = std::min(c.window, pos + 1);
        if (ratio) {
            const int comp_len = (pos + 1) / ratio;
            bool have_latent = false;
            // the latent and the index key are built in place in their cache rows
            float *lat = l.kv_source ? l.comp_kv + (size_t)(pos / ratio) * c.head_dim : nullptr;
            if (l.kv_source) {  // Compressor
                if (ratio == 1) {
                    stbl_rms_norm(lat, m->compk + (size_t)j * c.head_dim, l.comp_norm, 1, c.head_dim, c.eps, m->st);
                    have_latent = true;
                } else {
                    const int slot = pos % ratio;
                    float *skv = l.comp_state_kv + (size_t)slot * c.head_dim, *ssc = l.comp_state_sc + (size_t)slot * c.head_dim;
                    undo_save(m, skv, c.head_dim, j);
                    undo_save(m, ssc, c.head_dim, j);
                    CK(cudaMemcpyAsync(skv, m->compk + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ssc, m->compg + (size_t)j * c.head_dim, (size_t)c.head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    if ((pos + 1) % ratio == 0) {
                        stbl_compress_pool(m->t0, l.comp_state_kv, l.comp_state_sc, ratio, c.head_dim, m->st);
                        stbl_rms_norm(lat, m->t0, l.comp_norm, 1, c.head_dim, c.eps, m->st);
                        have_latent = true;
                    }
                }
            }
            const float *lat_cs = m->rope_comp + (size_t)(pos + 1 - ratio) * c.rope;
            if (l.index_source) {
                if (have_latent) {  // index keys from the latent before its RoPE
                    float *key = l.idx_k + (size_t)(pos / ratio) * c.idim;
                    gemv(m, l.idx_wk, m->t0, lat, true);
                    stbl_rms_norm(key, m->t0, l.idx_k_norm, 1, c.idim, c.eps, m->st);
                    stbl_rope(key, lat_cs, 1, c.idim, c.rope, 0, m->st);
                    stbl_act_quant_fp4(key, c.idim, 32, 0, m->st);
                }
                if (ib) m->npick[j] = std::min(c.index_topk, comp_len);  // the picks after the loop
                else if (comp_len == 0) m->npick[j] = 0;
                else index_pick(m, il, j, comp_len);
            }
            if (have_latent) {
                stbl_rope(lat, lat_cs, 1, c.head_dim, c.rope, 0, m->st);
                stbl_act_quant_fp4(lat, c.head_dim, 16, 1, m->st);
            }
        }
        const int npick = ratio ? m->npick[j] : 0;
        if (m->attn_batch) {  // part 2 counts the picks from the position
            if (ratio && npick != std::min(c.index_topk, (pos + 1) / pick_ratio(c, il))) throw std::runtime_error("unexpected pick count");
            continue;
        }
        int *aidx = m->attn_idx + (size_t)j * (c.window + c.index_topk + 8);
        stbl_attn_idx(aidx, nwin, m->picks + (size_t)j * c.index_topk, npick, m->st);
        stbl_sparse_attn(m->o + (size_t)j * qd, m->q + (size_t)j * qd, l.win_kv, c.window, comp_kv ? comp_kv : l.win_kv,
                         aidx, nwin + npick, l.sinks, c.heads, c.head_dim, (float)(1.0 / sqrt((double)c.head_dim)),
                         m->st);
    }
    if (ib) index_batch(m, il, n);
}
