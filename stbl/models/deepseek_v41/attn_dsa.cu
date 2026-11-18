// split_engine.py: stbl/model.cu lines 3036-3318, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// Official precompute_freqs_cis in fp32: base frequencies, YaRN ramp when orig > 0.
float *rope_table(int dim, int ctx, double orig, double base, double factor, double fast, double slow) {
    std::vector<float> freqs(dim / 2);
    for (int i = 0; i < dim / 2; i++) freqs[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
    if (orig > 0) {
        auto corr = [&](double rot) { return dim * log(orig / (rot * 2 * M_PI)) / (2 * log(base)); };
        const int low = std::max((int)floor(corr(fast)), 0), high = std::min((int)ceil(corr(slow)), dim - 1);
        const float span = (float)std::max((double)(high - low), 1e-3);
        for (int i = 0; i < dim / 2; i++) {
            const float ramp = std::min(std::max(((float)i - (float)low) / span, 0.f), 1.f);
            const float smooth = 1 - ramp;
            freqs[i] = freqs[i] / (float)factor * (1 - smooth) + freqs[i] * smooth;
        }
    }
    std::vector<float> t((size_t)ctx * dim);
    for (int p = 0; p < ctx; p++)
        for (int i = 0; i < dim / 2; i++) {
            const float a = (float)p * freqs[i];
            t[((size_t)p * (dim / 2) + i) * 2] = cosf(a);
            t[((size_t)p * (dim / 2) + i) * 2 + 1] = sinf(a);
        }
    float *d = dalloc(t.size());
    CK(cudaMemcpy(d, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

// ---- attention ------------------------------------------------------------------------------------

int owner_of(const Cfg &c, int il) {
    int o = -1;
    for (int s : c.ds->kv_source) if (s <= il) o = s;
    return o;
}

// The compression ratio of the latest index source layer up to il (whose picks layer il reads).
int pick_ratio(const Cfg &c, int il) {
    int r = 0;
    for (int s : c.ds->index_source) if (s <= il) r = c.ds->ratio[s];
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
    const int k = std::min(c.ds->index_topk, comp_len);
    int *picks = m->ds->picks + (size_t)j * c.ds->index_topk;
    m->ds->npick[j] = k;
    const bool host = c.ds->cand_layer >= 0 && m->pos + j + 1 > (int64_t)c.ds->cand_blocks * c.ds->cand_block;
    if (comp_len > k || host)
        stbl_index_score(m->ds->idx_score, m->ds->idx_q + (size_t)j * c.ds->ih * c.ds->idim, owner.ds->idx_k, m->ds->idx_w + (size_t)j * c.ds->ih,
                         comp_len, c.ds->ih, c.ds->idim, m->st);
    if (!host) {
        stbl_index_topk(picks, m->ds->idx_score, comp_len, k, c.ds->window, m->st);
        return;
    }
    std::vector<float> s = to_host(m, m->ds->idx_score, comp_len);
    if (il == c.ds->cand_layer) {
        m->ds->cand[j] = candidate_mask(s, comp_len, c.ds->cand_blocks, c.ds->cand_block);
    } else if (c.ds->cand_layer >= 0 && il > c.ds->cand_layer) {
        for (int i = 0; i < comp_len; i++) if (!m->ds->cand[j][i]) s[i] = -INFINITY;
    }
    std::vector<int> o(comp_len);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    for (int &p : o) p += c.ds->window;  // decode: every pick is < comp_len, so valid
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
    const int ratio = c.ds->ratio[il];
    int *nh = m->ds->ib_nh + (size_t)il * 2 * kMaxPos, *mh = nh + kMaxPos;
    int *nd = m->ds->ib_nd + (size_t)il * 2 * kMaxPos, *md = nd + kMaxPos;
    int maxn = 0, maxm = 0;
    for (int j = 0; j < n; j++) {
        const int64_t pos = m->pos + j;
        nh[j] = (int)((pos + 1) / ratio);
        m->ds->npick[j] = std::min(c.ds->index_topk, nh[j]);
        maxn = std::max(maxn, nh[j]);
        const bool cand = c.ds->cand_layer >= 0 && il >= c.ds->cand_layer && pos + 1 > (int64_t)c.ds->cand_blocks * c.ds->cand_block;
        mh[j] = cand ? nh[j] : 0;
        maxm = std::max(maxm, mh[j]);
    }
    CK(cudaMemcpyAsync(nd, nh, 2 * kMaxPos * sizeof(int), cudaMemcpyHostToDevice, m->st));
    const size_t lds = (size_t)m->ctx + 8;
    if (m->ds->idx_cand && maxm > 0 && il > c.ds->cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
        if (!m->ds->ib_keep) throw std::runtime_error("no candidate buffers");
        int maxl = 0;
        for (int j = 0; j < n; j++) maxl = std::max(maxl, mh[j] ? std::min(nh[j], c.ds->cand_blocks * c.ds->cand_block) : nh[j]);
        stbl_pf_index_cand(m->ds->picks, c.ds->index_topk, m->ds->ib_score, lds, m->ds->idx_q, owner.ds->idx_k, m->ds->idx_w, nd, md, m->ds->ib_keep,
                           m->ds->ib_ldk, m->ds->ib_cpicks, m->ds->ib_nb, maxl, n, c.ds->cand_block, c.ds->cand_blocks, c.ds->ih, c.ds->index_topk, c.ds->window,
                           m->st);
        return;
    }
    if (maxn > c.ds->index_topk)
        (m->ds->idx_share && n > 1 ? stbl_pf_index_score_q : stbl_pf_index_score)(m->ds->ib_score, lds, m->ds->idx_q, owner.ds->idx_k, m->ds->idx_w, nd,
                                                                              maxn, c.ds->ih, n, m->st);
    if (maxm > 0) {
        if (!m->ds->ib_keep) throw std::runtime_error("no candidate buffers");
        if (il == c.ds->cand_layer)
            stbl_pf_cand(m->ds->ib_keep, m->ds->ib_ldk, m->ds->ib_bs, m->ds->ib_ldk, m->ds->ib_nb, m->ds->ib_cpicks, m->ds->ib_score, lds, md, maxm, n,
                         c.ds->cand_block, c.ds->cand_blocks, m->st);
        else
            stbl_pf_cand_mask(m->ds->ib_score, lds, m->ds->ib_keep, m->ds->ib_ldk, md, maxm, n, c.ds->cand_block, m->st);
    }
    stbl_pf_index_topk(m->ds->picks, c.ds->index_topk, m->ds->ib_score, lds, nd, n, c.ds->index_topk, c.ds->window, m->st);
}

// low = wo_a o, grouped (block-diagonal over the o_groups); the exact FP8 copy when there is one.
void wo_a_gemv(stbl_model *m, const Layer &l, int n) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)c.ds->heads * c.ds->head_dim;
    if (l.ds->wo_a8) stbl_gemv_fp8w_n(m->ds->low, l.ds->wo_a8, l.ds->wo_a8s, m->ds->o, qd, c.ds->o_groups * c.ds->o_rank, (int)qd / c.ds->o_groups, 1, c.ds->o_rank, n, m->st);
    else stbl_gemv_bf16_n(m->ds->low, l.ds->wo_a.w, m->ds->o, qd, c.ds->o_groups * c.ds->o_rank, (int)qd / c.ds->o_groups, 1, c.ds->o_rank, n, m->st);
}

// RoPE of the forward's positions pos .. pos + n - 1 (in a graph forward the first one is read from d_pos).
void rope_pos(stbl_model *m, int ratio, float *x, size_t xs, int n, int heads, int width, int inverse) {
    const float *t = ratio ? m->ds->rope_comp : m->ds->rope_plain;
    if (m->graph_now) stbl_rope_n_at(x, xs, t, (const int *)m->d_pos, n, heads, width, m->c.ds->rope, inverse, m->st);
    else stbl_rope_n(x, xs, t + (size_t)m->pos * m->c.ds->rope, n, heads, width, m->c.ds->rope, inverse, m->st);
}

// part 0: the products before the per-position loop (fixed shape), 1: the loop, 2: the output products (fixed shape).
void attention(stbl_model *m, int il, const float *x, float *out, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int ratio = c.ds->ratio[il];
    const size_t qd = (size_t)c.ds->heads * c.ds->head_dim;
    const bool fz = m->fuse & 1;  // STBL_FUSE bit 1
    const float *cs = ratio ? m->ds->rope_comp : m->ds->rope_plain;  // rope_pos's table and first position
    const int *cs_pos = m->graph_now ? (const int *)m->d_pos : nullptr;
    if (!m->graph_now) cs += (size_t)m->pos * c.ds->rope;
    if (part == 0) {
        // STBL_GEMV_MERGE bit 4: wq_a and wkv in one launch, wkv's output in t0 past wq_a's kMaxPos rows
        const bool am = (m->gmerge & 4) && l.ds->wq_a.type == DT_F8_E4M3 && l.ds->wkv.type == DT_F8_E4M3 && l.ds->wq_a.k == l.ds->wkv.k;
        float *kvt = m->t0;
        bool amd = false;
        if (am) {
            if (!m->ds->xq_attn) stbl_act_quant_fp8_to(m->xq, x, n * l.ds->wq_a.k, m->st);
            float *ay[2] = {m->t0, m->t0 + (size_t)kMaxPos * l.ds->wq_a.rows};
            const void *aw[2] = {l.ds->wq_a.w, l.ds->wkv.w}, *as[2] = {l.ds->wq_a.s, l.ds->wkv.s};
            const int ar[2] = {l.ds->wq_a.rows, l.ds->wkv.rows}, a1[2] = {1, 1};
            amd = stbl_gemv_multi(1, 2, ay, aw, as, ar, a1, m->xq, 0, l.ds->wq_a.k, n, m->st);
            if (amd) kvt = ay[1];
        }
        if (!amd) gemv_n(m, l.ds->wq_a, m->t0, x, n, true, (am || m->ds->xq_attn) && l.ds->wq_a.type == DT_F8_E4M3);
        const bool q2 = fz && !(m->ds->fuse_skip & 2) && stbl_norm_q(m->ds->qr, m->ds->xq2, m->t0, l.ds->q_norm, n, c.ds->q_rank, c.eps, nullptr, nullptr, 0, m->st);
        if (!q2) stbl_rms_norm(m->ds->qr, m->t0, l.ds->q_norm, n, c.ds->q_rank, c.eps, m->st);
        if (!amd) gemv_n(m, l.ds->wkv, m->t0, x, n, true, l.ds->wq_a.type == DT_F8_E4M3);  // before wq_b, which requantizes m->xq
        if (!fz || (m->ds->fuse_skip & 4) || !stbl_norm_q(m->ds->kvs, nullptr, kvt, l.ds->kv_norm, n, c.ds->head_dim, c.eps, cs, cs_pos, c.ds->rope, m->st)) {
            stbl_rms_norm(m->ds->kvs, kvt, l.ds->kv_norm, n, c.ds->head_dim, c.eps, m->st);
            rope_pos(m, ratio, m->ds->kvs, c.ds->head_dim, n, 1, c.ds->head_dim, 0);
            stbl_act_quant_fp8(m->ds->kvs, n * c.ds->head_dim, m->st);
        }
        if (q2 && l.ds->wq_b.type == DT_F8_E4M3) {
            if (m->ds->ride_on && stbl_gemv_fp8_n_hc(&m->ds->ride, m->ds->q, l.ds->wq_b.w, l.ds->wq_b.s, m->ds->xq2, l.ds->wq_b.rows, l.ds->wq_b.k, 1, n, m->st))
                m->ds->ride_on = false;
            else stbl_gemv_fp8_n(m->ds->q, l.ds->wq_b.w, l.ds->wq_b.s, m->ds->xq2, l.ds->wq_b.rows, l.ds->wq_b.k, 1, n, m->st);
        } else gemv_n(m, l.ds->wq_b, m->ds->q, m->ds->qr, n, true);
        ride_flush(m, n);
        rope_pos(m, ratio, m->ds->q, qd, n, c.ds->heads, c.ds->head_dim, 0);
        if (ratio) {
            if (l.ds->kv_source) {  // STBL_GEMV_MERGE bit 8: wkv and wgate in one launch
                const bool cm = (m->gmerge & 8) && ratio > 1 && l.ds->comp_wkv.type == DT_BF16 && l.ds->comp_gate.type == DT_BF16 &&
                                l.ds->comp_wkv.k == l.ds->comp_gate.k;
                float *cy[2] = {m->ds->compk, m->ds->compg};
                const void *cw[2] = {l.ds->comp_wkv.w, l.ds->comp_gate.w};
                const int cr[2] = {l.ds->comp_wkv.rows, l.ds->comp_gate.rows}, c0[2] = {0, 0};
                if (!cm || !stbl_gemv_multi(0, 2, cy, cw, nullptr, cr, c0, x, (size_t)l.ds->comp_wkv.k, l.ds->comp_wkv.k, n, m->st)) {
                    gemv_n(m, l.ds->comp_wkv, m->ds->compk, x, n, ratio == 1);
                    if (ratio > 1) gemv_n(m, l.ds->comp_gate, m->ds->compg, x, n, false);
                }
            }
            if (l.ds->index_source) {
                if (q2 && l.ds->idx_wq_b.type == DT_F8_E4M3)
                    stbl_gemv_fp8_n(m->ds->idx_q, l.ds->idx_wq_b.w, l.ds->idx_wq_b.s, m->ds->xq2, l.ds->idx_wq_b.rows, l.ds->idx_wq_b.k, 1, n, m->st);
                else gemv_n(m, l.ds->idx_wq_b, m->ds->idx_q, m->ds->qr, n, true);
                if (!fz || (m->ds->fuse_skip & 8) || !stbl_rope_quant_n(m->ds->idx_q, (size_t)c.ds->ih * c.ds->idim, cs, cs_pos, n, c.ds->ih, c.ds->idim, c.ds->rope, 0, 1, m->st)) {
                    rope_pos(m, ratio, m->ds->idx_q, (size_t)c.ds->ih * c.ds->idim, n, c.ds->ih, c.ds->idim, 0);
                    stbl_act_quant_fp4(m->ds->idx_q, n * c.ds->ih * c.ds->idim, 32, 0, m->st);
                }
                gemv_n(m, l.ds->idx_proj, m->ds->idx_w, x, n, true);
                stbl_scale_bf16(m->ds->idx_w, (float)(1.0 / sqrt((double)c.ds->idim) * (1.0 / sqrt((double)c.ds->ih))), n * c.ds->ih, m->st);
            }
        }
        return;
    }
    if (part == 2) {
        if (m->ds->attn_batch) {  // all positions at once, then their window slots (the loop logged the undo records)
            const int *pd = m->graph_now ? (const int *)m->d_pos : nullptr;
            const int rs = ratio ? pick_ratio(c, il) : 0, last = (int)m->pos + n - 1;
            const int nmax = m->graph_now ? c.ds->window + (ratio ? c.ds->index_topk : 0)
                                          : std::min(c.ds->window, last + 1) + (ratio ? std::min(c.ds->index_topk, (last + 1) / rs) : 0);
            stbl_sparse_attn_n(m->ds->o, m->ds->q, l.ds->win_kv, c.ds->window, ratio ? m->L[owner_of(c, il)].ds->comp_kv : l.ds->win_kv, m->ds->kvs,
                               m->ds->picks, c.ds->index_topk, c.ds->index_topk, rs, pd, (int)m->pos, n, nmax, l.ds->sinks, c.ds->heads,
                               c.ds->head_dim, (float)(1.0 / sqrt((double)c.ds->head_dim)), m->st);
            stbl_win_write(l.ds->win_kv, c.ds->window, m->ds->kvs, m->batch_n > 1 ? m->ds->undo_win + (size_t)il * kMaxPos * c.ds->head_dim : nullptr,
                           pd, (int)m->pos, n, c.ds->head_dim, m->st);
        }
        mark(m, T_ATTN);
        if (!fz || (m->ds->fuse_skip & 16) || !stbl_rope_quant_n(m->ds->o, qd, cs, cs_pos, n, c.ds->heads, c.ds->head_dim, c.ds->rope, 1, 0, m->st)) {
            rope_pos(m, ratio, m->ds->o, qd, n, c.ds->heads, c.ds->head_dim, 1);
            stbl_act_quant_fp8(m->ds->o, n * (int)qd, m->st);
        }
        wo_a_gemv(m, l, n);
        gemv_n(m, l.ds->wo_b, out, m->ds->low, n, true);
        return;
    }
    const float *comp_kv = ratio ? m->L[owner_of(c, il)].ds->comp_kv : nullptr;
    // STBL_IDX_BATCH: the keys of all positions first (a query reads none of the later ones), then index_batch
    const bool ib = ratio && l.ds->index_source && m->ds->idx_batch && m->ds->attn_batch;
    mark(m, T_ATTN_POS);
    for (int j = 0; j < n; j++) {
        const int pos = m->pos + j;
        float *slot_kv = l.ds->win_kv + (size_t)(pos % c.ds->window) * c.ds->head_dim;
        if (!m->ds->attn_batch) {
            undo_save(m, slot_kv, c.ds->head_dim, j);
            CK(cudaMemcpyAsync(slot_kv, m->ds->kvs + (size_t)j * c.ds->head_dim, (size_t)c.ds->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
        } else if (m->batch_n > 1) {  // part 2 saves the slot there before writing it
            m->undo.push_back({slot_kv, m->ds->undo_win + ((size_t)il * kMaxPos + j) * c.ds->head_dim, (size_t)c.ds->head_dim, j});
        }
        const int nwin = std::min(c.ds->window, pos + 1);
        if (ratio) {
            const int comp_len = (pos + 1) / ratio;
            bool have_latent = false;
            // the latent and the index key are built in place in their cache rows
            float *lat = l.ds->kv_source ? l.ds->comp_kv + (size_t)(pos / ratio) * c.ds->head_dim : nullptr;
            if (l.ds->kv_source) {  // Compressor
                if (ratio == 1) {
                    stbl_rms_norm(lat, m->ds->compk + (size_t)j * c.ds->head_dim, l.ds->comp_norm, 1, c.ds->head_dim, c.eps, m->st);
                    have_latent = true;
                } else {
                    const int slot = pos % ratio;
                    float *skv = l.ds->comp_state_kv + (size_t)slot * c.ds->head_dim, *ssc = l.ds->comp_state_sc + (size_t)slot * c.ds->head_dim;
                    undo_save(m, skv, c.ds->head_dim, j);
                    undo_save(m, ssc, c.ds->head_dim, j);
                    CK(cudaMemcpyAsync(skv, m->ds->compk + (size_t)j * c.ds->head_dim, (size_t)c.ds->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ssc, m->ds->compg + (size_t)j * c.ds->head_dim, (size_t)c.ds->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    if ((pos + 1) % ratio == 0) {
                        stbl_compress_pool(m->t0, l.ds->comp_state_kv, l.ds->comp_state_sc, ratio, c.ds->head_dim, m->st);
                        stbl_rms_norm(lat, m->t0, l.ds->comp_norm, 1, c.ds->head_dim, c.eps, m->st);
                        have_latent = true;
                    }
                }
            }
            const float *lat_cs = m->ds->rope_comp + (size_t)(pos + 1 - ratio) * c.ds->rope;
            if (l.ds->index_source) {
                if (have_latent) {  // index keys from the latent before its RoPE
                    float *key = l.ds->idx_k + (size_t)(pos / ratio) * c.ds->idim;
                    gemv(m, l.ds->idx_wk, m->t0, lat, true);
                    stbl_rms_norm(key, m->t0, l.ds->idx_k_norm, 1, c.ds->idim, c.eps, m->st);
                    stbl_rope(key, lat_cs, 1, c.ds->idim, c.ds->rope, 0, m->st);
                    stbl_act_quant_fp4(key, c.ds->idim, 32, 0, m->st);
                }
                if (ib) m->ds->npick[j] = std::min(c.ds->index_topk, comp_len);  // the picks after the loop
                else if (comp_len == 0) m->ds->npick[j] = 0;
                else index_pick(m, il, j, comp_len);
            }
            if (have_latent) {
                stbl_rope(lat, lat_cs, 1, c.ds->head_dim, c.ds->rope, 0, m->st);
                stbl_act_quant_fp4(lat, c.ds->head_dim, 16, 1, m->st);
            }
        }
        const int npick = ratio ? m->ds->npick[j] : 0;
        if (m->ds->attn_batch) {  // part 2 counts the picks from the position
            if (ratio && npick != std::min(c.ds->index_topk, (pos + 1) / pick_ratio(c, il))) throw std::runtime_error("unexpected pick count");
            continue;
        }
        int *aidx = m->ds->attn_idx + (size_t)j * (c.ds->window + c.ds->index_topk + 8);
        stbl_attn_idx(aidx, nwin, m->ds->picks + (size_t)j * c.ds->index_topk, npick, m->st);
        stbl_sparse_attn(m->ds->o + (size_t)j * qd, m->ds->q + (size_t)j * qd, l.ds->win_kv, c.ds->window, comp_kv ? comp_kv : l.ds->win_kv,
                         aidx, nwin + npick, l.ds->sinks, c.ds->heads, c.ds->head_dim, (float)(1.0 / sqrt((double)c.ds->head_dim)),
                         m->st);
    }
    if (ib) index_batch(m, il, n);
}
