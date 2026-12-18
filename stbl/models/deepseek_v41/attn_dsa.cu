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
    for (int s : ds_of(c)->kv_source) if (s <= il) o = s;
    return o;
}

int kv_src_idx(const Cfg &c, int il) {
    const auto &v = ds_of(c)->kv_source;
    for (size_t i = 0; i < v.size(); i++) if (v[i] == il) return (int)i;
    return -1;
}

// The compression ratio of the latest index source layer up to il (whose picks layer il reads).
int pick_ratio(const Cfg &c, int il) {
    int r = 0;
    for (int s : ds_of(c)->index_source) if (s <= il) r = ds_of(c)->ratio[s];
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
    const int k = std::min(ds_of(c)->index_topk, comp_len);
    int *picks = ds_of(m)->picks + (size_t)j * ds_of(c)->index_topk;
    ds_of(m)->npick[j] = k;
    const bool host = ds_of(c)->cand_layer >= 0 && m->pos + j + 1 > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block;
    if (comp_len > k || host) {
        if (ds_of(m)->kv_fp4)
            stbl_index_score_fp4(ds_of(m)->idx_score, ds_of(m)->idx_q + (size_t)j * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k, ds_of(m)->idx_w + (size_t)j * ds_of(c)->ih,
                                 comp_len, ds_of(c)->ih, ds_of(c)->idim, m->st);
        else
            stbl_index_score(ds_of(m)->idx_score, ds_of(m)->idx_q + (size_t)j * ds_of(c)->ih * ds_of(c)->idim, ds_of(owner)->idx_k, ds_of(m)->idx_w + (size_t)j * ds_of(c)->ih,
                             comp_len, ds_of(c)->ih, ds_of(c)->idim, m->st);
    }
    if (!host) {
        stbl_index_topk(picks, ds_of(m)->idx_score, comp_len, k, ds_of(c)->window, m->st);
        return;
    }
    std::vector<float> s = to_host(m, ds_of(m)->idx_score, comp_len);
    if (il == ds_of(c)->cand_layer) {
        ds_of(m)->cand[j] = candidate_mask(s, comp_len, ds_of(c)->cand_blocks, ds_of(c)->cand_block);
    } else if (ds_of(c)->cand_layer >= 0 && il > ds_of(c)->cand_layer) {
        for (int i = 0; i < comp_len; i++) if (!ds_of(m)->cand[j][i]) s[i] = -INFINITY;
    }
    std::vector<int> o(comp_len);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    for (int &p : o) p += ds_of(c)->window;  // decode: every pick is < comp_len, so valid
    CK(cudaMemcpyAsync(picks, o.data(), (size_t)k * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
}

// STBL_IDX_PRUNE: Higham-certified 0-ULP sub-page pruning wrapper shared by decode (index_batch) and prefill (pf_index).
// Builds BF16 page centroids + FP64 Higham radii lazily ONLY for finalized pages (< safe_final_keys / 64), invalidating
// cleanly on seq_epoch changes (reset / state_load) or position rewinds.
bool ds_try_index_score_pruned(stbl_model *m, Layer &owner, int il, int safe_final_keys, int maxn, int maxm,
                               const int *nd, const float *q, const float *w, float *score, size_t lds, int gn) {
    DsState *ds = ds_of(m);
    const DsCfg *dc = ds_of(m->c);
    DsLayer *ol = ds_of(owner);
    if (!ds->idx_prune || !ds->kv_fp4 || !ol->idx_page_c || !ds->idx_prune_ub || m->dump_attn || m->capturing ||
        dc->idim != 128 || dc->ih != 32 || gn <= 0 || gn > 64 || !stbl_pf_sm121_dense())
        return false;
    int cand_blk = 0, cand_blks = 0;
    if (maxm > 0) {
        if (il != dc->cand_layer || dc->cand_block != 8 || maxn < 32768) return false;
        cand_blk = dc->cand_block;
        cand_blks = dc->cand_blocks;
    } else {
        if (maxn < 8192) return false;
    }
    if (ol->idx_page_epoch != m->seq_epoch) {
        ol->idx_pages_built = 0;
        ol->idx_page_last_pos = -1;
        ol->idx_page_epoch = m->seq_epoch;
    }
    if (safe_final_keys < ol->idx_page_last_pos)
        ol->idx_pages_built = std::min(ol->idx_pages_built, std::max(0, safe_final_keys / 64));
    ol->idx_page_last_pos = safe_final_keys;
    const int want_built = std::min(std::max(0, safe_final_keys / 64), ol->idx_pages_cap);
    if (want_built > ol->idx_pages_built) {
        stbl_idx_build_pages_fp4(ol->idx_page_c, ol->idx_page_r, ol->idx_k, ol->idx_pages_built, want_built, m->st);
        ol->idx_pages_built = want_built;
    }
    stbl_idx_score_fp4_pruned(score, lds, q, ol->idx_k, w, nd, maxn, dc->ih, gn, dc->index_topk,
                              cand_blk, cand_blks, ol->idx_page_c, ol->idx_page_r, ol->idx_pages_built,
                              ds->idx_prune_ub, ds->idx_prune_mask, ds->idx_prune_ldp,
                              ds->idx_prune_stats, ds->idx_prune_stats + 1, m->st);
    return true;
}

// STBL_IDX_BATCH: index_pick for positions 0 .. n - 1 of the forward at index source layer il (its keys and every
// position's idx_q / idx_w in place), as pf_index does it: position j's query reads its (pos + 1) / ratio keys, past
// cand_blocks * cand_block positions with the candidate blocks (chosen at the candidate layer, applied after it).
// The counts' pinned row is the layer's own; a forward ends with a sync before the next one rewrites it.
void index_batch(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &owner = m->L[owner_of(c, il)];
    const int ratio = ds_of(c)->ratio[il];
    int *nh = ds_of(m)->ib_nh + (size_t)il * 2 * kMaxPos, *mh = nh + kMaxPos;
    int *nd = ds_of(m)->ib_nd + (size_t)il * 2 * kMaxPos, *md = nd + kMaxPos;
    int maxn = 0, maxm = 0;
    for (int j = 0; j < n; j++) {
        const int64_t pos = m->pos + j;
        nh[j] = (int)((pos + 1) / ratio);
        ds_of(m)->npick[j] = std::min(ds_of(c)->index_topk, nh[j]);
        maxn = std::max(maxn, nh[j]);
        const bool cand = ds_of(c)->cand_layer >= 0 && il >= ds_of(c)->cand_layer && pos + 1 > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block;
        mh[j] = cand ? nh[j] : 0;
        maxm = std::max(maxm, mh[j]);
    }
    CK(cudaMemcpyAsync(nd, nh, 2 * kMaxPos * sizeof(int), cudaMemcpyHostToDevice, m->st));
    const size_t lds = (size_t)m->ctx + 8;
    if (ds_of(m)->idx_cand && maxm > 0 && il > ds_of(c)->cand_layer) {  // STBL_IDX_CAND: only the kept blocks' keys (stbl_pf_cand's scratch)
        if (!ds_of(m)->ib_keep) throw std::runtime_error("no candidate buffers");
        int maxl = 0;
        for (int j = 0; j < n; j++) maxl = std::max(maxl, mh[j] ? std::min(nh[j], ds_of(c)->cand_blocks * ds_of(c)->cand_block) : nh[j]);
        if (ds_of(m)->kv_fp4)
            stbl_pf_index_cand_fp4(ds_of(m)->picks, ds_of(c)->index_topk, ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd, md, ds_of(m)->ib_keep,
                                   ds_of(m)->ib_ldk, ds_of(m)->ib_cpicks, ds_of(m)->ib_nb, maxl, n, ds_of(c)->cand_block, ds_of(c)->cand_blocks, ds_of(c)->ih, ds_of(c)->index_topk, ds_of(c)->window,
                                   m->st);
        else
            stbl_pf_index_cand(ds_of(m)->picks, ds_of(c)->index_topk, ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd, md, ds_of(m)->ib_keep,
                               ds_of(m)->ib_ldk, ds_of(m)->ib_cpicks, ds_of(m)->ib_nb, maxl, n, ds_of(c)->cand_block, ds_of(c)->cand_blocks, ds_of(c)->ih, ds_of(c)->index_topk, ds_of(c)->window,
                               m->st);
        return;
    }
    if (maxn > ds_of(c)->index_topk) {
        if (ds_of(m)->kv_fp4) {
            // Only pages strictly before m->pos are finalized (never include speculative draft rows in page summaries!)
            const int safe_keys = (int)(m->pos / ratio);
            if (!ds_try_index_score_pruned(m, owner, il, safe_keys, maxn, maxm, nd, ds_of(m)->idx_q, ds_of(m)->idx_w,
                                           ds_of(m)->ib_score, lds, n) &&
                !(!m->dump_attn && ds_of(c)->idim == 128 &&
                  stbl_pf_sm121_index_score_fp4(ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd,
                                                maxn, ds_of(c)->ih, n, m->st)))
                (ds_of(m)->idx_share && n > 1 ? stbl_pf_index_score_q_fp4 : stbl_pf_index_score_fp4)(
                    ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd, maxn, ds_of(c)->ih, n, m->st);
        } else if (!(!m->dump_attn && ds_of(c)->idim == 128 &&
                     stbl_pf_sm121_index_score(ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd,
                                               maxn, ds_of(c)->ih, n, m->st)))
            (ds_of(m)->idx_share && n > 1 ? stbl_pf_index_score_q : stbl_pf_index_score)(ds_of(m)->ib_score, lds, ds_of(m)->idx_q, ds_of(owner)->idx_k, ds_of(m)->idx_w, nd,
                                                                                  maxn, ds_of(c)->ih, n, m->st);
    }
    if (maxm > 0) {
        if (!ds_of(m)->ib_keep) throw std::runtime_error("no candidate buffers");
        if (il == ds_of(c)->cand_layer)
            stbl_pf_cand(ds_of(m)->ib_keep, ds_of(m)->ib_ldk, ds_of(m)->ib_bs, ds_of(m)->ib_ldk, ds_of(m)->ib_nb, ds_of(m)->ib_cpicks, ds_of(m)->ib_score, lds, md, maxm, n,
                         ds_of(c)->cand_block, ds_of(c)->cand_blocks, m->st);
        else
            stbl_pf_cand_mask(ds_of(m)->ib_score, lds, ds_of(m)->ib_keep, ds_of(m)->ib_ldk, md, maxm, n, ds_of(c)->cand_block, m->st);
    }
    stbl_pf_index_topk(ds_of(m)->picks, ds_of(c)->index_topk, ds_of(m)->ib_score, lds, nd, n, ds_of(c)->index_topk, ds_of(c)->window, m->st);
}

// STBL_DS_LEAF: exact 1-row indexer picks for leaf column L at logical position q = m->pos + lf_dep.
// Uses the exact same kernel chain as index_batch(n=1) when ib is active, else index_pick -> 0-ULP bit-exact.
void ds_leaf_index_pick(stbl_model *m, int il, int L, int q, bool ib) {
    const Cfg &c = m->c;
    DsState *ds = ds_of(m);
    Layer &owner = m->L[owner_of(c, il)];
    const int ratio = ds_of(c)->ratio[il];
    const int comp_len = (q + 1) / ratio;
    const int k = std::min(ds_of(c)->index_topk, comp_len);
    ds->lf_npick = k;
    if (comp_len == 0) return;
    const float *iq = ds->idx_q + (size_t)L * ds_of(c)->ih * ds_of(c)->idim;
    const float *iw = ds->idx_w + (size_t)L * ds_of(c)->ih;
    const bool cand = ds_of(c)->cand_layer >= 0 && il >= ds_of(c)->cand_layer &&
                      (int64_t)q + 1 > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block;
    if (ib) {
        ds->lf_nh[0] = comp_len;
        ds->lf_nh[1] = cand ? comp_len : 0;
        CK(cudaMemcpyAsync(ds->lf_nd, ds->lf_nh, 2 * sizeof(int), cudaMemcpyHostToDevice, m->st));
        const int *nd = ds->lf_nd, *md = ds->lf_nd + 1;
        const size_t lds = (size_t)m->ctx + 8;
        if (ds->idx_cand && cand && il > ds_of(c)->cand_layer) {
            if (!ds->lf_ib_keep) throw std::runtime_error("no leaf candidate buffers");
            const int maxl = std::min(comp_len, ds_of(c)->cand_blocks * ds_of(c)->cand_block);
            if (ds->kv_fp4)
                stbl_pf_index_cand_fp4(ds->lf_picks, ds_of(c)->index_topk, ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, md,
                                       ds->lf_ib_keep, ds->ib_ldk, ds->ib_cpicks, ds->ib_nb, maxl, 1, ds_of(c)->cand_block,
                                       ds_of(c)->cand_blocks, ds_of(c)->ih, ds_of(c)->index_topk, ds_of(c)->window, m->st);
            else
                stbl_pf_index_cand(ds->lf_picks, ds_of(c)->index_topk, ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, md,
                                   ds->lf_ib_keep, ds->ib_ldk, ds->ib_cpicks, ds->ib_nb, maxl, 1, ds_of(c)->cand_block,
                                   ds_of(c)->cand_blocks, ds_of(c)->ih, ds_of(c)->index_topk, ds_of(c)->window, m->st);
            return;
        }
        if (comp_len > ds_of(c)->index_topk) {
            if (ds->kv_fp4) {
                if (!(!m->dump_attn && ds_of(c)->idim == 128 &&
                      stbl_pf_sm121_index_score_fp4(ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, comp_len, ds_of(c)->ih, 1, m->st)))
                    stbl_pf_index_score_fp4(ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, comp_len, ds_of(c)->ih, 1, m->st);
            } else if (!(!m->dump_attn && ds_of(c)->idim == 128 &&
                         stbl_pf_sm121_index_score(ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, comp_len, ds_of(c)->ih, 1, m->st))) {
                stbl_pf_index_score(ds->ib_score, lds, iq, ds_of(owner)->idx_k, iw, nd, comp_len, ds_of(c)->ih, 1, m->st);
            }
        }
        if (cand) {
            if (!ds->lf_ib_keep) throw std::runtime_error("no leaf candidate buffers");
            if (il == ds_of(c)->cand_layer)
                stbl_pf_cand(ds->lf_ib_keep, ds->ib_ldk, ds->ib_bs, ds->ib_ldk, ds->ib_nb, ds->ib_cpicks, ds->ib_score, lds, md, comp_len, 1,
                             ds_of(c)->cand_block, ds_of(c)->cand_blocks, m->st);
            else
                stbl_pf_cand_mask(ds->ib_score, lds, ds->lf_ib_keep, ds->ib_ldk, md, comp_len, 1, ds_of(c)->cand_block, m->st);
        }
        stbl_pf_index_topk(ds->lf_picks, ds_of(c)->index_topk, ds->ib_score, lds, nd, 1, ds_of(c)->index_topk, ds_of(c)->window, m->st);
        return;
    }
    const bool host = ds_of(c)->cand_layer >= 0 && (int64_t)q + 1 > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block;
    if (comp_len > k || host) {
        if (ds->kv_fp4)
            stbl_index_score_fp4(ds->idx_score, iq, ds_of(owner)->idx_k, iw, comp_len, ds_of(c)->ih, ds_of(c)->idim, m->st);
        else
            stbl_index_score(ds->idx_score, iq, ds_of(owner)->idx_k, iw, comp_len, ds_of(c)->ih, ds_of(c)->idim, m->st);
    }
    if (!host) {
        stbl_index_topk(ds->lf_picks, ds->idx_score, comp_len, k, ds_of(c)->window, m->st);
        return;
    }
    std::vector<float> s = to_host(m, ds->idx_score, comp_len);
    if (il == ds_of(c)->cand_layer) ds->lf_cand = candidate_mask(s, comp_len, ds_of(c)->cand_blocks, ds_of(c)->cand_block);
    else if (ds_of(c)->cand_layer >= 0 && il > ds_of(c)->cand_layer)
        for (int i = 0; i < comp_len; i++) if (!ds->lf_cand[i]) s[i] = -INFINITY;
    std::vector<int> o(comp_len);
    std::iota(o.begin(), o.end(), 0);
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
    o.resize(k);
    std::sort(o.begin(), o.end());
    for (int &p : o) p += ds_of(c)->window;
    CK(cudaMemcpyAsync(ds->lf_picks, o.data(), (size_t)k * 4, cudaMemcpyHostToDevice, m->st));
    CK(cudaStreamSynchronize(m->st));
}

// low = wo_a o, grouped (block-diagonal over the o_groups); the exact FP8 copy when there is one.
void wo_a_gemv(stbl_model *m, const Layer &l, int n) {
    const Cfg &c = m->c;
    const size_t qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim;
    if (ds_of(l)->wo_a8) stbl_gemv_fp8w_n(ds_of(m)->low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, ds_of(m)->o, qd, ds_of(c)->o_groups * ds_of(c)->o_rank, (int)qd / ds_of(c)->o_groups, 1, ds_of(c)->o_rank, n, m->st);
    else stbl_gemv_bf16_n(ds_of(m)->low, ds_of(l)->wo_a.w, ds_of(m)->o, qd, ds_of(c)->o_groups * ds_of(c)->o_rank, (int)qd / ds_of(c)->o_groups, 1, ds_of(c)->o_rank, n, m->st);
}

// RoPE of the forward's positions pos .. pos + n - 1 (in a graph forward the first one is read from d_pos).
void rope_pos(stbl_model *m, int ratio, float *x, size_t xs, int n, int heads, int width, int inverse) {
    const float *t = ratio ? ds_of(m)->rope_comp : ds_of(m)->rope_plain;
    if (m->graph_now) stbl_rope_n_at(x, xs, t, (const int *)m->d_pos, n, heads, width, ds_of(m->c)->rope, inverse, m->st);
    else stbl_rope_n(x, xs, t + (size_t)m->pos * ds_of(m->c)->rope, n, heads, width, ds_of(m->c)->rope, inverse, m->st);
}

// part 0: the products before the per-position loop (fixed shape), 1: the loop, 2: the output products (fixed shape).
void attention(stbl_model *m, int il, const float *x, float *out, int n, int part) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    DsState *ds = ds_of(m);
    const int ratio = ds_of(c)->ratio[il];
    const size_t qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim;
    const bool fz = m->fuse & 1;  // STBL_FUSE bit 1
    const bool leaf = ds->lf_col == n - 1 && ds->lf_dep >= 1 && ds->lf_dep < n - 1;
    const int n_lin = leaf ? (n - 1) : n, L = n - 1, q_leaf = (int)m->pos + ds->lf_dep;
    const float *rope_tbl = ratio ? ds->rope_comp : ds->rope_plain;
    const float *cs = rope_tbl;  // rope_pos's table and first position
    const int *cs_pos = m->graph_now ? (const int *)m->d_pos : nullptr;
    if (!m->graph_now) cs += (size_t)m->pos * ds_of(c)->rope;
    const float *cs_leaf = rope_tbl + (size_t)q_leaf * ds_of(c)->rope;
    if (part == 0) {
        // STBL_GEMV_MERGE bit 4: wq_a and wkv in one launch, wkv's output in t0 past wq_a's kMaxPos rows
        const bool am = (m->gmerge & 4) && ds_of(l)->wq_a.type == DT_F8_E4M3 && ds_of(l)->wkv.type == DT_F8_E4M3 && ds_of(l)->wq_a.k == ds_of(l)->wkv.k;
        float *kvt = m->t0;
        bool amd = false;
        if (am) {
            if (!ds_of(m)->xq_attn) stbl_act_quant_fp8_to(m->xq, x, n * ds_of(l)->wq_a.k, m->st);
            float *ay[2] = {m->t0, m->t0 + (size_t)kMaxPos * ds_of(l)->wq_a.rows};
            const void *aw[2] = {ds_of(l)->wq_a.w, ds_of(l)->wkv.w}, *as[2] = {ds_of(l)->wq_a.s, ds_of(l)->wkv.s};
            const int ar[2] = {ds_of(l)->wq_a.rows, ds_of(l)->wkv.rows}, a1[2] = {1, 1};
            amd = stbl_gemv_multi(1, 2, ay, aw, as, ar, a1, m->xq, 0, ds_of(l)->wq_a.k, n, m->st);
            if (amd) kvt = ay[1];
        }
        if (!amd) gemv_n(m, ds_of(l)->wq_a, m->t0, x, n, true, (am || ds_of(m)->xq_attn) && ds_of(l)->wq_a.type == DT_F8_E4M3);
        const bool q2 = fz && !(ds_of(m)->fuse_skip & 2) && stbl_norm_q(ds_of(m)->qr, ds_of(m)->xq2, m->t0, ds_of(l)->q_norm, n, ds_of(c)->q_rank, c.eps, nullptr, nullptr, 0, m->st);
        if (!q2) stbl_rms_norm(ds_of(m)->qr, m->t0, ds_of(l)->q_norm, n, ds_of(c)->q_rank, c.eps, m->st);
        if (!amd) gemv_n(m, ds_of(l)->wkv, m->t0, x, n, true, ds_of(l)->wq_a.type == DT_F8_E4M3);  // before wq_b, which requantizes m->xq
        if (!leaf) {
            if (!fz || (ds_of(m)->fuse_skip & 4) || !stbl_norm_q(ds_of(m)->kvs, nullptr, kvt, ds_of(l)->kv_norm, n, ds_of(c)->head_dim, c.eps, cs, cs_pos, ds_of(c)->rope, m->st)) {
                stbl_rms_norm(ds_of(m)->kvs, kvt, ds_of(l)->kv_norm, n, ds_of(c)->head_dim, c.eps, m->st);
                rope_pos(m, ratio, ds_of(m)->kvs, ds_of(c)->head_dim, n, 1, ds_of(c)->head_dim, 0);
                stbl_act_quant_fp8(ds_of(m)->kvs, n * ds_of(c)->head_dim, m->st);
            }
        } else {
            const size_t hd = ds_of(c)->head_dim;
            if (!fz || (ds->fuse_skip & 4) ||
                !stbl_norm_q(ds->kvs, nullptr, kvt, ds_of(l)->kv_norm, n_lin, (int)hd, c.eps, cs, nullptr, ds_of(c)->rope, m->st) ||
                !stbl_norm_q(ds->kvs + (size_t)L * hd, nullptr, kvt + (size_t)L * hd, ds_of(l)->kv_norm, 1, (int)hd, c.eps, cs_leaf, nullptr, ds_of(c)->rope, m->st)) {
                stbl_rms_norm(ds->kvs, kvt, ds_of(l)->kv_norm, n, (int)hd, c.eps, m->st);
                stbl_rope_n(ds->kvs, hd, cs, n_lin, 1, (int)hd, ds_of(c)->rope, 0, m->st);
                stbl_rope_n(ds->kvs + (size_t)L * hd, hd, cs_leaf, 1, 1, (int)hd, ds_of(c)->rope, 0, m->st);
                stbl_act_quant_fp8(ds->kvs, n * (int)hd, m->st);
            }
        }
        if (q2 && ds_of(l)->wq_b.type == DT_F8_E4M3) {
            if (ds_of(m)->ride_on && stbl_gemv_fp8_n_hc(&ds_of(m)->ride, ds_of(m)->q, ds_of(l)->wq_b.w, ds_of(l)->wq_b.s, ds_of(m)->xq2, ds_of(l)->wq_b.rows, ds_of(l)->wq_b.k, 1, n, m->st))
                ds_of(m)->ride_on = false;
            else stbl_gemv_fp8_n(ds_of(m)->q, ds_of(l)->wq_b.w, ds_of(l)->wq_b.s, ds_of(m)->xq2, ds_of(l)->wq_b.rows, ds_of(l)->wq_b.k, 1, n, m->st);
        } else gemv_n(m, ds_of(l)->wq_b, ds_of(m)->q, ds_of(m)->qr, n, true);
        ride_flush(m, n);
        if (!leaf) {
            rope_pos(m, ratio, ds_of(m)->q, qd, n, ds_of(c)->heads, ds_of(c)->head_dim, 0);
        } else {
            stbl_rope_n(ds->q, qd, cs, n_lin, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
            stbl_rope_n(ds->q + (size_t)L * qd, qd, cs_leaf, 1, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
        }
        if (ratio) {
            if (ds_of(l)->kv_source) {  // STBL_GEMV_MERGE bit 8: wkv and wgate in one launch
                const bool cm = (m->gmerge & 8) && ratio > 1 && ds_of(l)->comp_wkv.type == DT_BF16 && ds_of(l)->comp_gate.type == DT_BF16 &&
                                ds_of(l)->comp_wkv.k == ds_of(l)->comp_gate.k;
                float *cy[2] = {ds_of(m)->compk, ds_of(m)->compg};
                const void *cw[2] = {ds_of(l)->comp_wkv.w, ds_of(l)->comp_gate.w};
                const int cr[2] = {ds_of(l)->comp_wkv.rows, ds_of(l)->comp_gate.rows}, c0[2] = {0, 0};
                if (!cm || !stbl_gemv_multi(0, 2, cy, cw, nullptr, cr, c0, x, (size_t)ds_of(l)->comp_wkv.k, ds_of(l)->comp_wkv.k, n, m->st)) {
                    gemv_n(m, ds_of(l)->comp_wkv, ds_of(m)->compk, x, n, ratio == 1);
                    if (ratio > 1) gemv_n(m, ds_of(l)->comp_gate, ds_of(m)->compg, x, n, false);
                }
            }
            if (ds_of(l)->index_source) {
                if (q2 && ds_of(l)->idx_wq_b.type == DT_F8_E4M3)
                    stbl_gemv_fp8_n(ds_of(m)->idx_q, ds_of(l)->idx_wq_b.w, ds_of(l)->idx_wq_b.s, ds_of(m)->xq2, ds_of(l)->idx_wq_b.rows, ds_of(l)->idx_wq_b.k, 1, n, m->st);
                else gemv_n(m, ds_of(l)->idx_wq_b, ds_of(m)->idx_q, ds_of(m)->qr, n, true);
                const size_t iqs = (size_t)ds_of(c)->ih * ds_of(c)->idim;
                if (!leaf) {
                    if (!fz || (ds_of(m)->fuse_skip & 8) || !stbl_rope_quant_n(ds_of(m)->idx_q, iqs, cs, cs_pos, n, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, 1, m->st)) {
                        rope_pos(m, ratio, ds_of(m)->idx_q, iqs, n, ds_of(c)->ih, ds_of(c)->idim, 0);
                        stbl_act_quant_fp4(ds_of(m)->idx_q, n * (int)iqs, 32, 0, m->st);
                    }
                } else {
                    if (!fz || (ds->fuse_skip & 8) ||
                        !stbl_rope_quant_n(ds->idx_q, iqs, cs, nullptr, n_lin, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, 1, m->st) ||
                        !stbl_rope_quant_n(ds->idx_q + (size_t)L * iqs, iqs, cs_leaf, nullptr, 1, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, 1, m->st)) {
                        stbl_rope_n(ds->idx_q, iqs, cs, n_lin, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                        stbl_rope_n(ds->idx_q + (size_t)L * iqs, iqs, cs_leaf, 1, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                        stbl_act_quant_fp4(ds->idx_q, n * (int)iqs, 32, 0, m->st);
                    }
                }
                gemv_n(m, ds_of(l)->idx_proj, ds_of(m)->idx_w, x, n, true);
                stbl_scale_bf16(ds_of(m)->idx_w, (float)(1.0 / sqrt((double)ds_of(c)->idim) * (1.0 / sqrt((double)ds_of(c)->ih))), n * ds_of(c)->ih, m->st);
            }
        }
        return;
    }
    if (part == 2) {
        if (ds_of(m)->attn_batch) {  // all positions at once, then their window slots (the loop logged the undo records)
            const int *pd = m->graph_now ? (const int *)m->d_pos : nullptr;
            const int rs = ratio ? pick_ratio(c, il) : 0, last = (int)m->pos + n_lin - 1;
            const int nmax = m->graph_now ? ds_of(c)->window + (ratio ? ds_of(c)->index_topk : 0)
                                          : std::min(ds_of(c)->window, last + 1) + (ratio ? std::min(ds_of(c)->index_topk, (last + 1) / rs) : 0);
            if (ratio && ds_of(m)->kv_fp4)
                stbl_sparse_attn_n_fp4(ds_of(m)->o, ds_of(m)->q, ds_of(l)->win_kv, ds_of(c)->window, ds_of(m->L[owner_of(c, il)])->comp_kv, ds_of(m)->kvs,
                                       ds_of(m)->picks, ds_of(c)->index_topk, ds_of(c)->index_topk, rs, pd, (int)m->pos, n_lin, nmax, ds_of(l)->sinks, ds_of(c)->heads,
                                       ds_of(c)->head_dim, (float)(1.0 / sqrt((double)ds_of(c)->head_dim)), m->st);
            else
                stbl_sparse_attn_n(ds_of(m)->o, ds_of(m)->q, ds_of(l)->win_kv, ds_of(c)->window, ratio ? ds_of(m->L[owner_of(c, il)])->comp_kv : ds_of(l)->win_kv, ds_of(m)->kvs,
                                   ds_of(m)->picks, ds_of(c)->index_topk, ds_of(c)->index_topk, rs, pd, (int)m->pos, n_lin, nmax, ds_of(l)->sinks, ds_of(c)->heads,
                                   ds_of(c)->head_dim, (float)(1.0 / sqrt((double)ds_of(c)->head_dim)), m->st);
            if (leaf) {  // leaf column L at logical position q_leaf = m->pos + lf_dep on path [0..lf_dep-1, L], BEFORE win_write!
                const size_t hd = ds_of(c)->head_dim;
                const int d = ds->lf_dep;
                CK(cudaMemcpyAsync(ds->lf_kvs, ds->kvs, (size_t)d * hd * 4, cudaMemcpyDeviceToDevice, m->st));
                CK(cudaMemcpyAsync(ds->lf_kvs + (size_t)d * hd, ds->kvs + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                const int okvi = ratio ? kv_src_idx(c, owner_of(c, il)) : -1;
                const size_t comp_row_b = ds->kv_fp4 ? kDsCompKvFp4Bytes : hd * 4;
                const bool swap_kv = (okvi >= 0 && ds->lf_has_kv[okvi]);
                uint8_t *kv_slot = swap_kv ? ((uint8_t *)ds_of(m->L[owner_of(c, il)])->comp_kv + (size_t)ds->lf_kv_row[okvi] * comp_row_b) : nullptr;
                if (swap_kv) {
                    CK(cudaMemcpyAsync(ds->lf_save_kv, kv_slot, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(kv_slot, ds->lf_comp_kv + (size_t)okvi * comp_row_b, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
                }
                const int nmax_lf = std::min(ds_of(c)->window, q_leaf + 1) + (ratio ? std::min(ds_of(c)->index_topk, (q_leaf + 1) / rs) : 0);
                if (ratio && ds->kv_fp4)
                    stbl_sparse_attn_one_fp4(ds->o + (size_t)L * qd, ds->q + (size_t)L * qd, ds_of(l)->win_kv, ds_of(c)->window,
                                             ds_of(m->L[owner_of(c, il)])->comp_kv, ds->lf_kvs, ds->lf_picks, ds_of(c)->index_topk, rs,
                                             (int)m->pos, d, nmax_lf, ds_of(l)->sinks, ds_of(c)->heads, (int)hd,
                                             (float)(1.0 / sqrt((double)hd)), m->st);
                else
                    stbl_sparse_attn_one(ds->o + (size_t)L * qd, ds->q + (size_t)L * qd, ds_of(l)->win_kv, ds_of(c)->window,
                                         ratio ? ds_of(m->L[owner_of(c, il)])->comp_kv : ds_of(l)->win_kv, ds->lf_kvs, ds->lf_picks,
                                         ds_of(c)->index_topk, rs, (int)m->pos, d, nmax_lf, ds_of(l)->sinks, ds_of(c)->heads, (int)hd,
                                         (float)(1.0 / sqrt((double)hd)), m->st);
                if (swap_kv)
                    CK(cudaMemcpyAsync(kv_slot, ds->lf_save_kv, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
            }
            stbl_win_write(ds_of(l)->win_kv, ds_of(c)->window, ds_of(m)->kvs, m->batch_n > 1 ? ds_of(l)->undo_win : nullptr,
                           pd, (int)m->pos, n_lin, ds_of(c)->head_dim, m->st);
        }
        mark(m, T_ATTN);
        if (!leaf) {
            if (!fz || (ds_of(m)->fuse_skip & 16) || !stbl_rope_quant_n(ds_of(m)->o, qd, cs, cs_pos, n, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, 0, m->st)) {
                rope_pos(m, ratio, ds_of(m)->o, qd, n, ds_of(c)->heads, ds_of(c)->head_dim, 1);
                stbl_act_quant_fp8(ds_of(m)->o, n * (int)qd, m->st);
            }
        } else {
            if (!fz || (ds->fuse_skip & 16) ||
                !stbl_rope_quant_n(ds->o, qd, cs, nullptr, n_lin, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, 0, m->st) ||
                !stbl_rope_quant_n(ds->o + (size_t)L * qd, qd, cs_leaf, nullptr, 1, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, 0, m->st)) {
                stbl_rope_n(ds->o, qd, cs, n_lin, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, m->st);
                stbl_rope_n(ds->o + (size_t)L * qd, qd, cs_leaf, 1, ds_of(c)->heads, ds_of(c)->head_dim, ds_of(c)->rope, 1, m->st);
                stbl_act_quant_fp8(ds->o, n * (int)qd, m->st);
            }
        }
        wo_a_gemv(m, l, n);
        gemv_n(m, ds_of(l)->wo_b, out, ds_of(m)->low, n, true);
        return;
    }
    const float *comp_kv = ratio ? ds_of(m->L[owner_of(c, il)])->comp_kv : nullptr;
    // STBL_IDX_BATCH: the keys of all positions first (a query reads none of the later ones), then index_batch
    const bool ib = ratio && ds_of(l)->index_source && ds_of(m)->idx_batch && ds_of(m)->attn_batch;
    mark(m, T_ATTN_POS);
    for (int j = 0; j < n_lin; j++) {
        const int pos = m->pos + j;
        float *slot_kv = ds_of(l)->win_kv + (size_t)(pos % ds_of(c)->window) * ds_of(c)->head_dim;
        state_undo(m, il, pos, j, StateKind::kRing, ds_of(m)->attn_batch);  // attn_batch: part 2 saves the slot before writing it
        if (!ds_of(m)->attn_batch)
            CK(cudaMemcpyAsync(slot_kv, ds_of(m)->kvs + (size_t)j * ds_of(c)->head_dim, (size_t)ds_of(c)->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
        const int nwin = std::min(ds_of(c)->window, pos + 1);
        if (ratio) {
            const int comp_len = (pos + 1) / ratio;
            bool have_latent = false;
            const bool fp4 = ds_of(m)->kv_fp4;
            // the latent and the index key are built in place (FP32) or in lat_tmp/key_tmp then packed (STBL_KV_FP4)
            float *lat = ds_of(l)->kv_source ? (fp4 ? ds_of(m)->lat_tmp : ds_of(l)->comp_kv + (size_t)(pos / ratio) * ds_of(c)->head_dim) : nullptr;
            if (ds_of(l)->kv_source) {  // Compressor
                if (ratio == 1) {
                    stbl_rms_norm(lat, ds_of(m)->compk + (size_t)j * ds_of(c)->head_dim, ds_of(l)->comp_norm, 1, ds_of(c)->head_dim, c.eps, m->st);
                    have_latent = true;
                } else {
                    const int slot = pos % ratio;
                    float *skv = ds_of(l)->comp_state_kv + (size_t)slot * ds_of(c)->head_dim, *ssc = ds_of(l)->comp_state_sc + (size_t)slot * ds_of(c)->head_dim;
                    state_undo(m, il, pos, j, StateKind::kSlot);  // skv, then ssc
                    CK(cudaMemcpyAsync(skv, ds_of(m)->compk + (size_t)j * ds_of(c)->head_dim, (size_t)ds_of(c)->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ssc, ds_of(m)->compg + (size_t)j * ds_of(c)->head_dim, (size_t)ds_of(c)->head_dim * 4, cudaMemcpyDeviceToDevice, m->st));
                    if ((pos + 1) % ratio == 0) {
                        stbl_compress_pool(m->t0, ds_of(l)->comp_state_kv, ds_of(l)->comp_state_sc, ratio, ds_of(c)->head_dim, m->st);
                        stbl_rms_norm(lat, m->t0, ds_of(l)->comp_norm, 1, ds_of(c)->head_dim, c.eps, m->st);
                        have_latent = true;
                    }
                }
            }
            const float *lat_cs = ds_of(m)->rope_comp + (size_t)(pos + 1 - ratio) * ds_of(c)->rope;
            if (ds_of(l)->index_source) {
                if (have_latent) {  // index keys from the latent before its RoPE
                    float *key = fp4 ? ds_of(m)->key_tmp : ds_of(l)->idx_k + (size_t)(pos / ratio) * ds_of(c)->idim;
                    gemv(m, ds_of(l)->idx_wk, m->t0, lat, true);
                    stbl_rms_norm(key, m->t0, ds_of(l)->idx_k_norm, 1, ds_of(c)->idim, c.eps, m->st);
                    stbl_rope(key, lat_cs, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                    if (fp4) stbl_pack_mxfp4_rows((uint8_t *)ds_of(l)->idx_k + (size_t)(pos / ratio) * kDsIdxKFp4Bytes, key, 1, ds_of(c)->idim, m->st);
                    else stbl_act_quant_fp4(key, ds_of(c)->idim, 32, 0, m->st);
                }
                if (ib) ds_of(m)->npick[j] = std::min(ds_of(c)->index_topk, comp_len);  // the picks after the loop
                else if (comp_len == 0) ds_of(m)->npick[j] = 0;
                else index_pick(m, il, j, comp_len);
            }
            if (have_latent) {
                stbl_rope(lat, lat_cs, 1, ds_of(c)->head_dim, ds_of(c)->rope, 0, m->st);
                if (fp4) stbl_pack_nvfp4_rows((uint8_t *)ds_of(l)->comp_kv + (size_t)(pos / ratio) * kDsCompKvFp4Bytes, lat, 1, ds_of(c)->head_dim, m->st);
                else stbl_act_quant_fp4(lat, ds_of(c)->head_dim, 16, 1, m->st);
            }
        }
        const int npick = ratio ? ds_of(m)->npick[j] : 0;
        if (ds_of(m)->attn_batch) {  // part 2 counts the picks from the position
            if (ratio && npick != std::min(ds_of(c)->index_topk, (pos + 1) / pick_ratio(c, il))) throw std::runtime_error("unexpected pick count");
            continue;
        }
        int *aidx = ds_of(m)->attn_idx + (size_t)j * (ds_of(c)->window + ds_of(c)->index_topk + 8);
        stbl_attn_idx(aidx, nwin, ds_of(m)->picks + (size_t)j * ds_of(c)->index_topk, npick, m->st);
        if (comp_kv && ds_of(m)->kv_fp4)
            stbl_sparse_attn_fp4(ds_of(m)->o + (size_t)j * qd, ds_of(m)->q + (size_t)j * qd, ds_of(l)->win_kv, ds_of(c)->window, comp_kv,
                                 aidx, nwin + npick, ds_of(l)->sinks, ds_of(c)->heads, ds_of(c)->head_dim, (float)(1.0 / sqrt((double)ds_of(c)->head_dim)),
                                 m->st);
        else
            stbl_sparse_attn(ds_of(m)->o + (size_t)j * qd, ds_of(m)->q + (size_t)j * qd, ds_of(l)->win_kv, ds_of(c)->window, comp_kv ? comp_kv : ds_of(l)->win_kv,
                             aidx, nwin + npick, ds_of(l)->sinks, ds_of(c)->heads, ds_of(c)->head_dim, (float)(1.0 / sqrt((double)ds_of(c)->head_dim)),
                             m->st);
    }
    if (ib) index_batch(m, il, n_lin);
    if (leaf) {
        const size_t hd = ds_of(c)->head_dim;
        CK(cudaMemcpyAsync(ds->lf_win + (size_t)il * hd, ds->kvs + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
        if (ratio) {
            const int kvi = kv_src_idx(c, il);
            const bool fp4 = ds->kv_fp4;
            const size_t comp_row_b = fp4 ? kDsCompKvFp4Bytes : hd * 4;
            const size_t idx_row_b = fp4 ? kDsIdxKFp4Bytes : (size_t)ds_of(c)->idim * 4;
            if (ds_of(l)->kv_source && kvi >= 0) {
                bool have_latent = false;
                float *lat = fp4 ? ds->lat_tmp : (float *)(ds->lf_comp_kv + (size_t)kvi * comp_row_b);
                if (ratio == 1) {
                    stbl_rms_norm(lat, ds->compk + (size_t)L * hd, ds_of(l)->comp_norm, 1, (int)hd, c.eps, m->st);
                    have_latent = true;
                } else {
                    CK(cudaMemcpyAsync(ds->lf_cstate_kv + (size_t)kvi * hd, ds->compk + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ds->lf_cstate_sc + (size_t)kvi * hd, ds->compg + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                    if ((q_leaf + 1) % ratio == 0) {
                        // Leaf completes a ratio-2 pair with its predecessor q_leaf - 1 = m->pos + lf_dep - 1 (already in compk/compg).
                        const int prev_c = ds->lf_dep - 1;
                        CK(cudaMemcpyAsync(ds->lf_c2_kv, ds->compk + (size_t)prev_c * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                        CK(cudaMemcpyAsync(ds->lf_c2_kv + hd, ds->compk + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                        CK(cudaMemcpyAsync(ds->lf_c2_sc, ds->compg + (size_t)prev_c * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                        CK(cudaMemcpyAsync(ds->lf_c2_sc + hd, ds->compg + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
                        stbl_compress_pool(m->t0, ds->lf_c2_kv, ds->lf_c2_sc, ratio, (int)hd, m->st);
                        stbl_rms_norm(lat, m->t0, ds_of(l)->comp_norm, 1, (int)hd, c.eps, m->st);
                        have_latent = true;
                    }
                }
                const float *lat_cs = ds->rope_comp + (size_t)(q_leaf + 1 - ratio) * ds_of(c)->rope;
                if (have_latent) {
                    if (ds_of(l)->index_source) {
                        float *key = fp4 ? ds->key_tmp : (float *)(ds->lf_idx_k + (size_t)kvi * idx_row_b);
                        gemv(m, ds_of(l)->idx_wk, m->t0, lat, true);
                        stbl_rms_norm(key, m->t0, ds_of(l)->idx_k_norm, 1, ds_of(c)->idim, c.eps, m->st);
                        stbl_rope(key, lat_cs, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                        if (fp4) stbl_pack_mxfp4_rows(ds->lf_idx_k + (size_t)kvi * idx_row_b, key, 1, ds_of(c)->idim, m->st);
                        else stbl_act_quant_fp4(key, ds_of(c)->idim, 32, 0, m->st);
                    }
                    stbl_rope(lat, lat_cs, 1, (int)hd, ds_of(c)->rope, 0, m->st);
                    if (fp4) stbl_pack_nvfp4_rows(ds->lf_comp_kv + (size_t)kvi * comp_row_b, lat, 1, (int)hd, m->st);
                    else stbl_act_quant_fp4(lat, (int)hd, 16, 1, m->st);
                    ds->lf_has_kv[kvi] = true;
                    ds->lf_kv_row[kvi] = q_leaf / ratio;
                } else {
                    ds->lf_has_kv[kvi] = false;
                }
            }
            if (ds_of(l)->index_source) {
                const int okvi = kv_src_idx(c, owner_of(c, il));
                Layer &owner = m->L[owner_of(c, il)];
                const bool swap_ik = (okvi >= 0 && ds->lf_has_kv[okvi]);
                uint8_t *ik_slot = swap_ik ? ((uint8_t *)ds_of(owner)->idx_k + (size_t)ds->lf_kv_row[okvi] * idx_row_b) : nullptr;
                if (swap_ik) {
                    CK(cudaMemcpyAsync(ds->lf_save_ik, ik_slot, idx_row_b, cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(ik_slot, ds->lf_idx_k + (size_t)okvi * idx_row_b, idx_row_b, cudaMemcpyDeviceToDevice, m->st));
                }
                ds_leaf_index_pick(m, il, L, q_leaf, ib);
                if (swap_ik)
                    CK(cudaMemcpyAsync(ik_slot, ds->lf_save_ik, idx_row_b, cudaMemcpyDeviceToDevice, m->st));
            }
        }
        if (!ds->attn_batch) {  // non-attn_batch fallback: compute leaf attention right here
            const int d = ds->lf_dep;
            const int nwin_lf = std::min(ds_of(c)->window, q_leaf + 1);
            const int rs = ratio ? pick_ratio(c, il) : 0;
            const int okvi = ratio ? kv_src_idx(c, owner_of(c, il)) : -1;
            const size_t comp_row_b = ds->kv_fp4 ? kDsCompKvFp4Bytes : hd * 4;
            const bool swap_kv = (okvi >= 0 && ds->lf_has_kv[okvi]);
            uint8_t *kv_slot = swap_kv ? ((uint8_t *)ds_of(m->L[owner_of(c, il)])->comp_kv + (size_t)ds->lf_kv_row[okvi] * comp_row_b) : nullptr;
            if (swap_kv) {
                CK(cudaMemcpyAsync(ds->lf_save_kv, kv_slot, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
                CK(cudaMemcpyAsync(kv_slot, ds->lf_comp_kv + (size_t)okvi * comp_row_b, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
            }
            // Note: in !attn_batch mode, win_kv already has j=0..n_lin-1 written; restore win_kv via lf_kvs over committed rows?
            // Use stbl_sparse_attn_one with win_kv only when attn_batch is on (always on in production).
            const int nmax_lf = nwin_lf + (ratio ? std::min(ds_of(c)->index_topk, (q_leaf + 1) / rs) : 0);
            CK(cudaMemcpyAsync(ds->lf_kvs, ds->kvs, (size_t)d * hd * 4, cudaMemcpyDeviceToDevice, m->st));
            CK(cudaMemcpyAsync(ds->lf_kvs + (size_t)d * hd, ds->kvs + (size_t)L * hd, hd * 4, cudaMemcpyDeviceToDevice, m->st));
            if (comp_kv && ds->kv_fp4)
                stbl_sparse_attn_one_fp4(ds->o + (size_t)L * qd, ds->q + (size_t)L * qd, ds_of(l)->win_kv, ds_of(c)->window,
                                         comp_kv, ds->lf_kvs, ds->lf_picks, ds_of(c)->index_topk, rs, (int)m->pos, d, nmax_lf,
                                         ds_of(l)->sinks, ds_of(c)->heads, (int)hd, (float)(1.0 / sqrt((double)hd)), m->st);
            else
                stbl_sparse_attn_one(ds->o + (size_t)L * qd, ds->q + (size_t)L * qd, ds_of(l)->win_kv, ds_of(c)->window,
                                     comp_kv ? comp_kv : ds_of(l)->win_kv, ds->lf_kvs, ds->lf_picks, ds_of(c)->index_topk, rs,
                                     (int)m->pos, d, nmax_lf, ds_of(l)->sinks, ds_of(c)->heads, (int)hd, (float)(1.0 / sqrt((double)hd)), m->st);
            if (swap_kv)
                CK(cudaMemcpyAsync(kv_slot, ds->lf_save_kv, comp_row_b, cudaMemcpyDeviceToDevice, m->st));
        }
    }
}
