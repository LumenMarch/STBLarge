// The DeepSeek-V4.1 recipe's part of the layer-wise prefill (S7 of the generic-engine migration; core/prefill_pass.cu runs
// the pass): its buffers (DsPf) and the dense part, in the decode path's arithmetic (models/deepseek_v41/attn_dsa.cu,
// recipe.cu). Not a compile unit: stbl/prefill.cuh includes it inside the anonymous namespace, after
// core/prefill.cu.

// The dense part's buffers of a pass of at most p.ncap positions, in sub-chunks of p.sub.
void DsRecipe::pf_alloc(stbl_model *m, PfState &p, PfAlloc &a) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim, N = p.ncap, S = std::min(p.sub, p.ncap);
    d.hb = a.dev16(N * H);
    d.pre_mix = a.dev(N * c.hc), d.pre_ffn = a.dev(N * c.hc), d.post2 = a.dev(N * c.hc), d.comb2 = a.dev(N * c.hc * c.hc);
    d.kvs = a.dev(N * ds_of(c)->head_dim), d.compk = a.dev((N + 8) * ds_of(c)->head_dim), d.compg = a.dev((N + 8) * ds_of(c)->head_dim);
    d.picks = a.devi(N * ds_of(c)->index_topk);
    d.h = a.dev(S * H), d.res = a.dev(S * H), d.t0 = a.dev(S * std::max<size_t>(qd, H));
    d.qr = a.dev(S * ds_of(c)->q_rank), d.q = a.dev(S * qd), d.o = a.dev(S * qd), d.low = a.dev(S * ds_of(c)->o_groups * ds_of(c)->o_rank);
    d.idx_q = a.dev(S * ds_of(c)->ih * ds_of(c)->idim), d.idx_w = a.dev(S * ds_of(c)->ih), d.part = a.dev(S * 200);
    d.pre_attn = a.dev(S * c.hc), d.post = a.dev(S * c.hc), d.comb = a.dev(S * c.hc * c.hc);
    d.attn_sc = a.dev(S * stbl_pf_attn_scores_per_query());
    d.iscore = a.dev((size_t)64 * (m->ctx + 8));  // 64 queries at a time
    d.lat = a.dev((N / 1 + 8) * ds_of(c)->head_dim), d.keys = a.dev((N + 8) * ds_of(c)->idim);
    d.moe_g_s = a.dev(S * c.inter), d.moe_u_s = a.dev(S * c.inter), d.moe_mid_s = a.dev(S * c.inter);
    const int rows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads, nl = (int)ds_of(m)->eng_layers.size();
    if (nl) {
        d.eng_vals = a.dev(S * rows * 256), d.eng_kv = a.dev(S * (c.hc + 1) * c.dim);
        d.eng_raw = (uint8_t *)a.raw(S * rows * 264);
        a.host(d.eng_stage, (size_t)nl * N * rows * 264);
        a.host(d.eng_dedup_stage, (size_t)S * rows * 264);
        d.eng_kv_map = a.devi(S);
        a.host(d.eng_kv_map_h, N * sizeof(int));
    }
    d.nq_dev = a.devi(N);  // per position of the pass: a pinned row is never rewritten while queued
    a.host(d.nq_h, N * sizeof(int));
    d.nm_dev = a.devi(N);
    a.host(d.nm_h, N * sizeof(int));
    if (ds_of(c)->cand_layer >= 0 && m->ctx > (int64_t)ds_of(c)->cand_blocks * ds_of(c)->cand_block) {
        d.ldk = (size_t)m->ctx / ds_of(c)->cand_block + 8;
        d.ckeep = (uint8_t *)a.raw(N * d.ldk);
        d.cbs = a.dev((size_t)64 * d.ldk);
        d.cnb = a.devi(64);
        d.cpicks = a.devi((size_t)64 * ds_of(c)->cand_blocks);
    }
    d.mh = a.dev((size_t)128 * std::max<size_t>(ds_of(m)->dc.targets.size(), 1) * c.dim);
    if (ds_of(m)->cscale.active) {
        d.pf_raw_s_cap = 64;
        const size_t s01 = (size_t)c.inter * (size_t)(c.dim / 32);
        const size_t s2 = (size_t)c.dim * (size_t)(c.inter / 32);
        const size_t per_exp = ((s01 + 15) & ~size_t(15)) * 2 + ((s2 + 15) & ~size_t(15));
        d.pf_raw_s = (uint8_t *)a.raw(d.pf_raw_s_cap * per_exp);
    } else {
        d.pf_raw_s = nullptr;
        d.pf_raw_s_cap = 0;
    }
    if (stbl_pf_sm121_moe())  // STBL_PF_SM121: native sm_121a block-scaled MMA buffers (~1/3 the size of xsum)
        stbl_pf_sm121_bufs(a.raw(stbl_pf_sm121_bytes((int)N, p.pairs_cap, c.dim, c.inter)), (int)N, p.pairs_cap, c.dim, c.inter, p.xq);
    else if (stbl_pf_xsum_mode())  // STBL_PF_XSUM: its buffers (ops/prefill_xsum.cu) in the prefill's borrowed memory
        stbl_pf_xsum_bufs(a.raw(stbl_pf_xsum_bytes((int)N, (int)S, p.pairs_cap, c.dim, c.inter)), (int)N, (int)S, p.pairs_cap, c.dim, c.inter, p.g, p.u);
    if (pff_tc())  // STBL_PF_FAST=4: the routed experts' codes (models/deepseek_v41/kernels_pftcx.cu)
        stbl_pf_tcx_bufs(a.raw(stbl_pf_tcx_bytes((int)N, p.pairs_cap, c.dim, c.inter)), (int)N, p.pairs_cap, c.dim, c.inter);
}

// The pass's start: the tokens' Engram history and rows (read in the background, first engram layer first, positions in
// order, while the layers before them run: eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in, 2
// when a read failed), the embeddings into every copy of the stream and the one-hot pre_mix (the first copy), into hb.
void DsRecipe::pf_begin(stbl_model *m, PfState &p, const int *tokens, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const int S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    for (int j = 0; j < n; j++)
        ds_of(m)->history.push_back((!p.vl_mask.empty() && p.vl_mask[j]) ? kEngDead : (int64_t)ds_of(m)->token_map[tokens[j]]);
    // Engram rows of every position and engram layer, read (first engram layer first, positions in order) while the layers
    // before them run; eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in (2: a read failed)
    const int erows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads, nl = (int)ds_of(m)->eng_layers.size();
    d.eng_done.reset(new std::atomic<uint8_t>[std::max(1, nl * n)]());
    if (nl) {
        draft_engram_invalidate_ds(m);
        if (ds_of(m)->eng_ring.ur) row_reap(ds_of(m)->eng_ring, -1);
        RowBatch rb;  // STBL_ENG_DIRECT & 1: O_DIRECT
        for (int li = 0; li < nl; li++) rb.tab.push_back(&ds_of(m->L[ds_of(m)->eng_layers[li]])->eng_rows);
        rb.n = n, rb.rows = erows, rb.ncap = (size_t)p.ncap, rb.stage = d.eng_stage;
        rb.first = (int64_t)ds_of(m)->history.size() - n;
        rb.rows_of = [](const void *ctx, int li, int64_t q) { return engram_rows((const stbl_model *)ctx, li, (int)q); };
        rb.ctx = m, rb.direct = (ds_of(m)->eng_direct & 1) != 0, rb.align = m->dio_align;
        rb.skip = p.vl_mask.empty() ? nullptr : p.vl_mask.data();
        if (ds_of(m)->eng_cache.enabled()) rb.cache = &ds_of(m)->eng_cache;
        if (ds_of(m)->nvme_ka.period_ms > 0) rb.keepalive = &ds_of(m)->nvme_ka;
        d.eng_read = row_batch_read(rb, d.eng_done.get());
    }
    // embedding and the one-hot pre_mix, sub-chunk by sub-chunk into hb (p.tok_dev holds the tokens)
    {
        std::vector<float> one((size_t)n * c.hc, 0.f);
        for (int j = 0; j < n; j++) one[(size_t)j * c.hc] = 1.f;
        CK(cudaMemcpyAsync(d.pre_mix, one.data(), one.size() * 4, cudaMemcpyHostToDevice, m->st));
        std::vector<int> vl_idx;
        if (p.vl_n > 0) {
            vl_idx.assign(n, -1);
            for (int k = 0; k < p.vl_n; k++) vl_idx[p.vl_pos[k]] = k;
        }
        const StTensor *emb_t = p.vl_n > 0 ? m->f.tensor("embed.weight") : nullptr;
        const size_t row = (size_t)c.dim * 2;
        for (int j0 = 0; j0 < n; j0 += S) {
            const int sn = std::min(S, n - j0);
            bool has_vl = false;
            if (!vl_idx.empty()) {
                for (int j = 0; j < sn; j++)
                    if (vl_idx[j0 + j] >= 0) { has_vl = true; break; }
            }
            if (has_vl) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                for (int j = 0; j < sn; j++) {
                    uint8_t *dst = (uint8_t *)p.emb_stage + (size_t)j * row;
                    const int vk = vl_idx[j0 + j];
                    if (vk >= 0) {
                        memcpy(dst, p.vl_embeds + (size_t)vk * c.dim, row);
                    } else if (m->emb.fd[0] >= 0) {
                        if (!row_read(m->emb, (uint64_t)tokens[j0 + j], dst))
                            throw std::runtime_error("embedding row read failed");
                    } else if (emb_t) {
                        memcpy(dst, m->f.data(*emb_t) + (size_t)tokens[j0 + j] * row, row);
                    } else {
                        throw std::runtime_error("vision prefill: missing embed.weight");
                    }
                }
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, (size_t)sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(d.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else if (m->emb.fd[0] >= 0) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                for (int j = 0; j < sn; j++)
                    if (!row_read(m->emb, (uint64_t)tokens[j0 + j], (uint8_t *)p.emb_stage + j * row))
                        throw std::runtime_error("embedding row read failed");
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(d.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else {
                stbl_pf_embed(d.h, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
            }
            stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
        }
        CK(cudaStreamSynchronize(m->st));  // `one` goes out of scope
    }
}

// Compressor groups: the pass's rows of compk / compg start at row `lead` (the earlier positions of the first group come
// from the state).
void DsRecipe::pf_layer(stbl_model *m, PfState &p, int il, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const int lead = ratio > 1 ? P0 % ratio : 0;
    if (ds_of(l)->kv_source && ratio > 1 && lead) {
        CK(cudaMemcpyAsync(d.compk + (size_t)(8 - lead) * hd, ds_of(l)->comp_state_kv, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
        CK(cudaMemcpyAsync(d.compg + (size_t)(8 - lead) * hd, ds_of(l)->comp_state_sc, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
    }
}

// Rows j0 .. j0 + sn - 1 of layer il's input: the stream from hb into h (where the drafter reads it), Engram.
static inline bool ds_hb_fast(const stbl_model *m) {
    return stbl_pf_sm121_dense() && !m->cl && m->c.hc == 4 && (m->c.dim & 3) == 0 && m->c.dim <= 8192;
}

void DsRecipe::pf_input(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const size_t H = (size_t)c.hc * c.dim;
    const int erows = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    const bool hb_fast = ds_hb_fast(m);
    if (!hb_fast || ds_of(l)->engram >= 0) {
        stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    } else if (m->drafter) {
        // DSpark's pf_layer_input reads d.h for the last 128 positions on its target layers only.
        const auto &tg = ds_of(m)->dc.targets;
        if (std::find(tg.begin(), tg.end(), il) != tg.end()) {
            const int j_from = std::max(j0, n - std::min(n, 128));
            if (j_from < j0 + sn) {
                const int cnt = (j0 + sn) - j_from;
                stbl_bf16_to_f32_async(d.h + (size_t)(j_from - j0) * H, d.hb + (size_t)j_from * H, (size_t)cnt * H, m->st);
            }
        }
    }
    pf_mark(m, p, 12);
    if (ds_of(l)->engram >= 0) {
        const int li = ds_of(l)->engram;
        for (int j = j0; j < j0 + sn; j++) {  // this sub-chunk's rows
            int v;
            while ((v = d.eng_done[(size_t)li * n + j].load()) == 0) std::this_thread::yield();
            if (v == 2) throw std::runtime_error("engram row read failed");
        }
        const uint8_t *stage_base = d.eng_stage + ((size_t)li * p.ncap + j0) * erows * 264;
        const size_t row_bytes = (size_t)erows * 264;
        const int ng = ds_of(m)->eng_ngram;
        // Exact N-gram Engram WKV dedup (0-ULP): positions with identical N-gram context produce bit-identical
        // [erows][264] Engram inputs, hence identical engram.wkv outputs. Compute unique rows once, read via kv_map.
        bool did_dedup = false;
        if (ds_of(m)->eng_dedup && ng >= 2 && ng <= 8 && sn >= 32 && d.eng_dedup_stage && d.eng_kv_map && d.eng_kv_map_h) {
            const int64_t hist_base = (int64_t)ds_of(m)->history.size() - n;
            const int64_t *hist = ds_of(m)->history.data();
            const int64_t pad = ds_of(m)->eng_pad;
            const uint8_t *vlm = p.vl_mask.empty() ? nullptr : p.vl_mask.data() + j0;
            struct Key { int64_t t[8]; };
            constexpr int kHTCap = 4096, kHTMask = kHTCap - 1;
            int ht_slot[kHTCap];
            if (sn <= 2048) {
                memset(ht_slot, -1, sizeof(ht_slot));
                std::vector<Key> uniq_keys;
                std::vector<int> uniq_src;
                uniq_keys.reserve(sn);
                uniq_src.reserve(sn);
                int *kmap = d.eng_kv_map_h + j0;
                for (int j = 0; j < sn; j++) {
                    if (vlm && vlm[j]) { kmap[j] = 0; continue; }
                    const int64_t pos = hist_base + j0 + j;
                    Key k = {};
                    bool blocked = false;
                    uint64_t h = 0xcbf29ce484222325ULL;
                    for (int sh = 0; sh < ng; sh++) {
                        int64_t tok = pad;
                        if (!blocked && pos >= sh) {
                            const int64_t val = hist[pos - sh];
                            if (val == kEngDead) blocked = true;
                            else tok = val;
                        }
                        k.t[sh] = tok;
                        h ^= (uint64_t)tok;
                        h *= 0x100000001b3ULL;
                    }
                    int slot = (int)((h ^ (h >> 32)) & (uint64_t)kHTMask);
                    int found = -1;
                    while (ht_slot[slot] >= 0) {
                        const int u = ht_slot[slot];
                        bool eq = true;
                        for (int sh = 0; sh < ng; sh++)
                            if (uniq_keys[u].t[sh] != k.t[sh]) { eq = false; break; }
                        if (eq) { found = u; break; }
                        slot = (slot + 1) & kHTMask;
                    }
                    if (found >= 0) {
                        kmap[j] = found;
                    } else {
                        const int u = (int)uniq_src.size();
                        ht_slot[slot] = u;
                        uniq_keys.push_back(k);
                        uniq_src.push_back(j);
                        kmap[j] = u;
                    }
                }
                const int nu = (int)uniq_src.size();
                ds_of(m)->eng_dedup_total += (uint64_t)sn;
                // Require at least 16 saved rows and (when SM121 dense is active) nu >= 16 so the exact same kernel runs (0-ULP).
                if (nu > 0 && (sn - nu) >= 16 && (!stbl_pf_sm121_dense() || nu >= 16)) {
                    if (ds_of(m)->eng_dedup_ev && ds_of(m)->eng_dedup_ev_armed)
                        CK(cudaEventSynchronize(ds_of(m)->eng_dedup_ev));
                    for (int u = 0; u < nu; u++)
                        memcpy(d.eng_dedup_stage + (size_t)u * row_bytes, stage_base + (size_t)uniq_src[u] * row_bytes, row_bytes);
                    CK(cudaMemcpyAsync(d.eng_raw, d.eng_dedup_stage, (size_t)nu * row_bytes, cudaMemcpyHostToDevice, m->st));
                    if (ds_of(m)->eng_dedup_ev) {
                        CK(cudaEventRecord(ds_of(m)->eng_dedup_ev, m->st));
                        ds_of(m)->eng_dedup_ev_armed = true;
                    }
                    CK(cudaMemcpyAsync(d.eng_kv_map, kmap, (size_t)sn * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    if (!(ds_of(l)->eng_kv.type == DT_F8_E4M3 &&
                          stbl_pf_sm121_engram_fp8(d.eng_kv, ds_of(l)->eng_kv.w, ds_of(l)->eng_kv.s, d.eng_raw,
                                                   ds_of(l)->eng_kv.rows, erows, nu, 1, m->st))) {
                        stbl_engram_rows(d.eng_vals, d.eng_raw, nu * erows, m->st);
                        pf_linear(m, p, ds_of(l)->eng_kv, d.eng_kv, d.eng_vals, nu, true);
                    }
                    stbl_pf_engram_gate_mapped(d.h, d.eng_kv, d.eng_kv_map, ds_of(l)->eng_q, ds_of(l)->eng_k, c.dim, c.hc, c.eps,
                                               sn, p.vl_mask_d ? p.vl_mask_d + j0 : nullptr, m->st);
                    ds_of(m)->eng_dedup_saved += (uint64_t)(sn - nu);
                    did_dedup = true;
                }
            }
        }
        if (!did_dedup) {
            CK(cudaMemcpyAsync(d.eng_raw, stage_base, (size_t)sn * row_bytes, cudaMemcpyHostToDevice, m->st));
            if (!(ds_of(l)->eng_kv.type == DT_F8_E4M3 &&
                  stbl_pf_sm121_engram_fp8(d.eng_kv, ds_of(l)->eng_kv.w, ds_of(l)->eng_kv.s, d.eng_raw,
                                           ds_of(l)->eng_kv.rows, erows, sn, 1, m->st))) {
                stbl_engram_rows(d.eng_vals, d.eng_raw, sn * erows, m->st);
                pf_linear(m, p, ds_of(l)->eng_kv, d.eng_kv, d.eng_vals, sn, true);
            }
            if (p.vl_mask_d)
                stbl_pf_engram_gate_masked(d.h, d.eng_kv, ds_of(l)->eng_q, ds_of(l)->eng_k, c.dim, c.hc, c.eps, sn,
                                           p.vl_mask_d + j0, m->st);
            else
                stbl_pf_engram_gate(d.h, d.eng_kv, ds_of(l)->eng_q, ds_of(l)->eng_k, c.dim, c.hc, c.eps, sn, m->st);
        }
        if (hb_fast) stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
        pf_mark(m, p, 13);
    }
}

// CED (STBL_DS_CED): at the first full-resolution KV source layer (layer 20), compute only the global KV latents and
// index keys for skipped rows [0, j_skip), leaving their decoder attention, FFN, and routed MoE uncomputed.
void DsRecipe::pf_ced_kv(stbl_model *m, PfState &p, int il, int j_skip, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, hd = ds_of(c)->head_dim, S = p.sub;
    const size_t H = (size_t)c.hc * c.dim;
    const bool hb_fast = ds_hb_fast(m);
    float *compk = d.compk + (size_t)8 * hd;
    for (int j0 = 0; j0 < j_skip; j0 += S) {
        const int sn = std::min(S, j_skip - j0), pos0 = P0 + j0;
        const int donor = ds_of(m)->cone_donor_to;
        if (donor > 0 && pos0 + sn <= donor) continue;  // exact donor comp_kv/idx_k already loaded
        const int skip = (donor > pos0) ? (donor - pos0) : 0;
        const int sn_w = sn - skip, pos_w = pos0 + skip, j_w = j0 + skip;
        if (hb_fast) {
            pf_mark(m, p, 12);
            stbl_pf_sm121_hc_pre_norm_bf16(p.xn, nullptr, d.hb + (size_t)j_w * H, d.pre_mix + (size_t)j_w * c.hc,
                                           ds_of(l)->norm[0], c.hc, c.dim, c.eps, sn_w, m->st);
            pf_mark(m, p, 0);
        } else {
            stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j_w * H, (size_t)sn_w * H, m->st);
            pf_mark(m, p, 12);
            stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j_w * c.hc, c.hc, c.dim, sn_w, m->st);
            stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[0], sn_w, c.dim, c.eps, m->st);
            pf_mark(m, p, 0);
        }
        pf_linear(m, p, ds_of(l)->comp_wkv, compk + (size_t)j_w * hd, p.xn, sn_w, true);
        pf_mark(m, p, 1);
        const bool fp4 = ds_of(m)->kv_fp4;
        float *lat = fp4 ? d.lat : ds_of(l)->comp_kv + (size_t)pos_w * hd;
        stbl_rms_norm(lat, compk + (size_t)j_w * hd, ds_of(l)->comp_norm, sn_w, hd, c.eps, m->st);
        if (ds_of(l)->index_source) {
            float *key = fp4 ? d.keys : ds_of(l)->idx_k + (size_t)pos_w * ds_of(c)->idim;
            pf_linear(m, p, ds_of(l)->idx_wk, d.keys, lat, sn_w, true);
            stbl_rms_norm(key, d.keys, ds_of(l)->idx_k_norm, sn_w, ds_of(c)->idim, c.eps, m->st);
            stbl_pf_rope(key, ds_of(c)->idim, ds_of(m)->rope_comp, pos_w, 1, sn_w, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
            if (fp4) stbl_pack_mxfp4_rows((uint8_t *)ds_of(l)->idx_k + (size_t)pos_w * kDsIdxKFp4Bytes, key, sn_w, ds_of(c)->idim, m->st);
            else stbl_act_quant_fp4(key, sn_w * ds_of(c)->idim, 32, 0, m->st);
        }
        stbl_pf_rope(lat, hd, ds_of(m)->rope_comp, pos_w, 1, sn_w, 1, hd, ds_of(c)->rope, 0, m->st);
        if (fp4) stbl_pack_nvfp4_rows((uint8_t *)ds_of(l)->comp_kv + (size_t)pos_w * kDsCompKvFp4Bytes, lat, sn_w, hd, m->st);
        else stbl_act_quant_fp4(lat, sn_w * hd, 16, 1, m->st);
        pf_mark(m, p, 2);
    }
}

// Rows j0 .. j0 + sn - 1 from h: mHC, the attention (its products, the compressor's latents and index keys of the groups
// completing here, the picks, the sparse attention, the output), hc_post into hb, the FFN side's mHC and norm into p.xn.
void DsRecipe::pf_front(stbl_model *m, PfState &p, int il, int j0, int sn, int n) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    const int P0 = m->pos, pos0 = P0 + j0, ratio = ds_of(c)->ratio[il], hd = ds_of(c)->head_dim;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)ds_of(c)->heads * ds_of(c)->head_dim;
    const float *rope_t = ratio ? ds_of(m)->rope_comp : ds_of(m)->rope_plain;
    float *compk = d.compk + (size_t)8 * hd, *compg = d.compg + (size_t)8 * hd;  // row j: position P0 + j
    const bool hb_fast = ds_hb_fast(m);
    if (hb_fast) {
        stbl_pf_sm121_hc_mixes_bf16(d.pre_attn, d.post, d.comb, d.hb + (size_t)j0 * H, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0],
                                    ds_of(l)->hc_base[0], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part, m->st);
        pf_mark(m, p, 14);
        stbl_pf_sm121_hc_pre_norm_bf16(p.xn, m->dump_attn ? d.t0 : nullptr, d.hb + (size_t)j0 * H, d.pre_mix + (size_t)j0 * c.hc,
                                       ds_of(l)->norm[0], c.hc, c.dim, c.eps, sn, m->st);
        if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, d.t0, nullptr, 0);
        pf_mark(m, p, 0);
    } else {
        stbl_pf_hc_mixes(d.pre_attn, d.post, d.comb, d.h, ds_of(l)->hc_fn[0], ds_of(l)->hc_scale[0], ds_of(l)->hc_base[0], c.hc, c.dim,
                         ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part, m->st);
        pf_mark(m, p, 14);
        stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
        if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, d.t0, nullptr, 0);
        stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[0], sn, c.dim, c.eps, m->st);
        pf_mark(m, p, 0);
    }
    // attention products (attention() part 0)
    float *kvs = d.kvs + (size_t)j0 * hd;
    pf_linear(m, p, ds_of(l)->wq_a, d.t0, p.xn, sn, true);
    stbl_rms_norm(d.qr, d.t0, ds_of(l)->q_norm, sn, ds_of(c)->q_rank, c.eps, m->st);
    pf_linear(m, p, ds_of(l)->wkv, d.t0, p.xqs, sn, true, ds_of(l)->wq_a.type == DT_F8_E4M3);
    stbl_rms_norm(kvs, d.t0, ds_of(l)->kv_norm, sn, hd, c.eps, m->st);
    stbl_rope_n(kvs, hd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, 1, hd, ds_of(c)->rope, 0, m->st);
    stbl_act_quant_fp8(kvs, sn * hd, m->st);
    pf_linear(m, p, ds_of(l)->wq_b, d.q, d.qr, sn, true);
    stbl_rope_n(d.q, qd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, 0, m->st);
    if (ratio) {
        if (ds_of(l)->kv_source) {
            pf_linear(m, p, ds_of(l)->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
            if (ratio > 1) pf_linear(m, p, ds_of(l)->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
        }
        if (ds_of(l)->index_source) {
            pf_linear(m, p, ds_of(l)->idx_wq_b, d.idx_q, d.qr, sn, true);
            stbl_rope_n(d.idx_q, (size_t)ds_of(c)->ih * ds_of(c)->idim, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->ih, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
            stbl_act_quant_fp4(d.idx_q, sn * ds_of(c)->ih * ds_of(c)->idim, 32, 0, m->st);
            pf_linear(m, p, ds_of(l)->idx_proj, d.idx_w, p.xn, sn, true);
            stbl_scale_bf16(d.idx_w, (float)(1.0 / sqrt((double)ds_of(c)->idim) * (1.0 / sqrt((double)ds_of(c)->ih))), sn * ds_of(c)->ih, m->st);
        }
    }
    pf_mark(m, p, 1);
    // the compressor's latents of the groups completing in this sub-chunk, their index keys, the picks
    if (ratio) {
        if (ds_of(l)->kv_source) {
            // groups g (positions g * ratio .. g * ratio + ratio - 1) whose last position is in this sub-chunk
            const int gs = pos0 / ratio;
            const int donor_g = (ds_of(m)->cone_donor_to > 0) ? (ds_of(m)->cone_donor_to / ratio) : 0;
            const int gs_w = std::max(gs, donor_g);
            const int ng_w = (pos0 + sn) / ratio - gs_w;
            if (ng_w > 0) {
                const bool fp4 = ds_of(m)->kv_fp4;
                float *lat = fp4 ? d.lat : ds_of(l)->comp_kv + (size_t)gs_w * hd;
                if (ratio == 1) {
                    stbl_rms_norm(lat, compk + (size_t)(gs_w - P0) * hd, ds_of(l)->comp_norm, ng_w, hd, c.eps, m->st);
                } else {
                    const long r0 = (long)gs_w * ratio - P0;  // row of the group's first position (>= -lead)
                    stbl_pf_compress_pool(d.lat, compk + r0 * hd, compg + r0 * hd, ratio, hd, ng_w, m->st);
                    stbl_rms_norm(lat, d.lat, ds_of(l)->comp_norm, ng_w, hd, c.eps, m->st);
                }
                if (ds_of(l)->index_source) {  // index keys from the latents before their RoPE
                    float *key = fp4 ? d.keys : ds_of(l)->idx_k + (size_t)gs_w * ds_of(c)->idim;
                    pf_linear(m, p, ds_of(l)->idx_wk, d.keys, lat, ng_w, true);
                    stbl_rms_norm(key, d.keys, ds_of(l)->idx_k_norm, ng_w, ds_of(c)->idim, c.eps, m->st);
                    stbl_pf_rope(key, ds_of(c)->idim, ds_of(m)->rope_comp, gs_w * ratio, ratio, ng_w, 1, ds_of(c)->idim, ds_of(c)->rope, 0, m->st);
                    if (fp4) stbl_pack_mxfp4_rows((uint8_t *)ds_of(l)->idx_k + (size_t)gs_w * kDsIdxKFp4Bytes, key, ng_w, ds_of(c)->idim, m->st);
                    else stbl_act_quant_fp4(key, ng_w * ds_of(c)->idim, 32, 0, m->st);
                }
                stbl_pf_rope(lat, hd, ds_of(m)->rope_comp, gs_w * ratio, ratio, ng_w, 1, hd, ds_of(c)->rope, 0, m->st);
                if (fp4) stbl_pack_nvfp4_rows((uint8_t *)ds_of(l)->comp_kv + (size_t)gs_w * kDsCompKvFp4Bytes, lat, ng_w, hd, m->st);
                else stbl_act_quant_fp4(lat, ng_w * hd, 16, 1, m->st);
            }
        }
        if (ds_of(l)->index_source) pf_index(m, p, il, P0, j0, sn);
    }
    pf_mark(m, p, 2);
    // sparse attention (part 2)
    const int rs = ratio ? pick_ratio(c, il) : 0, last = pos0 + sn - 1;
    const int nmax = std::min(ds_of(c)->window, last + 1) + (ratio ? std::min(ds_of(c)->index_topk, (last + 1) / rs) : 0);
    const float *kv2 = ratio ? ds_of(m->L[owner_of(c, il)])->comp_kv : ds_of(l)->win_kv;
    const float scale = (float)(1.0 / sqrt((double)hd));
    if (ratio && ds_of(m)->kv_fp4) {
        stbl_pf_sparse_attn_floor_fp4(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks,
                                      ds_of(c)->index_topk, ds_of(c)->index_topk, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale,
                                      d.attn_sc, p.ced_win_floor, m->st);
    } else if (!(!p.ced_win_floor && !stbl_pf_sm121_attn() && pff_tc() &&
          stbl_pf_tc_attn(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks,
                          ds_of(c)->index_topk, ds_of(c)->index_topk, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale,
                          d.attn_sc, m->st)))  // STBL_PF_FAST=4: BF16 MMAs (ops/pf_tc.cu)
        stbl_pf_sparse_attn_floor(d.o - (size_t)j0 * qd, d.q - (size_t)j0 * qd, ds_of(l)->win_kv, ds_of(c)->window, kv2, d.kvs, d.picks,
                                  ds_of(c)->index_topk, ds_of(c)->index_topk, rs, P0, j0, sn, nmax, ds_of(l)->sinks, ds_of(c)->heads, hd, scale,
                                  d.attn_sc, p.ced_win_floor, m->st);
    pf_mark(m, p, 3);
    stbl_rope_n(d.o, qd, rope_t + (size_t)pos0 * ds_of(c)->rope, sn, ds_of(c)->heads, hd, ds_of(c)->rope, 1, m->st);
    const int wo_rows = ds_of(c)->o_groups * ds_of(c)->o_rank, wo_k = (int)qd / ds_of(c)->o_groups;
    const bool sm121_wo = ds_of(l)->wo_a8 && stbl_pf_sm121_dense() && sn >= 16 &&
                          ds_of(c)->o_rank % 64 == 0 && wo_k % 64 == 0 && (int)qd % 64 == 0;
    if (!sm121_wo) stbl_act_quant_fp8(d.o, sn * (int)qd, m->st);
    pf_mark(m, p, 15);
    if (sm121_wo && stbl_pf_sm121_fp8_grouped(d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, d.o, (int)qd, wo_rows,
                                              wo_rows, wo_k, sn, 1, ds_of(c)->o_rank, m->st)) {
        // STBL_PF_SM121 took it (quantized d.o in place into E4M3 + UE8M0 scratch)
    } else if (ds_of(l)->wo_a8 && pff_grouped_fp8(m, d.low, ds_of(l)->wo_a8, ds_of(l)->wo_a8s, d.o, (int)qd, wo_rows,
                                                  wo_rows, wo_k, sn, true, ds_of(c)->o_rank)) {
        // STBL_PF_FAST took it
    } else if (ds_of(l)->wo_a8)
        stbl_pf_strided(d.low, ds_of(l)->wo_a8, 2, ds_of(l)->wo_a8s, d.o, (int)qd, wo_rows, wo_rows,
                        wo_k, sn, 1, ds_of(c)->o_rank, m->st);
    else
        stbl_pf_strided(d.low, ds_of(l)->wo_a.w, 1, nullptr, d.o, (int)qd, wo_rows, wo_rows,
                        wo_k, sn, 1, ds_of(c)->o_rank, m->st);
    pf_mark(m, p, 16);
    pf_linear(m, p, ds_of(l)->wo_b, p.sub_out, d.low, sn, true);
    pf_mark(m, p, 17);
    // the FFN input
    if (hb_fast) {
        stbl_pf_sm121_hc_post_bf16(d.hb + (size_t)j0 * H, p.sub_out, d.post, d.comb, c.hc, c.dim, sn, m->st);
        pf_mark(m, p, 18);
        stbl_pf_sm121_hc_mixes_bf16(d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc,
                                    d.hb + (size_t)j0 * H, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim,
                                    ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn, d.part, m->st);
        pf_mark(m, p, 19);
        stbl_pf_sm121_hc_pre_norm_bf16(p.xn, nullptr, d.hb + (size_t)j0 * H, d.pre_attn, ds_of(l)->norm[1], c.hc, c.dim, c.eps, sn, m->st);
        pf_mark(m, p, 20);
        pf_mark(m, p, 8);
    } else {
        stbl_hc_post_n(d.res, p.sub_out, d.h, d.post, d.comb, c.hc, c.dim, sn, m->st);
        pf_mark(m, p, 18);
        stbl_pf_hc_mixes(d.pre_ffn + (size_t)j0 * c.hc, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc,
                         d.res, ds_of(l)->hc_fn[1], ds_of(l)->hc_scale[1], ds_of(l)->hc_base[1], c.hc, c.dim, ds_of(c)->sinkhorn, c.eps, ds_of(c)->hc_eps, sn,
                         d.part, m->st);
        pf_mark(m, p, 19);
        stbl_hc_pre_n(d.t0, d.res, d.pre_attn, c.hc, c.dim, sn, m->st);
        stbl_rms_norm(p.xn, d.t0, ds_of(l)->norm[1], sn, c.dim, c.eps, m->st);
        pf_mark(m, p, 20);
        stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.res, (size_t)sn * H, m->st);  // hb now holds res
        pf_mark(m, p, 8);
    }
}

// The routed experts' input (FP8 per 32) into p.xq, which the shared expert (FP8 w1, w3, w2) reads too.
void DsRecipe::pf_shared(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const Layer &l = m->L[il];
    float *xq = p.xq + (size_t)j0 * c.dim;
    if (stbl_pf_sm121_moe()) {
        stbl_pf_sm121_in(xq, p.xn, j0, sn, c.dim, m->st);
    } else {
        const int xm = stbl_pf_xsum_mode();  // STBL_PF_XSUM: =1 the same quantization, with the limbs; =2 both, compared
        if (xm != 1) stbl_act_quant_fp8_to(xq, p.xn, sn * c.dim, m->st);
        if (xm) stbl_pf_xsum_in(xq, p.xn, j0, sn, c.dim, m->st);
        if (pff_tc()) stbl_pf_tcx_in(xq, j0, sn, c.dim, m->st);  // STBL_PF_FAST=4: their codes (models/deepseek_v41/kernels_pftcx.cu)
    }
    pf_linear(m, p, l.sh_w1, d.moe_g_s, xq, sn, true, true);
    pf_linear(m, p, l.sh_w3, d.moe_u_s, xq, sn, true, true);
    if (!(l.sh_w2.type == DT_F8_E4M3 &&
          stbl_pf_sm121_swiglu_fp8(p.shared + (size_t)j0 * c.dim, l.sh_w2.w, l.sh_w2.s, d.moe_g_s, d.moe_u_s,
                                   c.swiglu_limit, l.sh_w2.rows, c.inter, sn, 1, m->st))) {
        stbl_swiglu(d.moe_mid_s, d.moe_g_s, d.moe_u_s, 1.f, c.swiglu_limit, sn * c.inter, m->st);
        pf_linear(m, p, l.sh_w2, p.shared + (size_t)j0 * c.dim, d.moe_mid_s, sn, true);
    }
    pf_mark(m, p, 10);
}

// The pass's rows of the window ring (its KV rows) and of the compressor's half-block state (its kv / gate rows).
const float *DsRecipe::pf_rows(stbl_model *m, PfState &p, int il, const StateEntry &s) {
    const DsLayer &l = *ds_of(m->L[il]);
    DsPf &d = ds_of(m)->pf;
    const size_t hd = ds_of(m->c)->head_dim;
    if (s.p == l.win_kv) return d.kvs;
    if (l.comp_state_kv && s.p == l.comp_state_kv) return d.compk + 8 * hd;
    if (l.comp_state_sc && s.p == l.comp_state_sc) return d.compg + 8 * hd;
    return nullptr;
}

// hc_post of the layer's output (p.sub_out) into hb, the next layer's stream; STBL_PF_DUMP appends it.
void DsRecipe::pf_back(stbl_model *m, PfState &p, int il, int j0, int sn) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    if (ds_hb_fast(m) && !p.dump) {
        stbl_pf_sm121_hc_post_bf16(d.hb + (size_t)j0 * H, p.sub_out, d.post2 + (size_t)j0 * c.hc,
                                   d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc, c.dim, sn, m->st);
        return;
    }
    stbl_bf16_to_f32_async(d.res, d.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
    stbl_hc_post_n(d.h, p.sub_out, d.res, d.post2 + (size_t)j0 * c.hc, d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc,
                   c.dim, sn, m->st);
    stbl_f32_to_bf16_async(d.hb + (size_t)j0 * H, d.h, (size_t)sn * H, m->st);
    if (p.dump) {
        std::vector<float> hv = to_host(m, d.h, (int)(sn * H));
        fwrite(hv.data(), 4, hv.size(), p.dump);
    }
}

bool DsRecipe::pf_moe_back(stbl_model *m, PfState &p, int il, int j0, int sn, const void *eo, const float *shared, int K) {
    const Cfg &c = m->c;
    if (!ds_hb_fast(m) || p.dump) return false;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    return stbl_pf_sm121_moe_sum_hc_post_bf16(d.hb + (size_t)j0 * H, eo, shared, d.post2 + (size_t)j0 * c.hc,
                                              d.comb2 + (size_t)j0 * c.hc * c.hc, c.hc, c.dim, K, sn, m->st) != 0;
}

void DsRecipe::pf_layer_end(stbl_model *m, PfState &p, int il) {
    DsPf &d = ds_of(m)->pf;
    std::swap(d.pre_mix, d.pre_ffn);
}

// Row j's output head input: hc_pre with its pre_mix, the output norm.
void DsRecipe::pf_final(stbl_model *m, PfState &p, int j) {
    const Cfg &c = m->c;
    DsPf &d = ds_of(m)->pf;
    const size_t H = (size_t)c.hc * c.dim;
    stbl_bf16_to_f32_async(d.h, d.hb + (size_t)j * H, H, m->st);
    stbl_hc_pre_n(d.t0, d.h, d.pre_mix + (size_t)j * c.hc, c.hc, c.dim, 1, m->st);
    stbl_rms_norm(p.xn, d.t0, m->out_norm, 1, c.dim, c.eps, m->st);
}

// The Engram reads are over (ok: a failed one throws here).
void DsRecipe::pf_end(stbl_model *m, PfState &p, bool ok) {
    DsPf &d = ds_of(m)->pf;
    ds_of(m)->cone_donor_to = 0;
    if (stbl_pf_sm121_mode()) stbl_pf_sm121_end();
    if (!stbl_pf_sm121_moe() && stbl_pf_xsum_mode()) stbl_pf_xsum_report(m->st);  // STBL_PF_XSUM: the pass's line
    if (!d.eng_read.valid()) return;
    if (ok) return d.eng_read.get();
    try {
        d.eng_read.get();
    } catch (...) {
    }
}

// The routed experts of a prefill group (ExpertOp::batch): gate and up of every expert in one tree GEMM over their pairs
// (MXFP4 codes with their E8M0 scales, as in the slot), SwiGLU times the routing weights, FP8 quantization, down into p.eo.
void ds_expert_batch(stbl_model *m, PfState &p, const ExpertLayout &xs, const ExpertBatch &b, float limit, cudaStream_t st) {
    const Cfg &c = m->c;
    const bool use_cs = ds_of(m)->cscale.active;
    std::vector<const uint8_t *> s0_v, s1_v, s2_v;
    if (use_cs) {
        DsPf &d = ds_of(m)->pf;
        if ((size_t)b.ne > d.pf_raw_s_cap)
            throw std::runtime_error("STBL_SCALE_COMP: prefill batch exceeds pf_raw_s_cap (64)");
        const size_t s01 = ((size_t)c.inter * (size_t)(c.dim / 32) + 15) & ~size_t(15);
        const size_t s2 = ((size_t)c.dim * (size_t)(c.inter / 32) + 15) & ~size_t(15);
        const size_t per_exp = 2 * s01 + s2;
        std::vector<const uint8_t *> src3((size_t)b.ne * 3);
        std::vector<uint8_t *> dst3((size_t)b.ne * 3);
        s0_v.resize(b.ne); s1_v.resize(b.ne); s2_v.resize(b.ne);
        for (int g = 0; g < b.ne; g++) {
            uint8_t *base = d.pf_raw_s + (size_t)g * per_exp;
            for (int k = 0; k < 3; k++) src3[(size_t)g * 3 + k] = ds_cscale_for_slot(m, b.slot[g], k);
            dst3[(size_t)g * 3 + 0] = base;
            dst3[(size_t)g * 3 + 1] = base + s01;
            dst3[(size_t)g * 3 + 2] = base + 2 * s01;
            s0_v[g] = dst3[(size_t)g * 3 + 0];
            s1_v[g] = dst3[(size_t)g * 3 + 1];
            s2_v[g] = dst3[(size_t)g * 3 + 2];
        }
        stbl_cscale_unpack_batch(src3.data(), dst3.data(), b.ne, c.dim, c.inter, st);
        if (stbl_pf_sm121_moe() &&
            stbl_pf_sm121_moe_batch_s(b.ne, b.slot,
                                      xs.seg[0].at, xs.seg[1].at, xs.seg[2].at,
                                      s0_v.data(), s1_v.data(), s2_v.data(),
                                      b.q0, b.cnt, p.xi, p.yi, p.wts, p.eo, p.mid, limit, c.dim, c.inter, st)) {
            return;
        }
    } else if (stbl_pf_sm121_moe() &&
        stbl_pf_sm121_moe_batch(b.ne, b.slot,
                                xs.seg[0].at, xs.seg[0].scale_at,
                                xs.seg[1].at, xs.seg[1].scale_at,
                                xs.seg[2].at, xs.seg[2].scale_at,
                                b.q0, b.cnt, p.xi, p.yi, p.wts, p.eo, p.mid, limit, c.dim, c.inter, st)) {
        return;
    }
    if (!use_cs && !stbl_pf_sm121_moe() && pff_tc()) {  // STBL_PF_FAST=4: block-scaled FP8 MMAs (models/deepseek_v41/kernels_pftcx.cu); a group it does not take: below
        const uint64_t at[6] = {xs.seg[0].at, xs.seg[0].scale_at, xs.seg[1].at, xs.seg[1].scale_at, xs.seg[2].at, xs.seg[2].scale_at};
        if (stbl_pf_tcx_experts(b.slot, b.q0, b.cnt, b.ne, b.widest, b.q, at, p.xi, p.yi, p.wts, p.eo, c.dim, c.inter, limit, st)) return;
    }
    std::vector<PfMatH> gu, dn;
    for (int g = 0; g < b.ne; g++) {
        const uint8_t *w = b.slot[g];
        const int q0 = b.q0[g];
        gu.push_back({w + xs.seg[0].at, use_cs ? s0_v[g] : w + xs.seg[0].scale_at, p.xq, p.xi + q0, p.g + (size_t)q0 * c.inter, nullptr, b.cnt[g]});
        dn.push_back({w + xs.seg[2].at, use_cs ? s2_v[g] : w + xs.seg[2].scale_at, p.mid + (size_t)q0 * c.inter, nullptr, p.eo, p.yi + q0, b.cnt[g]});
    }
    for (int g = 0; g < b.ne; g++) {
        PfMatH x = gu[g];
        x.w = b.slot[g] + xs.seg[1].at, x.s = use_cs ? s1_v[g] : b.slot[g] + xs.seg[1].scale_at, x.y = p.u + ((float *)gu[g].y - p.g);
        gu.push_back(x);
    }
    const void *mg = pf_mats(m, p, gu);
    if (stbl_pf_sm121_moe()) {
        stbl_pf_sm121_gu(mg, (int)gu.size(), b.widest, c.inter, c.dim, p.tr, p.xq, st);
        stbl_pf_sm121_swiglu_mid(p.mid, p.g, p.u, p.wts, limit, c.inter, b.q, b.widest, st);
        const void *md = pf_mats(m, p, dn);
        stbl_pf_sm121_dn(md, (int)dn.size(), b.widest, c.dim, c.inter, p.tr, p.mid, st);
        return;
    }
    const int fmt = 2, xm = stbl_pf_xsum_mode();  // STBL_PF_XSUM: =1 the GEMMs on the tensor cores (the same outputs); =2 both, compared
    if (xm != 1) stbl_pf_tree(mg, (int)gu.size(), b.widest, fmt, p.tr, c.inter, c.dim, c.dim, c.inter, 1, 0, st);
    if (xm) stbl_pf_xsum_gu(mg, (int)gu.size(), b.widest, c.inter, c.dim, p.tr, p.xq, b.q, st);
    stbl_pf_swiglu(p.mid, p.g, p.u, p.wts, limit, c.inter, b.q, st);
    if (xm) stbl_pf_xsum_mid(p.mid, b.q * c.inter, st);
    if (xm != 1) stbl_act_quant_fp8(p.mid, b.q * c.inter, st);
    if (xm == 2) stbl_pf_xsum_mid_cmp(p.mid, b.q * c.inter, st);
    const void *md = pf_mats(m, p, dn);
    if (xm != 1) stbl_pf_tree(md, (int)dn.size(), b.widest, fmt, p.tr, c.dim, c.inter, c.inter, c.dim, 1, 1, st);
    if (xm) {
        stbl_pf_xsum_dn(md, (int)dn.size(), b.widest, c.dim, c.inter, p.tr, p.mid, p.yi, b.q, p.eo, st);
        stbl_pf_xsum_items(b.cnt, b.ne);
    }
}
