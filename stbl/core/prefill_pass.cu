// split_engine.py: stbl/prefill.cuh lines 453-1157, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/prefill.cuh (included by stbl/model.cu) includes it in the original order, inside the anonymous namespace.

// STBL_DUMP_ATTN / STBL_DUMP_MOE records as the decode path writes them (one record for n positions): header (layer, n,
// first position), routes [n][k] (when given), then the values [n][dim] as bf16 (device x, or host hx).
void pf_dump_bf16(stbl_model *m, FILE *f, int il, int n, int pos, const float *x, const int *routes, int k,
                  const std::vector<float> *hx = nullptr) {
    const int hdr[3] = {il, n, pos};
    fwrite(hdr, 4, 3, f);
    if (routes) fwrite(routes, 4, (size_t)n * k, f);
    const std::vector<float> v = hx ? *hx : to_host(m, x, n * m->c.dim);
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); i++) {
        uint32_t u;
        memcpy(&u, &v[i], 4);
        b[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    fwrite(b.data(), 2, b.size(), f);
}

// generic: mixed
// One pass: positions m->pos .. m->pos + n - 1. Returns the greedy token after the last; logits (if given) its logits.
int pf_pass(stbl_model *m, PfState &p, const int *tokens, int n, float *logits_out) {
    const Cfg &c = m->c;
    const int P0 = m->pos, S = p.sub, E = c.experts, K = c.topk, hd = c.ds->head_dim;
    const size_t H = (size_t)c.hc * c.dim, qd = (size_t)c.ds->heads * c.ds->head_dim;
    auto t_last = std::chrono::steady_clock::now();
    for (int j = 0; j < n; j++) m->ds->history.push_back((int64_t)m->ds->token_map[tokens[j]]);
    // Engram rows of every position and engram layer, read (first engram layer first, positions in order) while the layers
    // before them run; eng_done[li * n + j] turns 1 once position j's rows of engram layer li are in (2: a read failed)
    const int erows = (m->ds->eng_ngram - 1) * m->ds->eng_heads, nl = (int)m->ds->eng_layers.size();
    std::unique_ptr<std::atomic<uint8_t>[]> eng_done(new std::atomic<uint8_t>[std::max(1, nl * n)]());
    std::future<void> eng_read;
    if (nl) {
        if (m->ds->eur) eng_reap(m, -1);
        eng_read = std::async(std::launch::async, [m, &p, n, erows, nl, done = eng_done.get()] {
            std::atomic<int> next{0};
            std::atomic<bool> ok{true};
            const int H0 = (int)m->ds->history.size() - n;
            auto work = [&] {
                // STBL_ENG_DIRECT & 1: a row (r 0) or its scales (r 1) are read as the dio_align-aligned blocks around them
                // (no page cache: a pass's reads land on pages of their own, which filled the headroom and pushed this
                // process into swap); a failed direct read is read again through the page cache
                const uint64_t A = m->dio_align;
                uint8_t *bounce = (m->ds->eng_direct & 1) ? (uint8_t *)aligned_alloc(4096, 8192) : nullptr;
                auto rd = [&](const Layer &l, int r, uint8_t *dst, uint64_t off, uint64_t len) {
                    if (bounce && l.ds->eng_dfd[r] >= 0) {
                        const uint64_t a0 = off / A * A, a1 = (off + len + A - 1) / A * A;
                        if (a1 - a0 <= 8192 && pread(l.ds->eng_dfd[r], bounce, a1 - a0, (off_t)a0) >= (ssize_t)(off + len - a0)) {
                            memcpy(dst, bounce + (off - a0), len);
                            return true;
                        }
                    }
                    return pread(l.ds->eng_fd[r], dst, len, (off_t)off) == (ssize_t)len;
                };
                for (int t; ok && (t = next++) < nl * n;) {
                    const int li = t / n, j = t % n;
                    const Layer &l = m->L[m->ds->eng_layers[li]];
                    const std::vector<int64_t> rows = engram_rows(m, li, H0 + j);
                    bool good = true;
                    for (int r = 0; r < erows; r++) {
                        uint8_t *dst = p.eng_stage + (((size_t)li * p.ncap + j) * erows + r) * 264;
                        if (!rd(l, 0, dst, l.ds->eng_rows_off + (uint64_t)rows[r] * 256, 256) ||
                            !rd(l, 1, dst + 256, l.ds->eng_scale_off + (uint64_t)rows[r] * 8, 8))
                            good = false;
                    }
                    if (!good) ok = false;
                    done[t].store(good ? 1 : 2);
                }
                free(bounce);
            };
            std::vector<std::thread> pool;
            for (int t = 0; t < 64; t++) pool.emplace_back(work);
            for (auto &t : pool) t.join();
            if (!ok) throw std::runtime_error("engram row read failed");
        });
    }
    CK(cudaMemcpyAsync(p.tok_dev, tokens, n * sizeof(int), cudaMemcpyHostToDevice, m->st));
    // embedding and the one-hot pre_mix, sub-chunk by sub-chunk into hb
    {
        std::vector<float> one((size_t)n * c.hc, 0.f);
        for (int j = 0; j < n; j++) one[(size_t)j * c.hc] = 1.f;
        CK(cudaMemcpyAsync(p.pre_mix, one.data(), one.size() * 4, cudaMemcpyHostToDevice, m->st));
        for (int j0 = 0; j0 < n; j0 += S) {
            const int sn = std::min(S, n - j0);
            if (m->emb_fd >= 0) {
                CK(cudaStreamSynchronize(m->st));  // emb_stage is reused
                const size_t row = (size_t)c.dim * 2;
                for (int j = 0; j < sn; j++)
                    if (pread(m->emb_fd, (uint8_t *)p.emb_stage + j * row, row, (off_t)(m->emb_off + (uint64_t)tokens[j0 + j] * row)) !=
                        (ssize_t)row)
                        throw std::runtime_error("embedding row read failed");
                CK(cudaMemcpyAsync(p.emb_dev, p.emb_stage, sn * row, cudaMemcpyHostToDevice, m->st));
                stbl_pf_embed(p.h, p.emb_dev, nullptr, c.dim, c.hc, sn, m->st);
            } else {
                stbl_pf_embed(p.h, m->embed, p.tok_dev + j0, c.dim, c.hc, sn, m->st);
            }
            stbl_f32_to_bf16_async(p.hb + (size_t)j0 * H, p.h, (size_t)sn * H, m->st);
        }
        CK(cudaStreamSynchronize(m->st));  // `one` goes out of scope
    }
    // the expert pool: slots borrowed from the cache for the experts this prefill reads
    std::vector<int> pool_free;
    int pool_left = p.lazy ? p.pool_n : 0;  // STBL_PF_LAZY: slots still to take from the cache, one per read that needs it
    if (!p.lazy)
        for (int i = 0; i < p.pool_n; i++) pool_free.push_back(take_slot(m));
    // STBL_PF_RETAIN: released pool slots whose expert is still intact (key, slot), the oldest first; reads take them
    // after the empty ones, and the ones left at the end join the cache (its least recently used end)
    struct Stale {
        uint64_t key;
        int slot;
        double use;  // its decayed use count over the pass (0: read ahead, not routed)
    };
    std::deque<Stale> stale;
    auto avail = [&] { return pool_free.size() + stale.size() + (size_t)pool_left; };
    std::unordered_map<uint64_t, std::pair<int, std::shared_ptr<PfReader::Job>>> pooled;  // key -> (slot, read)
    PfReader rd;
    rd.th = std::thread(pf_reader_loop, m, &rd);
    auto queue_read = [&](int layer, int e, bool ahead) {  // false: no free slot
        const uint64_t key = (uint64_t)layer << 32 | (uint32_t)e;
        if (pooled.count(key) || m->ec.where.count(key)) return true;
        if (!avail()) return false;
        int slot;
        if (!pool_free.empty()) {
            slot = pool_free.back();
            pool_free.pop_back();
        } else if (pool_left > 0) {
            slot = take_slot(m);
            pool_left--;
        } else {
            slot = stale.front().slot;
            stale.pop_front();
        }
        auto j = std::make_shared<PfReader::Job>();
        j->layer = layer, j->e = e, j->dst = m->ec.mem + (uint64_t)slot * m->ec.slot_bytes;
        pooled[key] = {slot, j};
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            (ahead ? rd.qp : rd.q).push_back(j);
        }
        rd.cv.notify_one();
        return true;
    };
    auto finish = [&] {
        {
            std::lock_guard<std::mutex> lk(rd.mu);
            rd.stop = true;
            rd.q.clear(), rd.qp.clear();
        }
        rd.cv.notify_one();
        if (rd.th.joinable()) rd.th.join();
    };
    // experts that stay cached (previous / this layer): 1 the last p.keep positions route it, 2 STBL_PF_RETAIN picked it
    std::vector<char> keep_prev(E, 0), keep_cur(E, 0);
    std::vector<uint64_t> convert;                     // pooled experts of the previous layer that join the cache
    // STBL_PF_RETAIN: decayed use counts in ev_freq's units (each use weighted exp((pos - ev_pos0) / ev_half)), by expert of
    // the previous / this layer; the cold cached experts (below one use at the pass's first position), coldest first; the
    // slots left to share out; per routed (layer, expert) its last position, for the LRU order at the end
    const int64_t C0 = P0 + m->ev_off;  // the eviction clock at P0
    if (m->ev_tail > 0 && (C0 + n - m->ev_pos0) / m->ev_half > 600) {  // as moe() rebases
        const double f = exp(-(C0 - m->ev_pos0) / m->ev_half);
        for (double &v : m->ev_freq) v *= f;
        m->ev_pos0 = C0;
    }
    std::vector<double> use_prev(E, 0.0), use_cur(E, 0.0);
    std::vector<std::pair<double, uint64_t>> cold;
    size_t cold_next = 0;
    const double thr = exp((C0 - m->ev_pos0) / m->ev_half);
    if (p.retain && m->ev_tail > 0) {
        for (auto &kv : m->ec.where) {
            const double f = m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first];
            if (f < thr) cold.push_back({f, kv.first});
        }
        std::sort(cold.begin(), cold.end());
    }
    int64_t share = p.retain ? (int64_t)m->free_slots.size() + (m->ec.slots - m->next_slot) + (int64_t)cold.size() : 0;
    int64_t share0 = share, read_all = 0, kept_all = 0;  // the slots at the start; for the log: the pooled experts, those kept
    std::vector<int> lu_all;  // STBL_PF_RETAIN=2: last positions of the layers' read experts so far
    std::vector<std::pair<int, uint64_t>> last_use;  // (last position, key)
    // a slot without displacing a used expert: free, never used, or a cold expert's (dropped); -1 if none
    auto spare = [&]() -> int {
        if (!m->free_slots.empty()) {
            const int s = m->free_slots.back();
            m->free_slots.pop_back();
            return s;
        }
        if (m->next_slot < m->ec.slots) return m->next_slot++;
        while (cold_next < cold.size()) {
            const uint64_t key = cold[cold_next++].second;
            auto w = m->ec.where.find(key);
            if (w == m->ec.where.end() || m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] >= thr) continue;  // gone or used
            trace_ev(m, 'V', (int)(key >> 32), (int)(uint32_t)key);
            const int s = w->second.first;
            m->ec.lru.erase(w->second.second);
            m->ec.where.erase(w);
            return s;
        }
        return -1;
    };
    // a pooled expert joins the cache (its slot leaves the pool; the pool gets a spare slot or, for an expert of the last
    // p.keep positions, one from the cache's least recently used end); `use`: its decayed use count over the pass
    auto adopt = [&](uint64_t key, int how, double use) {
        auto it = pooled.find(key);
        int s = p.retain ? spare() : -1;
        if (s < 0 && how == 2) return;  // no room: it goes with the pool
        if (s < 0) s = take_slot(m);
        m->ec.lru.push_front(key);
        m->ec.where[key] = {it->second.first, m->ec.lru.begin()};
        if (m->ev_tail > 0)
            m->ev_freq[(size_t)(key >> 32) * E + (uint32_t)key] += p.retain ? use : exp((ev_clock(m) + n - m->ev_pos0) / m->ev_half);
        pooled.erase(it);
        pool_free.push_back(s);
    };
    std::vector<float> dbg_x;  // STBL_DUMP_MOE: the layer's router inputs
    const int ds_n = m->ds->dspark ? std::min(n, 128) : 0;  // the last positions whose draft windows the prefill fills
    try {
        for (int il = 0; il < c.layers; il++) {
            Layer &l = m->L[il];
            const int ratio = c.ds->ratio[il];
            const float *rope_t = ratio ? m->ds->rope_comp : m->ds->rope_plain;
            // ---- stage 1, sub-chunk by sub-chunk: Engram, attention, the FFN input and the routers
            // compressor groups: the pass's rows of compk / compg start at row `lead` (the earlier positions of the
            // first group come from the state)
            const int lead = ratio > 1 ? P0 % ratio : 0;
            if (l.ds->kv_source && ratio > 1 && lead) {
                CK(cudaMemcpyAsync(p.compk + (size_t)(8 - lead) * hd, l.ds->comp_state_kv, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
                CK(cudaMemcpyAsync(p.compg + (size_t)(8 - lead) * hd, l.ds->comp_state_sc, (size_t)lead * hd * 4, cudaMemcpyDeviceToDevice, m->st));
            }
            float *compk = p.compk + (size_t)8 * hd, *compg = p.compg + (size_t)8 * hd;  // row j: position P0 + j
            for (int j0 = 0; j0 < n; j0 += S) {
                const int sn = std::min(S, n - j0), pos0 = P0 + j0;
                stbl_bf16_to_f32_async(p.h, p.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
                if (l.ds->engram >= 0) {
                    const int li = l.ds->engram;
                    for (int j = j0; j < j0 + sn; j++) {  // this sub-chunk's rows
                        int v;
                        while ((v = eng_done[(size_t)li * n + j].load()) == 0) std::this_thread::yield();
                        if (v == 2) throw std::runtime_error("engram row read failed");
                    }
                    CK(cudaMemcpyAsync(p.eng_raw, p.eng_stage + ((size_t)li * p.ncap + j0) * erows * 264, (size_t)sn * erows * 264,
                                       cudaMemcpyHostToDevice, m->st));
                    stbl_engram_rows(p.eng_vals, p.eng_raw, sn * erows, m->st);
                    pf_linear(m, p, l.ds->eng_kv, p.eng_kv, p.eng_vals, sn, true);
                    stbl_pf_engram_gate(p.h, p.eng_kv, l.ds->eng_q, l.ds->eng_k, c.dim, c.hc, c.eps, sn, m->st);
                }
                for (int t = 0; ds_n && t < 3; t++)
                    if (il == kDsTargets[t])
                        for (int j = std::max(j0, n - ds_n); j < j0 + sn; j++)
                            stbl_hc_mean(p.mh + ((size_t)(j - (n - ds_n)) * 3 + t) * c.dim, p.h + (size_t)(j - j0) * H, c.hc, c.dim, m->st);
                stbl_pf_hc_mixes(p.pre_attn, p.post, p.comb, p.h, l.ds->hc_fn[0], l.ds->hc_scale[0], l.ds->hc_base[0], c.hc, c.dim,
                                 c.ds->sinkhorn, c.eps, c.ds->hc_eps, sn, p.part, m->st);
                stbl_hc_pre_n(p.t0, p.h, p.pre_mix + (size_t)j0 * c.hc, c.hc, c.dim, sn, m->st);
                if (m->dump_attn) pf_dump_bf16(m, m->dump_attn, il, sn, pos0, p.t0, nullptr, 0);
                stbl_rms_norm(p.xn, p.t0, l.ds->norm[0], sn, c.dim, c.eps, m->st);
                pf_mark(m, p, 0, t_last);
                // attention products (attention() part 0)
                float *kvs = p.kvs + (size_t)j0 * hd;
                pf_linear(m, p, l.ds->wq_a, p.t0, p.xn, sn, true);
                stbl_rms_norm(p.qr, p.t0, l.ds->q_norm, sn, c.ds->q_rank, c.eps, m->st);
                pf_linear(m, p, l.ds->wkv, p.t0, p.xqs, sn, true, l.ds->wq_a.type == DT_F8_E4M3);
                stbl_rms_norm(kvs, p.t0, l.ds->kv_norm, sn, hd, c.eps, m->st);
                stbl_rope_n(kvs, hd, rope_t + (size_t)pos0 * c.ds->rope, sn, 1, hd, c.ds->rope, 0, m->st);
                stbl_act_quant_fp8(kvs, sn * hd, m->st);
                pf_linear(m, p, l.ds->wq_b, p.q, p.qr, sn, true);
                stbl_rope_n(p.q, qd, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->heads, hd, c.ds->rope, 0, m->st);
                if (ratio) {
                    if (l.ds->kv_source) {
                        pf_linear(m, p, l.ds->comp_wkv, compk + (size_t)j0 * hd, p.xn, sn, ratio == 1);
                        if (ratio > 1) pf_linear(m, p, l.ds->comp_gate, compg + (size_t)j0 * hd, p.xn, sn, false);
                    }
                    if (l.ds->index_source) {
                        pf_linear(m, p, l.ds->idx_wq_b, p.idx_q, p.qr, sn, true);
                        stbl_rope_n(p.idx_q, (size_t)c.ds->ih * c.ds->idim, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->ih, c.ds->idim, c.ds->rope, 0, m->st);
                        stbl_act_quant_fp4(p.idx_q, sn * c.ds->ih * c.ds->idim, 32, 0, m->st);
                        pf_linear(m, p, l.ds->idx_proj, p.idx_w, p.xn, sn, true);
                        stbl_scale_bf16(p.idx_w, (float)(1.0 / sqrt((double)c.ds->idim) * (1.0 / sqrt((double)c.ds->ih))), sn * c.ds->ih, m->st);
                    }
                }
                pf_mark(m, p, 1, t_last);
                // the compressor's latents of the groups completing in this sub-chunk, their index keys, the picks
                if (ratio) {
                    if (l.ds->kv_source) {
                        // groups g (positions g * ratio .. g * ratio + ratio - 1) whose last position is in this sub-chunk
                        const int gs = pos0 / ratio, ng = (pos0 + sn) / ratio - gs;
                        if (ng > 0) {
                            float *lat = l.ds->comp_kv + (size_t)gs * hd;
                            if (ratio == 1) {
                                stbl_rms_norm(lat, compk + (size_t)(gs - P0) * hd, l.ds->comp_norm, ng, hd, c.eps, m->st);
                            } else {
                                const long r0 = (long)gs * ratio - P0;  // row of the group's first position (>= -lead)
                                stbl_pf_compress_pool(p.lat, compk + r0 * hd, compg + r0 * hd, ratio, hd, ng, m->st);
                                stbl_rms_norm(lat, p.lat, l.ds->comp_norm, ng, hd, c.eps, m->st);
                            }
                            if (l.ds->index_source) {  // index keys from the latents before their RoPE
                                float *key = l.ds->idx_k + (size_t)gs * c.ds->idim;
                                pf_linear(m, p, l.ds->idx_wk, p.keys, lat, ng, true);
                                stbl_rms_norm(key, p.keys, l.ds->idx_k_norm, ng, c.ds->idim, c.eps, m->st);
                                stbl_pf_rope(key, c.ds->idim, m->ds->rope_comp, gs * ratio, ratio, ng, 1, c.ds->idim, c.ds->rope, 0, m->st);
                                stbl_act_quant_fp4(key, ng * c.ds->idim, 32, 0, m->st);
                            }
                            stbl_pf_rope(lat, hd, m->ds->rope_comp, gs * ratio, ratio, ng, 1, hd, c.ds->rope, 0, m->st);
                            stbl_act_quant_fp4(lat, ng * hd, 16, 1, m->st);
                        }
                    }
                    if (l.ds->index_source) pf_index(m, p, il, P0, j0, sn);
                }
                pf_mark(m, p, 2, t_last);
                // sparse attention (part 2)
                const int rs = ratio ? pick_ratio(c, il) : 0, last = pos0 + sn - 1;
                const int nmax = std::min(c.ds->window, last + 1) + (ratio ? std::min(c.ds->index_topk, (last + 1) / rs) : 0);
                stbl_pf_sparse_attn(p.o - (size_t)j0 * qd, p.q - (size_t)j0 * qd, l.ds->win_kv, c.ds->window,
                                    ratio ? m->L[owner_of(c, il)].ds->comp_kv : l.ds->win_kv, p.kvs, p.picks, c.ds->index_topk, c.ds->index_topk,
                                    rs, P0, j0, sn, nmax, l.ds->sinks, c.ds->heads, hd, (float)(1.0 / sqrt((double)hd)), p.attn_sc, m->st);
                pf_mark(m, p, 3, t_last);
                stbl_rope_n(p.o, qd, rope_t + (size_t)pos0 * c.ds->rope, sn, c.ds->heads, hd, c.ds->rope, 1, m->st);
                stbl_act_quant_fp8(p.o, sn * (int)qd, m->st);
                if (l.ds->wo_a8)
                    stbl_pf_strided(p.low, l.ds->wo_a8, 2, l.ds->wo_a8s, p.o, (int)qd, c.ds->o_groups * c.ds->o_rank, c.ds->o_groups * c.ds->o_rank,
                                    (int)qd / c.ds->o_groups, sn, 1, c.ds->o_rank, m->st);
                else
                    stbl_pf_strided(p.low, l.ds->wo_a.w, 1, nullptr, p.o, (int)qd, c.ds->o_groups * c.ds->o_rank, c.ds->o_groups * c.ds->o_rank,
                                    (int)qd / c.ds->o_groups, sn, 1, c.ds->o_rank, m->st);
                pf_linear(m, p, l.ds->wo_b, p.sub_out, p.low, sn, true);
                // the FFN input, the routers, the shared expert
                stbl_hc_post_n(p.res, p.sub_out, p.h, p.post, p.comb, c.hc, c.dim, sn, m->st);
                stbl_pf_hc_mixes(p.pre_ffn + (size_t)j0 * c.hc, p.post2 + (size_t)j0 * c.hc, p.comb2 + (size_t)j0 * c.hc * c.hc,
                                 p.res, l.ds->hc_fn[1], l.ds->hc_scale[1], l.ds->hc_base[1], c.hc, c.dim, c.ds->sinkhorn, c.eps, c.ds->hc_eps, sn,
                                 p.part, m->st);
                stbl_hc_pre_n(p.t0, p.res, p.pre_attn, c.hc, c.dim, sn, m->st);
                stbl_rms_norm(p.xn, p.t0, l.ds->norm[1], sn, c.dim, c.eps, m->st);
                if (m->dump_moe) {
                    const std::vector<float> xh = to_host(m, p.xn, sn * c.dim);
                    dbg_x.insert(dbg_x.end(), xh.begin(), xh.end());
                }
                stbl_f32_to_bf16_async(p.hb + (size_t)j0 * H, p.res, (size_t)sn * H, m->st);  // hb now holds res
                if (l.gate16) stbl_pf_strided(p.router, l.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                else stbl_pf_strided(p.router, l.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                stbl_sqrt_softplus(p.router, sn * E, m->st);
                CK(cudaMemcpyAsync(p.scores_h + (size_t)j0 * E, p.router, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                if (il + 1 < c.layers) {  // the next layer's router on this input: which of its experts to read ahead
                    const Layer &nx = m->L[il + 1];
                    if (nx.gate16) stbl_pf_strided(p.router2, nx.gate16, 1, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    else stbl_pf_strided(p.router2, nx.gate_w, 0, nullptr, p.xn, c.dim, E, E, c.dim, sn, 0, 0, m->st);
                    CK(cudaMemcpyAsync(p.scores2_h + (size_t)j0 * E, p.router2, (size_t)sn * E * 4, cudaMemcpyDeviceToHost, m->st));
                }
                float *xq = p.xq + (size_t)j0 * c.dim;
                stbl_act_quant_fp8_to(xq, p.xn, sn * c.dim, m->st);
                pf_linear(m, p, l.sh_w1, p.moe_g_s, xq, sn, true, true);
                pf_linear(m, p, l.sh_w3, p.moe_u_s, xq, sn, true, true);
                stbl_swiglu(p.moe_mid_s, p.moe_g_s, p.moe_u_s, 1.f, c.swiglu_limit, sn * c.inter, m->st);
                pf_linear(m, p, l.sh_w2, p.shared + (size_t)j0 * c.dim, p.moe_mid_s, sn, true);
                pf_mark(m, p, 4, t_last);
            }
            // the window ring and the compressor state as the decode leaves them after the last position
            const int wn = std::min(n, c.ds->window);
            stbl_win_write(l.ds->win_kv, c.ds->window, p.kvs + (size_t)(n - wn) * hd, nullptr, nullptr, P0 + n - wn, wn, hd, m->st);
            if (l.ds->kv_source && ratio > 1)
                for (int pos = std::max(P0, P0 + n - ratio); pos < P0 + n; pos++) {
                    CK(cudaMemcpyAsync(l.ds->comp_state_kv + (size_t)(pos % ratio) * hd, compk + (size_t)(pos - P0) * hd, hd * 4,
                                       cudaMemcpyDeviceToDevice, m->st));
                    CK(cudaMemcpyAsync(l.ds->comp_state_sc + (size_t)(pos % ratio) * hd, compg + (size_t)(pos - P0) * hd, hd * 4,
                                       cudaMemcpyDeviceToDevice, m->st));
                }
            pf_sync(m, p);  // the router scores are on the host
            pf_mark(m, p, 5, t_last);
            // ---- stage 2: routing, the routed experts by expert, the sum and hc_post
            const Layer &L = l;
            std::vector<std::vector<std::pair<int, int>>> by(E);  // expert -> (position, rank)
            std::vector<int> routes;
            std::vector<float> wpair((size_t)n * K);
            keep_prev.swap(keep_cur);
            std::fill(keep_cur.begin(), keep_cur.end(), 0);
            // STBL_PF_PAR: every position's top k first, on several threads (the same lists)
            std::vector<int> tops;
            if (p.par > 1 && n >= 256) {
                tops.resize((size_t)n * K);
                pf_par(p.par, n, [&](int j) {
                    const std::vector<int> o = top_k(p.scores_h + (size_t)j * E, L.bias_h, E, K);
                    std::copy(o.begin(), o.end(), tops.begin() + (size_t)j * K);
                });
            }
            for (int j = 0; j < n; j++) {
                const float *sc = p.scores_h + (size_t)j * E;
                const std::vector<int> order = p.par > 1 && n >= 256 ? std::vector<int>(tops.begin() + (size_t)j * K, tops.begin() + (size_t)(j + 1) * K)
                                                         : top_k(sc, L.bias_h, E, K);
                if (j >= n - p.keep)
                    for (int e : order) keep_cur[e] = 1;
                float sum = 0.f;
                for (int i = 0; i < K; i++) sum += sc[order[i]];
                if (m->dump_moe) routes.insert(routes.end(), order.begin(), order.end());
                for (int i = 0; i < K; i++) {
                    float wt = sc[order[i]];
                    wt /= sum + 1e-20f;
                    wt *= c.route_scale;
                    wpair[(size_t)j * K + i] = wt;
                    by[order[i]].push_back({j, i});
                }
            }
            if (m->dump_moe) {
                pf_dump_bf16(m, m->dump_moe, il, n, P0, nullptr, routes.data(), K, &dbg_x);
                dbg_x.clear();
            }
            use_prev.swap(use_cur);
            for (int e = 0; e < E; e++) {  // one use per 8-position forward of the decode path (positions P0 + 8 f ..)
                use_cur[e] = 0.0;
                for (size_t t = 0, f = ~(size_t)0; t < by[e].size(); t++)
                    if ((size_t)by[e][t].first / kMaxPos != f) {
                        f = by[e][t].first / kMaxPos;
                        use_cur[e] += exp((C0 + (double)f * kMaxPos - m->ev_pos0) / m->ev_half);
                    }
                if (p.retain && !by[e].empty()) last_use.push_back({by[e].back().first, (uint64_t)il << 32 | (uint32_t)e});
            }
            // the previous layer's pool slots are free (its kernels ran before the sync above), except reads in flight
            convert.clear();
            for (auto it = pooled.begin(); it != pooled.end();) {
                const int layer = (int)(it->first >> 32);
                if (layer == il - 1 && keep_prev[(uint32_t)it->first] && it->second.second->done.load() == 1) {
                    convert.push_back(it->first);
                    ++it;
                } else if (layer < il && it->second.second->done.load() != 0) {
                    if (p.retain && it->second.second->done.load() == 1)
                        stale.push_back({it->first, it->second.first, layer == il - 1 ? use_prev[(uint32_t)it->first] : 0.0});
                    else pool_free.push_back(it->second.first);
                    it = pooled.erase(it);
                } else {
                    ++it;
                }
            }
            std::vector<int> need;  // routed experts, the most used first
            for (int e = 0; e < E; e++)
                if (!by[e].empty()) need.push_back(e);
            std::stable_sort(need.begin(), need.end(), [&](int a, int b) { return by[a].size() > by[b].size(); });
            std::vector<const uint8_t *> wslot(E, nullptr);
            std::vector<std::shared_ptr<PfReader::Job>> wjob(E);
            for (int e : need) {
                const uint64_t key = (uint64_t)il << 32 | (uint32_t)e;
                auto it = m->ec.where.find(key);
                if (it != m->ec.where.end()) {
                    m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, it->second.second);
                    wslot[e] = m->ec.mem + (uint64_t)it->second.first * m->ec.slot_bytes;
                    m->ec.hits++;
                    if (p.retain && m->ev_tail > 0) m->ev_freq[(size_t)il * E + e] += use_cur[e];  // (now not cold)
                    continue;
                }
                auto pq = pooled.find(key);  // read ahead and still queued: now a demand read
                if (pq != pooled.end() && pq->second.second->done.load() == 0) {
                    std::lock_guard<std::mutex> lk(rd.mu);
                    auto f = std::find(rd.qp.begin(), rd.qp.end(), pq->second.second);
                    if (f != rd.qp.end()) rd.qp.erase(f), rd.q.push_back(pq->second.second);
                }
                if (!queue_read(il, e, false)) throw std::runtime_error("prefill expert pool too small");
                auto &pe = pooled[key];
                wslot[e] = m->ec.mem + (uint64_t)pe.first * m->ec.slot_bytes;
                wjob[e] = pe.second;
                m->ec.misses++;
            }
            // after this layer's cached experts were touched: none is evicted
            for (uint64_t key : convert) adopt(key, keep_prev[(uint32_t)key], use_prev[(uint32_t)key]);
            if (p.retain) {  // this layer's share of the spare slots: its read experts with the highest use counts
                std::vector<int> cand;
                int kept = 0;
                for (int e : need) {
                    if (!wjob[e]) continue;  // cached already
                    if (keep_cur[e]) kept++;
                    else cand.push_back(e);
                }
                const int rest = c.layers - il;  // this layer and the later ones
                read_all += kept + (int64_t)cand.size();
                int64_t take;
                if (p.retain == 2) {  // by last use over all layers: the newest last uses that the slots hold
                    for (int e : need)
                        if (wjob[e]) lu_all.push_back(by[e].back().first);
                    std::sort(lu_all.begin(), lu_all.end(), std::greater<int>());
                    // the last-use threshold at which the layers so far, scaled to all layers, fill the slots
                    const size_t k = (size_t)((double)share0 * (il + 1) / c.layers);
                    const int T = k < lu_all.size() ? lu_all[k] : -1;  // keep last uses above T
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return by[a].back().first > by[b].back().first; });
                    take = 0;
                    while (take < (int64_t)cand.size() && by[cand[take]].back().first > T) take++;
                    take = std::min<int64_t>(take, std::max<int64_t>(0, share - kept));
                } else {  // an even share of the slots (or what the later layers will not need), by use count
                    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return use_cur[a] > use_cur[b]; });
                    const int64_t future = (int64_t)((double)read_all / (il + 1) * (rest - 1));
                    const int64_t quota = std::max<int64_t>(0, std::max(share / rest, share - future) - kept);
                    take = std::min<int64_t>(quota, (int64_t)cand.size());
                }
                for (int i = 0; i < (int)take; i++) keep_cur[cand[i]] = 2;
                share -= kept + take;
                kept_all += kept + take;
            }
            // read ahead: the next layer's experts that its router, on this layer's FFN input, puts in some position's top
            // K, by how many positions do (only while the pool has room for them besides this layer's); in a long pass every
            // uncached expert of the next two layers, while the pool has room
            if (il + 1 < c.layers && p.ahead > 0 && n >= p.ahead) {
                std::vector<int> cnt(E, 0);
                if (p.par > 1 && n >= 256) {
                    std::vector<std::atomic<int>> ac(E);
                    pf_par(p.par, n, [&](int j) {
                        for (int e : top_k(p.scores2_h + (size_t)j * E, m->L[il + 1].bias_h, E, K)) ac[e].fetch_add(1, std::memory_order_relaxed);
                    });
                    for (int e = 0; e < E; e++) cnt[e] = ac[e].load();
                } else {
                    for (int j = 0; j < n; j++)
                        for (int e : top_k(p.scores2_h + (size_t)j * E, m->L[il + 1].bias_h, E, K)) cnt[e]++;
                }
                std::vector<int> o(E);
                std::iota(o.begin(), o.end(), 0);
                std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
                if (p.all_n > 0 && n >= p.all_n) {
                    for (int e : o)
                        if (!avail() || !queue_read(il + 1, e, true)) break;
                    for (int e = 0; e < E && il + 2 < c.layers; e++)
                        if (!avail() || !queue_read(il + 2, e, true)) break;
                } else {
                    for (int e : o)
                        if (!cnt[e] || (int)avail() <= E || !queue_read(il + 1, e, true)) break;
                }
            }
            pf_mark(m, p, 6, t_last);
            // experts already in place first, then the rest in read order
            std::vector<int> ready, later;
            for (int e : need) (wjob[e] && wjob[e]->done.load() == 0 ? later : ready).push_back(e);
            const uint64_t up = L.exp_bytes[0], down = L.exp_bytes[0] + L.exp_bytes[1];
            // work items: an expert's (position, rank) pairs in slices of at most 2048, so no item outgrows the pair buffers
            auto run = [&](const std::vector<int> &es) {
                std::vector<std::tuple<int, int, int>> items;  // expert, first pair, pairs
                for (int e : es)
                    for (int a0 = 0; a0 < (int)by[e].size(); a0 += 2048) items.emplace_back(e, a0, std::min<int>(2048, (int)by[e].size() - a0));
                for (size_t a = 0; a < items.size();) {
                    std::vector<std::tuple<int, int, int>> grp;
                    int np = 0, widest = 0;
                    while (a < items.size() && grp.size() < 64 && np + std::get<2>(items[a]) <= p.pairs_cap) {
                        np += std::get<2>(items[a]);
                        widest = std::max(widest, std::get<2>(items[a]));
                        grp.push_back(items[a++]);
                    }
                    const auto tw = std::chrono::steady_clock::now();
                    for (auto &it : grp) {
                        const int e = std::get<0>(it);
                        if (wjob[e]) {
                            while (wjob[e]->done.load() == 0) std::this_thread::yield();
                            if (wjob[e]->done.load() == 2) throw std::runtime_error("expert read failed");
                        }
                    }
                    if (p.timing) p.read_wait += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
                    CK(cudaStreamSynchronize(m->st));  // the pinned pair arrays are rewritten
                    p.mats_used = 0;
                    std::vector<PfMatH> gu, dn;
                    int q = 0;
                    for (auto &[e, a0, cnt] : grp) {
                        const int q0 = q;
                        for (int t = a0; t < a0 + cnt; t++) {
                            const auto [j, i] = by[e][t];
                            p.xi_h[q] = j, p.yi_h[q] = j * K + i, p.wts_h[q] = wpair[(size_t)j * K + i];
                            q++;
                        }
                        // the checkpoint's layout: a matrix's scales follow its codes (STBL_MX_PACK=1: 17-byte blocks)
                        const uint8_t *gs = m->mx_split ? wslot[e] + (size_t)c.inter * c.dim / 2 : nullptr;
                        const uint8_t *ds = m->mx_split ? wslot[e] + down + (size_t)c.dim * c.inter / 2 : nullptr;
                        gu.push_back({wslot[e], gs, p.xq, p.xi + q0, p.g + (size_t)q0 * c.inter, nullptr, cnt});
                        dn.push_back({wslot[e] + down, ds, p.mid + (size_t)q0 * c.inter, nullptr, p.eo, p.yi + q0, cnt});
                    }
                    for (int g = 0; g < (int)grp.size(); g++) {
                        PfMatH x = gu[g];
                        x.w = (const uint8_t *)x.w + up, x.y = p.u + ((float *)gu[g].y - p.g);
                        if (x.s) x.s = (const uint8_t *)x.s + up;
                        gu.push_back(x);
                    }
                    CK(cudaMemcpyAsync(p.xi, p.xi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.yi, p.yi_h, q * sizeof(int), cudaMemcpyHostToDevice, m->st));
                    CK(cudaMemcpyAsync(p.wts, p.wts_h, q * sizeof(float), cudaMemcpyHostToDevice, m->st));
                    const void *mg = pf_mats(m, p, gu);
                    const int fmt = m->mx_split ? 2 : 1;
                    stbl_pf_tree(mg, (int)gu.size(), widest, fmt, p.tr, c.inter, c.dim, c.dim, c.inter, 1, 0, m->st);
                    stbl_pf_swiglu(p.mid, p.g, p.u, p.wts, c.swiglu_limit, c.inter, q, m->st);
                    stbl_act_quant_fp8(p.mid, q * c.inter, m->st);
                    const void *md = pf_mats(m, p, dn);
                    stbl_pf_tree(md, (int)dn.size(), widest, fmt, p.tr, c.dim, c.inter, c.inter, c.dim, 1, 1, m->st);
                }
            };
            run(ready);
            pf_mark(m, p, 7, t_last);
            run(later);
            pf_mark(m, p, 7, t_last);
            // out = the experts' sum and the shared expert's, then hc_post into the next layer's stream
            for (int j0 = 0; j0 < n; j0 += S) {
                const int sn = std::min(S, n - j0);
                stbl_pf_moe_sum(p.sub_out, p.eo + (size_t)j0 * K * c.dim, p.shared + (size_t)j0 * c.dim, sn, K, c.dim, m->st);
                stbl_bf16_to_f32_async(p.res, p.hb + (size_t)j0 * H, (size_t)sn * H, m->st);
                stbl_hc_post_n(p.h, p.sub_out, p.res, p.post2 + (size_t)j0 * c.hc, p.comb2 + (size_t)j0 * c.hc * c.hc, c.hc,
                               c.dim, sn, m->st);
                stbl_f32_to_bf16_async(p.hb + (size_t)j0 * H, p.h, (size_t)sn * H, m->st);
                if (p.dump) {
                    std::vector<float> hv = to_host(m, p.h, (int)(sn * H));
                    fwrite(hv.data(), 4, hv.size(), p.dump);
                }
            }
            std::swap(p.pre_mix, p.pre_ffn);
            pf_mark(m, p, 4, t_last);
        }
    } catch (...) {
        finish();
        throw;
    }
    finish();
    if (eng_read.valid()) eng_read.get();
    for (int e = 0; e < E; e++) {  // the last layer's kept experts
        const uint64_t key = (uint64_t)(c.layers - 1) << 32 | (uint32_t)e;
        auto it = pooled.find(key);
        if (keep_cur[e] && it != pooled.end() && it->second.second->done.load() == 1) adopt(key, keep_cur[e], use_cur[e]);
    }
    // the pool's slots go back to the cache holding what they hold (the least recently used end), the rest free
    for (auto &kv : pooled) {
        if (kv.second.second->done.load() == 1) {
            m->ec.lru.push_back(kv.first);
            m->ec.where[kv.first] = {kv.second.first, std::prev(m->ec.lru.end())};
            if (p.retain && m->ev_tail > 0 && (int)(kv.first >> 32) == c.layers - 1)  // the last layer's: its use counts
                m->ev_freq[(size_t)(kv.first >> 32) * E + (uint32_t)kv.first] += use_cur[(uint32_t)kv.first];
        } else {
            m->free_slots.push_back(kv.second.first);
        }
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) {  // the pool's leftovers: the oldest at the very end
        m->ec.lru.push_back(it->key);
        m->ec.where[it->key] = {it->slot, std::prev(m->ec.lru.end())};
        if (m->ev_tail > 0) m->ev_freq[(size_t)(it->key >> 32) * E + (uint32_t)it->key] += it->use;
    }
    if (p.retain) {  // the pass's cached experts in the LRU order of their last use (the newest at the front), as the decode path
        std::stable_sort(last_use.begin(), last_use.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
        for (auto &[pos, key] : last_use)
            if (auto w = m->ec.where.find(key); w != m->ec.where.end())
                m->ec.lru.splice(m->ec.lru.begin(), m->ec.lru, w->second.second);
    }
    for (int s : pool_free) m->free_slots.push_back(s);
    if (p.timing) {
        fprintf(stderr, "stbl: prefill reads %lu experts (%.1f GB), host waits for them %.2fs\n", (unsigned long)rd.reads,
                rd.reads * (double)(m->L[0].exp_bytes[0] + m->L[0].exp_bytes[1] + m->L[0].exp_bytes[2]) / 1e9, p.read_wait);
        p.read_wait = 0;
    }
    if (p.retain)
        fprintf(stderr, "stbl: prefill of %d positions keeps %ld of the %ld experts it read (%ld spare slots, %zu of them cold), "
                "%zu more left in the pool\n", n, (long)kept_all, (long)read_all, (long)share0, cold.size(), stale.size());
    // the logits of the last position
    const int jl = n - 1;
    stbl_bf16_to_f32_async(p.h, p.hb + (size_t)jl * H, H, m->st);
    stbl_hc_pre_n(p.t0, p.h, p.pre_mix + (size_t)jl * c.hc, c.hc, c.dim, 1, m->st);
    stbl_rms_norm(p.xn, p.t0, m->out_norm, 1, c.dim, c.eps, m->st);
    stbl_gemv_bf16_n(m->logits, m->head, p.xn, (size_t)c.dim, c.vocab, c.dim, 0, 0, 1, m->st);
    std::vector<float> lg = to_host(m, m->logits, c.vocab);
    if (logits_out) memcpy(logits_out, lg.data(), lg.size() * 4);
    // positions done: the draft windows of the last ds_n positions (ds_flush, eight at a time)
    m->undo.clear(), m->undo_used = 0, m->batch_n = 0;
    if (ds_n) {
        m->ds->ds_pos = std::max(m->ds->ds_pos, P0 + n - ds_n);
        for (int a = 0; a < ds_n; a += kMaxPos) {
            const int cnt = std::min(kMaxPos, ds_n - a);
            CK(cudaMemcpyAsync(m->ds->mh, p.mh + (size_t)a * 3 * c.dim, (size_t)cnt * 3 * c.dim * 4, cudaMemcpyDeviceToDevice, m->st));
            m->batch_pos0 = m->ds->ds_pos = P0 + n - ds_n + a;
            m->pos = m->batch_pos0 + cnt;
            ds_flush(m);
        }
        CK(cudaStreamSynchronize(m->st));
    }
    m->pos = P0 + n;
    m->batch_pos0 = m->pos;
    return (int)(std::max_element(lg.begin(), lg.end()) - lg.begin());
}

int prefill(stbl_model *m, const int *tokens, int n, float *logits) {
    PfState *p = m->lwp;
    if (m->pos + n > m->ctx) throw std::runtime_error("context full");
    for (int j = 0; j < n; j++)
        if (tokens[j] < 0 || tokens[j] >= m->c.vocab) throw std::runtime_error("token out of range");
    if (!p || n < p->min_n) {  // the decode path, eight positions per forward
        std::vector<float> lg((size_t)kMaxPos * m->c.vocab);
        int next[kMaxPos], last = -1;
        for (int a = 0; a < n; a += kMaxPos) {
            const int cnt = std::min(kMaxPos, n - a);
            forward(m, tokens + a, cnt, a + cnt == n && logits ? lg.data() : nullptr, next);
            last = next[cnt - 1];
            if (a + cnt == n && logits) memcpy(logits, lg.data() + (size_t)(cnt - 1) * m->c.vocab, (size_t)m->c.vocab * 4);
        }
        return last;
    }
    ds_flush(m);  // the last forward's positions, if any
    pf_settle(m);
    pf_borrow(m, *p, std::min(p->cap, n));
    int last = -1;
    try {
        for (int a = 0; a < n; a += p->cap) {
            const int cnt = std::min(p->cap, n - a);
            last = pf_pass(m, *p, tokens + a, cnt, a + cnt == n ? logits : nullptr);
        }
    } catch (...) {
        pf_return(m, *p);
        throw;
    }
    pf_return(m, *p);
    if (p->timing) {
        const char *nm[8] = {"engram/hc", "attn products", "compressor/indexer", "sparse attn", "wo/ffn in/shared/moe sum",
                             "sync", "routing/reads queued", "experts"};
        fprintf(stderr, "stbl: prefill %d positions:", n);
        for (int i = 0; i < 8; i++) fprintf(stderr, " %s %.2fs", nm[i], p->t[i]);
        fprintf(stderr, "\n");
        std::fill(p->t, p->t + 8, 0.0);
    }
    return last;
}
