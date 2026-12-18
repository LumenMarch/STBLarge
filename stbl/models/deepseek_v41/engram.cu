// split_engine.py: stbl/model.cu lines 3331-3469, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- Engram ----------------------------------------------------------------------------------------

// Sentinel stored in DsState::history for vision token positions (matches official inference/engram.py DEAD):
// no n-gram may include or cross a vision position; lookback truncates to eng_pad at the first kEngDead.
constexpr int64_t kEngDead = -1;

// Table rows of engram layer li for history position p.
std::vector<int64_t> engram_rows(const stbl_model *m, int li, int p) {
    const int per_layer = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    std::vector<int64_t> rows(per_layer);
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < ds_of(m)->eng_ngram; shift++) {
        int64_t tok = ds_of(m)->eng_pad;
        if (!blocked && p >= shift) {
            const int64_t v = ds_of(m)->history[p - shift];
            if (v == kEngDead) blocked = true;
            else tok = v;
        }
        const uint64_t prod = (uint64_t)tok * ds_of(m)->mult[(size_t)li * ds_of(m)->eng_ngram + shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < ds_of(m)->eng_heads; h++) {
            const int j = (shift - 1) * ds_of(m)->eng_heads + h;
            const uint64_t pr = ds_of(m)->primes[(size_t)li * per_layer + j];
            uint64_t off = 0;
            for (int q = 0; q < j; q++) off += ds_of(m)->primes[(size_t)li * per_layer + q];
            rows[j] = (int64_t)(rolling % pr + off);
        }
    }
    return rows;
}

// Table rows of engram layer li for a virtual position `base_pos + offset`, given extra mapped tokens `extra[0..extra_n)`.
std::vector<int64_t> engram_rows_virt(const stbl_model *m, int li, int base_pos, const int64_t *extra, int extra_n, int offset) {
    const int per_layer = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    std::vector<int64_t> rows(per_layer);
    const int p = base_pos + offset;
    uint64_t rolling = 0;
    bool blocked = false;
    for (int shift = 0; shift < ds_of(m)->eng_ngram; shift++) {
        int64_t tok = ds_of(m)->eng_pad;
        if (!blocked && p >= shift) {
            const int idx = p - shift;
            const int64_t v = idx < base_pos ? ds_of(m)->history[idx]
                                             : (idx - base_pos < extra_n ? extra[idx - base_pos] : (int64_t)ds_of(m)->eng_pad);
            if (v == kEngDead) blocked = true;
            else tok = v;
        }
        const uint64_t prod = (uint64_t)tok * ds_of(m)->mult[(size_t)li * ds_of(m)->eng_ngram + shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < ds_of(m)->eng_heads; h++) {
            const int j = (shift - 1) * ds_of(m)->eng_heads + h;
            const uint64_t pr = ds_of(m)->primes[(size_t)li * per_layer + j];
            uint64_t off = 0;
            for (int q = 0; q < j; q++) off += ds_of(m)->primes[(size_t)li * per_layer + q];
            rows[j] = (int64_t)(rolling % pr + off);
        }
    }
    return rows;
}

void draft_engram_invalidate_ds(stbl_model *m) {
    DsState *ds = ds_of(m);
    if (!ds) return;
    if (ds->eng_pf_pos >= 0 && ds->eng_ring.ur) {
        try {
            row_reap(ds->eng_ring, -1);
        } catch (...) {
        }
    }
    ds->eng_pf_pos = -1;
    ds->eng_pf_n = 0;
    ds->eng_pf_hlen = 0;
    ds->eng_pf_slot = 0;
}

// STBL_ENGRAM_DRAFT_PF: starts Engram io_uring reads during drafting for token at m->pos + offset (offset = 0..kMaxPos-1).
void draft_engram_prefetch_ds(stbl_model *m, int offset, int token) {
    DsState *ds = ds_of(m);
    if (!ds || !ds->eng_draft_pf || !ds->eng_ring.ur || ds->eng_layers.empty()) return;
    if (offset < 0 || offset >= kMaxPos || token < 0 || (size_t)token >= ds->token_map.size()) return;
    RowRing &rr = ds->eng_ring;
    const int nl = (int)ds->eng_layers.size();
    const size_t max_rows = rr.part_done.empty() ? (rr.cp.size() / 2) : rr.part_done.size();
    if (offset == 0) {
        row_reap(rr, -1);
        ds->eng_pf_pos = (int)ds->history.size();
        ds->eng_pf_n = 0;
        ds->eng_pf_slot = 0;
        ds->eng_pf_hlen = std::min(3, ds->eng_pf_pos);
        for (int h = 0; h < ds->eng_pf_hlen; h++)
            ds->eng_pf_hist[h] = ds->history[ds->eng_pf_pos - ds->eng_pf_hlen + h];
    } else if (ds->eng_pf_pos != (int)ds->history.size() || offset != ds->eng_pf_n) {
        return;  // sequence moved or out-of-order offset: skip prefetch safely
    }
    ds->eng_pf_toks[offset] = (int64_t)ds->token_map[token];
    ds->eng_pf_n = offset + 1;

    const bool cache_on = ds->eng_cache.enabled();
    unsigned tail = *rr.ur->sq_tail, queued = 0;
    for (int li = 0; li < nl; li++) {
        const Layer *l = &m->L[ds->eng_layers[li]];
        const std::vector<int64_t> rows = engram_rows_virt(m, li, ds->eng_pf_pos, ds->eng_pf_toks, ds->eng_pf_n, offset);
        for (size_t r = 0; r < rows.size(); r++) {
            uint8_t *dst = ds->eng_stage + (((size_t)offset * nl + li) * 64 + r) * 264;
            if (cache_on && ds->eng_cache.get(li, (uint64_t)rows[r], dst)) continue;
            if (max_rows > 0 && ds->eng_pf_slot >= max_rows) {
                if (queued) row_submit(rr, tail, queued), queued = 0;
                row_reap(rr, -1);
                tail = *rr.ur->sq_tail;
                ds->eng_pf_slot = 0;
            }
            queued += row_queue(rr, ds_of(*l)->eng_rows, (uint64_t)rows[r], dst, (uint32_t)li, ds->eng_pf_slot++, m->dio_align, tail,
                                cache_on ? li : -1);
        }
    }
    row_submit(rr, tail, queued);
}

// Reads the rows of every engram layer for the last n history positions into eng_stage
// [position][engram layer][64 rows][264 bytes], first engram layer first: checks Engram RAM hot cache first,
// reuses any matching draft-time prefetches (STBL_ENGRAM_DRAFT_PF), then submits remaining misses on io_uring
// (STBL_ENGRAM_URING, core/row_table.cu, reaped by engram()), else with 32 threads.
void read_engram(stbl_model *m, int n) {
    struct Row {
        uint8_t *dst;
        const Layer *l;
        uint64_t row;
        int li;
    };
    DsState *ds = ds_of(m);
    const int nl = (int)ds->eng_layers.size();
    const bool leaf = ds->lf_col == n - 1 && ds->lf_dep >= 1 && ds->lf_dep < n - 1;
    const int n_lin = leaf ? (n - 1) : n;
    const int base_pos = (int)ds->history.size() - n_lin;
    const bool cache_on = ds->eng_cache.enabled();

    // Reuse any exact prefix already prefetched during drafting (verified on base_pos, 3-token lookback, and exact mapped tokens).
    int matched = 0;
    if (ds->eng_ring.ur && ds->eng_pf_pos == base_pos && ds->eng_pf_n > 0) {
        bool hist_ok = (ds->eng_pf_hlen == std::min(3, base_pos));
        for (int h = 0; hist_ok && h < ds->eng_pf_hlen; h++)
            hist_ok = (ds->history[base_pos - ds->eng_pf_hlen + h] == ds->eng_pf_hist[h]);
        if (hist_ok) {
            const int lim = std::min(n_lin, ds->eng_pf_n);
            while (matched < lim && ds->history[base_pos + matched] == ds->eng_pf_toks[matched]) matched++;
        }
    }
    const int prev_pf_n = ds->eng_pf_n;
    ds->eng_pf_pos = -1;
    ds->eng_pf_n = 0;

    // If any prefetched position j >= matched had a different token (e.g. a runner-up leaf replaced a draft),
    // reap in-flight prefetch reads first so they cannot race with new reads targeting eng_stage[j].
    // Positions 0..matched-1 remain valid in eng_stage and are NOT re-read.
    if (ds->eng_ring.ur && (matched == 0 || matched < prev_pf_n)) {
        row_reap(ds->eng_ring, -1);
        ds->eng_pf_slot = 0;
    }

    std::vector<Row> todo;
    for (int li = 0; li < nl; li++) {
        const Layer *l = &m->L[ds->eng_layers[li]];
        for (int j = matched; j < n_lin; j++) {
            const std::vector<int64_t> rows = engram_rows(m, li, base_pos + j);
            for (size_t r = 0; r < rows.size(); r++) {
                uint8_t *dst = ds->eng_stage + (((size_t)j * nl + li) * 64 + r) * 264;
                if (cache_on && ds->eng_cache.get(li, (uint64_t)rows[r], dst)) continue;
                todo.push_back({dst, l, (uint64_t)rows[r], li});
            }
        }
        if (leaf) {  // leaf column L = n - 1 sits at logical position base_pos + lf_dep on path [0..lf_dep-1, lf_tok]
            const int64_t ltok = (int64_t)ds->token_map[ds->lf_tok];
            const std::vector<int64_t> rows = engram_rows_virt(m, li, base_pos + ds->lf_dep, &ltok, 1, 0);
            for (size_t r = 0; r < rows.size(); r++) {
                uint8_t *dst = ds->eng_stage + (((size_t)(n - 1) * nl + li) * 64 + r) * 264;
                if (cache_on && ds->eng_cache.get(li, (uint64_t)rows[r], dst)) continue;
                todo.push_back({dst, l, (uint64_t)rows[r], li});
            }
        }
    }
    if (ds->eng_ring.ur) {
        RowRing &rr = ds->eng_ring;
        const size_t max_rows = rr.part_done.empty() ? (rr.cp.size() / 2) : rr.part_done.size();
        if (max_rows > 0 && ds->eng_pf_slot + todo.size() > max_rows) {
            row_reap(rr, -1);
            ds->eng_pf_slot = 0;
        }
        unsigned tail = *rr.ur->sq_tail, queued = 0;
        for (size_t i = 0; i < todo.size(); i++)  // its 256 E4M3 bytes, its 8 E8M0 scales
            queued += row_queue(rr, ds_of(todo[i].l)->eng_rows, todo[i].row, todo[i].dst, (uint32_t)todo[i].li,
                                ds->eng_pf_slot++, m->dio_align, tail, cache_on ? todo[i].li : -1);
        row_submit(rr, tail, queued);
        return;
    }
    if (todo.empty()) return;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t r; ok && (r = next++) < todo.size();) {  // a row: its 256 E4M3 bytes, then its 8 E8M0 scales
            const Row &w = todo[r];
            if (!row_read(ds_of(w.l)->eng_rows, w.row, w.dst)) ok = false;
            else if (cache_on) ds->eng_cache.put(w.li, w.row, w.dst);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < 32; t++) pool.emplace_back(work);  // two small reads per row (32 threads: 5.7 -> 2.2 ms/token waited)
    for (auto &t : pool) t.join();
    if (!ok) throw std::runtime_error("engram row read failed");
}

void engram(stbl_model *m, int il, int n) {
    const Cfg &c = m->c;
    Layer &l = m->L[il];
    const int li = ds_of(l)->engram, nl = (int)ds_of(m)->eng_layers.size();
    mark(m, T_ENGRAM);
    const int per_layer = (ds_of(m)->eng_ngram - 1) * ds_of(m)->eng_heads;
    if (ds_of(m)->eng_read.valid()) ds_of(m)->eng_read.get();  // rethrows a failed read
    else if (ds_of(m)->eng_ring.ur) row_reap(ds_of(m)->eng_ring, li);
    for (int j = 0; j < n; j++) {
        uint8_t *raw = ds_of(m)->eng_raw + (size_t)j * 64 * 264;
        CK(cudaMemcpyAsync(raw, ds_of(m)->eng_stage + ((size_t)j * nl + li) * 64 * 264, (size_t)per_layer * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(ds_of(m)->eng_vals + (size_t)j * per_layer * 256, raw, per_layer, m->st);
    }
    gemv_n(m, ds_of(l)->eng_kv, ds_of(m)->eng_kv, ds_of(m)->eng_vals, n, true);
    for (int j = 0; j < n; j++)
        stbl_engram_gate(m->h + (size_t)j * c.hc * c.dim, ds_of(m)->eng_kv + (size_t)j * (c.hc + 1) * c.dim, ds_of(l)->eng_q, ds_of(l)->eng_k,
                         c.dim, c.hc, c.eps, m->st);
    // eng_stage is rewritten only by the next forward's read_engram, after this forward's final sync
    mark(m, T_HC);
}

int engram_hot_keys_ds(const stbl_model *m, uint64_t *keys, int cap) {
    const DsState *ds = ds_of(m);
    if (!ds || !ds->eng_cache.enabled()) return 0;
    return ds->eng_cache.export_hot_keys(keys, cap);
}

// Sorted-LBA parallel coalesced prewarm into EngramCache: groups & sorts by ascending row_id (LBA),
// coalesces gaps <= 4 KiB (16 rows, up to 256 KiB spans), and drives 16 parallel pread workers so
// NVMe queue depth stays saturated (~1-2s for 68K rows instead of QD=1 serial stalls).
int engram_prewarm_ds(stbl_model *m, const uint64_t *keys, int n) {
    DsState *ds = ds_of(m);
    if (!ds || !ds->eng_cache.enabled() || !keys || n <= 0 || ds->eng_layers.empty()) return 0;
    const int nl = (int)ds->eng_layers.size();
    const int per_layer = (ds->eng_ngram - 1) * ds->eng_heads;
    std::vector<uint64_t> max_rows(nl, 0);
    for (int li = 0; li < nl; li++) {
        uint64_t sum = 0;
        for (int j = 0; j < per_layer; j++) sum += ds->primes[(size_t)li * per_layer + j];
        max_rows[li] = sum;
    }
    std::vector<std::vector<uint64_t>> by_layer(nl);
    for (int i = 0; i < n; i++) {
        const uint64_t k = keys[i];
        const int li = (int)(k >> 48);
        const uint64_t rid = k & 0x0000ffffffffffffULL;
        if (li >= 0 && li < nl && rid < max_rows[li]) by_layer[li].push_back(rid);
    }
    struct Span {
        int li;
        size_t i0, i1;
    };
    constexpr size_t kMaxSpanBytes = 256ULL * 1024ULL;
    constexpr uint64_t kMaxGapRows = 16;  // 16 * 256 B = 4 KiB (same/adjacent NVMe block)
    std::vector<Span> spans;
    for (int li = 0; li < nl; li++) {
        auto &rids = by_layer[li];
        if (rids.empty()) continue;
        std::sort(rids.begin(), rids.end());
        rids.erase(std::unique(rids.begin(), rids.end()), rids.end());
        const RowTable &t = ds_of(m->L[ds->eng_layers[li]])->eng_rows;
        if (t.fd[0] < 0 || t.fd[1] < 0 || t.bytes[0] != 256 || t.bytes[1] != 8) continue;
        size_t i = 0;
        while (i < rids.size()) {
            const uint64_t r0 = rids[i];
            size_t j = i + 1;
            while (j < rids.size()) {
                const uint64_t r = rids[j];
                if (r - rids[j - 1] > kMaxGapRows) break;
                if ((r - r0 + 1) * 256ULL > kMaxSpanBytes) break;
                j++;
            }
            spans.push_back({li, i, j});
            i = j;
        }
    }
    if (spans.empty()) return 0;
    std::atomic<size_t> next{0};
    std::atomic<int> loaded{0};
    const int nthreads = std::min<int>(16, (int)spans.size());
    auto work = [&] {
        std::vector<uint8_t> wbuf(kMaxSpanBytes), sbuf((kMaxSpanBytes / 256) * 8 + 64);
        uint8_t raw[264];
        int local_loaded = 0;
        for (size_t si; (si = next.fetch_add(1, std::memory_order_relaxed)) < spans.size();) {
            const Span &sp = spans[si];
            const auto &rids = by_layer[sp.li];
            const RowTable &t = ds_of(m->L[ds->eng_layers[sp.li]])->eng_rows;
            const uint64_t r0 = rids[sp.i0];
            const uint64_t span_rows = rids[sp.i1 - 1] - r0 + 1;
            const size_t wlen = (size_t)(span_rows * 256ULL);
            const size_t slen = (size_t)(span_rows * 8ULL);
            const ssize_t wr = pread(t.fd[0], wbuf.data(), wlen, (off_t)(t.off[0] + r0 * 256ULL));
            const ssize_t sr = pread(t.fd[1], sbuf.data(), slen, (off_t)(t.off[1] + r0 * 8ULL));
            if (wr == (ssize_t)wlen && sr == (ssize_t)slen) {
                for (size_t q = sp.i0; q < sp.i1; q++) {
                    const size_t rel = (size_t)(rids[q] - r0);
                    memcpy(raw, wbuf.data() + rel * 256, 256);
                    memcpy(raw + 256, sbuf.data() + rel * 8, 8);
                    if (ds->eng_cache.put_prewarm(sp.li, rids[q], raw)) local_loaded++;
                }
            }
        }
        loaded.fetch_add(local_loaded, std::memory_order_relaxed);
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (int t = 0; t < nthreads; t++) pool.emplace_back([&, t] { cpu_pin_io_worker(t); work(); });
    for (auto &t : pool) t.join();
    return loaded.load(std::memory_order_relaxed);
}
