// split_engine.py: stbl/model.cu lines 3331-3469, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

// ---- Engram ----------------------------------------------------------------------------------------

// Table rows of engram layer li for history position p.
std::vector<int64_t> engram_rows(const stbl_model *m, int li, int p) {
    const int per_layer = (m->ds->eng_ngram - 1) * m->ds->eng_heads;
    std::vector<int64_t> rows(per_layer);
    uint64_t rolling = 0;
    for (int shift = 0; shift < m->ds->eng_ngram; shift++) {
        const int64_t tok = p < shift ? m->ds->eng_pad : m->ds->history[p - shift];
        const uint64_t prod = (uint64_t)tok * m->ds->mult[(size_t)li * m->ds->eng_ngram + shift];
        rolling = shift == 0 ? prod : rolling ^ prod;
        if (shift == 0) continue;
        for (int h = 0; h < m->ds->eng_heads; h++) {
            const int j = (shift - 1) * m->ds->eng_heads + h;
            const uint64_t pr = m->ds->primes[(size_t)li * per_layer + j];
            uint64_t off = 0;
            for (int q = 0; q < j; q++) off += m->ds->primes[(size_t)li * per_layer + q];
            rows[j] = (int64_t)(rolling % pr + off);
        }
    }
    return rows;
}

// STBL_ENGRAM_URING: reaps the Engram ring's completions until engram layer li's reads (li < 0: all) are in.
void eng_reap(stbl_model *m, int li) {
    Uring &u = *m->ds->eur;
    for (;;) {
        unsigned head = *u.cq_head;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];  // user_data: length << 32 | engram layer
            if (c.user_data >> 63) {  // STBL_ENG_DIRECT & 2: 1 << 63 | eng_cp index << 32 | engram layer
                const DsState::EngCopy &x = m->ds->eng_cp[(c.user_data >> 32) & 0x7fffffff];
                if (c.res >= (int)x.need) memcpy(x.dst, x.src, x.len);
                else if (pread(x.fd, x.dst, x.len, (off_t)x.off) != (ssize_t)x.len) m->ds->eng_bad = true;  // again, buffered
            } else if (c.res != (int)(c.user_data >> 32)) m->ds->eng_bad = true;
            m->ds->eng_left[(uint32_t)c.user_data]--, m->ds->eng_inflight--, head++;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (li < 0 ? !m->ds->eng_inflight : !m->ds->eng_left[li]) break;
        if (syscall(__NR_io_uring_enter, u.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
    }
    if (m->ds->eng_bad) throw std::runtime_error("engram row read failed");
}

// Reads the rows of every engram layer for the last n history positions into eng_stage
// [position][engram layer][64 rows][264 bytes], first engram layer first: in one io_uring batch submitted here
// (STBL_ENGRAM_URING, reaped by engram()), else with 32 threads; the rows depend only on the tokens, so
// the reads run while the GPU works through the layers before them.
void read_engram(stbl_model *m, int n) {
    struct Row {
        uint8_t *dst;
        const Layer *l;
        uint64_t row;
        int li;
    };
    std::vector<Row> todo;
    const int nl = (int)m->ds->eng_layers.size();
    for (int li = 0; li < nl; li++) {
        const Layer *l = &m->L[m->ds->eng_layers[li]];
        for (int j = 0; j < n; j++) {
            const std::vector<int64_t> rows = engram_rows(m, li, (int)m->ds->history.size() - n + j);
            for (size_t r = 0; r < rows.size(); r++)
                todo.push_back({m->ds->eng_stage + (((size_t)j * nl + li) * 64 + r) * 264, l, (uint64_t)rows[r], li});
        }
    }
    if (m->ds->eur) {
        Uring &u = *m->ds->eur;
        eng_reap(m, -1);  // the last forward's reads (its engram layers have reaped them unless it failed)
        unsigned tail = *u.sq_tail;
        const uint64_t A = m->dio_align;
        for (size_t i = 0; i < todo.size(); i++)
            for (int r = 0; r < 2; r++) {  // its 256 E4M3 bytes, its 8 E8M0 scales
                const Row &w = todo[i];
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = IORING_OP_READ;
                e->fd = w.l->ds->eng_fd[r];
                e->off = r ? w.l->ds->eng_scale_off + w.row * 8 : w.l->ds->eng_rows_off + w.row * 256;
                e->addr = (uint64_t)(w.dst + r * 256);
                e->len = r ? 8 : 256;
                e->user_data = (uint64_t)e->len << 32 | (uint32_t)w.li;
                if (m->ds->eng_dio && w.l->ds->eng_dfd[r] >= 0) {  // STBL_ENG_DIRECT & 2: the dio_align-aligned blocks around them
                    const size_t k = 2 * i + r;
                    const uint64_t a0 = e->off / A * A, a1 = (e->off + e->len + A - 1) / A * A;
                    uint8_t *src = m->ds->eng_dio + k * 2 * A;
                    m->ds->eng_cp[k] = {(uint8_t *)e->addr, src + (e->off - a0), e->len, (uint32_t)(e->off + e->len - a0), e->fd, e->off};
                    e->fd = w.l->ds->eng_dfd[r], e->off = a0, e->addr = (uint64_t)src, e->len = (uint32_t)(a1 - a0);
                    e->user_data = 1ull << 63 | (uint64_t)k << 32 | (uint32_t)w.li;
                }
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, m->ds->eng_left[w.li]++, m->ds->eng_inflight++;
            }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        for (unsigned left = (unsigned)todo.size() * 2; left;) {
            const int k = (int)syscall(__NR_io_uring_enter, u.fd, left, 0, 0, nullptr, 0);
            if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) throw std::runtime_error("io_uring_enter failed");
            if (k > 0) left -= (unsigned)k;
        }
        return;
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (size_t r; ok && (r = next++) < todo.size();) {  // a row: its 256 E4M3 bytes, then its 8 E8M0 scales
            const Row &w = todo[r];
            if (pread(w.l->ds->eng_fd[0], w.dst, 256, (off_t)(w.l->ds->eng_rows_off + w.row * 256)) != 256 ||
                pread(w.l->ds->eng_fd[1], w.dst + 256, 8, (off_t)(w.l->ds->eng_scale_off + w.row * 8)) != 8)
                ok = false;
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
    const int li = l.ds->engram, nl = (int)m->ds->eng_layers.size();
    mark(m, T_ENGRAM);
    const int per_layer = (m->ds->eng_ngram - 1) * m->ds->eng_heads;
    if (m->ds->eng_read.valid()) m->ds->eng_read.get();  // rethrows a failed read
    else if (m->ds->eur) eng_reap(m, li);
    for (int j = 0; j < n; j++) {
        uint8_t *raw = m->ds->eng_raw + (size_t)j * 64 * 264;
        CK(cudaMemcpyAsync(raw, m->ds->eng_stage + ((size_t)j * nl + li) * 64 * 264, (size_t)per_layer * 264,
                           cudaMemcpyHostToDevice, m->st));
        stbl_engram_rows(m->ds->eng_vals + (size_t)j * per_layer * 256, raw, per_layer, m->st);
    }
    gemv_n(m, l.ds->eng_kv, m->ds->eng_kv, m->ds->eng_vals, n, true);
    for (int j = 0; j < n; j++)
        stbl_engram_gate(m->h + (size_t)j * c.hc * c.dim, m->ds->eng_kv + (size_t)j * (c.hc + 1) * c.dim, l.ds->eng_q, l.ds->eng_k,
                         c.dim, c.hc, c.eps, m->st);
    // eng_stage is rewritten only by the next forward's read_engram, after this forward's final sync
    mark(m, T_HC);
}
