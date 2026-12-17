// split_engine.py: stbl/model.cu lines 3319-3330, moved verbatim (S1 of the generic-engine migration).
// The row tables' reads (core/row_table.h; S5). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace.

// Row `row` of table t into dst (its bytes, then its companion's) through the buffered descriptors.
bool row_read(const RowTable &t, uint64_t row, uint8_t *dst) {
    for (int r = 0; r < 2 && t.bytes[r]; r++) {
        if (pread(t.fd[r], dst + (r ? t.bytes[0] : 0), t.bytes[r], (off_t)t.at(r, row)) != (ssize_t)t.bytes[r]) return false;
        g_io.read(kIoRows, t.bytes[r]);
    }
    return true;
}

// Part r of row `row` (0 its bytes, 1 its companion's) into dst: with a bounce buffer (8 KiB, page aligned) and an O_DIRECT
// descriptor as the A-aligned blocks around it (no page cache); without, or when that read fails, through the buffered one.
bool row_part_read(const RowTable &t, int r, uint64_t row, uint8_t *dst, uint8_t *bounce, uint64_t A) {
    const uint64_t off = t.at(r, row), len = t.bytes[r];
    if (bounce && t.dfd[r] >= 0) {
        const uint64_t a0 = off / A * A, a1 = (off + len + A - 1) / A * A;
        if (a1 - a0 <= 8192) {
            const ssize_t n = pread(t.dfd[r], bounce, a1 - a0, (off_t)a0);
            if (n > 0) g_io.read(kIoRows, (uint64_t)n);
            if (n >= (ssize_t)(off + len - a0)) {
                memcpy(dst, bounce + (off - a0), len);
                return true;
            }
        }
    }
    if (pread(t.fd[r], dst, len, (off_t)off) != (ssize_t)len) return false;
    g_io.read(kIoRows, len);
    return true;
}

constexpr uint64_t kRowPadFlag = 1ull << 62;  // dummy mod-8 padding CQE (ignored on reap)

// Registers rr.dio (and optional rr.pad_buf) with io_uring for IORING_OP_READ_FIXED (best-effort; falls back cleanly).
void row_ring_register(RowRing &rr, size_t dio_bytes) {
    if (!rr.ur || !rr.dio || dio_bytes == 0) return;
    iovec iov[2] = {};
    unsigned niov = 1;
    iov[0] = {rr.dio, dio_bytes};
    if (rr.pad_mod8) {
        if (!rr.pad_buf) rr.pad_buf = (uint8_t *)aligned_alloc(4096, 4096);
        if (rr.pad_buf) iov[niov++] = {rr.pad_buf, 4096};
    }
    rr.fixed_buf = syscall(__NR_io_uring_register, rr.ur->fd, IORING_REGISTER_BUFFERS, iov, niov) == 0;
}

// Queues the reads of row `row` of t into dst (its bytes, then its companion's) on ring rr, counted as group g's: a read
// each, or with rr.dio and an O_DIRECT descriptor the A-aligned blocks around it into read slot k = 2 i + r of rr.dio
// (i: the row's index in the batch), copied out when reaped. tail: the submission ring's tail, advanced; returns the reads.
unsigned row_queue(RowRing &rr, const RowTable &t, uint64_t row, uint8_t *dst, uint32_t g, size_t i, uint64_t A, unsigned &tail,
                   int32_t cache_li = -1) {
    Uring &u = *rr.ur;
    unsigned q = 0;
    const uint8_t nparts = t.bytes[1] ? 2 : 1;
    if (cache_li >= 0 && i < rr.part_done.size()) rr.part_done[i] = 0;
    for (int r = 0; r < 2 && t.bytes[r]; r++) {
        io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
        memset(e, 0, sizeof *e);
        e->opcode = IORING_OP_READ;
        e->fd = t.fd[r];
        e->off = t.at(r, row);
        e->addr = (uint64_t)(dst + (r ? t.bytes[0] : 0));
        e->len = t.bytes[r];
        const size_t k = 2 * i + r;
        if (rr.dio && t.dfd[r] >= 0) {
            const uint64_t a0 = e->off / A * A, a1 = (e->off + e->len + A - 1) / A * A;
            uint8_t *src = rr.dio + k * 2 * A;
            rr.cp[k] = {(uint8_t *)e->addr, src + (e->off - a0), e->len, (uint32_t)(e->off + e->len - a0), e->fd, e->off,
                        dst, row, cache_li, (uint32_t)i, nparts};
            e->opcode = rr.fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
            if (rr.fixed_buf) e->buf_index = 0;
            e->fd = t.dfd[r], e->off = a0, e->addr = (uint64_t)src, e->len = (uint32_t)(a1 - a0);
            e->user_data = 1ull << 63 | (uint64_t)k << 32 | g;
        } else if (cache_li >= 0 && k < rr.cp.size()) {
            rr.cp[k] = {(uint8_t *)e->addr, nullptr, e->len, e->len, e->fd, e->off, dst, row, cache_li, (uint32_t)i, nparts};
            e->user_data = 1ull << 63 | (uint64_t)k << 32 | g;
        } else {
            e->user_data = (uint64_t)e->len << 32 | g;
        }
        u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
        tail++, rr.left[g]++, rr.inflight++, q++;
    }
    return q;
}

// Publishes the queued reads up to tail and submits `count` of them.
void row_submit(RowRing &rr, unsigned tail, unsigned count) {
    if (count == 0) return;
    Uring &u = *rr.ur;
    if (rr.pad_mod8 && rr.pad_fd >= 0 && rr.pad_buf && (count & 7u) != 0) {
        const unsigned pad = 8u - (count & 7u);
        for (unsigned p = 0; p < pad; p++) {
            io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
            memset(e, 0, sizeof *e);
            e->opcode = rr.fixed_buf ? IORING_OP_READ_FIXED : IORING_OP_READ;
            if (rr.fixed_buf) e->buf_index = 1;
            e->fd = rr.pad_fd;
            e->off = 0;
            e->addr = (uint64_t)rr.pad_buf;
            e->len = 4096;
            e->user_data = kRowPadFlag;
            u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
            tail++, rr.inflight++, count++;
        }
    }
    if (rr.keepalive) rr.keepalive->touch();
    __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
    for (unsigned left = count; left;) {
        const int k = (int)syscall(__NR_io_uring_enter, u.fd, left, 0, 0, nullptr, 0);
        if (k < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) throw std::runtime_error("io_uring_enter failed");
        if (k > 0) left -= (unsigned)k;
    }
}

// Reaps the ring's completions until group g's reads (g < 0: all) are in.
void row_reap(RowRing &rr, int g) {
    Uring &u = *rr.ur;
    if (g < 0 ? !rr.inflight : !rr.left[g]) {
        if (rr.bad) throw std::runtime_error("engram row read failed");
        return;
    }
    for (;;) {
        unsigned head = *u.cq_head;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];
            if (c.user_data & kRowPadFlag) {
                rr.inflight--, head++;
                continue;
            }
            if (c.res > 0) g_io.read(kIoRows, (uint64_t)c.res);
            if (c.user_data >> 63) {  // slot-backed read (O_DIRECT or cached plain read): 1 << 63 | slot << 32 | group
                const RowCopy &x = rr.cp[(c.user_data >> 32) & 0x3fffffff];
                bool part_ok = true;
                if (x.src) {
                    if (c.res >= (int)x.need) memcpy(x.dst, x.src, x.len);
                    else if (pread(x.fd, x.dst, x.len, (off_t)x.off) != (ssize_t)x.len) rr.bad = true, part_ok = false;
                    else g_io.read(kIoRows, x.len);
                } else if (c.res != (int)x.len) {
                    rr.bad = true, part_ok = false;
                }
                if (part_ok && rr.cache && x.cache_li >= 0 && x.row_dst && x.row_slot < rr.part_done.size()) {
                    if (++rr.part_done[x.row_slot] == x.nparts) rr.cache->put(x.cache_li, x.row_id, x.row_dst);
                }
            } else if (c.res != (int)(c.user_data >> 32)) rr.bad = true;
            rr.left[(uint32_t)c.user_data]--, rr.inflight--, head++;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        if (g < 0 ? !rr.inflight : !rr.left[g]) break;
        if (syscall(__NR_io_uring_enter, u.fd, 0, 1, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
    }
    if (rr.bad) throw std::runtime_error("engram row read failed");
}

// Lightweight RAII io_uring for a short-lived worker thread in row_batch_read (not registered in close_ledger).
struct BatchUring {
    int fd = -1;
    uint8_t *sq = nullptr, *cq = nullptr;
    size_t sq_len = 0, cq_len = 0, sqes_len = 0;
    io_uring_sqe *sqes = nullptr;
    unsigned *sq_tail = nullptr, *sq_mask = nullptr, *sq_arr = nullptr;
    unsigned *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe *cqes = nullptr;

    bool init(unsigned entries) {
        io_uring_params p{};
        fd = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (fd < 0) return false;
        sq_len = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_len = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        sqes_len = p.sq_entries * sizeof(io_uring_sqe);
        sq = (uint8_t *)mmap(nullptr, sq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
        cq = (uint8_t *)mmap(nullptr, cq_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
        sqes = (io_uring_sqe *)mmap(nullptr, sqes_len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
        if (sq == MAP_FAILED || cq == MAP_FAILED || sqes == MAP_FAILED) {
            cleanup();
            return false;
        }
        sq_tail = (unsigned *)(sq + p.sq_off.tail);
        sq_mask = (unsigned *)(sq + p.sq_off.ring_mask);
        sq_arr = (unsigned *)(sq + p.sq_off.array);
        cq_head = (unsigned *)(cq + p.cq_off.head);
        cq_tail = (unsigned *)(cq + p.cq_off.tail);
        cq_mask = (unsigned *)(cq + p.cq_off.ring_mask);
        cqes = (io_uring_cqe *)(cq + p.cq_off.cqes);
        return true;
    }

    void cleanup() {
        if (sqes && sqes != MAP_FAILED) munmap(sqes, sqes_len);
        if (cq && cq != MAP_FAILED) munmap(cq, cq_len);
        if (sq && sq != MAP_FAILED) munmap(sq, sq_len);
        if (fd >= 0) close(fd);
        sqes = nullptr; cq = nullptr; sq = nullptr; fd = -1;
    }

    ~BatchUring() { cleanup(); }
};

// Starts reading batch b (core/row_table.h) in the background, groups first to last (finishing each group before the next
// so layer 1's Engram rows land first), deduplicating identical row IDs within each group and sorting unique reads by file
// offset across multi-ring io_uring workers (falling back to deduplicated pread if io_uring is disabled/unavailable).
std::future<void> row_batch_read(const RowBatch &b, std::atomic<uint8_t> *done) {
    return std::async(std::launch::async, [b, done] {
        const char *eu = getenv("STBL_ENGRAM_URING");
        const bool use_uring = (!eu || !eu[0] || atoi(eu) != 0);
        const int G = (int)b.tab.size(), N = b.n, R = b.rows;
        const size_t total = (size_t)N * (size_t)R;

        // Probe io_uring availability once per batch (seccomp or disabled kernel falls back cleanly).
        bool uring_ok = false;
        if (use_uring && total > 0) {
            BatchUring probe;
            uring_ok = probe.init(64);
        }

        std::vector<int64_t> all_rows(total);
        std::vector<int32_t> occ_of(total);
        size_t ht_cap = 16;
        while (ht_cap < total * 2) ht_cap <<= 1;
        std::vector<int64_t> ht_key(ht_cap);
        std::vector<int32_t> ht_val(ht_cap);
        std::vector<int64_t> uniq_ids;
        uniq_ids.reserve(total);
        std::vector<uint32_t> order;
        order.reserve(total);
        std::vector<uint8_t> uniq_buf;

        for (int g = 0; g < G; g++) {
            const RowTable &tb = *b.tab[g];
            const size_t stride = (size_t)tb.bytes[0] + tb.bytes[1];
            const int nparts = tb.bytes[1] ? 2 : 1;

            // 1. Compute row IDs for every position in group g across 8 threads.
            {
                const int nthr = std::min(8, std::max(1, (N + 255) / 256));
                std::vector<std::thread> th;
                th.reserve(nthr);
                for (int t = 0; t < nthr; t++) {
                    const int j0 = (int)((size_t)t * N / nthr), j1 = (int)((size_t)(t + 1) * N / nthr);
                    th.emplace_back([&, j0, j1] {
                        for (int j = j0; j < j1; j++) {
                            int64_t *dst = all_rows.data() + (size_t)j * R;
                            if (b.skip && b.skip[j]) {
                                for (int r = 0; r < R; r++) dst[r] = -1;
                            } else {
                                const std::vector<int64_t> rows = b.rows_of(b.ctx, g, b.first + j);
                                for (int r = 0; r < R; r++) dst[r] = rows[r];
                            }
                        }
                    });
                }
                for (auto &t : th) t.join();
            }

            // 2. Deduplicate row IDs in a flat open-addressing table and sort unique rows by ID (ascending file offset).
            std::fill(ht_key.begin(), ht_key.end(), (int64_t)-1);
            uniq_ids.clear();
            const size_t mask = ht_cap - 1;
            for (size_t i = 0; i < total; i++) {
                const int64_t rid = all_rows[i];
                if (rid < 0) {
                    occ_of[i] = -1;
                    continue;
                }
                size_t h = ((uint64_t)rid * 0x9e3779b97f4a7c15ULL) >> 12;
                for (;; h++) {
                    size_t idx = h & mask;
                    if (ht_key[idx] == rid) {
                        occ_of[i] = ht_val[idx];
                        break;
                    }
                    if (ht_key[idx] < 0) {
                        const int32_t uid = (int32_t)uniq_ids.size();
                        ht_key[idx] = rid;
                        ht_val[idx] = uid;
                        uniq_ids.push_back(rid);
                        occ_of[i] = uid;
                        break;
                    }
                }
            }

            const size_t U = uniq_ids.size();
            uniq_buf.resize(U * stride);
            order.clear();
            if (b.cache && b.cache->enabled() && stride == b.cache->row_bytes) {
                for (size_t u = 0; u < U; u++) {
                    if (!b.cache->get(g, (uint64_t)uniq_ids[u], uniq_buf.data() + u * stride))
                        order.push_back((uint32_t)u);
                }
            } else {
                order.resize(U);
                for (size_t u = 0; u < U; u++) order[u] = (uint32_t)u;
            }
            const size_t M = order.size();
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) { return uniq_ids[a] < uniq_ids[c]; });

            // 3. Read all M cache-miss unique rows into uniq_buf (multi-ring io_uring with fixed buffers, or pread fallback).
            std::atomic<bool> ok{true};
            if (M > 0 && b.keepalive) b.keepalive->touch();
            if (M > 0 && uring_ok) {
                const int nthr = std::min(8, std::max(1, (int)((M + 255) / 256)));
                constexpr int kDepth = 128;
                const uint64_t A = b.align ? b.align : 512;
                const size_t slot_bytes = std::max<size_t>(4096, (size_t)(2 * A));
                std::vector<std::thread> pool;
                pool.reserve(nthr);
                for (int t = 0; t < nthr; t++) {
                    const size_t beg = (size_t)t * M / nthr, end = (size_t)(t + 1) * M / nthr;
                    pool.emplace_back([&, beg, end] {
                        BatchUring ur;
                        if (!ur.init(kDepth * 2)) {
                            uint8_t *bounce = b.direct ? (uint8_t *)aligned_alloc(4096, 8192) : nullptr;
                            for (size_t k = beg; k < end && ok.load(std::memory_order_relaxed); k++) {
                                const uint32_t u = order[k];
                                uint8_t *dst = uniq_buf.data() + (size_t)u * stride;
                                if (!row_part_read(tb, 0, (uint64_t)uniq_ids[u], dst, bounce, A) ||
                                    (tb.bytes[1] && !row_part_read(tb, 1, (uint64_t)uniq_ids[u], dst + tb.bytes[0], bounce, A)))
                                    ok.store(false, std::memory_order_relaxed);
                            }
                            free(bounce);
                            return;
                        }
                        struct SlotMeta {
                            uint8_t *dst;
                            uint32_t off_in_buf;
                            uint32_t len;
                            uint32_t need;
                            int bfd;
                            uint64_t boff;
                            bool is_dir;
                        };
                        const size_t dio_sz = (size_t)kDepth * slot_bytes;
                        uint8_t *dio_buf = b.direct ? (uint8_t *)aligned_alloc(4096, dio_sz) : nullptr;
                        bool fixed = false;
                        if (dio_buf) {
                            iovec iov{dio_buf, dio_sz};
                            fixed = syscall(__NR_io_uring_register, ur.fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0;
                        }
                        SlotMeta meta[kDepth];
                        int free_slots[kDepth];
                        int nfree = kDepth;
                        for (int s = 0; s < kDepth; s++) free_slots[s] = s;
                        const size_t total_ops = (end - beg) * (size_t)nparts;
                        size_t op = 0;
                        int inflight = 0;
                        unsigned tail = *ur.sq_tail;
                        while ((op < total_ops && ok.load(std::memory_order_relaxed)) || inflight > 0) {
                            unsigned submitted = 0;
                            while (op < total_ops && nfree > 0 && ok.load(std::memory_order_relaxed)) {
                                const size_t k = beg + op / (size_t)nparts;
                                const int part = (int)(op % (size_t)nparts);
                                op++;
                                const uint32_t u = order[k];
                                const uint64_t row = (uint64_t)uniq_ids[u];
                                const uint64_t off = tb.at(part, row);
                                const uint32_t len = tb.bytes[part];
                                uint8_t *dst = uniq_buf.data() + (size_t)u * stride + (part ? tb.bytes[0] : 0);
                                const int slot = free_slots[--nfree];
                                io_uring_sqe *e = &ur.sqes[tail & *ur.sq_mask];
                                memset(e, 0, sizeof *e);
                                e->opcode = IORING_OP_READ;
                                bool use_dir = false;
                                if (dio_buf && tb.dfd[part] >= 0) {
                                    const uint64_t a0 = off / A * A;
                                    const uint64_t a1 = (off + len + A - 1) / A * A;
                                    if (a1 - a0 <= slot_bytes) {
                                        use_dir = true;
                                        e->opcode = fixed ? IORING_OP_READ_FIXED : IORING_OP_READ;
                                        if (fixed) e->buf_index = 0;
                                        e->fd = tb.dfd[part];
                                        e->off = a0;
                                        e->addr = (uint64_t)(dio_buf + (size_t)slot * slot_bytes);
                                        e->len = (uint32_t)(a1 - a0);
                                        meta[slot] = {dst, (uint32_t)(off - a0), len, (uint32_t)(off + len - a0), tb.fd[part], off, true};
                                    }
                                }
                                if (!use_dir) {
                                    e->fd = tb.fd[part];
                                    e->off = off;
                                    e->addr = (uint64_t)dst;
                                    e->len = len;
                                    meta[slot] = {dst, 0, len, len, tb.fd[part], off, false};
                                }
                                e->user_data = (uint64_t)slot;
                                ur.sq_arr[tail & *ur.sq_mask] = tail & *ur.sq_mask;
                                tail++;
                                submitted++;
                                inflight++;
                            }
                            if (submitted) __atomic_store_n(ur.sq_tail, tail, __ATOMIC_RELEASE);
                            unsigned min_comp = (op >= total_ops || !ok.load(std::memory_order_relaxed))
                                                    ? (unsigned)inflight
                                                    : (unsigned)std::min(inflight, 16);
                            for (unsigned left = submitted;;) {
                                const int r = (int)syscall(__NR_io_uring_enter, ur.fd, left, min_comp,
                                                           min_comp ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
                                if (r < 0) {
                                    if (errno == EINTR || errno == EAGAIN || errno == EBUSY) continue;
                                    ok.store(false, std::memory_order_relaxed);
                                    break;
                                }
                                if ((unsigned)r >= left) break;
                                left -= (unsigned)r;
                            }
                            unsigned head = *ur.cq_head;
                            while (head != __atomic_load_n(ur.cq_tail, __ATOMIC_ACQUIRE)) {
                                const io_uring_cqe &c = ur.cqes[head & *ur.cq_mask];
                                const int slot = (int)c.user_data;
                                const SlotMeta &m = meta[slot];
                                if (c.res > 0) g_io.read(kIoRows, (uint64_t)c.res);
                                if (m.is_dir) {
                                    if (c.res >= (int)m.need) {
                                        memcpy(m.dst, dio_buf + (size_t)slot * slot_bytes + m.off_in_buf, m.len);
                                    } else if (pread(m.bfd, m.dst, m.len, (off_t)m.boff) == (ssize_t)m.len) {
                                        g_io.read(kIoRows, m.len);
                                    } else {
                                        ok.store(false, std::memory_order_relaxed);
                                    }
                                } else if (c.res != (int)m.len) {
                                    ok.store(false, std::memory_order_relaxed);
                                }
                                free_slots[nfree++] = slot;
                                inflight--;
                                head++;
                            }
                            __atomic_store_n(ur.cq_head, head, __ATOMIC_RELEASE);
                        }
                        free(dio_buf);
                    });
                }
                for (auto &th : pool) th.join();
            } else if (M > 0) {
                std::atomic<size_t> next{0};
                const int nthr = std::min(std::max(1, b.threads), (int)((M + 15) / 16));
                std::vector<std::thread> pool;
                pool.reserve(nthr);
                for (int t = 0; t < nthr; t++) {
                    pool.emplace_back([&] {
                        uint8_t *bounce = b.direct ? (uint8_t *)aligned_alloc(4096, 8192) : nullptr;
                        for (size_t k; ok.load(std::memory_order_relaxed) && (k = next.fetch_add(16, std::memory_order_relaxed)) < M;) {
                            const size_t kend = std::min(M, k + 16);
                            for (size_t i = k; i < kend; i++) {
                                const uint32_t u = order[i];
                                uint8_t *dst = uniq_buf.data() + (size_t)u * stride;
                                if (!row_part_read(tb, 0, (uint64_t)uniq_ids[u], dst, bounce, b.align) ||
                                    (tb.bytes[1] && !row_part_read(tb, 1, (uint64_t)uniq_ids[u], dst + tb.bytes[0], bounce, b.align)))
                                    ok.store(false, std::memory_order_relaxed);
                            }
                        }
                        free(bounce);
                    });
                }
                for (auto &th : pool) th.join();
            }
            if (ok.load(std::memory_order_relaxed) && M > 0 && b.cache && b.cache->enabled() && b.cache_fill && stride == b.cache->row_bytes) {
                for (size_t i = 0; i < M; i++) {
                    const uint32_t u = order[i];
                    b.cache->put(g, (uint64_t)uniq_ids[u], uniq_buf.data() + (size_t)u * stride);
                }
            }

            // 4. Parallel scatter from uniq_buf into b.stage and publish done[g * N + j].
            const uint8_t flag = ok.load(std::memory_order_relaxed) ? 1 : 2;
            {
                const int nthr = std::min(8, std::max(1, (N + 255) / 256));
                std::vector<std::thread> th;
                th.reserve(nthr);
                for (int t = 0; t < nthr; t++) {
                    const int j0 = (int)((size_t)t * N / nthr), j1 = (int)((size_t)(t + 1) * N / nthr);
                    th.emplace_back([&, j0, j1] {
                        for (int j = j0; j < j1; j++) {
                            uint8_t *pos_dst = b.stage + ((size_t)g * b.ncap + j) * R * stride;
                            if (flag == 1) {
                                if (b.skip && b.skip[j]) {
                                    memset(pos_dst, 0, (size_t)R * stride);
                                } else {
                                    const int32_t *occ = occ_of.data() + (size_t)j * R;
                                    for (int r = 0; r < R; r++)
                                        memcpy(pos_dst + (size_t)r * stride, uniq_buf.data() + (size_t)occ[r] * stride, stride);
                                }
                            }
                            done[(size_t)g * N + j].store(flag, std::memory_order_release);
                        }
                    });
                }
                for (auto &t : th) t.join();
            }
            if (flag != 1) throw std::runtime_error("row read failed");
        }
    });
}

// The token embedding table emb ([vocab][dim] BF16, the core's embedding kernel reads it) at load: read by row from the drive
// into the rows of a forward (embed_rows), or (STBL_EMBED_RESIDENT set and not 0) the whole table on the GPU.
void embed_open(stbl_model *m, const StTensor &emb) {
    const StDir &f = m->f;
    const Cfg &c = m->c;
    if (emb.type != DT_BF16 || emb.dims[0] != (uint64_t)c.dim) throw std::runtime_error("unexpected token embedding");
    const char *er = getenv("STBL_EMBED_RESIDENT");  // set and not 0: the whole table on the GPU
    if (er && er[0] && strcmp(er, "0")) {
        m->embed = upload(f, emb);
    } else {
        m->emb.fd[0] = f.fd[emb.shard], m->emb.shard[0] = emb.shard, m->emb.off[0] = emb.offset, m->emb.bytes[0] = c.dim * 2;
        CK(cudaMalloc(&m->embed, (size_t)kMaxPos * c.dim * 2));
        CK(cudaMallocHost(&m->emb_stage, (size_t)kMaxPos * c.dim * 2));
    }
}

// With the embedding table on SSD, reads the rows of tokens[0..n) into embed[0..n), so that token j is row j there
// (the same kernel then reads the same bytes).
void embed_rows(stbl_model *m, const int *tokens, int n) {
    if (m->emb.fd[0] < 0) return;
    const size_t row = (size_t)m->c.dim * 2;
    for (int j = 0; j < n; j++)
        if (!row_read(m->emb, (uint64_t)tokens[j], m->emb_stage + j * row)) throw std::runtime_error("embedding row read failed");
    // the stage is rewritten only by the next forward or draft, after this one's final sync
    CK(cudaMemcpyAsync(m->embed, m->emb_stage, n * row, cudaMemcpyHostToDevice, m->st));
}
