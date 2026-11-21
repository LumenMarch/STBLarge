// V1 (new tree only): the reader's order of pieces (uring_next, with and without STBL_PF_NOPRIO), a routed prefetch not yet
// started (expert(), with and without STBL_PF_NOTAKE), and the stbl_io_bytes counts by class and by fate (io_piece /
// pf_fate), on a model built by hand without a GPU (scripts/hostcheck stubs) and no reader thread. Prints one line per
// check; exits 1 on the first failure.
#include "model.cu"

static int checks = 0;
#define CHECK(c)                                                    \
    do {                                                            \
        if (!(c)) {                                                 \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);    \
            exit(1);                                                \
        }                                                           \
        printf("ok %d %s\n", ++checks, #c);                         \
    } while (0)

static std::shared_ptr<PfJob> job(stbl_model *m, int layer, int e, int pieces) {
    auto jb = std::make_shared<PfJob>();
    jb->layer = layer, jb->e = e, jb->seq = ++m->ur->qseq;
    for (int p = 0; p < pieces; p++) {
        Piece pc{};
        pc.layer = (int16_t)layer, pc.e = (int16_t)e, pc.off = (uint64_t)p;
        jb->ps.push_back(pc);
        m->pf_queue.emplace_back(jb, p);
    }
    return jb;
}

static void demand(stbl_model *m, UrWait &w, int layer, int pieces) {
    std::vector<Piece> ps(pieces);
    for (Piece &pc : ps) pc.layer = (int16_t)layer;
    uring_submit(m, ps, w);
}

// the classes of the pieces uring_next hands out until it has none: 'D' demand, 'Q' prefetch
static std::string order(stbl_model *m) {
    std::string s;
    for (UrReq rq; uring_next(m, rq);) s += rq.left ? 'D' : 'Q';
    return s;
}

int main() {
    stbl_model *m = new stbl_model();  // never deleted (its destructor would release device state)
    m->c.layers = 4, m->c.experts = 8;
    m->ur = std::make_unique<Uring>();
    Uring &u = *m->ur;
    u.pf_max = 8, u.with_demand = 8, u.depth = 16;

    // 1. default: demand pieces first, whatever was queued before
    UrWait w1;
    job(m, 1, 3, 2);
    demand(m, w1, 1, 2);
    CHECK(order(m) == "DDQQ");
    // 2. STBL_PF_NOPRIO: in the order queued; a demand piece queued before a prefetch still goes before it
    u.demand_busy = 0, u.pf_busy = 0;
    u.noprio = true;
    UrWait w2, w3;
    job(m, 1, 4, 2);
    demand(m, w2, 1, 1);
    job(m, 1, 5, 1);
    demand(m, w3, 1, 1);
    CHECK(order(m) == "QQDQD");
    // 3. STBL_PF_NOPRIO: an older prefetch that its caps hold back holds the demand piece back too
    u.demand_busy = 1, u.pf_busy = 8;
    UrWait w4;
    job(m, 1, 6, 1);
    demand(m, w4, 1, 1);
    UrReq rq;
    CHECK(!uring_next(m, rq));
    u.pf_busy = 0;
    CHECK(order(m) == "QD");
    // 4. STBL_PF_NOPRIO: cancelled prefetches at the queue's front are skipped
    u.demand_busy = 0, u.pf_busy = 0;
    UrWait w5;
    job(m, 1, 7, 2)->state = 3;
    demand(m, w5, 1, 1);
    CHECK(order(m) == "D");
    CHECK(m->pf_queue.empty());
    u.noprio = false;
    u.demand.clear(), u.demand_busy = 0, u.pf_busy = 0;

    // expert() on a routed prefetch not yet started (cache slot 0, key layer 2 expert 1)
    m->ec.slots = 4, m->ec.slot_bytes = 64;
    m->ds_use.assign(4, 0);  // as load sizes it (take_slot and expert() read it on both read paths)
    std::vector<uint8_t> mem(4 * 64);
    m->ec.mem = mem.data();
    m->next_slot = 1;
    auto routed = [&](int notake, int &got, std::vector<Piece> &ps, std::shared_ptr<PfJob> &pend) {
        const uint64_t key = (uint64_t)2 << 32 | 1u;
        m->pf_queue.clear(), m->pf_jobs.clear(), m->ec.where.clear(), m->ec.lru.clear();
        auto jb = job(m, 2, 1, 3);
        m->ec.lru.push_front(key);
        m->ec.where[key] = {0, m->ec.lru.begin()};
        m->pf_jobs[key] = jb;
        m->pf_notake = notake;
        const uint8_t *ptr = nullptr;
        got = expert(m, 2, 1, ps, &ptr, &pend);
        return jb;
    };
    {  // 5. default: taken over whole by the demand reads (its pieces to ps, the job marked 5), a miss
        int got;
        std::vector<Piece> ps;
        std::shared_ptr<PfJob> pend;
        const uint64_t b0[3] = {m->blk[0], m->blk[1], m->blk[2]};
        auto jb = routed(0, got, ps, pend);
        CHECK(got == 1 && ps.size() == 3 && jb->state.load() == 5 && !pend);
        CHECK(m->blk[1] == b0[1] + 1 && m->blk[2] == b0[2]);
    }
    {  // 6. STBL_PF_NOTAKE: waited for in the prefetch queue (state 0, its pieces still queued, none moved to demand)
        int got;
        std::vector<Piece> ps;
        std::shared_ptr<PfJob> pend;
        const uint64_t i0 = m->pf[2], b2 = m->blk[2];
        auto jb = routed(1, got, ps, pend);
        CHECK(got == 2 && ps.empty() && pend == jb && jb->state.load() == 0);
        CHECK(m->pf_queue.size() == 3 && u.demand.empty() && !m->pf_jobs.count((uint64_t)2 << 32 | 1u));
        CHECK(m->pf[2] == i0 + 1 && m->blk[2] == b2 + 1);
        CHECK(jb->fate.load() == 1);  // used
    }
    {  // 7. one being read (state 1): STBL_PF_PROMOTE moves its queued pieces to the demand queue, with or without NOTAKE
        for (int notake = 0; notake < 2; notake++) {
            int got;
            std::vector<Piece> ps;
            std::shared_ptr<PfJob> pend;
            m->pf_queue.clear(), u.demand.clear();
            const uint64_t key = (uint64_t)2 << 32 | 1u;
            m->pf_jobs.clear(), m->ec.where.clear(), m->ec.lru.clear();
            auto jb = job(m, 2, 1, 3);
            jb->state = 1;
            m->ec.lru.push_front(key);
            m->ec.where[key] = {0, m->ec.lru.begin()};
            m->pf_jobs[key] = jb;
            m->pf_notake = notake;
            const uint8_t *ptr = nullptr;
            got = expert(m, 2, 1, ps, &ptr, &pend);
            CHECK(got == 2 && pend == jb && m->pf_queue.empty() && u.demand.size() == 3 && u.demand.front().dem &&
                  u.demand.front().seq == jb->seq);
        }
        m->pf_notake = 0, u.demand.clear();
    }

    // stbl_io_bytes: classes and fates
    auto io = [](int k) { return g_io.b[k].load(); };
    {  // 8. by class
        UrReq d{}, dd{}, q{}, bg{};
        std::atomic<int> left{1};
        d.left = &left, d.pc.layer = 1;
        dd.left = &left, dd.pc.layer = 5;  // a draft head group (>= layers)
        auto jq = std::make_shared<PfJob>(), jbg = std::make_shared<PfJob>();
        jq->layer = 1, jbg->layer = 5, jbg->bg = true;
        q.job = jq, q.pc.layer = 1;
        bg.job = jbg, bg.bg = true, bg.pc.layer = 5;
        io_piece(m, d, 100), io_piece(m, dd, 7), io_piece(m, q, 30), io_piece(m, bg, 11);
        CHECK(io(kIoDemand) == 100 && io(kIoDraft) == 7 && io(kIoPrefetch) == 30 && io(kIoBackground) == 11);
        CHECK(jq->rd.load() == 30 && io(kIoPfUsed) == 0 && io(kIoPfWasted) == 0);  // not yet decided
        pf_fate(m, *jq, 2);
        CHECK(io(kIoPfWasted) == 30 && jq->rd.load() == 0);
        io_piece(m, q, 20);  // a piece landing after its layer left it unrouted (abandoned, still in flight)
        CHECK(io(kIoPfWasted) == 50 && io(kIoPrefetch) == 50);
        pf_fate(m, *jq, 1);  // decided once
        io_piece(m, q, 5);
        CHECK(io(kIoPfWasted) == 55 && io(kIoPfUsed) == 0);
        pf_fate(m, *jbg, 1);  // the background class has no fate
        CHECK(jbg->fate.load() == 0);
    }
    {  // 9. inside stbl_prefill everything counts as prefill
        UrReq q{};
        auto jq = std::make_shared<PfJob>();
        jq->layer = 2, q.job = jq, q.pc.layer = 2;
        const uint64_t p0 = io(kIoPrefetch);
        g_io.prefill = 1;
        io_piece(m, q, 64);
        g_io.prefill = 0;
        CHECK(io(kIoPrefill) == 64 && io(kIoPrefetch) == p0);
        pf_fate(m, *jq, 1);
        CHECK(io(kIoPfUsed) == 64);  // its fate still counts it as the main model's prefetch bytes
    }
    {  // 10. the reader's add and a fate decided at the same time: every byte counted once
        const uint64_t u0 = io(kIoPfUsed);
        for (int r = 0; r < 200; r++) {
            auto jq = std::make_shared<PfJob>();
            jq->layer = 1;
            UrReq q{};
            q.job = jq, q.pc.layer = 1;
            std::thread t([&] {
                for (int i = 0; i < 50; i++) io_piece(m, q, 1);
            });
            pf_fate(m, *jq, 1);
            t.join();
        }
        CHECK(io(kIoPfUsed) == u0 + 200 * 50);
    }
    {  // 11. stbl_guess_stats' layout and stbl_head_screen_stats' quantiles (from an index on)
        m->gs[1][2][4][1] = 7, m->gs_lead[1][3] = 11, m->gs_miss[1] = 13, m->sp_pf[1] = 17, m->sp_gpu_ms = 0.5, m->sp_drop = 19;
        uint64_t g[209] = {};
        CHECK(stbl_guess_stats(m, g, 209) == 209 && g[((1 * 4 + 2) * 6 + 4) * 4 + 1] == 7 && g[192 + 4 + 3] == 11 && g[201] == 13 &&
              g[203] == 17 && g[205] == 500 && g[208] == 19);
        for (int v : {50, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}) m->hs_counts.push_back(v);
        m->hs_fwd = 4, m->hs_fallback = 1;
        uint64_t h[9];
        CHECK(stbl_head_screen_stats(m, 1, h) == 9 && h[0] == 10 && h[1] == 6 && h[3] == 10 && h[4] == 10 && h[5] == 11 &&
              h[6] == 4 && h[7] == 1);
    }
    return 0;
}
