// Included twice: original reader and kc10 reader. No runtime layout dispatch here.
// The third version's split of a coded piece read in buffer i (gdec_take's part for STBL_GDEC=1): the GPU may take it when it is
// held below the cap, its scales resident or none and its header a 2 MiB x64 piece; stbl_gdec_route picks the side from what the
// reader sees (the class, the main stream if it may be asked, the CPU's work items ahead, the GPU's pieces held).
bool gdec_take3(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf, uint32_t v) {
    const GdecEnt &s = *g.ent;
    const Piece &pc = bf.rq.pc;
    const Uring &u = *m->ur;
    GdecBuf &x = g.gb[i];
    GdecAsk a{};
    a.cls = x.dem ? 0 : x.t_need ? 1 : 2;
    int why = -1;
    if (g.off) why = 6;
    else if (pc.sbytes && !pc.shost) why = 4;
    else if (g.held >= g.hold) why = 3;
    else {
        const int p = gdec_seg(s, pc.off);
        x.nr = s.seg_nr[p], x.lgk = s.seg_lgk[p];
        if (!stbl_entx_header(bf.src[0], v, s.S, x.nr, &g.buf[i].h) || g.buf[i].h.n != ent::kPiece || g.buf[i].h.n != pc.bytes || g.buf[i].h.table >= (uint32_t)s.ntab)
            why = 5;
    }
    a.gpu_ok = why < 0, a.idle = gdec_idle(m, u), a.held = g.held;
    for (int j = 0; j < (int)u.b.size(); j++)  // the CPU's work items ahead: as the decode threads take them (demand, routed, the rest)
        if (u.b[j].state == 5 && !g.buf[j].bad && (a.cls == 2 || g.gb[j].dem || (a.cls == 1 && g.gb[j].t_need)))
            a.ahead += g.buf[j].left.load(std::memory_order_relaxed);
    const uint64_t items = s.n_dec.load(std::memory_order_relaxed) * (uint64_t)std::max(1, s.items);
    g.rt.t_item = items ? s.busy_ns.load(std::memory_order_relaxed) / 1e6 / items : g.tc / std::max(1, s.items);
    GdecPick p{};
    if (g.v4) g.r4.t_item = g.rt.t_item, stbl_gdec_route4(&g.r4, &a, &p);  // stbl/gdec.cu
    else stbl_gdec_route(&g.rt, &a, &p);
    x.cls = a.cls, x.dest = p.dest, x.base = p.base, x.qms = p.qms, x.pen = p.pen;
    g.n_route[p.dest][a.cls]++;
    if (!p.dest) {
        if (x.dem) g.rej[why >= 0 ? why : 2]++, g.n_dem_cpu++;
        else g.n_pf_cpu++;
        return false;
    }
    x.gpu = true, x.table = g.buf[i].h.table;
    (x.dem ? g.n_dem_gpu : g.n_pf_gpu)++;
    if (p.dest == 2) g.ov_pen_ms += p.pen;
    g.held_max = std::max(g.held_max, ++g.held);
    return true;
}

bool gdec_take(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf) {
    const GdecEnt &s = *g.ent;
    const Piece &pc = bf.rq.pc;
    const int64_t now = ent_now();
    GdecBuf &x = g.gb[i];
    x.gpu = false, x.dem = bf.rq.left || bf.rq.dem, x.t_read = now, x.t_launch = x.t_need = 0, x.left = bf.rq.left, x.job = bf.rq.job.get();
    x.cls = -1, x.dest = 0;
    if (bf.rq.left) {  // the batch: found or begun
        int k = -1, fr = -1;
        for (int j = 0; j < 64 && k < 0; j++) {
            if (g.bat[j].left == bf.rq.left) k = j;
            else if (!g.bat[j].left && fr < 0) fr = j;
        }
        if (k < 0 && fr >= 0) k = fr, g.bat[k] = GdecBatch{bf.rq.left, now, now, 0, 0};
        if (k >= 0) g.bat[k].t_last = now;
        else g.n_bat_untracked++;
    } else if (x.job) {  // a prefetch piece: its slack (its layer routed it already: <= 0)
        if (x.job->fate.load(std::memory_order_relaxed) == 1) g.pf_need0++, x.t_need = now;
    }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return false;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece];
    if (v & 0x80000000u) return false;  // as is (gdec_start counts it)
    if (g.pf) return gdec_take3(m, g, i, bf, v);
    if (!x.dem) {
        g.n_pf_cpu++;
        return false;
    }
    int why = -1;
    if (!g.mode || g.off) why = 6;
    else if (pc.sbytes && !pc.shost) why = 4;
    else if (g.held >= g.hold) why = 3;
    else {
        const int p = gdec_seg(s, pc.off);
        x.nr = s.seg_nr[p], x.lgk = s.seg_lgk[p];
        if (!stbl_entx_header(bf.src[0], v, s.S, x.nr, &g.buf[i].h) || g.buf[i].h.n != ent::kPiece || g.buf[i].h.n != pc.bytes || g.buf[i].h.table >= (uint32_t)s.ntab)
            why = 5;
    }
    if (why < 0) {
        const int idle = gdec_idle(m, *m->ur);
        if (idle < 0) why = 1;
        else if (!idle) why = 0;
    }
    if (why < 0 && g.bias > 0) {  // the earliest landing: the GPU's queue against the CPU's demand queue
        int cdem = 0;
        for (int j = 0; j < (int)m->ur->b.size(); j++) cdem += m->ur->b[j].state == 5 && g.gb[j].dem;
        const int nth = std::max(1, s.items);
        const double cpu = std::max(g.tc / std::min(nth, 32), (cdem + 1) * g.tc / nth), gpu = g.tg1 + g.held * g.tgp;
        if (gpu > g.bias * cpu) why = 2;
    }
    if (why >= 0) {
        g.rej[why]++;
        g.n_dem_cpu++;
        return false;
    }
    x.gpu = true, x.table = g.buf[i].h.table;
    g.n_dem_gpu++;
    g.held_max = std::max(g.held_max, ++g.held);
    return true;
}

// STBL_CACHE_CHECK: a GPU-decoded piece's slot bytes (got; nullptr: not read back) against the CPU decoder on the same coded bytes.
void gdec_versus_cpu(stbl_model *m, const Piece &pc, const uint8_t *coded, const EntBuf &x, const GdecBuf &y, const uint8_t *got) {
    const GdecEnt &s = *m->gdec->ent;
    uint8_t *cpu = new uint8_t[ent::kPiece + 16], *tmp = new uint8_t[entx_kSub + 16];
    stbl_entx_decode_units(coded, &x.h, &s.tables[x.h.table], s.S, y.nr, 0, 32, cpu, tmp);  // stbl/gdec_cpu.cpp
    const bool same = got && !memcmp(cpu, got, pc.bytes);
    delete[] cpu;
    delete[] tmp;
    m->gdec->cc_n++;
    if (!same) {
        fprintf(stderr, "stbl: STBL_GDEC cache check: layer %d expert %d piece at %llu: the GPU decode differs from the CPU decode\n", pc.layer,
                pc.e, (unsigned long long)pc.off);
        throw std::runtime_error("STBL_GDEC: the GPU decode differs from the CPU decode");
    }
}

// GDEC copy of ent_bufs
// GDEC {
//G void ent_bufs(stbl_model *m, int n) {
void gdec_bufs(stbl_model *m, int n) {
    GdecStore &g = *m->gdec;
// GDEC }
    // GDEC {
    //G EntStore &s = *m->ent;
    GdecEnt &s = *g.ent;
    // GDEC }
    // GDEC {
    //G s.buf.reset(new EntBuf[n]);
    g.buf = new EntBuf[n], g.gb = new GdecBuf[n];
    // GDEC }
    // GDEC {
    //G s.nbuf = n;
    g.nbuf = n;
    // GDEC }
    // GDEC {
    //G for (int i = 0; i < n; i++) CK(cudaMallocHost(&s.buf[i].dec, ent::kPiece + 16));
    for (int i = 0; i < n; i++) CK(cudaMallocHost(&g.buf[i].dec, ent::kPiece + 16));
    for (int i = 0; i < n && g.mode; i++)  // the stages as the GPU reads them; none: every piece to the CPU
        if (!(g.gb[i].din = stbl_gdec_devptr(m->ur->b[i].stage))) g.off = true;
    for (int i = 0; i < n && g.p7; i++) g.gb[i].ddec = stbl_gdec_devptr(g.buf[i].dec);  // STBL_GDEC_P7: the transcode reads them
    // GDEC }
    // GDEC {
    //G for (int t = 0; t < s.items; t++) s.th.emplace_back(ents::worker, &s, t < (int)s.cpus.size() ? s.cpus[t] : -1);  // the decode threads
    g.th = new std::thread[s.items], g.nth = s.items;
    for (int t = 0; t < s.items; t++) g.th[t] = std::thread(gdec_worker, &g, t < (int)s.cpus.size() ? s.cpus[t] : -1);  // the decode threads
    // GDEC }
}

// The reader loop's first step: the waiting pieces launched; the prefetch pieces whose layer has routed them noted (slack); the
// main stream sampled while the GPU's pieces are in flight. True while pieces wait (the loop polls).
bool gdec_pump(stbl_model *m, GdecStore &g) {
    Uring &u = *m->ur;
    const int64_t now = ent_now();
    int wait = 0, fly = 0;
    for (int i = 0; i < (int)u.b.size(); i++) {
        Uring::Buf &bf = u.b[i];
        GdecBuf &x = g.gb[i];
        if (!bf.state) continue;
        if (x.gpu) (bf.state == 6 ? wait : fly)++;
        if (x.t_read && !x.dem && x.job && !x.t_need && x.job->fate.load(std::memory_order_relaxed) == 1) {
            x.t_need = now, gdec_h(g, 6, now - x.t_read);
            if (x.cls == 2) {  // (third version) a prefetch piece's slack
                if (g.v4) stbl_gdec_q(&g.r4.slack, (now - x.t_read) / 1e6);
                else stbl_gdec_est(&g.rt.slack, (now - x.t_read) / 1e6);
            }
        }
    }
    if (g.aw_auto && now - g.t_busy >= 50000) {  // (fourth version) the decode threads busy at once; the awake ones wanted
        g.t_busy = now;
        stbl_gdec_q(&g.busy, g.nth - g.aw.nwait.load(std::memory_order_relaxed));
        if (now - g.t_want >= 10000000) {
            const int w = std::max(1, std::min(g.aw_max, (int)ceil(g.busy.q90) + 1));
            g.aw.want.store(w, std::memory_order_relaxed);
            g.t_want = now, g.n_want++, g.sum_want += w;
        }
    }
    if (fly && g.t_ov && now - g.t_ov >= 100000) {  // a sample every 100 us at most
        const int idle = gdec_idle(m, u);
        (idle < 0 ? g.ov_unknown : idle ? g.ov_idle : g.ov_busy) += now - g.t_ov;
        g.t_ov = now;
    } else if (fly && !g.t_ov) {
        g.t_ov = now;
    } else if (!fly) {
        g.t_ov = 0;
    }
    if (wait) gdec_launch(m, g, now, 0), gdec_launch(m, g, now, 1);
    return false;
}

// A landed piece (state 2 done; ok: its event passed), before uring_done: the cache check, the counts, its batch (the last piece
// of a batch when its UrWait still waits for one: uring_done is what lets the host go on).
void gdec_done(stbl_model *m, GdecStore &g, int i, Uring::Buf &bf, bool ok) {
    GdecBuf &x = g.gb[i];
    if (ok && !m->cc_fd.empty()) gdec_cache_check(m, bf.rq.pc, x.gpu ? bf.src[0] : nullptr, &g.buf[i]);
    const int64_t now = ent_now();
    if (x.gpu) {
        g.held--;
        gdec_h(g, 1, now - x.t_launch);
        if (x.t_need) g.n_late++;
    }
    if (x.cls >= 0 && x.t_read) {  // (third version) the estimators, the landings by side and class
        const int side = x.gpu ? x.dest : 0;
        const double got = (now - x.t_read) / 1e6;
        if (ok && g.v4) stbl_gdec_q(side == 2 ? &g.r4.ro : side ? &g.r4.ri : &g.r4.wc, side ? got / std::max(x.base, 1e-3) : got - x.qms);
        else if (ok && side) stbl_gdec_est(side == 2 ? &g.rt.ro : &g.rt.ri, got / std::max(x.base, 1e-3));
        else if (ok) stbl_gdec_est(&g.rt.wc, got - x.qms);
        gdec_h3(g, (x.cls ? 3 : 0) + side, now - x.t_read);
        if (side == 2) g.ov_kernel_ms += (now - x.t_launch) / 1e6, gdec_h3(g, 6, now - x.t_launch);
        if (x.cls) (x.t_need ? g.pf_late : g.pf_early)[side]++;
    }
    if (x.t_read && x.dem) gdec_h(g, x.gpu ? 2 : 3, now - x.t_read);
    if (x.t_read && !x.dem && x.job && !x.t_need) g.pf_unneeded++;
    if (ok && bf.rq.left && x.left == bf.rq.left) {
        for (int j = 0; j < 64; j++) {
            GdecBatch &b = g.bat[j];
            if (b.left != bf.rq.left) continue;
            (x.gpu ? b.ngpu : b.ncpu)++;
            if (bf.rq.left->load() == 1) {  // the batch's last piece
                gdec_h(g, 4, now - b.t_last), gdec_h(g, 5, now - b.t_first);
                g.n_bat++, g.bat_gpu += b.ngpu, g.bat_all += b.ngpu + b.ncpu;
                b = GdecBatch{};
            }
            break;
        }
    }
    x.gpu = x.dem = false, x.t_read = x.t_launch = x.t_need = 0, x.left = nullptr, x.job = nullptr;
}

// GDEC copy of ent_cache_check
// GDEC {
//G void ent_cache_check(stbl_model *m, const Piece &pc) {
void gdec_cache_check(stbl_model *m, const Piece &pc, const uint8_t *coded, const EntBuf *x) {  // coded: a GPU decode's piece
// GDEC }
    if (m->cc_fd.empty()) return;
    // GDEC {
    //G const EntStore &s = *m->ent;
    const GdecEnt &s = *m->gdec->ent;
    // GDEC }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return cache_check(m, pc);
    const int fi = s.fd2file[pc.fd];
    const uint64_t e = pc.off / s.stride, rem = pc.off % s.stride;
    int p = 0;
    while (p + 1 < (int)s.dseg_at.size() && s.dseg_at[p + 1] <= rem) p++;
    // GDEC {
    //G const ExpSrc &os = s.orig[fi].src[p][e];
    const GdecOrig &os = gdec_orig(s, fi, p, e);
    // GDEC }
    // the buffered descriptor by a scan, not cc_fd.find: a second caller of that template stops GCC inlining it into cache_check,
    // a protected function (fncmp 11-25); STBL_CACHE_CHECK only, a few dozen descriptors
    const std::pair<const int, int> *it = nullptr;
    for (const auto &kv : m->cc_fd)
        if (kv.first == m->rfd[os.shard]) it = &kv;
    if (!it) return;
    std::vector<uint8_t> want(pc.bytes), got(pc.bytes + pc.sbytes);
    const bool rd = pread(it->second, want.data(), pc.bytes, (off_t)(os.w + rem - s.dseg_at[p])) == (ssize_t)pc.bytes;
    // GDEC {
    //G bool same = rd && cudaMemcpy(got.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) == cudaSuccess && !memcmp(got.data(), want.data(), pc.bytes);
    const bool back = m->gdec->p7 ? gdec_p7_back(m, pc, got.data()) : cudaMemcpy(got.data(), pc.dst, pc.bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
    bool same = rd && back && !memcmp(got.data(), want.data(), pc.bytes);
    if (coded) gdec_versus_cpu(m, pc, coded, *x, m->gdec->gb[x - m->gdec->buf], back ? got.data() : nullptr);  // the GPU's bytes against the CPU decoder's
    // GDEC }
    if (same && pc.sbytes)
        same = cudaMemcpy(got.data() + pc.bytes, pc.sdst, pc.sbytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
               (!pc.shost || !memcmp(got.data() + pc.bytes, pc.shost, pc.sbytes));
    m->cc_n++;
    if (!same && m->cc_bad++ < 8)
        fprintf(stderr, "stbl: STBL_CACHE_CHECK: layer %d expert %d piece at %llu (decoded) differs from the checkpoint\n", pc.layer, pc.e,
                (unsigned long long)pc.off);
}

// GDEC copy of uring_loop_ent
// GDEC {
//G void uring_loop_ent(stbl_model *m) {
void gdec_uring_loop(stbl_model *m) {
// GDEC }
// ENT }
    Uring &u = *m->ur;
    int reading = 0, extra = 0;  // reads in flight; of them, STBL_DIRECT_SLOT reads past a piece's first two
    const char *dd = getenv("STBL_DS_DEBUG");  // STBL_DS_DEBUG=1: log submissions, completions and stalls
    const bool dbg = dd && dd[0] && atoi(dd);
    long dbg_n = 0;
    auto dbg_t = std::chrono::steady_clock::now();
    if (u.cpu >= 0) {  // STBL_IO_CPU
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(u.cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    // ENT {
    // GDEC {
    //G ent_bufs(m, (int)u.b.size());
    gdec_bufs(m, (int)u.b.size());
    // GDEC }
    // GDEC {
    //G EntStore &es = *m->ent;
    GdecEnt &es = *m->gdec->ent;
    // GDEC }
    // GDEC {
    GdecStore &gs = *m->gdec;
    // GDEC }
    // STBL_PF_DEFER's staged reader buffers, as u.staged in uring_loop but of a type of its own: a second user of std::deque<int>'s
    // push (emplace_back<int>, _M_reallocate_map) stops GCC inlining them into uring_loop, a protected function (fncmp 11-25).
    // GDEC {
    //G std::deque<unsigned> staged;
#ifdef STBL_KC11_READER
    std::deque<unsigned long> staged;  // separate libstdc++ instantiation for the kc10 reader
#else
    std::deque<uint16_t> staged;  // (a type of its own: uring_loop_ent's std::deque<unsigned> keeps its one user)
#endif
    // GDEC }
    // ENT }
    for (;;) {
        bool copying = false;
        // GDEC {
        copying |= gdec_pump(m, gs);  // the GPU's pieces: launched
        // GDEC }
        // ENT {
        for (int i = 0; i < (int)u.b.size(); i++) {  // decode done: land as uring_loop lands a read piece (below)
            Uring::Buf &bf = u.b[i];
            if (bf.state != 5) continue;
            // GDEC {
            //G EntBuf &x = es.buf[i];
            EntBuf &x = gs.buf[i];
            // GDEC }
            if (x.left.load(std::memory_order_acquire)) {
                copying = true;  // polled, not slept on
                continue;
            }
            if (x.bad) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.src[0] = x.dec;
            if (es.stats) {  // STBL_ENT_STATS
                const int64_t now = ent_now(), t1 = x.t_start.load(), t2 = x.t_end.load() ? x.t_end.load() : now;
                // GDEC {
                //G ent_hist(es, x.demand, 0, (t1 ? t1 : now) - x.t_read), ent_hist(es, x.demand, 1, t2 - (t1 ? t1 : t2));
                gdec_hist(es, x.demand, 0, (t1 ? t1 : now) - x.t_read), gdec_hist(es, x.demand, 1, t2 - (t1 ? t1 : t2));
                // GDEC }
                // GDEC {
                //G ent_hist(es, x.demand, 2, now - t2), ent_hist(es, x.demand, 3, now - x.t_read);
                gdec_hist(es, x.demand, 2, now - t2), gdec_hist(es, x.demand, 3, now - x.t_read);
                // GDEC }
            }
            if (!bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged (decoded)
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                // GDEC {
                //G staged.push_back((unsigned)i);
                staged.push_back((uint16_t)i);
                // GDEC }
                m->pf_staged++;
                continue;
            }
            // GDEC {
            //G if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
            if (gdec_land(m, bf) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
            // GDEC }
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
            copying = true;
        }
        // ENT }
        for (Uring::Buf &bf : u.b) {
            if (bf.state != 2) continue;
            const cudaError_t q = cudaEventQuery(bf.ev);
            if (q == cudaErrorNotReady) {
                copying = true;
                continue;
            }
            // ENT {
            //O if (q == cudaSuccess && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);  // STBL_CACHE_CHECK: the staged piece in its slot
            // GDEC {
            //G if (q == cudaSuccess && !m->cc_fd.empty()) ent_cache_check(m, bf.rq.pc);  // decoded pieces against the checkpoint
            gdec_done(m, gs, (int)(&bf - u.b.data()), bf, q == cudaSuccess);  // the cache check (a GPU piece also against the CPU decode), counts
            // GDEC }
            // ENT }
            uring_done(m, bf.rq, q == cudaSuccess);
            bf.state = 0;
        }
        // ENT {
        //O if (!u.staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
        if (!staged.empty()) {  // STBL_PF_DEFER: drop the abandoned, copy the urgent (or all while the GPU waits)
        // ENT }
            const bool idle = m->gpu_wait.load() && cudaEventQuery(m->idle_ev) == cudaSuccess;
            int short_ = u.depth;
            for (const Uring::Buf &bf : u.b) short_ -= bf.state == 0;
            // ENT {
            //O for (auto it = u.staged.begin(); it != u.staged.end();) {
            for (auto it = staged.begin(); it != staged.end();) {
            // ENT }
                Uring::Buf &bf = u.b[*it];
                const int st = bf.rq.job->state.load();
                if (st == 6 || st == 3) {
                    if (m->pf_abandon) {
                        std::lock_guard<std::mutex> lk(m->pf_mu);
                        if (--bf.rq.job->inflight == 0 && st == 6) (bf.rq.job->nur ? m->nur_freed : m->pf_free).push_back(bf.rq.job->slot);
                    }
                    trace_ev(m, 'U', bf.rq.pc.layer, bf.rq.pc.e);
                    m->pf_unused++;
                    bf.rq = UrReq();
                    bf.state = 0;
                    // ENT {
                    //O it = u.staged.erase(it);
                    it = staged.erase(it);
                    // ENT }
                    continue;
                }
                const bool urgent = bf.rq.job->urgent.load();
                if (!urgent && !idle && short_ <= 0) {
                    ++it;
                    continue;
                }
                if (!urgent && idle) m->pf_idle_copied++;
                short_--;
                trace_ev(m, 'C', bf.rq.pc.layer, bf.rq.pc.e);
                // GDEC {
                //G if (land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                if (gdec_land(m, bf) != 0 || cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                // GDEC }
                    uring_done(m, bf.rq, false);
                    bf.state = 0;
                } else {
                    bf.state = 2;
                    copying = true;
                }
                // ENT {
                //O it = u.staged.erase(it);
                it = staged.erase(it);
                // ENT }
            }
        }
        // ENT {
        if (es.stats) {  // STBL_ENT_STATS: every reader buffer taken, and a demand read waiting for one
            es.full_polls_all++;
            bool full = true;
            for (const Uring::Buf &b2 : u.b) full &= b2.state != 0;
            if (full) {
                es.full_polls++;
                std::lock_guard<std::mutex> lk(u.mu);
                es.full_wait += !u.demand.empty();
            }
        }
        // ENT }
        // GDEC {
        gs.cpu_busy = gdec_cpu_busy(gs, u);  // reads start while the buffers not the GPU's are below the depth, as without it
        // GDEC }
        unsigned tail = *u.sq_tail, queued = 0, qextra = 0;
        for (int i = 0; i < (int)u.b.size(); i++) {
            Uring::Buf &bf = u.b[i];
            // GDEC {
            if (!bf.state && gs.cpu_busy >= u.depth) continue;
            // GDEC }
            if (bf.state || reading - extra + (int)(queued - qextra) >= 2 * u.depth || !uring_next(m, bf.rq)) continue;
            const Piece &pc = bf.rq.pc;
            int nr = 0;
            auto sub = [&](uint8_t *buf, uint64_t start, uint64_t len, uint64_t need, int bi) {
                io_uring_sqe *e = &u.sqes[tail & *u.sq_mask];
                memset(e, 0, sizeof *e);
                e->opcode = u.fixed && bi >= 0 ? IORING_OP_READ_FIXED : IORING_OP_READ;
                e->fd = pc.fd, e->off = start, e->addr = (uint64_t)buf, e->len = (unsigned)len;
                e->buf_index = (uint16_t)std::max(bi, 0), e->user_data = (uint64_t)i * 8 + nr;
                bf.need[nr] = need;
                u.sq_arr[tail & *u.sq_mask] = tail & *u.sq_mask;
                tail++, queued++, qextra += nr >= 2, nr++;
            };
            bf.nf = 0;
            bf.src[1] = pc.shost;  // resident companion scales: copied, not read
            for (int r = 0; r < (pc.sbytes && !pc.shost ? 2 : 1); r++) {  // codes, scales
                // ENT {
                //O const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : pc.bytes;
                // GDEC {
                //G const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : ent_read_bytes(m, pc);  // coded bytes
                const uint64_t off = r ? pc.soff : pc.off, bytes = r ? pc.sbytes : gdec_read_bytes(m, pc);  // coded bytes
                // GDEC }
                // ENT }
                if (pc.dir) {  // STBL_DIRECT_SLOT: the aligned middle into the slot, the head / tail blocks into the stage
                    uint8_t *dst = r ? pc.sdst : pc.dst;
                    const uint64_t A = m->dio_align, end = off + bytes, a0 = (off + A - 1) / A * A, a1 = end / A * A;
                    auto frag = [&](uint64_t s, uint64_t e2, uint64_t from, uint8_t *to, uint64_t n) {  // blocks [s, e2)
                        uint8_t *fb = bf.stage + (uint64_t)bf.nf * 2 * A;
                        bf.fsrc[bf.nf] = fb + (from - s), bf.fdst[bf.nf] = to, bf.flen[bf.nf] = (uint32_t)n, bf.nf++;
                        sub(fb, s, e2 - s, from + n - s, i);
                    };
                    if (a1 <= a0) frag(off / A * A, (end + A - 1) / A * A, off, dst, bytes);
                    else {
                        sub(dst + (a0 - off), a0, a1 - a0, a1 - a0, -1);
                        if (off < a0) frag(a0 - A, a0, off, dst, a0 - off);
                        if (a1 < end) frag(a1, a1 + A, a1, dst + (a1 - off), end - a1);
                    }
                    continue;
                }
                const uint64_t start = m->direct ? off & ~(kAlign - 1) : off;
                uint8_t *buf = pc.nur ? (r ? pc.sdst : pc.dst) - (off - start) : bf.stage + (r ? kScaleAt : 0);  // STBL_NURSERY: in place
                const uint64_t need = off - start + bytes;
                bf.src[r] = buf + (off - start);
                int bi = i;  // STBL_NURSERY: the registered chunk holding buf, or a plain read
                if (pc.nur) {
                    bi = -1;
                    for (int c = 0; u.nur_buf >= 0 && c < (int)m->nur_chunk.size(); c++)
                        if (buf >= m->nur_chunk[c].first && buf < m->nur_chunk[c].first + m->nur_chunk[c].second) bi = u.nur_buf + c;
                }
                sub(buf, start, m->direct ? (need + kAlign - 1) & ~(kAlign - 1) : need, need, bi);
            }
            bf.state = 1, bf.reads = nr, bf.bad = false, bf.got = 0;
            // GDEC {
            gs.cpu_busy++;
            // GDEC }
            if (dbg && dbg_n++ < 400)
                fprintf(stderr, "stbl: ds-debug piece buf %d layer %d e %d dir %d reads %d nf %d\n", i, pc.layer, pc.e, (int)pc.dir, nr, bf.nf);
            trace_ev(m, bf.rq.left ? 'D' : bf.rq.bg ? 'B' : 'Q', pc.layer, pc.e);
        }
        __atomic_store_n(u.sq_tail, tail, __ATOMIC_RELEASE);
        reading += (int)queued, extra += (int)qextra;
        if (dbg && queued && (queued > u.sq_n || dbg_n++ < 400))
            fprintf(stderr, "stbl: ds-debug submit %u (extra %u) reading %d extra %d sq %u%s\n", queued, qextra, reading, extra,
                    u.sq_n, queued > u.sq_n ? " SQ OVERFLOW" : "");
        if (dbg && reading && std::chrono::steady_clock::now() - dbg_t > std::chrono::seconds(2)) {
            dbg_t = std::chrono::steady_clock::now();
            fprintf(stderr, "stbl: ds-debug stall? reading %d extra %d copying %d staged %zu bufs:", reading, extra, (int)copying,
                    // ENT {
                    //O u.staged.size());
                    staged.size());
                    // ENT }
            for (int i = 0; i < (int)u.b.size(); i++)
                if (u.b[i].state) fprintf(stderr, " %d:s%d/r%d", i, u.b[i].state, u.b[i].reads);
            fprintf(stderr, "\n");
        }
        // ENT {
        //O if (!reading && !copying && !(m->gpu_wait.load() && !u.staged.empty())) {
        if (!reading && !copying && !(m->gpu_wait.load() && !staged.empty())) {
        // ENT }
            std::unique_lock<std::mutex> lk(u.mu);
            if (u.stop) break;
            if (u.demand.empty()) u.cv.wait_for(lk, std::chrono::milliseconds(1));
            continue;
        }
        bool spin = u.spin == 2 && reading;  // STBL_IO_SPIN: poll the completion queue instead of sleeping in it
        for (const Uring::Buf &bf : u.b)
            if (u.spin == 1 && bf.state == 1 && (bf.rq.left || bf.rq.dem)) spin = true;
        const unsigned wait = reading && !copying && !spin ? 1 : 0;  // pending copies are polled
        if (syscall(__NR_io_uring_enter, u.fd, queued, wait, IORING_ENTER_GETEVENTS, nullptr, 0) < 0 && errno != EINTR)
            throw std::runtime_error("io_uring_enter failed");
        unsigned head = *u.cq_head, reaped = 0;
        while (head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) {
            const io_uring_cqe &c = u.cqes[head & *u.cq_mask];
            Uring::Buf &bf = u.b[c.user_data / 8];
            head++, reaped++, reading--, extra -= c.user_data % 8 >= 2;
            if (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8]) bf.bad = true;
            if (c.res > 0) bf.got += (uint64_t)c.res;
            if (dbg && (c.res < 0 || (uint64_t)c.res < bf.need[c.user_data % 8] || dbg_n++ < 400))
                fprintf(stderr, "stbl: ds-debug cqe buf %llu read %llu res %d need %llu reads left %d reading %d\n",
                        (unsigned long long)(c.user_data / 8), (unsigned long long)(c.user_data % 8), c.res,
                        (unsigned long long)bf.need[c.user_data % 8], bf.reads - 1, reading);
            if (--bf.reads) continue;
            io_piece(m, bf.rq, bf.got);
            trace_ev(m, bf.rq.left ? 'Y' : bf.rq.bg ? 'b' : 'Z', bf.rq.pc.layer, bf.rq.pc.e);
            // ENT {
            // GDEC {
            //G if (!bf.bad && ent_start(m, (int)(c.user_data / 8), bf)) {
            if (!bf.bad && gdec_take(m, gs, (int)(c.user_data / 8), bf)) {
                bf.state = 6;  // to the GPU: gdec_pump launches it
                continue;
            }
            if (!bf.bad && gdec_start(m, gs, (int)(c.user_data / 8), bf)) {
            // GDEC }
                bf.state = 5;  // decoding (the loop's first step lands it)
                continue;
            }
            // ENT }
            if (bf.rq.pc.dir && !bf.bad) {  // STBL_DIRECT_SLOT: the head / tail bytes from the stage
                for (int k = 0; k < bf.nf; k++) memcpy(bf.fdst[k], bf.fsrc[k], bf.flen[k]);
                if (bf.rq.pc.shost) memcpy(bf.rq.pc.sdst, bf.rq.pc.shost, bf.rq.pc.sbytes);  // resident companion scales
            }
            if (bf.rq.pc.dir && !bf.bad && !m->cc_fd.empty()) cache_check(m, bf.rq.pc);
            if (bf.rq.pc.nur || bf.rq.pc.dir) {  // STBL_NURSERY / STBL_DIRECT_SLOT: read in place, nothing to copy
                uring_done(m, bf.rq, !bf.bad);
                bf.state = 0;
                continue;
            }
            if (!bf.bad && !bf.rq.left && m->pf_defer && !bf.rq.job->urgent.load()) {  // STBL_PF_DEFER: stays staged
                (bf.rq.bg ? u.bg_busy : u.pf_busy)--;
                bf.rq.counted = false;
                bf.state = 3;
                // ENT {
                //O u.staged.push_back((int)(c.user_data / 8));
                // GDEC {
                //G staged.push_back((unsigned)(c.user_data / 8));
                staged.push_back((uint16_t)(c.user_data / 8));
                // GDEC }
                // ENT }
                m->pf_staged++;
                continue;
            }
            // GDEC {
            //G if (bf.bad || land_copy(bf.rq.pc, bf.src[0], bf.src[1], bf.st) != 0 ||
            if (bf.bad || gdec_land(m, bf) != 0 ||
            // GDEC }
                cudaEventRecord(bf.ev, bf.st) != cudaSuccess) {
                uring_done(m, bf.rq, false);
                bf.state = 0;
                continue;
            }
            bf.state = 2;
        }
        __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
        // ENT {
        //O if (!reaped && (copying || !u.staged.empty() || spin)) std::this_thread::yield();
        if (!reaped && (copying || !staged.empty() || spin)) std::this_thread::yield();
        // ENT }
    }
}
