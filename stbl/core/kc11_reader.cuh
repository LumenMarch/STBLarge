// noipa includes noinline, noclone and no_icf in GCC 9+. Only private reader functions get it.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9
#define KC11_PRIVATE __attribute__((noipa))
#elif defined(__GNUC__) && !defined(__clang__)
#define KC11_PRIVATE __attribute__((no_icf,noinline,noclone))
#else
#define KC11_PRIVATE __attribute__((noinline))
#endif
KC11_PRIVATE void kc11_h(GdecStore &g, int k, int64_t ns) {
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    g.hist[k][b]++;
}

KC11_PRIVATE void kc11_h3(GdecStore &g, int k, int64_t ns) {  // (the third version's rows)
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    g.h3[k][b]++;
}

KC11_PRIVATE int kc11_seg(const GdecEnt &s, uint64_t off) {
    const uint64_t rem = off % s.stride;
    int p = 0;
    while (p + 1 < (int)s.dseg_at.size() && s.dseg_at[p + 1] <= rem) p++;
    return p;
}

KC11_PRIVATE GdecOrig kc11_orig(const GdecEnt &s, int fi, int p, uint64_t e) { return original(s.native, ((size_t)fi * s.dseg_at.size() + p) * s.experts + e); }

KC11_PRIVATE int kc11_cpu_busy(const GdecStore &g, const Uring &u) {
    int n = 0;
    for (int i = 0; i < (int)u.b.size(); i++) n += u.b[i].state != 0 && !g.gb[i].gpu;
    return n;
}

KC11_PRIVATE int kc11_idle(const Reader *m, const Uring &u) {
    bool dem = false;
    for (const Uring::Buf &bf : u.b) dem |= bf.state != 0 && (bf.rq.left || bf.rq.dem);
    if (!dem || __atomic_load_n(&m->capturing, __ATOMIC_ACQUIRE)) return -1;
    return cudaStreamQuery(m->st) == cudaSuccess ? 1 : 0;
}

KC11_PRIVATE int kc11_p7_place(const GdecStore &g, const Piece &pc, uint8_t *&mb, uint32_t &v0) {
    const GdecEnt &s = *g.ent;
    const int p = kc11_seg(s, pc.off);
    const uint64_t b = pc.off % s.stride - s.dseg_at[p];
    mb = pc.dst - b, v0 = (uint32_t)b;
    return p;
}

KC11_PRIVATE void kc11_hist(GdecEnt &s, bool dem, int stage, int64_t ns) {  // the reader thread only
// GDEC }
    int b = 0;
    for (int64_t us = ns / 1000; us > 0 && b < 23; us >>= 1) b++;
    s.hist[dem][stage][b]++;
}

KC11_PRIVATE void kc11_spin(GdecStore *g, int cpu) {  // cpu: the thread's (-1: not pinned, never awake)
    if (g->v4) {  // (fourth version) waiting from here to kc11_wait's end; the awake ones do not spin
        g->aw.nwait.fetch_add(1, std::memory_order_relaxed);
        if (g->aw_on && cpu >= 0 && stbl_gdec_awake_role(&g->aw)) return;
    }
    if (!g->spin_ns || g->nq.load(std::memory_order_acquire)) return;
    const int64_t t0 = ent_now();
    while (!g->nq.load(std::memory_order_acquire)) {
        if (ent_now() - t0 > g->spin_ns) {
            g->n_spin_sleep.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    g->n_spin_hit.fetch_add(1, std::memory_order_relaxed);
}

KC11_PRIVATE void kc11_wait(GdecStore *g, std::unique_lock<std::mutex> &lk, int cpu) {
    const auto ready = [&] { return g->stop || !g->q.empty() || !g->qd.empty(); };
    if (!g->v4) return g->cv.wait(lk, ready);
    while (!ready()) {
        if (g->aw_on && cpu >= 0 && stbl_gdec_awake_role(&g->aw)) {  // the mutex itself, not lk's unlock / lock: no new caller of those instances
            g->mu.unlock();
            stbl_gdec_awake_wait(&g->aw);  // stbl/gdec_cpu.cpp
            g->mu.lock();
        } else {
            g->cv.wait(lk);
        }
    }
    g->aw.nwait.fetch_sub(1, std::memory_order_relaxed);
}

KC11_PRIVATE void kc11_worker(GdecStore *g, int cpu) {
    GdecEnt *s = g->ent;
// GDEC }
    if (cpu >= 0) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    std::vector<uint8_t> tmp(ent::kSubVals + 16);
    for (;;) {
        // GDEC {
        //G EntWork w;
        GdecWork w;
        // GDEC }
        // GDEC {
        kc11_spin(g, cpu);
        // GDEC }
        {
            // GDEC {
            //G std::unique_lock<std::mutex> lk(s->mu);
            std::unique_lock<std::mutex> lk(g->mu);
            // GDEC }
            // GDEC {
            //G s->cv.wait(lk, [&] { return s->stop || !s->q.empty() || !s->qd.empty(); });
            kc11_wait(g, lk, cpu);
            // GDEC }
            // GDEC {
            //G if (!s->qd.empty()) {  // a piece the engine waits for
            if (!g->qd.empty()) {  // a piece the engine waits for
            // GDEC }
                // GDEC {
                //G w = s->qd.front();
                w = g->qd.front();
                // GDEC }
                // GDEC {
                //G s->qd.pop_front();
                g->qd.pop_front();
                // GDEC }
            // GDEC {
            //G } else if (s->q.empty()) {
            } else if (g->q.empty()) {
            // GDEC }
                return;  // stop
            } else {
                // GDEC {
                //G auto it = s->q.begin();
                auto it = g->q.begin();
                // GDEC }
                if (s->prio)  // a prefetch piece whose layer has routed it: the layer waits for it now
                    // GDEC {
                    //G for (auto j = s->q.begin(); j != s->q.end(); ++j)
                    for (auto j = g->q.begin(); j != g->q.end(); ++j)
                    // GDEC }
                        if (j->b->job && j->b->job->load(std::memory_order_relaxed) == 1) {
                            if (j != it) s->n_late.fetch_add(1, std::memory_order_relaxed);
                            it = j;
                            break;
                        }
                w = *it;
                // GDEC {
                //G s->q.erase(it);
                g->q.erase(it);
                // GDEC }
            }
        }
        // GDEC {
        g->nq.fetch_sub(1, std::memory_order_relaxed);
        // GDEC }
        const auto t0 = std::chrono::steady_clock::now();
        if (s->stats) {
            int64_t z = 0;
            w.b->t_start.compare_exchange_strong(z, ent_now());
        }
        // GDEC {
        //G stbl_ent_decode_subs(w.b->src, &w.b->h, &s->tables[w.b->h.table], w.sb0, w.sb1, w.b->dec, tmp.data());  // stbl/ent_decode.cpp
        stbl_entx_decode_units(w.b->src, &w.b->h, &s->tables[w.b->h.table], s->S, w.nr, w.sb0, w.sb1, w.b->dec, tmp.data());  // stbl/gdec_cpu.cpp
        // GDEC }
        s->busy_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                             std::memory_order_relaxed);
        if (s->stats && w.b->left.load(std::memory_order_relaxed) == 1) w.b->t_end.store(ent_now(), std::memory_order_relaxed);  // likely the last
        w.b->left.fetch_sub(1, std::memory_order_release);
    }
}

KC11_PRIVATE uint64_t kc11_read_bytes(const Reader *m, const Piece &pc) {
// GDEC }
    // GDEC {
    //G const EntStore &s = *m->ent;
    const GdecEnt &s = *m->gdec->ent;
    // GDEC }
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return pc.bytes;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece] & 0x7fffffffu;
    return ((uint64_t)v + 4095) / 4096 * 4096;
}

KC11_PRIVATE bool kc11_start(Reader *m, GdecStore &g, int i, const Uring::Buf &bf) {
// GDEC }
    // GDEC {
    //G EntStore &s = *m->ent;
    GdecEnt &s = *g.ent;
    // GDEC }
    const Piece &pc = bf.rq.pc;
    if (pc.fd < 0 || (size_t)pc.fd >= s.fd2file.size() || s.fd2file[pc.fd] < 0) return false;
    const uint32_t v = s.len[s.fd2file[pc.fd]][pc.off / ent::kPiece];
    if (v & 0x80000000u) {
        s.n_raw.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // GDEC {
    //G EntBuf &b = s.buf[i];
    EntBuf &b = g.buf[i];
    const uint32_t nr = s.seg_nr[kc11_seg(s, pc.off)];
    // GDEC }
    // GDEC {
    //G b.src = bf.src[0], b.bad = !ent::header(b.src, v, b.h) || b.h.n != pc.bytes || b.h.table >= s.tables.size();
    b.src = bf.src[0], b.bad = !stbl_entx_header(b.src, v, s.S, nr, &b.h) || b.h.n != pc.bytes || b.h.table >= (uint32_t)s.ntab;
    // GDEC }
    if (b.bad) {
        s.n_bad.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr, "stbl: STBL_ENT: layer %d expert %d at %llu: not a coded piece\n", pc.layer, pc.e, (unsigned long long)pc.off);
        b.left.store(0);
        return true;
    }
    const int n = std::min<int>(s.items, b.h.nsub);
    b.left.store(n, std::memory_order_relaxed);
    if (s.stats) b.demand = bf.rq.left || bf.rq.dem, b.t_read = ent_now(), b.t_start.store(0), b.t_end.store(0);
    b.job = bf.rq.fate;
    const bool dem = s.prio && (bf.rq.left || bf.rq.dem);  // the engine waits for it: a demand read, a promoted prefetch
    {
        // GDEC {
        //G std::lock_guard<std::mutex> lk(s.mu);
        std::lock_guard<std::mutex> lk(g.mu);
        // GDEC }
        // GDEC {
        //G if (s.stats) s.qlen[std::min<size_t>((s.qd.size() + (dem ? 0 : s.q.size())) / std::max(n, 1), 63)]++;  // pieces waiting ahead of this one
        if (s.stats) s.qlen[std::min<size_t>((g.qd.size() + (dem ? 0 : g.q.size())) / std::max(n, 1), 63)]++;  // pieces waiting ahead of this one
        // GDEC }
        // GDEC {
        //G std::deque<EntWork> &q = dem ? s.qd : s.q;
        std::deque<GdecWork> &q = dem ? g.qd : g.q;
        // GDEC }
        // GDEC {
        //G for (int k = 0; k < n; k++) q.push_back({&b, b.h.nsub * k / n, b.h.nsub * (k + 1) / n});
        for (int k = 0; k < n; k++) q.push_back({&b, b.h.nsub * k / n, b.h.nsub * (k + 1) / n, nr});
        g.nq.fetch_add(n, std::memory_order_release);
        // GDEC }
    }
    // GDEC {
    //G s.cv.notify_all();
    g.cv.notify_all();
    // GDEC }
    s.n_dec.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// Only the x64 reader selected at thread creation for kc10 calls these hooks.
int gdec_kc11_pack(GdecStore &g, const Piece &pc, const uint8_t *src, int max_blocks, cudaStream_t st, const uint8_t *host = nullptr,
                   const uint32_t *entropy_gt = nullptr) {
    uint8_t *mb;
    uint32_t first;
    const int p = kc11_p7_place(g,pc,mb,first);
    const auto &s = *g.ent;
    const auto &ix = *g.landing;
    const int f = pc.fd >= 0 && size_t(pc.fd) < s.fd2file.size() ? s.fd2file[pc.fd] : -1;
    uint64_t e = pc.off/s.stride;
    if (f < 0 || size_t(f) >= s.paths.size() || e >= s.experts) return cudaErrorInvalidValue;
    const auto *meta = ix.index + f*ix.per_file + ix.at[p] + e*ix.stride[p];
    if (entropy_gt) return stbl_kc14_fused(src,entropy_gt,mb,meta,g.p7_rows[p],1<<s.seg_lgk[p],
                                           s.seg_lgk[p],first,pc.bytes,g.p7_ecap[p],max_blocks,st);
    auto pack = src ? stbl_kc11_pack : stbl_kc11_pack_host;
    return pack(src ? src : host,mb,meta,g.p7_rows[p],1<<s.seg_lgk[p],
                          first,pc.bytes,g.p7_ecap[p],max_blocks,st);
}

int kc11_land(Reader *m, const Uring::Buf &bf) {
    auto &g = *m->gdec;
    const int i = int(&bf-m->ur->b.data());
    const Piece &pc = bf.rq.pc;
    bool raw = bf.src[0] != g.buf[i].dec;
    const uint8_t *src = raw ? stbl_gdec_devptr(bf.stage) : g.gb[i].ddec;
    if (raw && src) src += bf.src[0]-bf.stage;
    int e = gdec_kc11_pack(g,pc,src,g.sms,bf.st,bf.src[0]);
    if (!e && pc.sbytes) e = cudaMemcpyAsync(pc.sdst,bf.src[1],pc.sbytes,cudaMemcpyHostToDevice,bf.st);
    if (!e) e = cudaEventRecord(bf.ev,bf.st);
    if (e) {
        cudaStreamSynchronize(bf.st);  // do not recycle a source while queued work still owns it
        fprintf(stderr,"kc10: CPU landing piece %llu: %s\n",(unsigned long long)pc.off,cudaGetErrorString((cudaError_t)e));
        ++g.n_p7_fail;
        return e;
    }
    if (raw) ++g.n_p7_raw; else ++g.n_p7_pack;
    return 0;
}

void kc11_launch(Reader *m, GdecStore &g, int64_t now, int ov) {
    Uring &u = *m->ur;
    int idx[64], n = 0;
    for (int i = 0; i < (int)u.b.size() && n < 64; i++)
        if (u.b[i].state == 6 && g.gb[i].gpu && !g.gb[i].t_launch && (g.gb[i].dest == 2) == !!ov) idx[n++] = i;
    if (!n) return;
    // Bound the intermediate active set to 8 MiB per decode launch.
    constexpr int chunk = 4;
    const int cap = ov && g.ov.sms[g.ov.pick] > 0 ? g.ov.sms[g.ov.pick] : g.sms;
    for (int start = 0; start < n; start += chunk) {
        const int count = std::min(chunk,n-start);
        const uint8_t *in[chunk];
        uint8_t *out[chunk], lgk[chunk];
        uint32_t tab[chunk];
        bool fused = g.fused_count && cap > 0;
        int e = 0;
        for (int k = 0; k < count; ++k) {
            const int i = idx[start+k];
            const auto &bf = u.b[i];
            const auto &x = g.gb[i];
            in[k] = x.din ? x.din + (bf.src[0]-bf.stage) : nullptr;
            out[k] = const_cast<uint8_t *>(x.ddec);
            lgk[k] = x.lgk; tab[k] = x.table;
            fused &= (lgk[k] == 11 || lgk[k] == 12) && bf.rq.pc.bytes == ent::kPiece;
            if (!in[k]) e = cudaErrorInvalidValue;
        }
        if (!m->cc_fd.empty()) {
            static thread_local bool seen[2][chunk+1]{};
            if (!seen[ov][count]) {
                seen[ov][count] = true;
                fprintf(stderr,"kc10: reader batch %d ov %d pack_cap %d hold %d land %d\n",count,ov,cap,g.hold,fused ? 1 : 2);
            }
        }
        void *st = nullptr;
        if (!e && !g.off) {
            if (fused) {
                st = g.fused_streams[g.fused_next];
                g.fused_next = (g.fused_next+1) % g.fused_count;
            } else {
                for (int k = 0; k < count; ++k) if (!out[k]) e = cudaErrorInvalidValue;
                if (!e) e = stbl_gdec_launch(g.dev,count,in,out,tab,lgk,ov,&st);
            }
        }
        cudaStream_t stream = (cudaStream_t)st;
        int accepted = 0;
        while (!e && !g.off && accepted < count) {
            const int i = idx[start+accepted];
            auto &bf = u.b[i];
            const Piece &pc = bf.rq.pc;
            const uint32_t *gt = fused ? g.fused_gt+size_t(tab[accepted])*2048 : nullptr;
            e = gdec_kc11_pack(g,pc,fused ? in[accepted] : out[accepted],cap,stream,nullptr,gt);
            if (!e && pc.sbytes) e = cudaMemcpyAsync(pc.sdst,pc.shost,pc.sbytes,cudaMemcpyHostToDevice,stream);
            if (!e) e = cudaEventRecord(bf.ev,stream);
            if (e) break;
            bf.state = 2; g.gb[i].t_launch = now;
            kc11_h(g,0,now-g.gb[i].t_read);
            ++accepted;
        }
        g.n_p7_gpu += accepted;
        g.n_launched += accepted;
        if (accepted) g.n_launches += fused ? accepted : 1;
        if (accepted == count) continue;
        if (e) fprintf(stderr,"kc10: GPU landing (%s); retry outstanding pieces on CPU\n",cudaGetErrorString((cudaError_t)e));
        g.off = true;
        // Already-recorded events own the successful prefix. Drain any work on
        // the remaining buffers before the CPU can overwrite or recycle them.
        const bool drained = !stream || cudaStreamSynchronize(stream) == cudaSuccess;
        for (int j = accepted; j < count; ++j) {
            const int i = idx[start+j];
            auto &bf = u.b[i];
            g.gb[i].gpu = false; --g.held; ++g.n_fail;
            if (drained && kc11_start(m,g,i,bf)) bf.state = 5;
            else { done(m->native,bf.rq,false); bf.state = 0; }
        }
    }
}

bool kc11_back(Reader *m, const Piece &pc, uint8_t *out) {
    auto &g = *m->gdec;
    uint8_t *mb;
    uint32_t first;
    int p = kc11_p7_place(g,pc,mb,first);
    return !stbl_kc11_back(mb,out,g.p7_rows[p],1<<g.ent->seg_lgk[p],first,pc.bytes);
}


KC11_PRIVATE bool kc11_cache_check(Reader *, const Piece &, const uint8_t *, const EntBuf *);
#include "gdec_reader.cuh"
#undef KC11_PRIVATE
