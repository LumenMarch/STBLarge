// STBL_KV_GROW (default 1; 0: every per-position array allocated whole for ctx at load, as before): the dynamic context's
// bookkeeping. The engine takes its memory once, at load: the expert cache's block (MemAvailable less the headroom and
// --reserve). The block's top part, the donor zone, is mapped in granules (one cuMemCreate of G bytes each, 2 MiB on GB10),
// back to back after the rest, so a slot's address stays `ec.mem + slot * slot_bytes`. Each per-position array (KV, index keys,
// group keys, RoPE tables, a strided buffer's rows: row r of array k belongs to positions r * per .. r * per + per - 1) has its
// own reserved address range for P_max positions, fixed at load, so a kernel's `base + row * row_bytes` never changes. Growing
// moves donor granules from the cache's range to the end of the arrays' (cuMemUnmap there, cuMemMap here: the physical memory
// never leaves the engine); a slot any of whose granules is not in the cache's range is dead (its expert evicted first, at a
// safe point). The host memory that grows with the sequence is given back to the system out of the donor zone as positions
// pass their high-water mark (giving back is safe; nothing is ever asked back). A reset maps an array's granules past the
// margin back home, and the slots whose granules are all home come back.
//
// This header is the policy, free of CUDA and of the engine (a host-only unit test covers it). Not a compile unit:
// stbl/model.cu includes it inside the anonymous namespace; it needs <stdint.h>, <algorithm> and <vector> before it.
#pragma once

struct KvArr {
    uint64_t row_bytes = 0;  // bytes per row
    int per = 1;             // positions per row
    int seq = 0;             // its sequence slot (0: the load's; stbl_conc's others); -1: shared by all (a RoPE table, a
                             // forward's score rows): grown with whichever sequence asks, never copied, reset or dropped per sequence
    int64_t rows_max = 0;    // rows its range holds (P_max / per + 1)
    std::vector<int> gr;     // the donor granules mapped at its range's start, in order
    void **dst = nullptr;    // where the engine puts its base (the recipe's field)
};

enum : int8_t { kGranHome = 0, kGranArray = 1, kGranGone = 2 };  // in the cache's range; at an array's; given to the system
enum : int8_t { kBandMapped = 0, kBandLent = 1, kBandGone = 2 };  // in the cache; unmapped for a lease; given back for good

// A lease (stbl_mem_borrow): the bands unmapped for it; once returned, the ones still waiting for the water gate.
struct KvLease {
    int64_t id = 0;
    bool lng = false;                  // held for long (a vision tower open until it closes) or for a request
    bool returning = false;
    int64_t avail_before = 0;          // MemAvailable when it was lent (the water gate's line: kvb_take_back)
    int64_t moved_at = 0;              // KvBlock::moved then, less its own bands mapped back since
    std::vector<int> bands, pending;
};

struct KvBlock {
    uint64_t G = 2 << 20, slot_bytes = 0, d0 = 0;  // granule bytes; slot bytes; the donor zone's offset in the cache's range
    int slots = 0, ng = 0;                          // the cache's slots; the donor zone's granules
    int64_t margin = 1024, step = 1024;             // positions granted ahead of pos; at least this many more per grant
    int64_t cap = 0, pmax = 0;                      // the load's cap (model, --ctx); the longest context now
    double host_bpp = 0;                            // host bytes per position given back to the system as positions grow
    std::vector<int64_t> host_hw;                   // per sequence: the highest position the host memory was given for (each
                                                    // sequence's host buffers grow with its own positions)
    double host_owed = 0;                           // bytes of it not yet a whole granule
    std::vector<KvArr> a;
    std::vector<int8_t> gst;                        // per donor granule
    std::vector<char> dead;                         // per slot
    std::vector<int> pool;                          // granules at home whose slot is dead: moved first
    // the bulk [0, d0): bands of B bytes (the last one shorter), lent to the caller for a while (stbl_mem_borrow) or given
    // back for good (the running memory guard)
    uint64_t B = 128ull << 20;
    int nbd = 0;                                    // bands over the bulk
    std::vector<int8_t> bst;                        // per band: kBandMapped, kBandLent, kBandGone
    int floor_slots = 0;                            // live slots never below this (design §4.2)
    int64_t reserve = 0;                            // --reserve (bytes): a band is taken back only above reserve + 1 GiB
    std::vector<KvLease> leases;
    int64_t next_lease = 1;
    int64_t moved = 0;                              // bytes the leases have unmapped, less those mapped back: the engine's own
                                                    // change to MemAvailable
    std::vector<char> busy;                         // per slot, set by the engine before a grant (empty: none busy)

    uint64_t band_len(int b) const { return std::min<uint64_t>(B, d0 - (uint64_t)b * B); }
    void bands_of(int s, int &lo, int &hi) const {  // the bulk bands slot s overlaps: [lo, hi)
        const uint64_t s0 = (uint64_t)s * slot_bytes, s1 = std::min<uint64_t>(s0 + slot_bytes, d0);
        lo = hi = 0;
        if (s0 >= d0) return;
        lo = (int)(s0 / B), hi = (int)std::min<uint64_t>(nbd, (s1 + B - 1) / B);
    }
    bool bands_ok(int s) const {
        int lo, hi;
        bands_of(s, lo, hi);
        for (int b = lo; b < hi; b++)
            if (bst[b] != kBandMapped) return false;
        return true;
    }
    bool usable(int s) const { return !dead[s] && bands_ok(s); }  // can hold an expert now

    int64_t rows_for(const KvArr &x, int64_t pos) const { return std::min<int64_t>(x.rows_max, pos / x.per + 1); }
    int64_t gran_for(const KvArr &x, int64_t rows) const { return (int64_t)((rows * x.row_bytes + G - 1) / G); }
    int64_t granted(const KvArr &x) const { return std::min<int64_t>(x.rows_max, (int64_t)((uint64_t)x.gr.size() * G / x.row_bytes)); }
    void slots_of(int g, int &lo, int &hi) const {  // the slots granule g overlaps: [lo, hi)
        const uint64_t b0 = d0 + (uint64_t)g * G, b1 = b0 + G;
        lo = (int)std::min<uint64_t>(slots, b0 / slot_bytes), hi = (int)std::min<uint64_t>(slots, (b1 + slot_bytes - 1) / slot_bytes);
    }
    bool floor_gran(int g) const {  // granule g overlaps one of the lowest floor_slots slots (never moved nor given away)
        int lo, hi;
        slots_of(g, lo, hi);
        return lo < floor_slots;
    }
    void grans_of(int s, int &lo, int &hi) const {  // the donor granules slot s overlaps: [lo, hi)
        const uint64_t s0 = (uint64_t)s * slot_bytes, s1 = s0 + slot_bytes;
        lo = hi = 0;
        if (s1 <= d0) return;
        lo = (int)(s0 > d0 ? (s0 - d0) / G : 0), hi = (int)std::min<uint64_t>(ng, (s1 - d0 + G - 1) / G);
    }
    bool all_home(int s) const {
        int lo, hi;
        grans_of(s, lo, hi);
        for (int g = lo; g < hi; g++)
            if (gst[g] != kGranHome) return false;
        return true;
    }
};

// What a grant or a give-back does, for the engine to carry out at a safe point in this order: evict `kill` (their experts,
// after the reads and the GPU are done), unmap `moves` from the cache's range and map them at the arrays' ends (then zero
// them), unmap and release `gone`.
struct KvPlan {
    bool ok = true;
    bool wait = false;                            // not ok only because granules touch busy slots: retry once the reads land
    bool pool = false;                            // not ok because the granules are all held (other sequences, the host): the
                                                  // pool is full below this sequence's P_max (several sequences only)
    int seq = -1;                                 // kvb_grant_batch's refusal: the sequence refused
    std::vector<int> kill;                        // slots newly dead
    std::vector<std::pair<int, int>> moves;       // (granule, array index)
    std::vector<int> gone;                        // granules given to the system
};

// Granules needed for P positions of one sequence's arrays (sequence 0's: every sequence has the same arrays) and the host memory
// for P.
inline int64_t kvb_need(const KvBlock &k, int64_t P) {
    int64_t n = 0;
    for (const KvArr &x : k.a)
        if (x.seq == 0 || x.seq == -1) n += k.gran_for(x, k.rows_for(x, P + k.margin));
    return n + (int64_t)((k.host_bpp * (double)P + k.G - 1) / k.G);
}

// The longest context one sequence can reach alone with the donor granules not given away: min(cap, the largest P that fits).
// With several sequences (stbl_conc) they share the granules: a sequence may be refused below it (KvPlan::pool) while the others
// hold them.
inline int64_t kvb_pmax(const KvBlock &k) {
    int64_t usable = 0;
    for (int g = 0; g < k.ng; g++) usable += k.gst[g] != kGranGone && !k.floor_gran(g);
    usable += (int64_t)((k.host_hw.empty() ? 0 : k.host_hw[0]) * k.host_bpp / k.G);  // sequence 0's host granules: used, not gone
    int64_t lo = 0, hi = k.cap;
    if (kvb_need(k, 0) > usable) return 0;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (kvb_need(k, mid) <= usable) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// Load: the donor zone of `ng` granules from offset d0; the arrays pushed; their rows for cap positions.
inline int64_t kvb_open(KvBlock &k) {
    k.gst.assign(k.ng, kGranHome);
    k.dead.assign(k.slots, 0);
    k.pool.clear();
    k.nbd = (int)((k.d0 + k.B - 1) / k.B);
    k.bst.assign(k.nbd, kBandMapped);
    k.leases.clear();
    for (KvArr &x : k.a) x.rows_max = k.cap / x.per + 1, x.gr.clear();
    return k.pmax = kvb_pmax(k);
}

inline void kvb_repool(KvBlock &k) {
    k.pool.clear();
    for (int g = 0; g < k.ng; g++) {
        if (k.gst[g] != kGranHome) continue;
        int lo, hi;
        k.slots_of(g, lo, hi);
        for (int s = lo; s < hi; s++)
            if (k.dead[s]) {
                k.pool.push_back(g);
                break;
            }
    }
    std::sort(k.pool.begin(), k.pool.end(), std::greater<int>());  // the top first: a dead slot drains before the next dies
}

// One granule to move or give away: from the pool, else the slot holding the topmost home granule dies and its home granules
// join the pool. -1: none left.
// Whether granule g touches a busy slot (k.busy, set by the engine before a grant: slots in no list, as an abandoned prefetch
// still being read or a failed read's slot, STBL_WAVE's pins, a cluster worker's promised experts; mg_shrink's kSlotBusy).
inline bool kvb_touches_busy(const KvBlock &k, int g) {
    if (k.busy.empty()) return false;
    int lo, hi;
    k.slots_of(g, lo, hi);
    for (int s = lo; s < hi; s++)
        if (k.busy[s]) return true;
    return false;
}

inline int kvb_take(KvBlock &k, KvPlan &p) {
    auto first_free = [&]() {
        for (size_t i = 0; i < k.pool.size(); i++)
            if (!kvb_touches_busy(k, k.pool[i]) && !k.floor_gran(k.pool[i])) return (int)i;
        return -1;
    };
    if (first_free() < 0) {
        int g = k.ng - 1;
        while (g >= 0 && (k.gst[g] != kGranHome || kvb_touches_busy(k, g) || k.floor_gran(g))) g--;
        if (g < 0) return -1;
        int lo, hi;
        k.slots_of(g, lo, hi);
        for (int s = lo; s < hi; s++)
            if (!k.dead[s]) k.dead[s] = 1, p.kill.push_back(s);
        kvb_repool(k);
        if (std::find(k.pool.begin(), k.pool.end(), g) == k.pool.end())  // a granule past the last slot (the zone's tail)
            k.pool.push_back(g);
    }
    const int at = first_free();
    if (at < 0) return -1;
    const int g = k.pool[at];
    int lo, hi;  // a granule across two slots: the lower one dies too (its other granules join the pool)
    k.slots_of(g, lo, hi);
    bool more = false;
    for (int s = lo; s < hi; s++)
        if (!k.dead[s]) k.dead[s] = 1, p.kill.push_back(s), more = true;
    if (more) kvb_repool(k);
    k.pool.erase(std::find(k.pool.begin(), k.pool.end(), g));
    return g;
}

// A grant for sequence seq before a forward that writes positions below `pos`. ok false (nothing changes): pos is past P_max.
inline KvPlan kvb_grant(KvBlock &k, int seq, int64_t pos) {
    KvPlan p;
    if (pos > k.pmax) {
        p.ok = false;
        return p;
    }
    if ((int)k.host_hw.size() <= seq) k.host_hw.resize(seq + 1, 0);
    const KvBlock keep = k;
    auto mine = [&](const KvArr &x) { return x.seq == seq || x.seq == -1; };  // the sequence's arrays and the shared ones
    bool any = false;
    int64_t need = 0;  // granules the least grant (pos + margin) takes
    for (const KvArr &x : k.a)
        if (mine(x)) {
            any |= k.granted(x) < k.rows_for(x, pos + k.margin);
            need += std::max<int64_t>(0, k.gran_for(x, k.rows_for(x, pos + k.margin)) - (int64_t)x.gr.size());
        }
    if (pos > k.host_hw[seq]) any = true;
    need += (int64_t)((k.host_owed + (double)std::max<int64_t>(0, pos - k.host_hw[seq]) * k.host_bpp) / (double)k.G);  // the host's
    if (!any) return p;
    // every array of it up to pos + step (fewer grants later), or, when the granules do not reach that far, up to pos only
    for (const int64_t ahead : {k.step, (int64_t)0}) {
        bool short_of = false;
        for (size_t i = 0; i < k.a.size() && !short_of; i++) {
            KvArr &x = k.a[i];
            if (!mine(x)) continue;
            const int64_t want = k.gran_for(x, k.rows_for(x, std::min(pos + ahead, k.pmax) + k.margin));
            while ((int64_t)x.gr.size() < want) {
                const int g = kvb_take(k, p);
                if (g < 0) {
                    short_of = true;
                    break;
                }
                k.gst[g] = kGranArray, x.gr.push_back(g), p.moves.push_back({g, (int)i});
            }
        }
        if (!short_of && pos > k.host_hw[seq]) {  // the host memory for the new positions: given to the system, as owed
            k.host_owed += (pos - k.host_hw[seq]) * k.host_bpp;
            k.host_hw[seq] = pos;
            while (k.host_owed >= (double)k.G) {
                const int g = kvb_take(k, p);
                if (g < 0) {  // counted in P_max like the arrays: not skipped (a batch's outcome would hang on its order)
                    short_of = true;
                    break;
                }
                k.gst[g] = kGranGone, p.gone.push_back(g);
                k.host_owed -= (double)k.G;
            }
        }
        if (!short_of) break;
        k = keep;
        p = KvPlan();
        if (ahead == 0) {
            // enough granules home but some touch a busy slot (a read still landing): the engine waits for those reads and asks
            // again; fewer home than the least grant needs: the pool is full (other sequences hold them)
            int64_t home = 0;
            for (int g = 0; g < k.ng; g++) home += k.gst[g] == kGranHome && !k.floor_gran(g);
            p.ok = false, p.wait = home >= need, p.pool = home < need;
            return p;
        }
    }
    return p;
}

// A batched step (stbl_conc: every sequence in one forward): all the grants or none. The sequences' arrays up to pos + step,
// or, when the granules do not reach that far for all of them, every one up to pos only (no sequence's step starving a later
// one's pos). Not ok: nothing changes; seq is the sequence refused, wait / pool as kvb_grant's.
inline KvPlan kvb_grant_batch(KvBlock &k, const std::vector<std::pair<int, int64_t>> &req) {
    const KvBlock keep = k;
    const int64_t step = k.step;
    KvPlan bad;
    for (const int64_t s : {step, (int64_t)0}) {
        k.step = s;
        KvPlan all;
        bool ok = true;
        for (const auto &[seq, pos] : req) {
            KvPlan p = kvb_grant(k, seq, pos);
            if (!p.ok) {
                bad = p, bad.seq = seq, ok = false;
                break;
            }
            all.kill.insert(all.kill.end(), p.kill.begin(), p.kill.end());
            all.moves.insert(all.moves.end(), p.moves.begin(), p.moves.end());
            all.gone.insert(all.gone.end(), p.gone.begin(), p.gone.end());
        }
        k.step = step;
        if (ok) return all;
        k = keep;
    }
    return bad;
}

// stbl_reset of sequence seq: its arrays keep the margin's granules; the rest go home. Returns the slots that come back.
// stbl_conc opens sequence `seq`: its arrays, the same as sequence 0's, with no granules yet (each its own reserved range).
inline void kvb_add_seq(KvBlock &k, int seq) {
    std::vector<KvArr> add;
    for (const KvArr &x : k.a)
        if (x.seq == 0) {
            KvArr y = x;
            y.seq = seq, y.gr.clear(), y.dst = nullptr;
            add.push_back(y);
        }
    k.a.insert(k.a.end(), add.begin(), add.end());
}

inline std::vector<int> kvb_reset(KvBlock &k, int seq);

// A sequence closed (stbl_conc's slot given up): its granules go home, its arrays go. Returns the slots that come back.
inline std::vector<int> kvb_drop_seq(KvBlock &k, int seq) {
    for (KvArr &x : k.a)
        if (x.seq == seq)
            while (!x.gr.empty()) k.gst[x.gr.back()] = kGranHome, x.gr.pop_back();
    k.a.erase(std::remove_if(k.a.begin(), k.a.end(), [&](const KvArr &x) { return x.seq == seq; }), k.a.end());
    return kvb_reset(k, seq);  // (no arrays of it left: only revives the slots and refills the pool)
}

inline std::vector<int> kvb_reset(KvBlock &k, int seq) {
    for (KvArr &x : k.a) {
        if (x.seq != seq) continue;
        const int64_t keep = k.gran_for(x, k.rows_for(x, k.margin));
        while ((int64_t)x.gr.size() > keep) k.gst[x.gr.back()] = kGranHome, x.gr.pop_back();
    }
    std::vector<int> back;
    for (int s = 0; s < k.slots; s++) {
        if (k.dead[s] && k.all_home(s)) {
            k.dead[s] = 0;
            if (k.bands_ok(s)) back.push_back(s);  // a slot still in a lent or given-back band stays out of the free list
        }
    }
    kvb_repool(k);
    return back;
}

// The running memory guard gives `n` granules back (home ones only: never an array's); P_max shrinks for good.
inline KvPlan kvb_give_back(KvBlock &k, int n) {
    KvPlan p;
    for (int i = 0; i < n; i++) {
        const int g = kvb_take(k, p);
        if (g < 0) break;
        k.gst[g] = kGranGone, p.gone.push_back(g);
    }
    k.pmax = kvb_pmax(k);
    return p;
}

// ---- leases of bulk bands (stbl_mem_borrow / stbl_mem_return)

inline int kvb_live(const KvBlock &k) {
    int n = 0;
    for (int s = 0; s < k.slots; s++) n += k.usable(s);
    return n;
}

// The bands a lease of `bytes` would take, coldest first: mapped bands with no busy slot (busy[s]: pinned, borrowed by the
// prefill, being read), cost = the warmth of the usable slots it would take; stops at the floor. Returns them (possibly fewer
// bytes than asked: the caller sees the sum).
inline std::vector<int> kvb_pick_lend(const KvBlock &k, uint64_t bytes, const std::vector<float> &warm, const std::vector<char> &busy) {
    std::vector<std::pair<double, int>> c;
    for (int b = 0; b < k.nbd; b++) {
        if (k.bst[b] != kBandMapped) continue;
        const int s0 = (int)((uint64_t)b * k.B / k.slot_bytes);
        const int s1 = (int)std::min<uint64_t>(k.slots, ((uint64_t)b * k.B + k.band_len(b) + k.slot_bytes - 1) / k.slot_bytes);
        double cost = 0;
        bool ok = true;
        for (int s = s0; s < s1 && ok; s++) {
            if (s < k.floor_slots || (!busy.empty() && busy[s])) ok = false;  // the lowest floor_slots slots are never lent
            else if (k.usable(s)) cost += warm[s] + 1e-3;
        }
        if (ok) c.push_back({cost, b});
    }
    std::sort(c.begin(), c.end());
    KvBlock t = k;  // to count the live slots as bands go
    std::vector<int> got;
    uint64_t sum = 0;
    int live = kvb_live(t);
    for (auto [cost, b] : c) {
        if (sum >= bytes) break;
        t.bst[b] = kBandLent;
        const int after = kvb_live(t);
        if (after < k.floor_slots) {
            t.bst[b] = kBandMapped;
            continue;
        }
        live = after, got.push_back(b), sum += k.band_len(b);
    }
    (void)live;
    return got;
}

inline uint64_t kvb_lendable(const KvBlock &k, const std::vector<float> &warm, const std::vector<char> &busy) {
    uint64_t sum = 0;
    for (int b : kvb_pick_lend(k, ~0ull, warm, busy)) sum += k.band_len(b);
    return sum;
}

// A lease of at least `bytes` (whole bands) or nothing. kill: the slots it takes (their experts evicted before the unmap).
inline int64_t kvb_borrow(KvBlock &k, uint64_t bytes, bool lng, int64_t avail_now, const std::vector<float> &warm,
                          const std::vector<char> &busy, std::vector<int> &kill) {
    kill.clear();
    const std::vector<int> bands = kvb_pick_lend(k, bytes, warm, busy);
    uint64_t sum = 0;
    for (int b : bands) sum += k.band_len(b);
    if (sum < bytes || bytes == 0) return -1;
    std::vector<char> was(k.slots);
    for (int s = 0; s < k.slots; s++) was[s] = k.usable(s);
    for (int b : bands) k.bst[b] = kBandLent;
    for (int s = 0; s < k.slots; s++)
        if (was[s] && !k.usable(s)) kill.push_back(s);
    KvLease l;
    k.moved += (int64_t)sum;
    l.id = k.next_lease++, l.lng = lng, l.avail_before = avail_now, l.moved_at = k.moved, l.bands = bands;
    k.leases.push_back(l);
    return l.id;
}

// Maps a lease's waiting bands back while the water gate allows (avail: MemAvailable now, lowered by each band mapped).
// back: the slots usable again (empty). Returns the bands still waiting. The line: MemAvailable at the lease's making, moved by
// what the engine itself has unmapped or mapped back since (other leases), less 64 MiB, never under reserve + 1 GiB (as
// core/lend.cu cb_take_back).
inline size_t kvb_take_back(KvBlock &k, KvLease &l, int64_t &avail, std::vector<int> &back) {
    std::vector<char> was(k.slots);
    for (int s = 0; s < k.slots; s++) was[s] = k.usable(s);
    const int64_t line = std::max<int64_t>(l.avail_before + (k.moved - l.moved_at) - (64ll << 20), k.reserve + (1ll << 30));
    std::vector<int> still;
    for (int b : l.pending) {
        const int64_t len = (int64_t)k.band_len(b);
        if (avail - len >= line) k.bst[b] = kBandMapped, avail -= len, k.moved -= len, l.moved_at -= len;
        else still.push_back(b);
    }
    l.pending = still;
    l.bands = still;  // the bands mapped back are the cache's again: a later lease may take them
    for (int s = 0; s < k.slots; s++)
        if (!was[s] && k.usable(s)) back.push_back(s);
    return still.size();
}

// stbl_mem_return: 0 all back, 1 some bands wait (stbl_mem_poll takes them later), -1 no such lease.
inline int kvb_return(KvBlock &k, int64_t id, int64_t &avail, std::vector<int> &back) {
    back.clear();
    for (size_t i = 0; i < k.leases.size(); i++) {
        KvLease &l = k.leases[i];
        if (l.id != id || l.returning) continue;
        l.returning = true, l.pending = l.bands;
        if (!kvb_take_back(k, l, avail, back)) {
            k.leases.erase(k.leases.begin() + i);
            return 0;
        }
        return 1;
    }
    return -1;
}

// At a safe point while some returned lease still waits.
inline void kvb_poll_returns(KvBlock &k, int64_t &avail, std::vector<int> &back) {
    back.clear();
    for (size_t i = 0; i < k.leases.size();) {
        KvLease &l = k.leases[i];
        if (l.returning && !kvb_take_back(k, l, avail, back)) k.leases.erase(k.leases.begin() + i);
        else i++;
    }
}

// The running memory guard judged the system short: bands still waiting to be taken back stay with the system for good.
inline int kvb_guard_cancel(KvBlock &k) {
    int n = 0;
    for (size_t i = 0; i < k.leases.size();) {
        KvLease &l = k.leases[i];
        if (!l.returning) {
            i++;
            continue;
        }
        for (int b : l.pending) k.bst[b] = kBandGone, n++;
        k.leases.erase(k.leases.begin() + i);
    }
    return n;
}

// The invariants (the unit test checks them after every step).
inline const char *kvb_check(const KvBlock &k) {
    for (int s = 0; s < std::min(k.floor_slots, k.slots); s++)
        if (!k.usable(s)) return "one of the lowest floor_slots slots not usable (lent, dead or given back)";
    if (k.host_owed >= (double)k.G) return "host memory owed for a whole granule not given (a grant skipped it)";
    std::vector<int> own(k.ng, -1);
    for (size_t i = 0; i < k.a.size(); i++)
        for (int g : k.a[i].gr) {
            if (g < 0 || g >= k.ng || k.gst[g] != kGranArray) return "an array's granule not marked as moved";
            if (own[g] >= 0) return "a granule in two arrays";
            own[g] = (int)i;
        }
    for (int g = 0; g < k.ng; g++)
        if (k.gst[g] == kGranArray && own[g] < 0) return "a moved granule in no array";
    std::vector<char> pooled(k.ng, 0);
    for (int g : k.pool) {
        if (k.gst[g] != kGranHome) return "a pooled granule not home";
        pooled[g] = 1;
    }
    for (int s = 0; s < k.slots; s++) {
        if (!k.dead[s] && !k.all_home(s)) return "a live slot with a granule away";
        if (!k.dead[s]) continue;
        int lo, hi;
        k.grans_of(s, lo, hi);
        for (int g = lo; g < hi; g++)
            if (k.gst[g] == kGranHome && !pooled[g]) return "a dead slot's home granule out of the pool";
    }
    for (const KvArr &x : k.a)
        if ((int64_t)x.gr.size() > k.gran_for(x, x.rows_max)) return "an array past its range";
    std::vector<int> of(k.nbd, 0);  // leases per band
    for (const KvLease &l : k.leases) {
        for (int b : l.bands) of[b]++;
        if (!l.returning && !l.pending.empty()) return "a lease not returned with bands waiting";
        for (int b : l.pending) {
            if (std::find(l.bands.begin(), l.bands.end(), b) == l.bands.end()) return "a waiting band not of its lease";
            if (k.bst[b] != kBandLent) return "a waiting band not unmapped";
        }
        for (int b : l.bands)
            if (k.bst[b] == kBandLent && l.returning && std::find(l.pending.begin(), l.pending.end(), b) == l.pending.end())
                return "a returned band left unmapped";
            else if (!l.returning && k.bst[b] != kBandLent) return "a lent band mapped";
    }
    for (int b = 0; b < k.nbd; b++) {
        if (of[b] > 1) return "a band in two leases";
        if (k.bst[b] == kBandLent && !of[b]) return "an unmapped band in no lease";
        if (k.bst[b] == kBandGone && of[b]) return "a band given back still in a lease";
    }
    return nullptr;
}
