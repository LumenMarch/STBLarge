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
    int seq = 0;             // its sequence slot (0: the load's; stbl_conc's others)
    int64_t rows_max = 0;    // rows its range holds (P_max / per + 1)
    std::vector<int> gr;     // the donor granules mapped at its range's start, in order
    void **dst = nullptr;    // where the engine puts its base (the recipe's field)
};

enum : int8_t { kGranHome = 0, kGranArray = 1, kGranGone = 2 };  // in the cache's range; at an array's; given to the system

struct KvBlock {
    uint64_t G = 2 << 20, slot_bytes = 0, d0 = 0;  // granule bytes; slot bytes; the donor zone's offset in the cache's range
    int slots = 0, ng = 0;                          // the cache's slots; the donor zone's granules
    int64_t margin = 1024, step = 1024;             // positions granted ahead of pos; at least this many more per grant
    int64_t cap = 0, pmax = 0;                      // the load's cap (model, --ctx); the longest context now
    double host_bpp = 0;                            // host bytes per position given back to the system as positions grow
    int64_t host_hw = 0;                            // the highest position the host memory was given for
    double host_owed = 0;                           // bytes of it not yet a whole granule
    std::vector<KvArr> a;
    std::vector<int8_t> gst;                        // per donor granule
    std::vector<char> dead;                         // per slot
    std::vector<int> pool;                          // granules at home whose slot is dead: moved first

    int64_t rows_for(const KvArr &x, int64_t pos) const { return std::min<int64_t>(x.rows_max, pos / x.per + 1); }
    int64_t gran_for(const KvArr &x, int64_t rows) const { return (int64_t)((rows * x.row_bytes + G - 1) / G); }
    int64_t granted(const KvArr &x) const { return std::min<int64_t>(x.rows_max, (int64_t)((uint64_t)x.gr.size() * G / x.row_bytes)); }
    void slots_of(int g, int &lo, int &hi) const {  // the slots granule g overlaps: [lo, hi)
        const uint64_t b0 = d0 + (uint64_t)g * G, b1 = b0 + G;
        lo = (int)std::min<uint64_t>(slots, b0 / slot_bytes), hi = (int)std::min<uint64_t>(slots, (b1 + slot_bytes - 1) / slot_bytes);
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
    std::vector<int> kill;                        // slots newly dead
    std::vector<std::pair<int, int>> moves;       // (granule, array index)
    std::vector<int> gone;                        // granules given to the system
};

// Granules needed for P positions of every sequence's arrays and the host memory for P.
inline int64_t kvb_need(const KvBlock &k, int64_t P) {
    int64_t n = 0;
    for (const KvArr &x : k.a) n += k.gran_for(x, k.rows_for(x, P + k.margin));
    return n + (int64_t)((k.host_bpp * (double)P + k.G - 1) / k.G);
}

// The longest context every sequence can reach with the donor granules not given away: min(cap, the largest P that fits).
inline int64_t kvb_pmax(const KvBlock &k) {
    int64_t usable = 0;
    for (int8_t s : k.gst) usable += s != kGranGone;
    usable += (int64_t)(k.host_hw * k.host_bpp / k.G);  // granules already given for the host count as used, not as gone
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
inline int kvb_take(KvBlock &k, KvPlan &p) {
    if (k.pool.empty()) {
        int g = k.ng - 1;
        while (g >= 0 && k.gst[g] != kGranHome) g--;
        if (g < 0) return -1;
        int lo, hi;
        k.slots_of(g, lo, hi);
        for (int s = lo; s < hi; s++)
            if (!k.dead[s]) k.dead[s] = 1, p.kill.push_back(s);
        kvb_repool(k);
        if (k.pool.empty()) {  // a granule past the last slot (the zone's tail): no slot to kill
            k.pool.push_back(g);
        }
    }
    const int g = k.pool.front();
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
    const KvBlock keep = k;
    bool any = false;
    for (const KvArr &x : k.a) any |= x.seq == seq && k.granted(x) < k.rows_for(x, pos + k.margin);
    if (pos > k.host_hw) any = true;
    if (!any) return p;
    for (size_t i = 0; i < k.a.size(); i++) {
        KvArr &x = k.a[i];
        if (x.seq != seq || k.granted(x) >= k.rows_for(x, pos + k.margin)) continue;
        const int64_t want = k.gran_for(x, k.rows_for(x, std::min(pos + k.step, k.pmax) + k.margin));
        while ((int64_t)x.gr.size() < want) {
            const int g = kvb_take(k, p);
            if (g < 0) {
                k = keep;
                p = KvPlan();
                p.ok = false;
                return p;
            }
            k.gst[g] = kGranArray, x.gr.push_back(g), p.moves.push_back({g, (int)i});
        }
    }
    if (pos > k.host_hw) {
        k.host_owed += (pos - k.host_hw) * k.host_bpp;
        k.host_hw = pos;
        while (k.host_owed >= (double)k.G) {
            const int g = kvb_take(k, p);
            if (g < 0) break;  // the host's share is a safety allowance: none left is not an error
            k.gst[g] = kGranGone, p.gone.push_back(g);
            k.host_owed -= (double)k.G;
        }
    }
    return p;
}

// stbl_reset of sequence seq: its arrays keep the margin's granules; the rest go home. Returns the slots that come back.
inline std::vector<int> kvb_reset(KvBlock &k, int seq) {
    for (KvArr &x : k.a) {
        if (x.seq != seq) continue;
        const int64_t keep = k.gran_for(x, k.rows_for(x, k.margin));
        while ((int64_t)x.gr.size() > keep) k.gst[x.gr.back()] = kGranHome, x.gr.pop_back();
    }
    std::vector<int> back;
    for (int s = 0; s < k.slots; s++) {
        if (k.dead[s] && k.all_home(s)) k.dead[s] = 0, back.push_back(s);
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

// The invariants (the unit test checks them after every step).
inline const char *kvb_check(const KvBlock &k) {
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
    return nullptr;
}
