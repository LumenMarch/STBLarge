// STBL_KV_GROW (default 1; 0: every per-position array allocated whole for ctx at load, as before): the dynamic context's
// bookkeeping. The expert cache's one allocation (the block) also holds the per-position arrays (KV, index keys, group keys,
// RoPE tables: row r of array k belongs to positions r * per .. r * per + per - 1). Each array has a fixed range of the block
// (its partition: rows_max rows from `at`), laid out at load and never moved, so a kernel's `base + row * row_bytes` and a slot's
// `ec.mem + slot * slot_bytes` both stay as they are. The rows of a partition not yet granted hold experts; growing grants more
// rows, and the slots that overlap granted rows are dead (in no free list, no LRU: the engine evicts their experts at a safe
// point first). Nothing is mapped, unmapped or asked of the system while the engine runs.
//
// This header is the policy, free of CUDA and of the engine (a host-only unit test covers it): the layout and the longest
// context (P_max), the slots a grant kills, the slots a reset revives, and which bands the running memory guard may give back
// (only bands touching no granted row; afterwards each array's room ends at the first band given back in its partition, and
// P_max with it: given-back memory is never asked back). Not a compile unit: stbl/model.cu includes it inside the anonymous
// namespace; it needs <stdint.h>, <algorithm> and <vector> before it.
#pragma once

struct KvArr {
    uint64_t row_bytes = 0;  // bytes per row
    int per = 1;             // positions per row (DeepSeek's ratio, the pooled keys' 4)
    int seq = 0;             // the sequence slot it belongs to (0: the load's; stbl_conc's others)
    uint64_t at = 0;         // its partition's offset in the block
    int64_t rows_max = 0;    // its partition's rows (P_max / per + 1)
    int64_t granted = 0;     // rows granted (zeroed, written by kernels; their slots dead)
    int64_t room = 0;        // rows it can still reach (rows_max, or less after the guard gave back a band of its partition)
    void **dst = nullptr;    // where the engine puts its base pointer (the recipe's field)
};

struct KvBlock {
    uint64_t bytes = 0, slot_bytes = 0;  // the block = slots * slot_bytes
    int slots = 0;
    uint64_t align = 256;                // a partition's start (cudaMalloc's alignment)
    int64_t margin = 1024;               // positions granted ahead of the position (kernels read rows a little past it)
    int64_t step = 1024;                 // positions a grant adds at least, beyond pos + margin
    int64_t pmax = 0;                    // the longest context of every sequence now
    std::vector<KvArr> a;
    std::vector<char> dead;              // per slot: overlaps a granted row
    std::vector<char> gone;              // per slot: in a band the guard gave back (never mapped again)
    uint64_t band = 0;                   // the guard's band bytes (0: no guard)
    std::vector<char> band_out;          // per band: given back

    int64_t rows_for(const KvArr &x, int64_t pos) const { return std::min<int64_t>(x.rows_max, pos / x.per + 1); }
    uint64_t end_of(const KvArr &x) const { return x.at + (uint64_t)x.rows_max * x.row_bytes; }
};

// The slots [lo, hi) of a byte range [b0, b1) (b1 > b0).
inline void kvb_slots_of(const KvBlock &k, uint64_t b0, uint64_t b1, int &lo, int &hi) {
    lo = (int)(b0 / k.slot_bytes), hi = (int)std::min<uint64_t>(k.slots, (b1 + k.slot_bytes - 1) / k.slot_bytes);
}

// Bytes per position of sequence seq's arrays (their rows, per position).
inline double kvb_per_pos(const KvBlock &k, int seq) {
    double b = 0;
    for (const KvArr &x : k.a)
        if (x.seq == seq) b += (double)x.row_bytes / x.per;
    return b;
}

// Lays out the partitions of `seqs` sequences, each for P_max positions, from offset `from` of the block, leaving at least
// `floor_bytes` of the block to the cache past them: P_max = min(cap, the largest that fits). Returns P_max (0: not even one
// position fits). The arrays must be pushed in the order they are laid out; each sequence's arrays are laid out in turn.
inline int64_t kvb_layout(KvBlock &k, int64_t cap, uint64_t floor_bytes, uint64_t from = 0) {
    auto need = [&](int64_t p) {  // the bytes the partitions take from `from` with P_max = p
        uint64_t at = from;
        for (const KvArr &x : k.a) {
            at = (at + k.align - 1) / k.align * k.align;
            at += (uint64_t)(p / x.per + 1) * x.row_bytes;
        }
        return at;
    };
    if (k.bytes < floor_bytes || k.a.empty()) return k.pmax = 0;
    const uint64_t room = k.bytes - floor_bytes;
    int64_t lo = 0, hi = std::max<int64_t>(0, cap);
    if (need(hi) <= room) lo = hi;
    while (lo < hi) {  // the largest p with need(p) <= room
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (need(mid) <= room) lo = mid;
        else hi = mid - 1;
    }
    if (need(lo) > room) return k.pmax = 0;
    uint64_t at = from;
    for (KvArr &x : k.a) {
        at = (at + k.align - 1) / k.align * k.align;
        x.at = at, x.rows_max = lo / x.per + 1, x.granted = 0, x.room = x.rows_max;
        at += (uint64_t)x.rows_max * x.row_bytes;
    }
    k.dead.assign(k.slots, 0);
    if (k.gone.size() != (size_t)k.slots) k.gone.assign(k.slots, 0);
    return k.pmax = lo;
}

// The longest context sequence seq's arrays can still reach (each array's room, less the margin).
inline int64_t kvb_reach(const KvBlock &k, int seq) {
    int64_t r = INT64_MAX;
    bool any = false;
    for (const KvArr &x : k.a)
        if (x.seq == seq) any = true, r = std::min(r, x.room * x.per - k.margin);
    return any ? std::max<int64_t>(0, std::min(r, k.pmax)) : 0;
}

// A grant for sequence seq up to position `pos` (its next forward writes positions below it): the rows each of its arrays gets
// (granted <= new <= room) and the slots that become dead (ascending, none dead before). Nothing changes until kvb_commit. ok
// false: pos is past what the arrays can reach (context full); then nothing is granted.
struct KvGrant {
    bool ok = true, any = false;
    std::vector<int64_t> rows;  // per array (index into k.a); unchanged for the other sequences'
    std::vector<int> kill;      // slots newly dead
    std::vector<std::pair<uint64_t, uint64_t>> zero;  // byte ranges to zero (the new rows)
};

inline KvGrant kvb_plan(const KvBlock &k, int seq, int64_t pos) {
    KvGrant g;
    g.rows.resize(k.a.size());
    for (size_t i = 0; i < k.a.size(); i++) g.rows[i] = k.a[i].granted;
    if (pos > kvb_reach(k, seq)) {
        g.ok = false;
        return g;
    }
    std::vector<char> kill(k.slots, 0);
    for (size_t i = 0; i < k.a.size(); i++) {
        const KvArr &x = k.a[i];
        if (x.seq != seq) continue;
        if (k.rows_for(x, pos + k.margin) <= x.granted) continue;  // still margin ahead: nothing for this array
        int64_t want = std::min(x.room, k.rows_for(x, pos + k.margin + k.step));
        if (want <= x.granted) continue;
        const uint64_t b0 = x.at + (uint64_t)x.granted * x.row_bytes;
        {  // the last slot it kills is dead anyway: its rows up to that slot's end come free (fewer grants, no more memory)
            const uint64_t e = (x.at + (uint64_t)want * x.row_bytes + k.slot_bytes - 1) / k.slot_bytes * k.slot_bytes;
            want = std::min<int64_t>(x.room, (int64_t)((std::min(e, k.end_of(x)) - x.at) / x.row_bytes));
        }
        const uint64_t b1 = x.at + (uint64_t)want * x.row_bytes;
        g.rows[i] = want, g.any = true;
        g.zero.push_back({b0, b1});
        int lo, hi;
        kvb_slots_of(k, b0, b1, lo, hi);
        for (int s = lo; s < hi; s++)
            if (!k.dead[s]) kill[s] = 1;
    }
    for (int s = 0; s < k.slots; s++)
        if (kill[s]) g.kill.push_back(s);
    return g;
}

inline void kvb_commit(KvBlock &k, const KvGrant &g) {
    for (size_t i = 0; i < k.a.size(); i++) k.a[i].granted = g.rows[i];
    for (int s : g.kill) k.dead[s] = 1;
}

// Whether slot s overlaps a granted row of any array.
inline bool kvb_overlaps(const KvBlock &k, int s) {
    const uint64_t s0 = (uint64_t)s * k.slot_bytes, s1 = s0 + k.slot_bytes;
    for (const KvArr &x : k.a)
        if (x.granted && x.at < s1 && x.at + (uint64_t)x.granted * x.row_bytes > s0) return true;
    return false;
}

// stbl_reset (sequence seq starts over): its arrays keep only the margin's rows; the slots that no longer overlap any granted
// row come back to the cache (empty). Returns them, ascending.
inline std::vector<int> kvb_reset(KvBlock &k, int seq) {
    std::vector<int> back;
    std::vector<char> was = k.dead;
    for (KvArr &x : k.a)
        if (x.seq == seq) x.granted = std::min(x.granted, k.rows_for(x, k.margin));
    for (int s = 0; s < k.slots; s++)
        if (was[s] && !kvb_overlaps(k, s)) k.dead[s] = 0, back.push_back(s);
    return back;
}

// The running memory guard: whether band b may be given back (it touches no granted row, margin included).
inline bool kvb_band_free(const KvBlock &k, int b) {
    const uint64_t b0 = (uint64_t)b * k.band, b1 = std::min<uint64_t>(k.bytes, b0 + k.band);
    for (const KvArr &x : k.a)
        if (x.granted && x.at < b1 && x.at + (uint64_t)x.granted * x.row_bytes > b0) return false;
    return true;
}

// After the guard gave back band b (never mapped again): its slots are gone; every array whose partition it cuts keeps the
// rows before it; P_max = the least reach over the sequences.
inline void kvb_band_gone(KvBlock &k, int b) {
    const uint64_t b0 = (uint64_t)b * k.band, b1 = std::min<uint64_t>(k.bytes, b0 + k.band);
    if (k.band_out.size() <= (size_t)b) k.band_out.resize(b + 1, 0);
    k.band_out[b] = 1;
    int lo, hi;
    kvb_slots_of(k, b0, b1, lo, hi);
    for (int s = lo; s < hi; s++) k.gone[s] = 1;
    for (KvArr &x : k.a)
        if (x.at < b1 && k.end_of(x) > b0) x.room = std::min<int64_t>(x.room, b0 <= x.at ? 0 : (int64_t)((b0 - x.at) / x.row_bytes));
    int64_t p = k.pmax;
    for (const KvArr &x : k.a) p = std::min(p, kvb_reach(k, x.seq));
    k.pmax = p;
}

// The invariants (the unit test checks them after every step): a slot is dead exactly when it overlaps a granted row; no
// array grants past its room; partitions do not overlap and lie in the block.
inline const char *kvb_check(const KvBlock &k) {
    for (int s = 0; s < k.slots; s++) {
        if ((bool)k.dead[s] != kvb_overlaps(k, s)) return k.dead[s] ? "a dead slot overlaps no granted row" : "a live slot overlaps a granted row";
    }
    for (size_t b = 0; b < k.band_out.size(); b++) {
        if (!k.band_out[b]) continue;
        const uint64_t b0 = (uint64_t)b * k.band, b1 = std::min<uint64_t>(k.bytes, b0 + k.band);
        for (const KvArr &x : k.a)
            if (x.granted && x.at < b1 && x.at + (uint64_t)x.granted * x.row_bytes > b0) return "a granted row in memory given back";
    }
    for (size_t i = 0; i < k.a.size(); i++) {
        const KvArr &x = k.a[i];
        if (x.granted > x.room || x.room > x.rows_max) return "an array granted past its room";
        if (k.end_of(x) > k.bytes) return "a partition past the block";
        if (i && k.a[i - 1].at > x.at) return "partitions out of order";
        if (i && k.end_of(k.a[i - 1]) > x.at) return "partitions overlap";
    }
    return nullptr;
}
