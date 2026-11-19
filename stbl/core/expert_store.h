// split_engine.py: stbl/model.cu lines 371-391, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/model.cu includes it in the original order, inside the anonymous namespace.

struct ExpertCache {
    int slots = 0;
    uint64_t slot_bytes = 0;
    uint8_t *mem = nullptr;
    std::unordered_map<uint64_t, std::pair<int, std::list<uint64_t>::iterator>> where;
    std::list<uint64_t> lru;
    uint64_t hits = 0, misses = 0;
};

// STBL_NURSERY: a pinned slot that an expert is read into and computed from. Its codes keep the cache slot's offsets (matrix
// p at base + the codes' offset in a cache slot) with base at the file's offset within the 4 KiB page, so that O_DIRECT reads
// land in place; the scales are in their own areas, likewise. key ~0: free (or held while abandoned reads land).
struct NurSlot {
    uint64_t key = ~0ull;
    uint8_t *start = nullptr, *base = nullptr, *scale[3] = {};
    int uses = 0;         // routed lookups (a prefetch starts at 0, a demand read at 1)
    uint32_t tick = 0;    // the moe() call that last routed it (its kernels may still run while that call lasts)
    uint32_t gen = 0;     // assignments (nur_age entries of an earlier one are stale)
    int cslot = -1;       // being copied into this cache slot (promotion)
};
