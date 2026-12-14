// STBL_SLOT_POOLS (default 1; 0: one slot size, the largest expert's, as before): the expert cache in pools when the expert
// groups' experts are not all one size (Inkling-2-Small: 17.9 MB NVFP4 experts in 40 layers, 32.8 MB MXFP8 ones in 8). The
// cache is units of U bytes (ec.slot_bytes = U, ec.slots = the units): a slot is `span` units from its first unit, and its
// number is that unit's, so mem + slot x slot_bytes stays every expert's address (the protected moe() and expert_pieces()
// unchanged). Each pool holds slots of one span, contiguous; the bytes are shared out at the load as if every group kept as
// many experts (each layer routes as many per token). A take (take_slot) fills the pool of the expert about to be read:
// stbl_model::sp_key, set by resident() (moe()'s prefetch asks it right before its take) or by the caller; none set: the pool
// of the largest slots, which fits any expert. One size, or the switch off: no pools, the code as before. Not a compile unit:
// stbl/model.cu includes it at the start of its second anonymous namespace (core/slot_pools.cu, last, has the code).

struct SlotPool {
    uint64_t bytes = 0;  // its experts' size (the largest of its groups')
    int span = 1;        // units per slot
    int u0 = 0, n = 0;   // its first unit, its slots
    int64_t reads = 0;   // takes into it (misses and prefetches)
};

struct SlotPools {
    std::vector<SlotPool> p;       // smallest slots first
    std::vector<int8_t> of_group;  // expert group -> pool (-1: resident, never cached)
    int big = 0, main = 0;         // the pool of the largest slots (a take of unknown size); the one with the most bytes
    int cur = -1;                  // the pool take_slot fills now: the eviction scan looks at its slots only
    int64_t unsized = 0;           // takes with no key set (the largest slots)
    int of_unit(int u) const {
        for (int i = 0; i < (int)p.size(); i++)
            if (u >= p[i].u0 && u < p[i].u0 + p[i].n * p[i].span) return i;
        return -1;
    }
};

int sp_plan(stbl_model *m, int slots, uint64_t &bytes, bool fixed);
int sp_take(stbl_model *m);
int sp_free(stbl_model *m, int pool);
int sp_pool_of(const stbl_model *m, uint64_t key);
int cache_slots(const stbl_model *m);
inline int sp_span(const stbl_model *m, int s) {
    if (!m->sp) return 1;
    const int i = m->sp->of_unit(s);
    return i < 0 ? 1 : m->sp->p[i].span;
}
