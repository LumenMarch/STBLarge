// split_engine.py: stbl/model.cu lines 371-391, moved verbatim (S1 of the generic-engine migration).
// The expert cache, and (S4) the expert segment table; stbl/model.cu includes it inside the anonymous namespace, before
// core/engine_types.h (Layer holds an ExpertLayout).

// The expert segment table (S4 of the generic-engine migration; design 3.5): where each routed expert of a layer (or of a
// draft block) is in the checkpoint and where its bytes go in a cache slot. The checkpoint's layout is kept: the bytes a
// slot holds are the bytes on the drive, and the expert kernels read them there. A segment is one stretch of the slot
// read from one place of one shard, with or without its scales: with them (sdiv > 0) every piece of codes reads the
// codes' scales too (code bytes / sdiv, at the scale offset), so a piece is at most two reads. The recipe fills the
// table at load (DeepSeek-V4.1: expert_srcs, three matrices of MXFP4 codes + E8M0 scales in one shard; Hy4-flash would
// give two segments without scales in two shards, GLM-5.3 its FP8 weights and their 128 x 128 block scales as segments
// of their own). Every expert of a layer has the same segments; only the file offsets differ (src).
constexpr int kExpSegs = 6;

struct ExpSeg {
    uint64_t at = 0;        // the codes' offset in the slot
    uint64_t bytes = 0;     // code bytes
    uint64_t scale_at = 0;  // the scales' offset in the slot (sdiv > 0)
    uint32_t sdiv = 0;      // code bytes per scale byte (16: MXFP4, 32 values per E8M0 byte); 0: no scales. At least 16
                            // (a piece's scales fit the reader stage's kPiece / 16)
    int8_t mat = 0;         // the matrix it belongs to (STBL_EXPERT_EARLY: gate / up before down)
};

struct ExpSrc {
    int shard;
    uint64_t w, s;  // file offsets of a segment's codes and of their scales
};

struct ExpertLayout {
    int nseg = 0, matrices = 0;
    ExpSeg seg[kExpSegs];
    std::vector<ExpSrc> src[kExpSegs];  // [segment][expert]
    uint64_t mat_at[3] = {};            // each matrix's offset in the slot (the expert kernels read matrix k at slot + mat_at[k])
    uint64_t slot = 0;                  // bytes of an expert in the slot
    uint64_t piece_read = 0;            // bytes a full piece reads (codes and scales; STBL_SPEC_WAIT's estimate)
};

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
