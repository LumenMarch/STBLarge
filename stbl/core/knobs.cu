// Derived switches (S9 of the generic-engine migration; design 4.2; core/calib.h): the defaults of the switches that follow
// from the model's shape and the drive's speed, so that a model of another shape starts from fitting values. The constants
// are DeepSeek-V4.1-Flash's defaults turned into times: STBL_PREFETCH's 5 experts and STBL_SPEC_CAP's 32 of 18.8 MB at
// the reference drive's D (core/calib.h). A switch set in the environment wins (knob_env). Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, before core/engine_load.cu.

constexpr double kRefExpertBytes = 18800640.0, kRefDiskBps = kRefDiskGbps * 1e9;  // DeepSeek-V4.1-Flash's expert slot, this drive
constexpr double kPfWindow = 5 * kRefExpertBytes / kRefDiskBps;       // 8.77 ms: a layer's prefetch reads
constexpr double kSpecWindow = 32 * kRefExpertBytes / kRefDiskBps;    // 56.1 ms: a stall-time guess's prefetch reads

Knobs derive_knobs(const KnobIn &k) {
    Knobs o;
    o.spec_topk = k.topk;
    o.heat_soft_k = 2 * k.topk;
    o.pf_verify = 2 * k.topk;
    o.prefetch = std::max(1, (int)std::lround(kPfWindow * k.disk_bps / k.expert_bytes));
    o.spec_cap = std::max(1, (int)std::lround(kSpecWindow * k.disk_bps / k.expert_bytes));
    o.evict_tail = std::max(128, (int)std::lround((double)k.layers * k.experts / 15 / 128) * 128);
    o.evict_long_tail = 4 * o.evict_tail;
    return o;
}

// A whole-number switch: its value when set in the environment, else the derived default.
int knob_env(const char *name, int derived) {
    const char *v = getenv(name);
    return v && v[0] ? atoi(v) : derived;
}
