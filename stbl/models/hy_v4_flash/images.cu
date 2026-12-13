// Hy4-flash with images in the sequence (the image set: models/qwen4_exp/vision.h stbl_qv_mm_*, registered by the caller with
// t 1, h the merged rows, w the merged columns + 1: every merged row ends with its newline token). HYV4FlashModel (Transformers
// c2ec850 modeling_hy_v4_flash.py): the features take the placeholders' embeddings (forward 1828-1835, masked_scatter); an
// image's token (r, c) sits at (s, s + r, s + c), the text after it from s + max(H, W + 1) on (get_vision_position_ids 1541-1556,
// get_rope_index 1651); both RoPE tables take frequency f's angle from the H plane when f % 3 == 1 and f < 3 x mrope_section[1],
// from the W plane when f % 3 == 2 and f < 3 x mrope_section[2], else from T (recomposition_frequencies 133-141), the compressed
// indexer's queries at their own positions and a pooled group at its first slot's (413-419, 647); masks follow the slots; no
// Engram at the image, video and padding tokens (build_engram_inputs 1894-1898).
// Each model's records live in a registry of their own (made at the load, gone at the close), not in HyState: a text-only
// forward reads one atomic (no model holds an image) besides its Engram mask's two ids. Not a compile unit: stbl/model.cu
// includes it inside the anonymous namespace, before models/hy_v4_flash/attn_mla.cu.

// The RoPE rows of a call over sequence rows lo .. hi - 1 (hy_mm_tables), one per stream that runs attention calls (the main
// stream's, the stall-time guess's): cs the two tables that call reads (sliding, indexed), indexed by slot as rope_swa / rope_idx
// are; swa / idx the gathered rows [cap][rope] (hy_mm_rows), pdev / ph their 3-D positions.
constexpr int kHyMmRows = kMaxPos + 8;  // a forward's positions and the 3 slots before them back to a group's start (ratio 4)
struct HyMmRows {
    int lo = -1, hi = -1;  // the rows cs is for (-1: none since the forward's start)
    const float *cs[2] = {};
    int *pdev = nullptr;
    float *swa = nullptr, *idx = nullptr;
    int ph[3 * kHyMmRows] = {};
};

struct HyMm {
    QvMm *mm = nullptr;          // the image set at the forward's start (null: none ever registered for this model)
    bool on = false;             // it holds an image: no CUDA graphs, the tables by hy_mm_tables
    int img = -1, vid = -1;      // image_token_id, video_token_id
    int lh = 0, lw = 0;          // 3 x mrope_section[1], 3 x mrope_section[2] (0: no M-RoPE in the checkpoint)
    const float *tab[2] = {};    // the tables the current call reads: [0] sliding, [1] indexed
    HyMmRows rows[2];            // [0] the main stream's, [1] the stall-time guess's
    bool graphs = true;          // stbl_model::graphs before the sequence took an image (given back when it holds none)
};

std::atomic<int> g_hy_mm_on{0};  // models whose sequence holds an image now

std::mutex &hy_mm_mu() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<const stbl_model *, std::unique_ptr<HyMm>> &hy_mm_all() {
    static std::unordered_map<const stbl_model *, std::unique_ptr<HyMm>> all;
    return all;
}
HyMm *hy_mm(const stbl_model *m) {
    std::lock_guard<std::mutex> g(hy_mm_mu());
    auto it = hy_mm_all().find(m);
    return it == hy_mm_all().end() ? nullptr : it->second.get();
}
// The table a RoPE step of the current call reads (sparse: the indexed layers'), indexed by slot.
const float *hy_table(const stbl_model *m, bool sparse) {
    const HyState &s = *hy_of(m);
    if (g_hy_mm_on.load(std::memory_order_relaxed))
        if (const HyMm *x = hy_mm(m); x && x->on) return x->tab[sparse];
    return sparse ? s.rope_idx : s.rope_swa;
}

// The load (hy_config, LoadStep::kConfig): m's records from config.json (CkptMeta with HyRecipe::meta's "top." records): the two
// ids, and mrope_section, the same for both attention types and interleaved (else refused: another recomposition).
void hy_mm_make(stbl_model *m, const CkptMeta &g) {
    auto x = std::make_unique<HyMm>();
    if (g.kv.count("top.image_token_id")) x->img = (int)g.u32("top.image_token_id");
    if (g.kv.count("top.video_token_id")) x->vid = (int)g.u32("top.video_token_id");
    std::vector<uint64_t> sec;
    for (const auto &kv : g.kv) {
        const std::string &k = kv.first, pre = "rope_parameters.", suf = ".mrope_section";
        if (k.compare(0, pre.size(), pre) || k.size() <= pre.size() + suf.size() || k.compare(k.size() - suf.size(), suf.size(), suf)) continue;
        const std::vector<uint64_t> v = g.uints(k);
        const std::string lt = k.substr(0, k.size() - suf.size());
        if (v.size() != 3 || (!sec.empty() && v != sec) || (int)(v[0] + v[1] + v[2]) * 2 != hy_of(m)->c.rope ||
            (g.kv.count(lt + ".mrope_interleaved") && !g.u32(lt + ".mrope_interleaved")))
            throw std::runtime_error("hy_v4_flash: " + k + " is not the interleaved M-RoPE of both attention types");
        sec = v;
    }
    if (!sec.empty()) x->lh = 3 * (int)sec[1], x->lw = 3 * (int)sec[2];
    std::lock_guard<std::mutex> lk(hy_mm_mu());
    hy_mm_all()[m] = std::move(x);
}

// The rows' buffers of both streams: at the load (LoadStep::kScratch) with the user's STBL_HY_IMAGES=1, else on the first forward
// whose sequence holds an image (hy_mm_begin): a text-only load allocates nothing for images.
void hy_mm_rows(stbl_model *m, HyMm *x) {
    const int rope = hy_of(m)->c.rope;
    for (HyMmRows &R : x->rows) {
        R.pdev = (int *)dalloc((size_t)kHyMmRows * 3);
        R.swa = dalloc((size_t)kHyMmRows * rope), R.idx = dalloc((size_t)kHyMmRows * rope);
    }
}

void hy_mm_alloc(stbl_model *m) {
    const char *e = getenv("STBL_HY_IMAGES");
    HyMm *x = hy_mm(m);
    if (!x || !e || !e[0] || !atoi(e)) return;
    hy_mm_rows(m, x);
}

// The close: m's records out of the registry (the device buffers are the model's, as its other dalloc buffers), and its image set,
// dropped or not, deleted (stbl_qv_mm_forget: a model opened later at the same handle starts without it).
void hy_mm_close(stbl_model *m) {
    stbl_qv_mm_forget(m);
    std::lock_guard<std::mutex> g(hy_mm_mu());
    auto it = hy_mm_all().find(m);
    if (it == hy_mm_all().end()) return;
    if (it->second->on) g_hy_mm_on.fetch_sub(1);
    hy_mm_all().erase(it);
}

// A forward's or a layer-wise prefill pass's start (begin, pf_begin): the image set looked up; with an image, the checkpoint
// must have its sections and the M-RoPE rows' buffers are made if the load did not make them (hy_mm_rows). The cached rows forgotten
// (the set may have changed since the last forward). While the sequence holds an image its forwards replay no CUDA graphs
// (stbl_model::graphs off: the forward reads it after begin): the graphs hold the text tables and the attention reads the
// position from the device (hy_attention_graph); given back as it was once the sequence holds none. Returns m's records (null:
// none, a recipe made outside this load).
HyMm *hy_mm_begin(stbl_model *m) {
    HyMm *x = hy_mm(m);
    if (!x) return nullptr;
    QvMm *mm = stbl_qv_mm_find(m);
    const bool on = mm && stbl_qv_mm_count(m) > 0;
    if (on && !x->lh) throw std::runtime_error("hy_v4_flash: images need the checkpoint's mrope_section");
    if (on && !x->rows[0].pdev) hy_mm_rows(m, x);
    if (on && !x->on) x->graphs = m->graphs, m->graphs = false;
    if (!on && x->on) m->graphs = x->graphs;
    if (on != x->on) g_hy_mm_on.fetch_add(on ? 1 : -1);
    x->mm = mm, x->on = on;
    for (HyMmRows &R : x->rows) R.lo = R.hi = -1;
    const HyState &s = *hy_of(m);
    x->tab[0] = s.rope_swa, x->tab[1] = s.rope_idx;
    return x;
}

// The tables a call over rows lo .. hi - 1 reads (HyMm::tab, by slot): nothing to do while the sequence holds no image (the text
// tables); the text tables shifted by D when every row is text after the last image at the same D (stbl_qv_mm_cs's shift, no
// launch); else every row's (t, h, w) (stbl_qv_mm_pos) uploaded and both tables' rows gathered (stbl_hy_mrope_rows) into this
// stream's buffers. Once per stream and range within a forward (the next call of the same range reads the same rows). Callers:
// hy_attention_mid (every attention of a forward, a prefill pass's group, a guess), the draft head's block; never while a graph
// is captured (hy_mm_begin turns the graphs off while the sequence holds an image).
void hy_mm_tables(stbl_model *m, int lo, int hi) {
    if (!g_hy_mm_on.load(std::memory_order_relaxed)) return;
    HyMm *x = hy_mm(m);
    if (!x || !x->on) return;
    HyMmRows &R = x->rows[m->sp_st && m->st == m->sp_st ? 1 : 0];
    if (R.lo != lo || R.hi != hi) {
        const HyState &s = *hy_of(m);
        const int rows = hi - lo, rope = s.c.rope;
        if (lo < 0 || rows < 1 || rows > kHyMmRows) throw std::runtime_error("hy_v4_flash: M-RoPE rows " + std::to_string(lo) + ".." + std::to_string(hi));
        bool shift = true;
        int d = 0;
        for (int r = 0; r < rows; r++) {
            int *p = R.ph + 3 * r;
            if (stbl_qv_mm_pos(m, lo + r, p)) p[0] = p[1] = p[2] = lo + r;  // the set dropped since the forward's start: text (as stbl_qv_mm_cs)
            if (p[0] != p[1] || p[0] != p[2] || (r && p[0] - (lo + r) != d)) shift = false;
            if (!r) d = p[0] - lo;
        }
        if (shift) {  // d <= 0, and every row's position >= 0
            R.cs[0] = s.rope_swa + (ptrdiff_t)d * rope, R.cs[1] = s.rope_idx + (ptrdiff_t)d * rope;
        } else {
            // pageable memory: staged before the call returns, run in this stream's order (after its kernels that read the last rows)
            CK(cudaMemcpyAsync(R.pdev, R.ph, (size_t)rows * 3 * sizeof(int), cudaMemcpyHostToDevice, m->st));
            stbl_hy_mrope_rows(R.swa, s.rope_swa, R.pdev, rows, rope, x->lh, x->lw, m->st);
            stbl_hy_mrope_rows(R.idx, s.rope_idx, R.pdev, rows, rope, x->lh, x->lw, m->st);
            R.cs[0] = R.swa - (ptrdiff_t)lo * rope, R.cs[1] = R.idx - (ptrdiff_t)lo * rope;
        }
        R.lo = lo, R.hi = hi;
    }
    x->tab[0] = R.cs[0], x->tab[1] = R.cs[1];
}
