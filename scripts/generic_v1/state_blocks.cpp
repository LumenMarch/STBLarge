// V1 (generic-engine migration, design 6): the session state's block list and header, old tree against new, without a
// GPU. Compiles the engine's compile unit stbl/model.cu host-only (scripts/hostcheck stubs; no CUDA call is made), builds
// a model by hand with marked fake buffer addresses on a small DeepSeek-shaped config (window, compressed and index
// layers, ratios 1 / 4 / 128, three draft blocks) and prints, for several positions, state_header's words, state_blocks'
// list (buffer mark, floats) and state_size. Built once against each tree (run_v1.sh), the two outputs must be equal.
// The tree's layout is told apart by models/deepseek_v41/state.h (S2 on) and core/state_list.h (S6 on).
#include "model.cu"

#if __has_include("models/deepseek_v41/state.h")
#define CF(x) m->c.ds->x
#define LF(l, x) (l).ds->x
#define MF(x) m->ds->x
#define DRAFTS m->ds->D
#else
#define CF(x) m->c.x
#define LF(l, x) (l).x
#define MF(x) m->x
#define DRAFTS m->D
#endif

static float *mark_ptr(int id) { return (float *)(uintptr_t)(0x100000 + (uintptr_t)id * 0x1000); }
static long mark_of(const float *p) { return ((long)(uintptr_t)p - 0x100000) / 0x1000; }

int main() {
    stbl_model *m = new stbl_model();
#if __has_include("models/deepseek_v41/state.h")
    m->ds = std::make_unique<DsState>();
    m->c.ds = &m->ds->c;
#endif
    Cfg &c = m->c;
    c.layers = 5, c.vocab = 1000, c.experts = 16, c.dim = 64, c.hc = 4;
    CF(window) = 128, CF(head_dim) = 512, CF(idim) = 128;
    CF(ratio) = {1, 4, 128, 4, 1};
    CF(kv_source) = {1, 2, 3};
    CF(index_source) = {2};
    m->ctx = 8192;
    m->L.resize(c.layers);
#if __has_include("models/deepseek_v41/state.h")
    m->ds->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) m->L[il].ds = &m->ds->layer_ds[il];
    m->ds->D.resize(3);
    m->ds->draft_ds.resize(3);
    for (int s = 0; s < 3; s++) m->ds->D[s].ds = &m->ds->draft_ds[s];
#else
    m->D.resize(3);
#endif
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        LF(l, win_kv) = mark_ptr(il * 10 + 1);
        if (std::find(CF(kv_source).begin(), CF(kv_source).end(), il) != CF(kv_source).end()) {
            LF(l, comp_kv) = mark_ptr(il * 10 + 2), LF(l, idx_k) = mark_ptr(il * 10 + 3);
            if (CF(ratio)[il] > 1) LF(l, comp_state_kv) = mark_ptr(il * 10 + 4), LF(l, comp_state_sc) = mark_ptr(il * 10 + 5);
        }
    }
    for (int s = 0; s < 3; s++) LF(DRAFTS[s], win_kv) = mark_ptr(100 + s);
#if __has_include("core/state_list.h")
    m->recipe = deepseek_v41_recipe();  // S6: the blocks come from the recipe's state list
    state_build(m);
#endif
    for (int ext = 0; ext < 2; ext++) {
        m->ext_next = ext;
        for (int64_t pos : {0, 1, 3, 4, 5, 127, 128, 129, 1000, 4097, 8192}) {
            int64_t h[kStateHdr];
            state_header(m, pos, h);
            printf("pos %lld ext %d header", (long long)pos, ext);
            for (int i = 0; i < kStateHdr; i++) printf(" %lld", (long long)h[i]);
            printf("\n  blocks");
            for (const StateBlk &b : state_blocks(m, pos)) printf(" %ld:%zu", mark_of(b.p), b.n);
            printf("\n  size %zu\n", state_size(m, pos));
        }
    }
    (void)MF(history);
    return 0;
}
