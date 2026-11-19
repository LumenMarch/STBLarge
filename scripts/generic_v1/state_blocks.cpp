// V1 (generic-engine migration, design 6): the state a sequence keeps, old tree against new, without a GPU. Compiles the
// engine's compile unit stbl/model.cu host-only (scripts/hostcheck stubs: CUDA calls do nothing), builds a model by hand
// with marked fake buffer addresses on a small DeepSeek-shaped config (window, compressed and index layers, ratios
// 1 / 4 / 128, three draft blocks) and prints, for several positions: state_header's position and last word (all its
// words to stderr: the S6 format STBLSES2 has other ones), state_blocks' list (buffer
// mark, floats) and state_size; the stall-time guess's saves of each layer (spec_front: saved copy <- buffer + offset,
// floats); a multi-position forward's undo records of each layer (attention: overwritten row, saved copy, floats,
// position), with and without STBL_ATTN_BATCH. Built once against each tree (run_v1.sh), the two outputs must be equal.
// Where the S6 state list replaced code that runs only beside kernels (the guess's saves, the attention's undo calls), the
// old side is that code as it stood, transcribed here.
// The tree's layout is told apart by models/deepseek_v41/state.h (S2 on) and core/state_list.h (S6 on).
#include "model.cu"

#if __has_include("models/deepseek_v41/state.h")
#include "ds_compat.h"
#define CF(x) V1_DSC(m->c)->x
#define LF(l, x) V1_DSL(l)->x
#define MF(x) V1_DS(m)->x
#define DRAFTS V1_DS(m)->D
#else
#define CF(x) m->c.x
#define LF(l, x) (l).x
#define MF(x) m->x
#define DRAFTS m->D
#endif

static const uintptr_t kBase = (uintptr_t)1 << 36, kSpan = (uintptr_t)1 << 32;  // a fake buffer every 4 GiB
static float *mark_ptr(int id) { return (float *)(kBase + (uintptr_t)id * kSpan); }
static long mark_of(const float *p) { return (long)(((uintptr_t)p - kBase) / kSpan); }
static std::string at(const float *p) {  // buffer mark + float offset
    return std::to_string(mark_of(p)) + "+" + std::to_string(((uintptr_t)p - kBase) % kSpan / 4);
}

int main() {
    stbl_model *m = new stbl_model();
#if __has_include("models/deepseek_v41/state.h")
    V1_DS_MAKE(m);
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
    V1_DS(m)->layer_ds.resize(c.layers);
    for (int il = 0; il < c.layers; il++) V1_DS_LAYER(m->L[il], &V1_DS(m)->layer_ds[il]);
    V1_DS(m)->D.resize(3);
    V1_DS(m)->draft_ds.resize(3);
    for (int s = 0; s < 3; s++) V1_DS_LAYER(V1_DS(m)->D[s], &V1_DS(m)->draft_ds[s]);
#else
    m->D.resize(3);
#endif
    for (int il = 0; il < c.layers; il++) {
        Layer &l = m->L[il];
        LF(l, win_kv) = mark_ptr(il * 10 + 1);
        LF(l, index_source) = std::find(CF(index_source).begin(), CF(index_source).end(), il) != CF(index_source).end();
        if ((LF(l, kv_source) = std::find(CF(kv_source).begin(), CF(kv_source).end(), il) != CF(kv_source).end())) {
            LF(l, comp_kv) = mark_ptr(il * 10 + 2), LF(l, idx_k) = mark_ptr(il * 10 + 3);
            if (CF(ratio)[il] > 1) LF(l, comp_state_kv) = mark_ptr(il * 10 + 4), LF(l, comp_state_sc) = mark_ptr(il * 10 + 5);
        }
    }
    for (int s = 0; s < 3; s++) LF(DRAFTS[s], win_kv) = mark_ptr(100 + s);
#if __has_include("core/state_list.h")
    m->recipe = deepseek_v41_recipe();  // S6: the blocks come from the recipe's state list
#if __has_include("core/drafter.h")
    m->drafter = std::make_unique<DsDrafter>(V1_DS(m));  // S8: the draft blocks' rings come from the drafter's list
    m->ext_next = false;
#endif
    state_build(m);
#endif
    for (int ext = 0; ext < 2; ext++) {
        m->ext_next = ext;
        for (int64_t pos : {0, 1, 3, 4, 5, 127, 128, 129, 1000, 4097, 8192}) {
            // the header's words differ between formats (S6: STBLSES2): to stderr; compared are its position and its
            // last word (the next draft's block), the blocks and the size past the header
            int64_t h[kStateHdr];
            state_header(m, pos, h);
            printf("pos %lld ext %d header pos %lld last %lld", (long long)pos, ext, (long long)h[2], (long long)h[kStateHdr - 1]);
            fprintf(stderr, "pos %lld ext %d header", (long long)pos, ext);
            for (int i = 0; i < kStateHdr; i++) fprintf(stderr, " %llx", (unsigned long long)h[i]);
            fprintf(stderr, "\n");
            printf("\n  blocks");
            for (const StateBlk &b : state_blocks(m, pos)) printf(" %ld:%zu", mark_of(b.p), b.n);
            printf("\n  size past the header %zu\n", state_size(m, pos) - kStateHdr * 8);
        }
    }
    // the stall-time guess's saves (spec_front): the state rows layer il's front half writes for positions pos .. pos + n - 1
    float *const save = mark_ptr(902);
    for (int il = 0; il < c.layers; il++)
        for (int pos : {0, 3, 127, 128, 1000, 4097})
            for (int n : {1, 3, 8}) {
                printf("guess %d %d %d:", il, pos, n);
#if __has_include("core/state_list.h")
                m->guess_mem = save, m->guess_cap = (size_t)1 << 28;
                guess_save(m, il, pos, n);
                for (const auto &k : m->guess_keep)
                    printf(" %s<-%s:%zu", at(std::get<1>(k)).c_str(), at(std::get<0>(k)).c_str(), std::get<2>(k));
#else
                // spec_front's saves up to S5 (5d792b6), the save area's bookkeeping aside
                const Layer &l = m->L[il];
                const int ratio = CF(ratio)[il];
                size_t used = 0;
                auto keep = [&](float *dst, size_t k) {
                    printf(" %s<-%s:%zu", at(save + used).c_str(), at(dst).c_str(), k);
                    used += k;
                };
                for (int j = 0; j < n; j++) keep(LF(l, win_kv) + (size_t)((pos + j) % CF(window)) * CF(head_dim), CF(head_dim));
                if (ratio && LF(l, kv_source)) {
                    const int r0 = pos / ratio, r1 = (pos + n - 1) / ratio;
                    if (ratio > 1) {
                        keep(LF(l, comp_state_kv), (size_t)ratio * CF(head_dim));
                        keep(LF(l, comp_state_sc), (size_t)ratio * CF(head_dim));
                    }
                    keep(LF(l, comp_kv) + (size_t)r0 * CF(head_dim), (size_t)(r1 - r0 + 1) * CF(head_dim));
                    if (LF(l, index_source)) keep(LF(l, idx_k) + (size_t)r0 * CF(idim), (size_t)(r1 - r0 + 1) * CF(idim));
                }
#endif
                printf("\n");
            }
    // the undo records a forward of n = 8 positions from pos logs in layer il's attention (part 1's loop)
    m->batch_n = 8;
#if __has_include("core/state_list.h")
    size_t ulog, uring;
    state_undo_sizes(m, ulog, uring);
    state_place_undo(m, mark_ptr(900), (size_t)1 << 28, mark_ptr(901));
    fprintf(stderr, "guess save area: %zu floats, undo log %zu, ring undo areas %zu\n", guess_cap(m), ulog, uring);
#else
    m->undo_mem = mark_ptr(900), m->undo_cap = (size_t)1 << 28, MF(undo_win) = mark_ptr(901);
#endif
    for (int ab = 0; ab < 2; ab++)
        for (int il = 0; il < c.layers; il++)
            for (int pos : {0, 3, 125, 1000}) {
                Layer &l = m->L[il];
                const int ratio = CF(ratio)[il];
                m->undo.clear(), m->undo_used = 0;
                for (int j = 0; j < m->batch_n; j++) {
                    const int p = pos + j;
#if __has_include("core/state_list.h")
                    state_undo(m, il, p, j, StateKind::kRing, ab);
                    if (ratio > 1 && LF(l, kv_source)) state_undo(m, il, p, j, StateKind::kSlot);
#else
                    // attention() up to S5 (5d792b6), the undo calls of part 1's loop
                    float *slot_kv = LF(l, win_kv) + (size_t)(p % CF(window)) * CF(head_dim);
                    if (!ab) undo_save(m, slot_kv, CF(head_dim), j);
                    else if (m->batch_n > 1)
                        m->undo.push_back({slot_kv, MF(undo_win) + ((size_t)il * kMaxPos + j) * CF(head_dim), (size_t)CF(head_dim), j});
                    if (ratio > 1 && LF(l, kv_source)) {
                        const int slot = p % ratio;
                        undo_save(m, LF(l, comp_state_kv) + (size_t)slot * CF(head_dim), CF(head_dim), j);
                        undo_save(m, LF(l, comp_state_sc) + (size_t)slot * CF(head_dim), CF(head_dim), j);
                    }
#endif
                }
                printf("undo %d %d %d:", ab, il, pos);
                for (const auto &u : m->undo) printf(" %s<-%s:%zu@%d", at(u.saved).c_str(), at(u.dst).c_str(), u.n, u.j);
                printf("\n");
            }
#if __has_include("core/state_list.h")
    // S6's format: a saved state loads back; the format before (STBLSES1) and another layout (hash) are refused
    {
        m->undo.clear(), m->undo_used = 0, m->batch_n = 0, m->pos = 5;
        MF(history).assign(5, 7);
        std::vector<uint8_t> buf(state_size(m, m->pos));
        state_save(m, buf.data(), buf.size());
        auto loads = [&](const std::vector<uint8_t> &b) {
            try {
                state_load(m, b.data(), b.size());
                return std::string("loaded");
            } catch (const std::exception &e) {
                return std::string(e.what());
            }
        };
        std::vector<uint8_t> v1 = buf, other = buf;
        memcpy(v1.data(), "STBLSES1", 8);
        other[3 * 8] ^= 1;  // the list's hash
        const std::string a = loads(buf), b = loads(v1), d = loads(other);
        fprintf(stderr, "format: own %s; STBLSES1: %s; other hash: %s\n", a.c_str(), b.c_str(), d.c_str());
        if (a != "loaded" || b.find("STBLSES1") == std::string::npos || d.find("another model") == std::string::npos) return 1;
    }
#endif
    (void)MF(history);
    return 0;
}
