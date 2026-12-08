// The draft head's runner-up as a leaf of the verify forward (core/leaf.cu, a compile unit of its own, linked last). A leaf is the
// draft head's second candidate for draft k (depth k + 1), verified in the same forward as one more column after the drafts (its
// path: the round's token and drafts 0 .. k - 1, then the leaf); it can add a token only when draft k is the first one rejected and
// the main model's token there is the leaf. The rule (core/spec.cu draft()) hangs at most one a round, where its value, A_k p_k
// exp(-margin_k / T) (A_k: the drafts before it all right, p_k: the rule's probability that draft k is right), beats the rule's
// own price of one more verified position. T is fitted on the current request: every round whose draft k is the first rejected
// labels whether the main model's token there was the runner-up (no leaf needed for the label); a new request starts from the
// prior T0 (stbl_reset), a saved state carries the fit. Only which positions a forward verifies changes: every column, the leaf's
// included, is the main model's greedy output on its own path. A recipe that can keep a leaf's path state (the leaf's rows of its
// rings and caches past the drafts' columns, adopted into place when the leaf is kept) makes the StblLeaf at load; with none, the
// core runs as before. Included by stbl/model.cu at file scope.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>

struct StblLeaf;
// The recipe's adoption of a kept leaf: the model, the forward's first position, the leaf's depth, its column, its token.
typedef void (*StblLeafAdopt)(void *m, int pos0, int depth, int col, int token);

#ifdef __cplusplus
extern "C" {
#endif

// A leaf state: t0 the prior temperature; a leaf at position p (its depth's) is not hung when ratio > 0, (p + 1) % ratio == 0 and
// (p + 1) / ratio > dense (the position completes a group of the recipe's sparse selection past its dense range); maxpos: the
// forward's widest; adopt (the recipe's): called with the model when a kept leaf takes its place (pos0, depth, column, token).
StblLeaf *stbl_leaf_new(double t0, int ratio, int dense, int maxpos, StblLeafAdopt adopt);
void stbl_leaf_free(StblLeaf *L);
void stbl_leaf_round(StblLeaf *L, int pos0);  // a draft round at pos0 starts (-1: not a rule round): nothing hung
void stbl_leaf_note(StblLeaf *L, int k, double p, double margin);  // the rule's p and the margin of draft k
// Draft k's runner-up id into the leaf's device slot k, from the pick the core made (top / second value top2 [2], top id *ids):
// exact: the lowest id other than the top whose row[id] + bias[id] equals the second value; else from the screen's candidates
// (scratch as stbl_ds_screen lays it out: cap candidates, *cnt of them). -1: none (the second value came from elsewhere).
void stbl_leaf_id2(StblLeaf *L, int k, int exact, const float *row, const float *bias, int V, const void *scr, int cap, const int *cnt,
                   const float *top2, const int *ids, cudaStream_t st);
// After the rule chose nv drafts (best: its objective there; price2: STBL_CONF_DYN_VER=2's rate * seconds - tokens, rate tokens a
// second; else seconds a token), the leaf worth a position s seconds, if any: its depth (0: none). Waits for the stream once when a
// leaf is worth it (its id).
int stbl_leaf_choose(StblLeaf *L, int nv, double best, int price2, double rate, double s, cudaStream_t st);
// A test's leaf at depth after nv drafts (token): 1 hung, 0 refused by the group rule or the width (counted as the rule's would be).
int stbl_leaf_force(StblLeaf *L, int pos0, int nv, int depth, int token);
// The leaf hung for a forward of n positions from pos with these tokens (the drafts' columns, then the leaf last): its depth, or 0.
int stbl_leaf_armed(const StblLeaf *L, int pos, int n, const int *tokens);
int stbl_leaf_get(const StblLeaf *L, int *pos0, int *depth, int *token, int *col);  // 1: a leaf is hung
void stbl_leaf_disarm(StblLeaf *L);
// The verify forward's outcome: k the first rejected draft (k >= the drafts noted: none), miss the main model's token there; kept:
// the leaf was kept. The label of k, the fit, the counters.
void stbl_leaf_label(StblLeaf *L, int k, int miss, int kept, cudaStream_t st);
StblLeafAdopt stbl_leaf_adopt_fn(const StblLeaf *L);
// The fit back to the prior (a new request); a saved state's words.
void stbl_leaf_reset(StblLeaf *L);
size_t stbl_leaf_words(const StblLeaf *L);
void stbl_leaf_save(const StblLeaf *L, double *w);
void stbl_leaf_load(StblLeaf *L, const double *w);
double stbl_leaf_t(const StblLeaf *L);
// cnt copies dst[i] <- src[i], n[i] floats each, in one launch (a kept leaf's rows into place).
void stbl_leaf_copy(StblLeaf *L, float *const *dst, const float *const *src, const size_t *n, int cnt, cudaStream_t st);
void stbl_leaf_close(const StblLeaf *L);  // its line on stderr
// Its counts into out [n]: rounds, leaves hung (the rule's, a test's), kept, not hung by the group rule, by the width, runner-up not
// found, labels, labels right, T, its prior; returns 11.
int stbl_leaf_counts(const StblLeaf *L, double *out, int n);

#ifdef __cplusplus
}
#endif
