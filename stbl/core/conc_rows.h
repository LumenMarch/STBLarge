// One sequence's rows of a batched verify forward (core/conc.cu) as the readers after a forward take them (core/conc_rows.cu, a compile
// unit of its own): the GPU sampling candidates (core/sample.cu) and chosen tokens' exact logits, as stbl_sample_gpu and stbl_logit_at give
// them for a forward of that sequence alone. stbl/model.cu's stbl_conc_sample_gpu / stbl_conc_logit_at (core/conc_api.cu) fill it in.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {

struct StblCRows {
    const void *model;
    uint64_t fwd;        // this sequence's rows of that forward (a key of their own: a full head computed for them marks only them)
    float *logits;       // the forward's [N][V] buffer at the sequence's first column (screen scores, or the full logits when full)
    const float *cb;     // the screen's per-vocabulary-row bound (the same for every column)
    const void *head;    // the BF16 output head [V][dim]
    const float *x;      // the head's input at the sequence's first column [n][dim]
    int *out4;           // scratch: [maxpos][4] ints (the screen's out, free after the forward)
    void *scr;           // scratch: the screen's (free after the forward)
    int V, dim, n, maxpos, cap, full, hb;
    cudaStream_t st;
};

// stbl_sample_gpu's candidates of these rows (row j's token takes position pos[j]); 0, or throws std::runtime_error.
int stbl_crows_sample(const StblCRows *r, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt, int *tok,
                      float *y, double *u, int *info);
// stbl_logit_at's values on these rows: count (row, token) pairs, rows < n, at most 2 tokens a row; throws std::runtime_error.
void stbl_crows_logit_at(const StblCRows *r, int count, const int *rows, const int *tokens, float *out);

}  // extern "C"
