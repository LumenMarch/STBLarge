// Sampling's candidates on the GPU (core/sample.cu, a compile unit of its own): what stbl/model.cu's stbl_sample_gpu
// (core/sample_api.cu) hands it of the last verify forward, as plain pointers.
#pragma once
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" {

struct StblSgpu {
    const void *model;    // the state's key (buffers are kept per model)
    uint64_t fwd;         // the forward (the model's screened-forward count)
    float *logits;        // [n][V]: the full logits (full) or the screen's scores z; the full head goes here when it is computed
    const float *cb;      // the screen's per-row bound (z within cb |x| of the full head's value)
    const void *head;     // the BF16 output head [V][dim]
    const float *x;       // the head's input [n][dim]
    const int64_t *pos;   // [n] the position each row's token takes (the noise's counter)
    uint64_t seed, choice;
    double T;
    int V, dim, n, maxpos, cap, topk, full, hb;
    cudaStream_t st;
};

// The candidates of each row: cnt[j] entries at tok / y / u [j * cap ...] (the tokens in no order, each one's exact logit and
// its u). info: {0 from the screen's scores, 1 from full logits, 2 the full head computed here; entries in all; candidate rows
// valued exactly (screened); the most in a row}. Throws std::runtime_error.
int stbl_sgpu_run(const StblSgpu *q, int *cnt, int *tok, float *y, double *u, int *info);
// The full head of the forward into q->logits (marked as that forward's full logits for stbl_sgpu_marked).
void stbl_sgpu_full_head(const StblSgpu *q);
int stbl_sgpu_marked(const StblSgpu *q);
// stbl_close: the model's buffers freed and its entry free again (none kept: nothing).
__attribute__((visibility("hidden"))) void stbl_sgpu_forget(const void *model);

}  // extern "C"
