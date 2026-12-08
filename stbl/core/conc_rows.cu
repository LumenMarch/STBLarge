// One sequence's rows of a batched verify forward (core/conc_rows.h): a compile unit of its own, linked after everything else. Its rows'
// buffers start at the sequence's first column, so what reads them is what reads a forward of that sequence alone: core/sample.cu's
// stbl_sgpu_run on these rows, and core/logit_at.cu's arithmetic (stbl_head_screen_fin on these rows of x, the BF16 rounding).
#include "conc_rows.h"

#include <stdexcept>
#include <string>
#include <string.h>

#include "../kernels.h"
#include "sample.h"

namespace {
constexpr int kRowsLogitAtCap = 2;  // tokens per row (as core/logit_at.cu)

float crows_bf16_round(float v) {  // __float2bfloat16_rn then back (round to nearest even), as core/logit_at.cu
    uint32_t b;
    memcpy(&b, &v, 4);
    if ((b & 0x7f800000u) != 0x7f800000u) b += 0x7fffu + ((b >> 16) & 1u);
    b &= 0xffff0000u;
    memcpy(&v, &b, 4);
    return v;
}

void crows_ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("stbl_conc rows: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

extern "C" {

int stbl_crows_sample(const StblCRows *r, const int64_t *pos, uint64_t seed, uint64_t choice, double T, int top_k, int *cnt, int *tok,
                      float *y, double *u, int *info) {
    StblSgpu q{};
    q.model = r->model, q.fwd = r->fwd, q.logits = r->logits, q.cb = r->cb, q.head = r->head, q.x = r->x;
    q.V = r->V, q.dim = r->dim, q.n = r->n, q.maxpos = r->maxpos, q.cap = r->cap, q.hb = r->hb, q.st = r->st;
    q.full = r->full ? 1 : stbl_sgpu_marked(&q);  // screened rows, unless a full head was computed for these rows since
    q.pos = pos, q.seed = seed, q.choice = choice, q.T = T, q.topk = top_k;
    return stbl_sgpu_run(&q, cnt, tok, y, u, info);
}

void stbl_crows_logit_at(const StblCRows *r, int count, const int *rows, const int *tokens, float *out) {
    const int n = r->n;
    if (n < 1 || n > r->maxpos) throw std::runtime_error("stbl_conc_logit_at: no rows");
    if (count < 1 || count > n * kRowsLogitAtCap) throw std::runtime_error("stbl_conc_logit_at: " + std::to_string(count) + " tokens");
    int cand[64] = {}, cnt[32] = {}, slot[64];
    if (r->maxpos * kRowsLogitAtCap > 64) throw std::runtime_error("stbl_conc_logit_at: too many positions");
    for (int i = 0; i < count; i++) {
        const int q = rows[i], t = tokens[i];
        if (q < 0 || q >= n || t < 0 || t >= r->V || cnt[q] == kRowsLogitAtCap)
            throw std::runtime_error("stbl_conc_logit_at: pair " + std::to_string(i) + " (row " + std::to_string(q) + ", token " + std::to_string(t) + ")");
        slot[i] = q * kRowsLogitAtCap + cnt[q]++;
        cand[slot[i]] = t;
    }
    int *cand_d = (int *)r->scr, *cnt_d = cand_d + r->maxpos * kRowsLogitAtCap;  // the screen's scratch: free after the forward
    float *val_d = (float *)(cnt_d + r->maxpos);
    crows_ck(cudaMemcpyAsync(cand_d, cand, sizeof(int) * r->maxpos * kRowsLogitAtCap, cudaMemcpyHostToDevice, r->st), "tokens");
    crows_ck(cudaMemcpyAsync(cnt_d, cnt, sizeof(int) * r->maxpos, cudaMemcpyHostToDevice, r->st), "counts");
    stbl_head_screen_fin(r->out4, val_d, r->head, r->x, r->dim, cand_d, cand_d, cnt_d, n, kRowsLogitAtCap, r->st);
    float val[64];
    crows_ck(cudaMemcpyAsync(val, val_d, sizeof(float) * n * kRowsLogitAtCap, cudaMemcpyDeviceToHost, r->st), "values");
    crows_ck(cudaStreamSynchronize(r->st), "sync");
    for (int i = 0; i < count; i++) out[i] = r->hb ? crows_bf16_round(val[slot[i]]) : val[slot[i]];
}

}  // extern "C"
