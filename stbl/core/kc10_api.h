// Extension declarations. Keep the original P7 compilation inputs identical to the baseline.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {
int stbl_p7c_layout10();
int stbl_gemv_fp8b_cols_kc10(const void *const *w, const int *nc, const float *const *x, float *const *y,
                             int n, int rows, int k, int round_out, cudaStream_t st);
// Offsets and lengths are in original FP8 bytes. meta is a device conversion record.
int stbl_kc11_pack(const uint8_t *src, uint8_t *slot, const uint8_t *meta, int rows, int k,
                   uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st);
int stbl_kc11_pack_host(const uint8_t *host, uint8_t *slot, const uint8_t *meta, int rows, int k,
                        uint32_t first, uint32_t bytes, uint32_t cap, int max_blocks, cudaStream_t st);
int stbl_kc11_back(const uint8_t *slot, uint8_t *host, int rows, int k, uint32_t first, uint32_t bytes);
}

// STBL_PF_XBATCH (kc10_xbatch.cu, 0; GLM's recipe: 1): the layer-wise prefill's experts on kc10 slots as one batched kernel per matrix,
// every output bit for bit stbl_gemv_fp8b_cols_kc10's. glm_expert_batch_10 hands it a batch: stbl_pf_xbatch_glm returns 1 when
// it computed the batch (=1), 2 when the existing path is to run and stbl_pf_xbatch_glm_check to compare after it (=2), 0
// otherwise (off, a shape it does not take, no item over 8 pairs). stbl_kc10_xbatch: ne matrices w[j] (kc10 slots, rows x k), matrix j's pairs
// q0[j] .. q0[j] + cnt[j] - 1, pair q's QA128 input row x + (xi ? xi[q] : q) * ldx, its output y + q * ldy; returns 0 for a shape
// it does not take (rows % 64, k % 128). stbl_pf_xbatch_mode sets the mode (benchmarks; GLM's recipe default, res_io.cpp).
struct StblXbGlm {
    int ne, q, dim, inter;
    const uint8_t *const *slot;
    const int *q0, *cnt;
    const uint64_t *mat_at;
    const float *xq;
    const int *xi, *yi;
    float *g, *u, *mid, *dout;
    uint16_t *eo;
    float limit;
    int trace;
};
extern "C" {
int stbl_pf_xbatch_glm(const StblXbGlm *b, cudaStream_t main, cudaStream_t st);
void stbl_pf_xbatch_glm_check(const StblXbGlm *b, cudaStream_t st);
int stbl_kc10_xbatch(const void *const *w, const int *q0, const int *cnt, int ne, const float *x, const int *xi, int ldx, float *y, int ldy,
                     int rows, int k, int ro, cudaStream_t st);
void stbl_pf_xbatch_mode(int mode);
}

struct stbl_model;
extern "C" void stbl_kc10_decide_layout();
#pragma GCC visibility push(hidden)
namespace kc13 {
void require_store(bool eligible);
int budget(int slots, bool fixed, int topk, uint64_t expert_bytes, uint64_t index);
void close(const stbl_model *);
}
#pragma GCC visibility pop
