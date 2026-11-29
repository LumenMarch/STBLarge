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

struct stbl_model;
extern "C" void stbl_kc10_decide_layout();
#pragma GCC visibility push(hidden)
namespace kc13 {
void require_store(bool eligible);
int budget(int slots, bool fixed, int topk, uint64_t expert_bytes, uint64_t index);
void close(const stbl_model *);
}
#pragma GCC visibility pop
