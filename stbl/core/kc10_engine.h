#pragma once
#include "kc10_api.h"
#include <cstdint>
#include <string>
#include <vector>

struct stbl_model;
#pragma GCC visibility push(hidden)
namespace kc13 {
struct Landing;
struct Load {
    const std::string &dir;
    const std::vector<std::string> &paths;
    const std::vector<uint64_t> &dseg_at, &dseg_bytes;
    const std::vector<uint32_t> &seg_lgk;
    uint64_t experts;
    const uint32_t *rows;
    const uint64_t *scales;
};
Landing *open(stbl_model *, const Load &s, uint64_t *capacities, uint64_t *offsets, uint64_t &slot, uint64_t fp8_slot);
Landing *find(const stbl_model *);
uint64_t index_bytes(const Landing *);
void gemv(const void *const *w, const int *nc, const float *const *x, float *const *y,
          int n, int rows, int k, cudaStream_t stream);
struct Batch {
    int ne, q, dim, inter;
    const uint8_t *const *slot;
    const int *q0, *cnt;
    const uint64_t *mat_at;
    const float *xq;
    const int *xi_h, *yi;
    float *g, *u, *mid, *dout;
    uint16_t *eo;
};
void batch(const Batch &, float limit, cudaStream_t main, cudaStream_t st, bool check);
} // namespace kc13
#pragma GCC visibility pop
