// Qwen3.8-Flash-Next's routing on the GPU (models/qwen4_exp/kernels_route.cu): the router's softmax, each position's top k and
// routed weights, and the forward's (position, expert) list, without the host. Not called by the forward yet: the forward
// routes as core/moe_sched.cu moe() does (the scores to the host, core/router.h). C linkage.
#pragma once
#include <cuda_runtime.h>

// The list (ints, kQwRtListInts of them): [0] U, the distinct experts; [kQwRtUe + u] expert u, in the order the core's moe()
// takes them (routed_all: by position, then rank, first occurrences); [kQwRtOff + u] the first pair of expert u (u = 0 .. U,
// the last = rows * K); [kQwRtPairs + q] pair q, j * K + i (position j, rank i), each expert's pairs in position then rank
// order: pair q is column q - off[u] of expert u, as moe()'s run_set numbers them (from the launch's first expert's off).
// Rows over kQwRtRows: [0] = -1 (no list; ids and w are written).
constexpr int kQwRtRows = 8, kQwRtK = 16, kQwRtPairsMax = kQwRtRows * kQwRtK;
constexpr int kQwRtUe = 1, kQwRtOff = kQwRtUe + kQwRtPairsMax, kQwRtPairs = kQwRtOff + kQwRtPairsMax + 1;
constexpr int kQwRtListInts = kQwRtPairs + kQwRtPairsMax;

#ifdef __cplusplus
extern "C" {
#endif

// logits [rows][E] (the router GEMV's fp32 outputs): h [rows][E] (non-null) gets the softmax scores as
// ops/router_softmax.cu's variant (kernels.h STBL_RS_*) computes them (the same arithmetic); ids [rows][K] each row's top K of
// score + bias (bias [E] or null for none; ties to the lower expert: core/moe_sched.cu top_k), w [rows][K] its routed weights
// (core/router.h route_weight on SumRule::kRank's sum: the K scores added one by one in rank order, then
// w = s / (sum + 1e-20) * scale), and with rows <= kQwRtRows the list (non-null). E 512 (any variant; the 4-bit checkpoint's rules, so 256, a BF16 checkpoint's, is refused), K <= kQwRtK. Returns 0, or -1 for
// arguments it does not take.
int stbl_qw_route_topk(const float *logits, float *h, const float *bias, int rows, int E, int K, float scale, int variant, int *ids,
                       float *w, int *list, cudaStream_t st);

#ifdef __cplusplus
}
#endif
