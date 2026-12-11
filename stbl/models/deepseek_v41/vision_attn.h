// DeepSeek-V4.1 vision attention in FlashAttention-2's order (vision_attn.cu; no cuBLAS).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// o = softmax(q k^T / sqrt(hd)) v over all n positions (bidirectional), each head on its own. q, k, v, o: BF16 bits [heads][n][hd],
// device memory; hd must be 64. Launches on st; throws std::runtime_error on a launch error.
void ds_vis_attention(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *o, int heads, int n, int hd, cudaStream_t st);
