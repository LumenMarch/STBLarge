// Interleaved RoPE (adjacent pairs rotate together, pair i at frequency i; no YaRN) with BF16 cos / sin and BF16 results:
// Hy4-flash's attention (θ by layer type), its indexer's queries and group keys, GLM-style models. A compile unit (S10): its
// kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// Row p of the table [ctx][rope / 2][cos, sin]: freq = float(p) * inv_freq[i] in fp32, cos / sin of it in fp32 (CUDA cosf /
// sinf, as torch's `freqs.cos()` on the device), rounded to BF16 (Transformers PR #50903 c2ec850 modeling_hy_v4_flash.py
// HYV4FlashRotaryEmbedding.forward: `freqs = position_ids[..., None].float() * inv_freq`, `cos = freqs.cos() *
// attention_scaling` with attention_scaling 1.0, `cos.to(dtype=x.dtype)` with x the BF16 activations).
__global__ void k_rope_table_il(float *table, const float *inv_freq, int half, int ctx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half * ctx) return;
    const int p = i / half, f = i % half;
    const float a = __fmul_rn((float)p, inv_freq[f]);
    table[2 * (size_t)i] = bf16r(cosf(a));
    table[2 * (size_t)i + 1] = bf16r(sinf(a));
}

// apply_rotary_pos_emb (same file): q_embed = q.float() * cos + rotate_half(q).float() * sin, rotate_half(x)[2i] = -x[2i + 1],
// [2i + 1] = x[2i], cos / sin repeat_interleave(2) of the first half (pair i: frequency i); separate fp32 products and sum
// (no FMA), then `.to(original_dtype)`: BF16.
__global__ void k_rope_il(float *x, size_t xstride, int heads, int width, int off, const float *table, int pos0, int half, const int *dpos) {
    pdl_wait();
    if (dpos) pos0 = *dpos;  // a CUDA graph's replay: the position from the device
    const int j = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * half) return;
    const int h = i / half, f = i % half;
    float *v = x + j * xstride + (size_t)h * width + off + 2 * f;
    const float *cs = table + ((size_t)(pos0 + j) * half + f) * 2;
    const float c = cs[0], s = cs[1], x0 = v[0], x1 = v[1];
    v[0] = bf16r(__fadd_rn(__fmul_rn(x0, c), __fmul_rn(-x1, s)));
    v[1] = bf16r(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
}

}  // namespace

extern "C" {

// table [ctx][rope / 2][2] (device) from inv_freq [rope / 2] (device fp32, as the reference computes it on the host).
void stbl_rope_table_il(float *table, const float *inv_freq, int rope, int ctx, cudaStream_t st) {
    const int half = rope / 2;
    k_rope_table_il<<<GRID(half * ctx, 256), 256, 0, st>>>(table, inv_freq, half, ctx);
}

// n positions pos0 .. pos0 + n - 1: in row j (x + j * xstride), heads of `width` floats, the rope floats from `off` of each.
void stbl_rope_il(float *x, size_t xstride, int n, int heads, int width, int off, int rope, const float *table, int pos0,
                  cudaStream_t st) {
    const int half = rope / 2;
    if (n > 0) launch(k_rope_il, dim3(GRID(heads * half, 128), n), 128, 0, st, x, xstride, heads, width, off, table, pos0, half, (const int *)nullptr);
}
// stbl_rope_il at positions *dpos + j (device).
void stbl_rope_il_dev(float *x, size_t xstride, int n, int heads, int width, int off, int rope, const float *table, const int *dpos,
                      cudaStream_t st) {
    const int half = rope / 2;
    if (n > 0) launch(k_rope_il, dim3(GRID(heads * half, 128), n), 128, 0, st, x, xstride, heads, width, off, table, 0, half, dpos);
}

}  // extern "C"
