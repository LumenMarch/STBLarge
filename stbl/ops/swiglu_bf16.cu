// SwiGLU with the rounding of a BF16 model run step by step in torch (each elementwise op computes in fp32 and rounds to
// BF16): silu(gate) rounded, then its product with up rounded. Hy4-flash: the routed experts on their merged gate / up rows
// (gate clamped above, up both ways), the shared expert, the dense FFN and the draft head's MLPs (no clamp). A compile unit
// (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// F.silu on a BF16 tensor (aten ActivationSiluKernel.cu: x / (1 + exp(-x)) in the op math type), rounded to BF16.
__device__ __forceinline__ float silu_bf16(float x) { return bf16r(x / (1.f + expf(-x))); }

// Pair p of cnt: gu [p][2 inter] (gate, then up: HYV4FlashExperts._apply_gate's gate_up.chunk(2, dim=-1)) -> mid [p][inter].
// limit > 0: gate.clamp(max=limit), up.clamp(-limit, limit) (exact on BF16 values: limit is one).
__global__ void k_swiglu2_bf16(float *mid, const float *gu, int inter, float limit) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inter) return;
    const float *row = gu + (size_t)blockIdx.y * 2 * inter;
    float g = row[i], u = row[inter + i];
    if (limit > 0) g = fminf(g, limit), u = fminf(fmaxf(u, -limit), limit);
    mid[(size_t)blockIdx.y * inter + i] = bf16r(silu_bf16(g) * u);
}

// out = bf16(bf16(silu(g)) * u): HYV4FlashMLP's act_fn(gate_proj(x)) * up_proj(x).
__global__ void k_silu_mul_bf16(float *out, const float *g, const float *u, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = bf16r(silu_bf16(g[i]) * u[i]);
}

}  // namespace

extern "C" {

void stbl_swiglu2_bf16(float *mid, const float *gu, int cnt, int inter, float limit, cudaStream_t st) {
    if (cnt > 0) launch(k_swiglu2_bf16, dim3(GRID(inter, 256), cnt), 256, 0, st, mid, gu, inter, limit);
}

void stbl_silu_mul_bf16(float *out, const float *g, const float *u, int n, cudaStream_t st) {
    launch(k_silu_mul_bf16, GRID(n, 256), 256, 0, st, out, g, u, n);
}

}  // extern "C"
