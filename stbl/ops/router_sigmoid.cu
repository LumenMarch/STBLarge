// The router's sigmoid scores (core/router.h ScoreFn::kSigmoid: Hy4-flash, GLM-5.3). A compile unit (S10): its kernels and
// the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// s = sigmoid(logit) in fp32, as torch's sigmoid on a float tensor computes it (aten UnaryOpsKernel.cu sigmoid_kernel_cuda:
// one / (one + std::exp(-a)) in the op math type; the router's logits are fp32: Transformers PR #50903 c2ec850
// modeling_hy_v4_flash.py HYV4FlashTopkRouter.forward, `router_logits.sigmoid()`).
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.f / (1.f + expf(-x)); }

__global__ void k_sigmoid(float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) s[i] = sigmoid_f32(s[i]);
}

// k_sigmoid of s into h (pinned host memory the host reads after the stream's event: no copy node).
__global__ void k_sigmoid_to(float *h, const float *s, int n) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = sigmoid_f32(s[i]);
}

}  // namespace

extern "C" {

void stbl_sigmoid(float *s, int n, cudaStream_t st) {
    if (stbl_rs_take(s, s, n, st)) return;  // the router softmax when set (ops/router_softmax.cu)
    launch(k_sigmoid, GRID(n, 256), 256, 0, st, s, n);
}

void stbl_sigmoid_to(float *h, const float *s, int n, cudaStream_t st) {
    if (stbl_rs_take(h, s, n, st)) return;  // the router softmax when set (ops/router_softmax.cu)
    launch(k_sigmoid_to, GRID(n, 256), 256, 0, st, h, s, n);
}

}  // extern "C"
