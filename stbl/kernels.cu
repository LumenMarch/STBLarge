// STBLarge DeepSeek-V4.1 kernels. Every activation buffer is fp32; where the official model keeps a
// tensor in bf16 the producing kernel rounds to bf16 (round to nearest even), so the values match the
// official inference/model.py. Decode only (one token): matrix products are GEMVs.
#include "kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

namespace {
#include "ops/common.cuh"
#include "ops/act_quant.cu"
#include "ops/gemv_fp8_block.cu"
#include "ops/gemv_mxfp4.cu"
#include "ops/expert_cols.cu"
#include "ops/gemv_n.cu"
#include "ops/convert.cu"
#include "ops/gemv_bf16.cu"
#include "ops/gemv_f32.cu"
#include "ops/norm.cu"
#include "ops/rope.cu"
#include "ops/hc_mhc.cu"
#include "ops/attn_mqa.cu"
#include "ops/router.cu"
#include "ops/swiglu.cu"
#include "ops/moe_sum.cu"
#include "ops/weight_quant.cu"
#include "models/deepseek_v41/kernels_engram.cu"
#include "models/deepseek_v41/kernels_dsa.cu"
#include "ops/hc_mean.cu"
#include "ops/embed.cu"
#include "ops/argmax.cu"
#include "ops/topk.cu"
#include "ops/kv_ring.cu"

#include "prefill_kernels.cuh"

}  // namespace

// ---- host wrappers --------------------------------------------------------------------------------

#define GRID(n, b) (((n) + (b) - 1) / (b))
#include "ops/dispatch.cu"
#include "ops/head_screen.cu"
#include "ops/gemv_mx6.cu"
#include "ops/draft_screen.cu"
#include "models/deepseek_v41/kernels_fused.cu"


extern "C" {
#include "ops/api.cu"

#include "prefill_host.cuh"

}  // extern "C"
