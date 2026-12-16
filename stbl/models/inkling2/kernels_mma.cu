// Inkling 2 (models/inkling2/kernels.h): the routed experts' matrix products, W4A4 (NVFP4 layers) and W8A8 (MXFP8 layers), in the
// factored form of the checkpoint's quantization: products of code x block scale on both sides (exact in fp32), fp32
// accumulation, the outer factors last. The order of the fp32 accumulation is the hardware's or a parameter's:
//   arm 0  the block-scaled MMA (m16n8k64 kind::mxf4nvf4 scale_vec::4X e2m1 x e2m1 ue4m3; m16n8k32 kind::mxf8f6f4
//          scale_vec::1X e4m3 x e4m3 ue8m0), the K blocks chained in the accumulator from 0
//   arm 1  the same MMA, each K block from 0, the blocks' sums added in fp32 in K order
//   arm 2  fp32 fma on the CUDA cores, k ascending from 0
//   arm 3  the official FP32 GEMM's order for one row (MXFP8; NVFP4 takes arm 1, its sums being exact)
// A warp computes 8 weight rows (the MMA's N) for 8 tokens (A rows 0..7; rows 8..15 zero). Every lane of a quad holds its token's
// and its weight row's scale bytes, so the scale lane the MMA reads within the quad does not matter. Fragments (PTX ISA, mma
// m16n8k64 .e2m1 / m16n8k32 .e4m3): lane = 4 g + t; A a0 row g, k 8t.. (FP4) / 4t.. (FP8), a2 the second half of K; B b0
// column g, the same k, b1 the second half; C c0, c1 row g, columns 2t, 2t + 1. The block-scaled MMA needs sm_120a / sm_121a (or
// the sm_12xf family): a build without it refuses arms 0 and 1 at the entry.
#include "models/inkling2/kernels.h"
#include "models/inkling2/tree_dot.cuh"
#include "ops/common.cuh"

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define IK_MMA_HW 1
#else
#define IK_MMA_HW 0
#endif

__device__ int ik_mma_hw = IK_MMA_HW;

namespace {

__device__ __forceinline__ void ik_mma_fp4(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if IK_MMA_HW
    const uint32_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

__device__ __forceinline__ void ik_mma_fp8(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if IK_MMA_HW
    const uint32_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

// y[tok][row] for 8 tokens x 8 rows a warp. kFp4: codes two a byte (k / 2 bytes a row), an E4M3 scale per 16, the epilogue
// bf16(fp32(fp32(xa / 1536) * alpha) * acc) (alpha from *ap when ap is given); else E4M3 codes (k bytes a row), a UE8M0 scale per
// 32, bf16(acc).
template <bool kFp4>
__global__ void __launch_bounds__(256) ik_mm(float *y, const uint8_t *wq, const uint8_t *ws, float alpha, const float *ap, const uint8_t *xq,
                                             const uint8_t *xs, const float *xa, int rows, int k, int n, int part) {
    pdl_wait();
    if (ap) alpha = *ap;
    constexpr int KB = kFp4 ? 64 : 32, SB = kFp4 ? 16 : 32;  // k a MMA, k a scale byte
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8, tok = blockIdx.y * 8 + g;
    if (n0 >= rows) return;
    const int rb = kFp4 ? k / 2 : k, sr = k / SB;
    const bool live = tok < n;
    const uint8_t *arow = xq + (size_t)(live ? tok : 0) * rb, *asr = xs + (size_t)(live ? tok : 0) * sr;
    const uint8_t *wrow = wq + (size_t)(n0 + g) * rb, *wsr = ws + (size_t)(n0 + g) * sr;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kb = 0; kb < k / KB; kb++) {
        const int o = kb * 32;  // the K block's first byte (64 e2m1 or 32 e4m3)
        const uint32_t a0 = live ? *(const uint32_t *)(arow + o + 4 * t) : 0u, a2 = live ? *(const uint32_t *)(arow + o + 16 + 4 * t) : 0u;
        const uint32_t b0 = *(const uint32_t *)(wrow + o + 4 * t), b1 = *(const uint32_t *)(wrow + o + 16 + 4 * t);
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        float *cc = part ? c : acc;
        if constexpr (kFp4) {
            const uint32_t sfa = live ? *(const uint32_t *)(asr + kb * 4) : 0u, sfb = *(const uint32_t *)(wsr + kb * 4);
            ik_mma_fp4(cc, a0, a2, b0, b1, sfa, sfb);
        } else {
            const uint32_t sfa = live ? asr[kb] : 127u, sfb = wsr[kb];
            ik_mma_fp8(cc, a0, a2, b0, b1, sfa, sfb);
        }
        if (part)
#pragma unroll
            for (int j = 0; j < 4; j++) acc[j] = __fadd_rn(acc[j], c[j]);
    }
    if (!live) return;
    float *o = y + (size_t)tok * rows + n0 + 2 * t;
    if constexpr (kFp4) {
        const float sc = __fmul_rn(__fdiv_rn(xa[tok], 1536.f), alpha);
        o[0] = bf16r(__fmul_rn(sc, acc[0])), o[1] = bf16r(__fmul_rn(sc, acc[1]));
    } else {
        o[0] = bf16r(acc[0]), o[1] = bf16r(acc[1]);
    }
}

__device__ __forceinline__ float ik_e2m1_val(uint32_t c) {
    const float v = (c & 7) < 4 ? __fmul_rn((float)(c & 7), .5f) : (c & 7) == 4 ? 2.f : (c & 7) == 5 ? 3.f : (c & 7) == 6 ? 4.f : 6.f;
    return (c & 8) ? -v : v;
}

__device__ __forceinline__ float ik_e4m3_v(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : __fmul_rn((float)m, 0x1p-9f);
    return (b & 0x80) ? -v : v;
}

__device__ __forceinline__ float ik_e8m0_v(uint32_t b) { return b ? __uint_as_float(b << 23) : 0x1p-127f; }

// Arms 2 and 3: a thread an output, value = code x block scale (exact), summed in the order of the tree (W, tile, comb)
// (tree_dot.cuh): arm 2 (1, k, 0), fma from 0 with k ascending; arm 3 (16, k, 1), the order of the official FP32 GEMM (cuBLAS,
// x @ w.t()) for one row, as a summation-tree probe of it reads it; a caller may give any tree.
template <bool kFp4>
__global__ void ik_mm_fma(float *y, const uint8_t *wq, const uint8_t *ws, float alpha, const float *ap, const uint8_t *xq, const uint8_t *xs,
                          const float *xa, int rows, int k, int n, int W, int tile, int comb) {
    pdl_wait();
    if (ap) alpha = *ap;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * rows) return;
    const int tok = i / rows, r = i % rows;
    constexpr int SB = kFp4 ? 16 : 32;
    const int rb = kFp4 ? k / 2 : k, sr = k / SB;
    float acc = ik_tree_dot(
        [&](int j, float &xv, float &wv) {
            if constexpr (kFp4) {
                xv = __fmul_rn(ik_e2m1_val((xq[(size_t)tok * rb + j / 2] >> (4 * (j & 1))) & 15), ik_e4m3_v(xs[(size_t)tok * sr + j / SB]));
                wv = __fmul_rn(ik_e2m1_val((wq[(size_t)r * rb + j / 2] >> (4 * (j & 1))) & 15), ik_e4m3_v(ws[(size_t)r * sr + j / SB]));
            } else {
                xv = __fmul_rn(ik_e4m3_v(xq[(size_t)tok * rb + j]), ik_e8m0_v(xs[(size_t)tok * sr + j / SB]));
                wv = __fmul_rn(ik_e4m3_v(wq[(size_t)r * rb + j]), ik_e8m0_v(ws[(size_t)r * sr + j / SB]));
            }
        },
        k, W, tile, comb);
    if constexpr (kFp4) acc = __fmul_rn(__fmul_rn(__fdiv_rn(xa[tok], 1536.f), alpha), acc);
    y[i] = bf16r(acc);
}

// Arm 3 for MXFP8 and one token (the experts' calls), the same values and order as ik_mm_fma's (16, k, 1) but read the way a GEMV
// reads: half a warp a row (8 rows a block of 128), lane l adding the products k = l, l + 16, ... by fma from 0, then xor halving
// 8, 4, 2, 1 as lane 0 sees it. The token's values (code x scale, exact) once into shared memory; each row's codes 256 at a time
// through shared memory in 16-byte words. k a multiple of 256, rows 16-byte aligned.
__global__ void __launch_bounds__(128) ik_mx8_16(float *y, const uint8_t *wq, const uint8_t *ws, const uint8_t *xq, const uint8_t *xs, int rows, int k) {
    pdl_wait();
    extern __shared__ float ik_sm[];
    float *xv = ik_sm;
    for (int j = threadIdx.x; j < k; j += 128) xv[j] = __fmul_rn(ik_e4m3_v(xq[j]), ik_e8m0_v(xs[j / 32]));
    __syncthreads();
    const int h = threadIdx.x / 16, l = threadIdx.x & 15, r = blockIdx.x * 8 + h, sr = k / 32;
    const bool live = r < rows;
    uint4 *stage = (uint4 *)(ik_sm + k) + h * 16;
    const uint8_t *sb = (const uint8_t *)stage;
    const uint4 *src = (const uint4 *)(wq + (size_t)(live ? r : 0) * k);
    const uint8_t *wsr = ws + (size_t)(live ? r : 0) * sr;
    float acc = 0.f;
    for (int c0 = 0; c0 < k; c0 += 256) {
        __syncwarp();
        const uint4 zero = {};
        stage[l] = live ? __ldcs(src + c0 / 16 + l) : zero;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const int j = c0 + l + 16 * i;
            acc = __fmaf_rn(xv[j], __fmul_rn(ik_e4m3_v(sb[l + 16 * i]), ik_e8m0_v(wsr[j / 32])), acc);
        }
    }
    for (int off = 8; off > 0; off /= 2) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, off));
    if (live && l == 0) y[r] = bf16r(acc);
}

int mma_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, ik_mma_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

// tree (W, tile, comb) for arm 4 only. NVFP4's products and sums are exact in fp32 (any order gives the same bits), so its
// arm 3 is arm 1, the MMA.
template <bool kFp4>
void mm(const char *what, float *y, const uint8_t *wq, const uint8_t *ws, float alpha, const float *ap, const uint8_t *xq, const uint8_t *xs,
        const float *xa, int rows, int k, int n, int arm, cudaStream_t st, const int *tree = nullptr) {
    if (rows <= 0 || rows % 8 || k <= 0 || k % (kFp4 ? 64 : 32) || n < 0 || arm < 0 || arm > (tree ? 4 : 3))
        throw std::runtime_error(std::string(what) + ": " + std::to_string(rows) + " x " + std::to_string(k) + " arm " + std::to_string(arm));
    if (kFp4 && arm == 3) arm = 1;
    if (arm == 4 && (tree[0] < 1 || tree[0] > 32 || tree[1] < 1 || (tree[2] == 1 && (tree[0] & (tree[0] - 1))) || tree[2] < 0 || tree[2] > 1))
        throw std::runtime_error(std::string(what) + ": tree " + std::to_string(tree[0]) + " / " + std::to_string(tree[1]) + " / " + std::to_string(tree[2]));
    if (arm < 2 && mma_hw() != 1) throw std::runtime_error(std::string(what) + ": built without the block-scaled MMA (needs sm_120a / sm_121a)");
    if (!kFp4 && arm == 3 && n == 1 && k % 256 == 0 && !((uintptr_t)wq & 15)) {  // the experts' one-token calls
        launch(ik_mx8_16, (unsigned)GRID(rows, 8), 128, (size_t)k * 4 + 8 * 256, st, y, wq, ws, xq, xs, rows, k);
        return;
    }
    if (arm >= 2) {
        const int W = arm == 2 ? 1 : arm == 3 ? 16 : tree[0], tile = arm == 4 ? tree[1] : k, comb = arm == 2 ? 0 : arm == 3 ? 1 : tree[2];
        launch(ik_mm_fma<kFp4>, dim3(GRID(n * rows, 256)), 256, 0, st, y, wq, ws, alpha, ap, xq, xs, xa, rows, k, n, W, tile, comb);
    } else {
        launch(ik_mm<kFp4>, dim3(GRID(rows, 64), GRID(n, 8)), 256, 0, st, y, wq, ws, alpha, ap, xq, xs, xa, rows, k, n, arm);
    }
}

}  // namespace

extern "C" {

void stbl_ik_nvfp4_mm(float *y, const uint8_t *wq, const uint8_t *ws, float alpha, const uint8_t *xq, const uint8_t *xs, const float *xa,
                      int rows, int k, int n, int arm, cudaStream_t st) {
    mm<true>("stbl_ik_nvfp4_mm", y, wq, ws, alpha, nullptr, xq, xs, xa, rows, k, n, arm, st);
}

void stbl_ik_nvfp4_mm_p(float *y, const uint8_t *wq, const uint8_t *ws, const float *alpha, const uint8_t *xq, const uint8_t *xs, const float *xa,
                        int rows, int k, int n, int arm, cudaStream_t st) {
    mm<true>("stbl_ik_nvfp4_mm_p", y, wq, ws, 0.f, alpha, xq, xs, xa, rows, k, n, arm, st);
}

void stbl_ik_mx8_mm(float *y, const uint8_t *wq, const uint8_t *ws, const uint8_t *xq, const uint8_t *xs, int rows, int k, int n, int arm,
                    cudaStream_t st) {
    mm<false>("stbl_ik_mx8_mm", y, wq, ws, 1.f, nullptr, xq, xs, nullptr, rows, k, n, arm, st);
}

void stbl_ik_mx8_mm_tree(float *y, const uint8_t *wq, const uint8_t *ws, const uint8_t *xq, const uint8_t *xs, int rows, int k, int n, int W,
                         int tile, int comb, cudaStream_t st) {
    const int tree[3] = {W, tile, comb};
    mm<false>("stbl_ik_mx8_mm_tree", y, wq, ws, 1.f, nullptr, xq, xs, nullptr, rows, k, n, 4, st, tree);
}

}  // extern "C"
