// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the dense MXFP8 projections (kq_nvfp4.h stbl_qw_mxfp8_*), in the arithmetic of
// the vLLM build's b12x 1.3.0 blockscaled GEMM (gemm/blockscaled/_ops.py: A16 for a batch of at most 8 rows, the quantized path for
// more; the projections' shapes are not in the GB10 table, so its heuristic (128, 64, split 4) applies: _policy.py:63-70).
//   A16   (_a16.py:136-183, _lib/dense_gemm.py:6557-6577, the DenseGemmKernel weight_only form): the activations stay BF16; each
//         weight pair decoded in the kernel as mxfp8_pair_to_bf16x2_sm120 does (intrinsics.py:2974-2996: cvt.rn.bf16x2.e4m3x2,
//         the scale byte twice through cvt.rn.bf16x2.ue8m0x2, mul.bf16x2); BF16 mma.sync m16n8k16 (MmaF16BF16Op, no K
//         permutation for A16: dense_gemm.py:990-1024), A = the activations (positions on M), B = the decoded weights (outputs on
//         N); the K tiles of 64 split in parts = min(4, K / 64), part p taking tiles [p T / parts, (p + 1) T / parts)
//         (dense_gemm.py:2133-2135), each a chain of the tiles' 4 K blocks of 16 in order from 0 (:2521-2524); the parts' fp32
//         partial sums (times alpha 1: :3060-3065) into ws [part][n][rows], then added from 0 in part order and rounded to BF16
//         (_DenseSplitKReduce, dense_gemm.py:6531-6538). One part (K = 64) writes bf16(acc) directly (_a16.py:163-183).
//   W8A8  (_linear.py:537-580 -> gemm/_shared/block_fp8.py:545 quantize_mxfp8_rows_cute, then dense_gemm MXFP8 x MXFP8): each row
//         quantized per 32 values (_lib/quant/mxfp8_rows.py:118-160): amax = max |x| (from |x0|), scale byte = pow2_ceil_ue8m0(
//         amax * fp32(1 / 448)) by integer bit operations (intrinsics.py:5605-5650; 127 when amax is 0), inverse scale =
//         ex2.approx.f32(127 - byte) (:5703-5730), codes = cvt.rn.satfinite.e4m3x2.f32(x * inverse) (:4336-4372); then
//         mma.sync m16n8k32 kind::mxf8f6f4 block_scale scale_vec::1X e4m3 x e4m3 with ue8m0 scales, the K blocks of 32 in order
//         from 0, no K split (more than 8 rows), y = bf16(acc) (alpha 1).
// To check on the machine (qwen-nv-k1): the K permutation CUTLASS's sm120 helpers give the FP8 MMA (get_permutation_mnk, not in
// the copied sources): kQwW8a8KPerm below is the order of the four 8-byte chunks of a K block of 32 in the MMA's K slots (the
// identity until measured); the scale-factor lane mapping of scale_vec::1X (taken as the block-scaled FP4 MMA's: kernels_nvfp4.cu).
// The block-scaled MMA and the ue8m0 to bf16x2 conversion need sm_120a / sm_121a (or the sm_12xf family): a build without
// them refuses at the entry. A compile unit.
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_dense_dev.cuh"  // the shared expert's elementwise steps (STBL_QW_FUSE's epilogues)
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/nvfp4_quant.cuh"

// Whether this build's kernels carry the family-specific instructions (KQ_E2M1_HW: the same architecture test).
__device__ int kq_mxfp8_hw = KQ_E2M1_HW;

namespace {

// The MMA's K slot chunk c (slots 8 c .. 8 c + 7 of a K block of 32) holds the activations' and weights' logical chunk
// kQwW8a8KPerm[c]. Identity until qwen-nv-k1 measures the reference's order.
__constant__ int kQwW8a8KPerm[4] = {0, 1, 2, 3};

// Two BF16 values held in fp32 (the upper halves), the lower k in the low half.
__device__ __forceinline__ uint32_t kq_bf16x2(float lo, float hi) { return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u); }

// mxfp8_pair_to_bf16x2_sm120 (intrinsics.py:2974-2996), its PTX: packed's low 16 bits two E4M3 (the lower k in the low byte).
// cvt.rn.bf16x2.e4m3x2 is PTX ISA 9.2 (CUDA 13.2); for CUDA 13.0's ptxas the pair goes E4M3 -> f16x2 -> f32 -> bf16x2, each step
// exact (an E4M3 value has at most 4 significant bits and lies in 2^-9 .. 448: an f16 normal or 0, and a BF16), so the same bits.
__device__ __forceinline__ uint32_t kq_mx8_pair(uint32_t packed, uint32_t scale) {
    uint32_t r = 0;
#if KQ_E2M1_HW
    asm("{\n\t.reg .b16 q, sf, hlo, hhi;\n\t.reg .b32 halves, values, factors, sf_pair;\n\t.reg .f32 flo, fhi;\n\t"
        "cvt.u16.u32 q, %1;\n\tcvt.rn.f16x2.e4m3x2 halves, q;\n\tmov.b32 {hlo, hhi}, halves;\n\t"
        "cvt.f32.f16 flo, hlo;\n\tcvt.f32.f16 fhi, hhi;\n\tcvt.rn.bf16x2.f32 values, fhi, flo;\n\t"
        "shl.b32 sf_pair, %2, 8;\n\tor.b32 sf_pair, %2, sf_pair;\n\tcvt.u16.u32 sf, sf_pair;\n\t"
        "cvt.rn.bf16x2.ue8m0x2 factors, sf;\n\tmul.bf16x2 %0, values, factors;\n\t}"
        : "=r"(r)
        : "r"(packed), "r"(scale));
#endif
    return r;
}

__device__ __forceinline__ void kq_mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void kq_mma_mxf8(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
#if KQ_E2M1_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

// A lane's weight words of one K tile of 64: per K block of 16 the two E4M3 pairs of its B fragment (k0 + 2 t, k0 + 8 + 2 t), and
// the tile's two scale bytes (K 32 each).
struct KqA16W {
    uint32_t p[4][2], sc[2];
};
__device__ __forceinline__ void kq_a16_load(KqA16W &r, const uint8_t *wrow, const uint8_t *srow, int kt, int t) {
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
        const int k0 = kt * 64 + kb * 16;
        r.p[kb][0] = *(const uint16_t *)(wrow + k0 + 2 * t);
        r.p[kb][1] = *(const uint16_t *)(wrow + k0 + 8 + 2 * t);
    }
    r.sc[0] = srow[kt * 2], r.sc[1] = srow[kt * 2 + 1];
}

// One K tile's 4 K blocks into the accumulators, in order from 0.
__device__ __forceinline__ void kq_a16_tile(float *c, const KqA16W &r, const float *xr, bool live, int kt, int t) {
#pragma unroll
    for (int kb = 0; kb < 4; kb++) {
        const int k0 = kt * 64 + kb * 16;
        const uint32_t a0 = live ? kq_bf16x2(xr[k0 + 2 * t], xr[k0 + 2 * t + 1]) : 0u;
        const uint32_t a2 = live ? kq_bf16x2(xr[k0 + 8 + 2 * t], xr[k0 + 9 + 2 * t]) : 0u;
        const uint32_t sc = r.sc[kb >> 1];
        kq_mma_bf16(c, a0, 0u, a2, 0u, kq_mx8_pair(r.p[kb][0], sc), kq_mx8_pair(r.p[kb][1], sc));
    }
}

// A warp's split-K part: K tiles kt0 .. kt1 - 1 of output rows n0 .. n0 + 7 (N 8 of the MMA; lane g reads row n0 + g) on
// positions g < n (M; rows 8 .. 15 empty), into c (c[0], c[1]: position g, rows n0 + 2 t, + 1). Every thread passes pdl_wait;
// a warp with live false (past its matrix, or a part the K split does not have) then does nothing. kPre (STBL_QW_PREREAD): the
// first tile's weight words read before pdl_wait (resident weights, which no kernel writes; the activations only after it).
template <bool kPre>
__device__ __forceinline__ void kq_a16_part(float *c, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int k, int n,
                                            int n0, bool live_rows, int kt0, int kt1, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const uint8_t *wrow = w + (size_t)(n0 + g) * k, *srow = s + (size_t)(n0 + g) * (k / 32);
    KqA16W r;
    if (kPre && live_rows && kt0 < kt1) kq_a16_load(r, wrow, srow, kt0, t);
    pdl_wait();
    if (!live_rows) return;
    const bool live = g < n;
    const float *xr = x + (size_t)(live ? g : 0) * xs;
    for (int kt = kt0; kt < kt1; kt++) {
        if (!kPre || kt > kt0) kq_a16_load(r, wrow, srow, kt, t);
        kq_a16_tile(c, r, xr, live, kt, t);
    }
}

// A16: block (output rows 64 x, part y); a warp 8 output rows; the part's fp32 sums into ws [part][n][rows].
template <bool kPre>
__global__ void __launch_bounds__(256) kq_mxfp8_a16(float *ws, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows,
                                                     int k, int n, int parts) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8;
    const int T = k / 64, part = blockIdx.y, kt0 = part * T / parts, kt1 = (part + 1) * T / parts;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    kq_a16_part<kPre>(c, w, s, x, xs, k, n, n0, n0 < rows, kt0, kt1, lane);
    if (n0 >= rows || g >= n) return;
    float *o = ws + ((size_t)part * n + g) * rows + n0 + 2 * t;
    o[0] = c[0], o[1] = c[1];
}

// The parts added from 0 in part order, rounded to BF16 (one part: its value rounded).
__global__ void kq_mxfp8_a16_reduce(float *y, const float *ws, int count, int parts) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    float v = ws[i];
    if (parts > 1) {
        v = __fadd_rn(0.f, v);
        for (int p = 1; p < parts; p++) v = __fadd_rn(v, ws[(size_t)p * count + i]);
    }
    y[i] = bf16r(v);
}

// A16 of up to kA16M matrices that read the same x (one k) in one launch, the parts added inside the block (STBL_QW_MERGE).
constexpr int kA16M = 4;
struct KqA16Mats {
    const uint8_t *w[kA16M], *s[kA16M];
    float *y[kA16M];
    int rows[kA16M];
    int b0[kA16M + 1];  // matrix i's blocks: b0[i] .. b0[i + 1] - 1
    const float *sg;    // kQwA16Gate: the shared expert gate's outputs [n]
};

// The parts of one output added from 0 in part order and rounded to BF16, as kq_mxfp8_a16_reduce adds them (red: the parts' sums
// of the outputs at e, kA16Warps apart).
__device__ __forceinline__ float kq_a16_sum(const float *red, int parts) {
    float v = red[0];
    if (parts > 1) {
        v = __fadd_rn(0.f, v);
        for (int p = 1; p < parts; p++) v = __fadd_rn(v, red[p * 64]);
    }
    return bf16r(v);
}

// Block (16 output rows of one matrix): warp w takes rows 8 (w >> 2) .. + 7 of the block and part w & 3 (warps of a part the K
// split does not have only pass pdl_wait), each part's sums into shared memory; then 128 threads add each output's parts. kEpi
// (kq_nvfp4.h kQwA16*): kQwA16Plain y = the sum; kQwA16Gate y = shared_gate_val(sg[position], sum) (stbl_qw_shared_gate's step);
// kQwA16ActVllm / kQwA16ActHf (2 matrices of equal rows, gate and up): block 8 rows, warps 0 .. 3 the gate's, 4 .. 7 the up's,
// y[0] = shared_act_val(gate sum, up sum) (stbl_qw_shared_act's step, its form).
template <bool kPre, int kEpi>
__global__ void __launch_bounds__(256) kq_mxfp8_a16m(KqA16Mats d, const float *x, size_t xs, int k, int n, int parts) {
    constexpr bool kPair = kEpi == kQwA16ActVllm || kEpi == kQwA16ActHf;
    __shared__ float red[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, part = warp & 3, half = warp >> 2;
    int i = 0;
    if (!kPair)
        while (i + 1 < kA16M && (int)blockIdx.x >= d.b0[i + 1]) i++;
    const int mi = kPair ? half : i, rows = d.rows[mi];
    const int r0 = kPair ? (int)blockIdx.x * 8 : ((int)blockIdx.x - d.b0[i]) * 16;
    const int n0 = r0 + (kPair ? 0 : half * 8), T = k / 64, kt0 = part * T / parts, kt1 = (part + 1) * T / parts;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    kq_a16_part<kPre>(c, d.w[mi], d.s[mi], x, xs, k, n, n0, part < parts && n0 < rows, kt0, kt1, lane);
    red[warp][2 * lane] = c[0], red[warp][2 * lane + 1] = c[1];
    __syncthreads();
    if (threadIdx.x >= (kPair ? 64 : 128)) return;
    const int h = threadIdx.x >> 6, e = threadIdx.x & 63, g = e >> 3, row = r0 + h * 8 + (e & 7);  // e = 2 lane + j: lane 4 g + t
    if (g >= n || row >= rows) return;
    const float v = kq_a16_sum(&red[h * 4][e], parts);
    float *o = d.y[mi] + (size_t)g * rows + row;
    if (kPair) *o = shared_act_val<kEpi == kQwA16ActVllm ? kVllm : kHf>(v, kq_a16_sum(&red[4][e], parts));
    else if (kEpi == kQwA16Gate) *o = shared_gate_val(d.sg[g], v);
    else *o = v;
}

// mxfp8_rows: one thread a block of 32 values of a row -> 32 codes at xq [row][k] and the scale byte at sc [row][k / 32].
__global__ void kq_mxfp8_quant(uint8_t *xq, uint8_t *sc, const float *x, size_t xs, int k, int n) {
    pdl_wait();
    const int ks = k / 32, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * ks) return;
    const int r = i / ks, b = i % ks;
    const float *v = x + (size_t)r * xs + b * 32;
    float amax = fabsf(v[0]);
    for (int j = 1; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
    uint32_t bits = __float_as_uint(__fmul_rn(amax, 0x1.24924ap-9f));  // fp32(1 / 448)
    if (bits & 0x7fffffu) bits = (bits + 0x800000u) & 0x7f800000u;
    const uint32_t byte = amax == 0.f ? 127u : (bits >> 23) & 0xffu;
    float inv;
    asm("{\n\t.reg .s32 e;\n\t.reg .f32 ef;\n\tsub.s32 e, 127, %1;\n\tcvt.rn.f32.s32 ef, e;\n\tex2.approx.f32 %0, ef;\n\t}" : "=f"(inv) : "r"(byte));
    if (byte == 0) inv = 0.f;
    uint8_t *o = xq + (size_t)r * k + b * 32;
    for (int j = 0; j < 32; j += 2) {
        uint16_t pr;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pr) : "f"(__fmul_rn(v[j], inv)), "f"(__fmul_rn(v[j + 1], inv)));
        *(uint16_t *)(o + j) = pr;
    }
    sc[i] = (uint8_t)byte;
}

// 4 bytes of K slots 4 t' .. 4 t' + 3 of the K block at p (slot = 4 t'): the logical chunk the slot's chunk holds.
__device__ __forceinline__ uint32_t kq_k4(const uint8_t *p, int slot) {
    return *(const uint32_t *)(p + kQwW8a8KPerm[slot >> 3] * 8 + (slot & 7));
}

// W8A8: block (output rows 64 x, positions 16 y); a warp 8 output rows, 16 positions on M.
__global__ void __launch_bounds__(256) kq_mxfp8_w8a8(float *y, const uint8_t *w, const uint8_t *s, const uint8_t *xq, const uint8_t *xsc,
                                                      int rows, int k, int n) {
    pdl_wait();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * 8 + warp) * 8, m0 = blockIdx.y * 16;
    if (n0 >= rows) return;
    const int ks = k / 32;
    const bool l0 = m0 + g < n, l1 = m0 + g + 8 < n;
    const uint8_t *a_lo = xq + (size_t)(l0 ? m0 + g : 0) * k, *a_hi = xq + (size_t)(l1 ? m0 + g + 8 : 0) * k;
    const uint8_t *wrow = w + (size_t)(n0 + g) * k, *srow = s + (size_t)(n0 + g) * ks;
    const int sfa_m = m0 + g + 8 * (t & 1);  // lanes 4 g (row g) and 4 g + 1 (row g + 8) hold the A scales (selector 0)
    const uint8_t *sfa_row = xsc + (size_t)(sfa_m < n ? sfa_m : 0) * ks;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int kb = 0; kb < ks; kb++) {
        const int k0 = kb * 32;
        const uint32_t a0 = l0 ? kq_k4(a_lo + k0, 4 * t) : 0u, a1 = l1 ? kq_k4(a_hi + k0, 4 * t) : 0u;
        const uint32_t a2 = l0 ? kq_k4(a_lo + k0, 16 + 4 * t) : 0u, a3 = l1 ? kq_k4(a_hi + k0, 16 + 4 * t) : 0u;
        const uint32_t b0 = kq_k4(wrow + k0, 4 * t), b1 = kq_k4(wrow + k0, 16 + 4 * t);
        const uint32_t sfa = sfa_m < n ? sfa_row[kb] : 127u, sfb = srow[kb];
        kq_mma_mxf8(c, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    if (l0) {
        float *o = y + (size_t)(m0 + g) * rows + n0 + 2 * t;
        o[0] = bf16r(c[0]), o[1] = bf16r(c[1]);
    }
    if (l1) {
        float *o = y + (size_t)(m0 + g + 8) * rows + n0 + 2 * t;
        o[0] = bf16r(c[2]), o[1] = bf16r(c[3]);
    }
}

int mxfp8_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_mxfp8_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

void check(const char *what, int rows, int k, int n, int kdiv) {
    if (rows <= 0 || rows % 8 || k <= 0 || k % kdiv || n < 0)
        throw std::runtime_error(std::string(what) + ": shape " + std::to_string(rows) + " x " + std::to_string(k) + " not taken");
    if (mxfp8_hw() != 1) throw std::runtime_error(std::string(what) + ": built without the MXFP8 instructions (needs -arch=sm_120a / sm_121a)");
}

}  // namespace

extern "C" {

void stbl_qw_mxfp8_a16(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n, float *ws,
                       int pre, cudaStream_t st) {
    check("stbl_qw_mxfp8_a16", rows, k, n, 64);
    if (n > 8) throw std::runtime_error("stbl_qw_mxfp8_a16: more than 8 rows");
    if (n == 0) return;
    const int parts = std::min(4, k / 64);
    if (pre) launch(kq_mxfp8_a16<true>, dim3(GRID(rows, 64), parts), 256, 0, st, ws, w, s, x, xs, rows, k, n, parts);
    else launch(kq_mxfp8_a16<false>, dim3(GRID(rows, 64), parts), 256, 0, st, ws, w, s, x, xs, rows, k, n, parts);
    launch(kq_mxfp8_a16_reduce, dim3(GRID(n * rows, 256)), 256, 0, st, y, (const float *)ws, n * rows, parts);
}

void stbl_qw_mxfp8_a16_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x,
                             size_t xs, int k, int n, int epi, const float *sg, int pre, cudaStream_t st) {
    const bool pair = epi == kQwA16ActVllm || epi == kQwA16ActHf;
    if (nm < 1 || nm > kA16M) throw std::runtime_error("stbl_qw_mxfp8_a16_multi: " + std::to_string(nm) + " matrices");
    if (n > 8) throw std::runtime_error("stbl_qw_mxfp8_a16_multi: more than 8 rows");
    if (epi < kQwA16Plain || epi > kQwA16Gate || (pair && (nm != 2 || rows[0] != rows[1])) || (epi == kQwA16Gate && (nm != 1 || !sg)))
        throw std::runtime_error("stbl_qw_mxfp8_a16_multi: epilogue " + std::to_string(epi) + " on " + std::to_string(nm) + " matrices");
    KqA16Mats d = {};
    d.sg = sg;
    for (int i = 0; i < nm; i++) {
        check("stbl_qw_mxfp8_a16_multi", rows[i], k, n, 64);
        d.w[i] = w[i], d.s[i] = s[i], d.y[i] = y[i], d.rows[i] = rows[i];
        d.b0[i + 1] = d.b0[i] + GRID(rows[i], 16);
    }
    for (int i = nm + 1; i <= kA16M; i++) d.b0[i] = d.b0[nm];
    if (n == 0) return;
    const int parts = std::min(4, k / 64), nb = pair ? rows[0] / 8 : d.b0[nm];
    switch (epi * 2 + (pre ? 1 : 0)) {
#define A16M(e) \
    case e * 2: launch(kq_mxfp8_a16m<false, e>, nb, 256, 0, st, d, x, xs, k, n, parts); break; \
    case e * 2 + 1: launch(kq_mxfp8_a16m<true, e>, nb, 256, 0, st, d, x, xs, k, n, parts); break;
        A16M(kQwA16Plain) A16M(kQwA16ActVllm) A16M(kQwA16ActHf) A16M(kQwA16Gate)
#undef A16M
    }
}

size_t stbl_qw_mxfp8_xq_bytes(int n, int k) { return (size_t)n * k + (size_t)n * (k / 32); }

void stbl_qw_mxfp8_w8a8(float *y, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int rows, int k, int n, uint8_t *xq,
                        cudaStream_t st) {
    check("stbl_qw_mxfp8_w8a8", rows, k, n, 32);
    if (n == 0) return;
    uint8_t *xsc = xq + (size_t)n * k;
    launch(kq_mxfp8_quant, dim3(GRID(n * (k / 32), 256)), 256, 0, st, xq, xsc, x, xs, k, n);
    launch(kq_mxfp8_w8a8, dim3(GRID(rows, 64), GRID(n, 16)), 256, 0, st, y, w, s, (const uint8_t *)xq, (const uint8_t *)xsc, rows, k, n);
}

}  // extern "C"
