// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: the MXFP8 projections in the official arithmetic: the inputs quantized to MXFP8 as
// modelopt quantizes them (kq_official.cuh, per 32 values, at every row count), codes times codes in the block-scaled FP8 MMA
// (m16n8k32, e4m3 x e4m3, ue8m0 scales), FP32 accumulation, one BF16 rounding per output. The grid, the warps' rows and K parts, the
// in-block sum of the parts in part order and the epilogues are kernels_mxfp8.cu kq_mxfp8_a16m's; a warp copies its 8 rows' bytes of
// NS stages of 2 K tiles ahead with 16-byte asynchronous copies (cp.async) into its own shared memory and its part's scale bytes once
// (the first stages before pdl_wait: resident weights no kernel writes). Two ways to the A operand, the same values: here, the 4 lanes
// of a position quantize the block's 32 inputs together (n <= 8; STBL_QW_A16_PIPE, kq_nvfp4.h stbl_qw_mxfp8_a16_pipe), or read from
// inputs quantized before (kq_mx8_quant; any n, 16 positions a block on the MMA's rows g and g + 8: stbl_qw_mxfp8_w8a8_multi, the
// official W8A8 at every row count). Each output depends on its own position's inputs and its row only. The streaming is
// kq_stream.cuh's (shared with kernels_xpipe.cu). A compile unit (sm_121a: block-scaled MMA, the e4m3 conversion).
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_official.cuh"
#include "models/qwen4_exp/kq_stream.cuh"
#include "models/qwen4_exp/nvfp4_quant.cuh"

#include <stdio.h>

#include <algorithm>
#include <mutex>

__device__ int kq_mxpipe_hw = KQ_E2M1_HW;

namespace {

constexpr int kMpM = 4;            // matrices a launch (kq_mxfp8_a16m's kA16M)
constexpr int kMpTS = 2;           // K tiles of 64 a stage
constexpr int kMpRow = kMpTS * 64 + 16;  // a stage's row in shared memory (+16 bytes: the 8 rows' words on distinct banks)
constexpr int kMpStage = 8 * kMpRow;
constexpr int kMpMaxK = 16384;     // scale bytes a row a part: at most 2 * 64 (k <= 16384)
constexpr int kMpScB = 8 * 128;
constexpr int kMpRed = 128;        // a warp's sums in the block's reduction buffer: 32 lanes x 4 (positions g and g + 8)

struct MpMats {
    const uint8_t *w[kMpM], *s[kMpM];
    float *y[kMpM];
    int rows[kMpM];
    int b0[kMpM + 1];
    const float *sg;
    const uint8_t *xq, *xsc;  // kPQ: the inputs already quantized (codes [n][k], scale bytes [n][k / 32]; kq_mx8_quant's)
};

// kernels_mxfp8.cu kq_mma_mxf8, the same text: A rows g (a0: k 4t .., a2: k 16 + 4t ..) and g + 8 (a1, a3); B column g (b0, b1);
// the A scales from lanes 4g (row g) and 4g + 1 (row g + 8), the B scale from lane 4g (selectors 0)
__device__ __forceinline__ void mp_mma_mxf8(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
#if KQ_E2M1_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}
__device__ __forceinline__ uint32_t mp_lds32(const uint8_t *p) { return *(const uint32_t *)p; }
// A lane's quarter of a position's block of 32 inputs (x[0 .. 3]: k 4t .., x[4 .. 7]: k 16 + 4t ..) quantized: the A words and the
// block's scale byte (the 4 lanes of the position take the block maximum together).
__device__ __forceinline__ void mp_quant8(const float *x, uint32_t &a0, uint32_t &a2, uint32_t &sb) {
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) m = fmaxf(m, ko_mx8_clamp(x[i]));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const int e = ko_mx8_exp(m);
    a0 = a2 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) a0 |= ko_mx8_code(x[i], e) << (8 * i), a2 |= ko_mx8_code(x[4 + i], e) << (8 * i);
    sb = (uint32_t)(e + 127);
}
// kernels_mxfp8.cu kq_a16_sum, the same text (the parts kMpRed apart)
__device__ __forceinline__ float mp_sum(const float *red, int parts) {
    float v = red[0];
    if (parts > 1) {
        v = __fadd_rn(0.f, v);
        for (int p = 1; p < parts; p++) v = __fadd_rn(v, red[p * kMpRed]);
    }
    return bf16r(v);
}

// A position's 32 inputs quantized (the codes and the scale byte mp_quant8's 4 lanes produce; one thread a block).
__global__ void __launch_bounds__(256) kq_mx8_quant(const float *x, size_t xs, int k, int n, uint8_t *xq, uint8_t *xsc) {
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, nb = k / 32;
    if (i >= n * nb) return;
    const float *v = x + (size_t)(i / nb) * xs + i % nb * 32;
    float m = 0.f;
    for (int q = 0; q < 32; q++) m = fmaxf(m, ko_mx8_clamp(v[q]));
    const int e = ko_mx8_exp(m);
    uint32_t *o = (uint32_t *)(xq + (size_t)(i / nb) * k + i % nb * 32);
    for (int q = 0; q < 8; q++) {
        uint32_t wd = 0;
        for (int b = 0; b < 4; b++) wd |= ko_mx8_code(v[4 * q + b], e) << (8 * b);
        o[q] = wd;
    }
    xsc[i] = (uint8_t)(e + 127);
}

// A warp's part: K tiles kt0 .. kt1 - 1 of rows n0 .. n0 + 7 (K blocks of 32 in order), the weight bytes streamed through sm.
// Positions on M: here quantized, positions 0 .. n - 1 (n <= 8) on rows g; kPQ, the A words and scale bytes read from the
// pre-quantized inputs (xq, xsc), positions p0 + g on rows g and p0 + 8 + g on rows g + 8 (c[2], c[3]).
template <int NS, bool kPQ>
__device__ __forceinline__ void mp_part(float *c, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, const uint8_t *xq,
                                        const uint8_t *xsc, int k, int n, int p0, int n0, bool live_rows, int kt0, int kt1, int lane,
                                        uint8_t *sm, int roll) {
    const int g = lane >> 2, t = lane & 3, nst = (kt1 - kt0 + kMpTS - 1) / kMpTS;
    const uint8_t *w0 = w + (size_t)n0 * k;
    uint8_t *sc = sm + NS * kMpStage;
    auto issue = [&](int st) {  // stage st: tiles kt0 + 2 st, + 1 of the 8 rows (16-byte chunks; a tile past kt1 not copied)
        uint8_t *d = sm + st % NS * kMpStage;
        const int tl = kt1 - (kt0 + st * kMpTS);
        ks_rows(d, kMpRow, w0 + (size_t)(kt0 + st * kMpTS) * 64, k, 8, (tl < kMpTS ? tl : kMpTS) * 64, lane);
    };
    auto ahead = [&](int st) {  // roll > 0: stage st's bytes into L2 (each stage from NS - 1 on, roll stages before its copy)
        const int tl = kt1 - (kt0 + st * kMpTS);
        if (st < nst) ks_pf_rows(w0 + (size_t)(kt0 + st * kMpTS) * 64, k, 8, (tl < kMpTS ? tl : kMpTS) * 64, lane);
    };
    if (live_rows) {
#pragma unroll
        for (int st = 0; st < NS - 1; st++) {
            if (st < nst) issue(st);
            ks_commit();
        }
        for (int st = NS - 1; st < NS - 1 + roll; st++) ahead(st);
    }
    pdl_wait();
    if (!live_rows) return;
    for (int i = lane; i < 8 * 2 * (kt1 - kt0); i += 32)  // the part's scale bytes of the 8 rows: [row][2 (kt - kt0) + h]
        sc[i / (2 * (kt1 - kt0)) * 128 + i % (2 * (kt1 - kt0))] = s[(size_t)(n0 + i / (2 * (kt1 - kt0))) * (k / 32) + kt0 * 2 + i % (2 * (kt1 - kt0))];
    const bool live = p0 + g < n, live8 = kPQ && p0 + 8 + g < n;
    const float *xr = kPQ ? x : x + (size_t)(live ? g : 0) * xs;
    const uint8_t *q0 = kPQ ? xq + (size_t)(live ? p0 + g : 0) * k : xq, *q8 = kPQ ? xq + (size_t)(live8 ? p0 + 8 + g : 0) * k : xq;
    const uint8_t *s0 = kPQ ? xsc + (size_t)(live ? p0 + g : 0) * (k / 32) : xsc, *s8 = kPQ ? xsc + (size_t)(live8 ? p0 + 8 + g : 0) * (k / 32) : xsc;
    for (int st = 0; st < nst; st++) {
        if (st + NS - 1 < nst) issue(st + NS - 1);
        if (roll) ahead(st + NS - 1 + roll);
        ks_commit();
        ks_wait<NS - 1>();
        __syncwarp();
        const uint8_t *d = sm + st % NS * kMpStage + g * kMpRow;
        for (int j = 0; j < kMpTS && kt0 + st * kMpTS + j < kt1; j++) {
            const int kt = kt0 + st * kMpTS + j;
#pragma unroll
            for (int h = 0; h < 2; h++) {  // K blocks of 32
                const int k0 = kt * 64 + h * 32, b = j * 64 + h * 32;
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, sfa = 127u;  // empty rows: codes 0, scale byte 127
                if constexpr (kPQ) {
                    if (live) a0 = __ldg((const unsigned *)(q0 + k0 + 4 * t)), a2 = __ldg((const unsigned *)(q0 + k0 + 16 + 4 * t));
                    if (live8) a1 = __ldg((const unsigned *)(q8 + k0 + 4 * t)), a3 = __ldg((const unsigned *)(q8 + k0 + 16 + 4 * t));
                    if ((t & 1) == 0 ? live : live8) sfa = ((t & 1) == 0 ? s0 : s8)[k0 / 32];  // row g from lane 4g, row g + 8 from 4g + 1
                } else {
                    float xv[8];
#pragma unroll
                    for (int i = 0; i < 4; i++) xv[i] = live ? xr[k0 + 4 * t + i] : 0.f, xv[4 + i] = live ? xr[k0 + 16 + 4 * t + i] : 0.f;
                    uint32_t q, r, sa;
                    mp_quant8(xv, q, r, sa);
                    if (live) a0 = q, a2 = r;
                    if (live && (t & 1) == 0) sfa = sa;  // rows 8 .. 15 (odd t) empty
                }
                mp_mma_mxf8(c, a0, a1, a2, a3, mp_lds32(d + b + 4 * t), mp_lds32(d + b + 16 + 4 * t), sfa, sc[g * 128 + 2 * (kt - kt0) + h]);
            }
        }
        __syncwarp();
    }
}

template <int NS>
__host__ __device__ constexpr int mp_warp_bytes() {
    return NS * kMpStage + kMpScB;
}

// kq_mxfp8_a16m's block, warps, parts, sums and epilogues with mp_part's chains; blockIdx.y: the positions 16 y .. 16 y + 15 (kPQ;
// here-quantized: n <= 8, y 0).
template <int NS, int kEpi, bool kPQ>
__global__ void __launch_bounds__(256) kq_mxfp8_a16p(MpMats d, const float *x, size_t xs, int k, int n, int parts, int roll) {
    constexpr bool kPair = kEpi == kQwA16ActVllm || kEpi == kQwA16ActHf;
    __shared__ float red[8][kMpRed];
    extern __shared__ __align__(16) uint8_t mp_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, part = warp & 3, half = warp >> 2, p0 = (int)blockIdx.y * 16;
    int i = 0;
    if (!kPair)
        while (i + 1 < kMpM && (int)blockIdx.x >= d.b0[i + 1]) i++;
    const int mi = kPair ? half : i, rows = d.rows[mi];
    const int r0 = kPair ? (int)blockIdx.x * 8 : ((int)blockIdx.x - d.b0[i]) * 16;
    const int n0 = r0 + (kPair ? 0 : half * 8), T = k / 64, kt0 = part * T / parts, kt1 = (part + 1) * T / parts;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    mp_part<NS, kPQ>(c, d.w[mi], d.s[mi], x, xs, d.xq, d.xsc, k, n, p0, n0, part < parts && n0 < rows, kt0, kt1, lane,
                     mp_sm + warp * mp_warp_bytes<NS>(), roll);
    red[warp][2 * lane] = c[0], red[warp][2 * lane + 1] = c[1];  // e = 8 g + 2 t + j: position p0 + g, row n0 + 2 t + j
    red[warp][64 + 2 * lane] = c[2], red[warp][64 + 2 * lane + 1] = c[3];  // position p0 + 8 + g
    __syncthreads();
    if (threadIdx.x >= (kPair ? 128 : 256)) return;
    const int h = threadIdx.x >> 7, e = threadIdx.x & 127, g = p0 + (e >> 3 & 7) + (e >> 6) * 8, row = r0 + h * 8 + (e & 7);
    if (g >= n || row >= rows) return;
    const float v = mp_sum(&red[h * 4][e], parts);
    float *o = d.y[mi] + (size_t)g * rows + row;
    if (kPair) *o = shared_act_val<kEpi == kQwA16ActVllm ? kVllm : kHf>(v, mp_sum(&red[4][e], parts));
    else if (kEpi == kQwA16Gate) *o = shared_gate_val(d.sg[g], v);
    else *o = v;
}

int mxpipe_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_mxpipe_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

template <int NS, bool kPQ>
void mp_launch(int epi, dim3 nb, const MpMats &d, const float *x, size_t xs, int k, int n, int parts, cudaStream_t st) {
    const int smem = 8 * mp_warp_bytes<NS>();
    // STBL_QW_L2_ROLL bit kQwRollMx: the stages each warp prefetches ahead, for the warps resident at once (the grid or SMs x occupancy)
    auto go = [&](auto kern) {
        static const long res = [&] {
            int occ = 0, dev = 0, sms = 0;
            if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, 256, smem) != cudaSuccess || cudaGetDevice(&dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
                return (void)cudaGetLastError(), 1L;
            return (long)occ * sms;
        }();
        const long blocks = std::min((long)nb.x * nb.y, res);
        launch(kern, nb, 256, smem, st, d, x, xs, k, n, parts, kq_l2_roll & kQwRollMx ? ks_roll_d(8 * kMpTS * 64, 8 * blocks) : 0);
    };
    switch (epi) {
#define MP(e)                                                                                           \
    case e:                                                                                             \
        if (smem > 48 * 1024) cudaFuncSetAttribute(kq_mxfp8_a16p<NS, e, kPQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
        return go(kq_mxfp8_a16p<NS, e, kPQ>);
        MP(kQwA16Plain) MP(kQwA16ActVllm) MP(kQwA16ActHf) MP(kQwA16Gate)
#undef MP
    }
}

long mp_calls;
std::once_flag mp_once;
void mp_exit() { fprintf(stderr, "stbl: STBL_QW_A16_PIPE: calls %ld\n", mp_calls); }

// stbl_qw_mxfp8_a16_pipe (xq null) and stbl_qw_mxfp8_a16_pipe_pq
int mp_entry(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs,
             const uint8_t *xq, const uint8_t *xsc, int k, int n, int epi, const float *sg, int ns, int mode, cudaStream_t st) {
    const bool pair = epi == kQwA16ActVllm || epi == kQwA16ActHf;
    if (nm < 1 || nm > kMpM || n < 1 || (!xq && n > 8) || (n + 15) / 16 > 65535 || k < 64 || k % 64 || k > kMpMaxK || epi < kQwA16Plain || epi > kQwA16Gate || mxpipe_hw() != 1 ||
        (pair && (nm != 2 || rows[0] != rows[1])) || (epi == kQwA16Gate && (nm != 1 || !sg)) || (xq && (((uintptr_t)xq & 3) || !xsc)))
        return 0;
    MpMats d = {};
    d.sg = sg, d.xq = xq, d.xsc = xsc;
    for (int i = 0; i < nm; i++) {
        if (rows[i] <= 0 || rows[i] % 8 || ((uintptr_t)w[i] & 15)) return 0;
        d.w[i] = w[i], d.s[i] = s[i], d.y[i] = y[i], d.rows[i] = rows[i];
        d.b0[i + 1] = d.b0[i] + GRID(rows[i], 16);
    }
    for (int i = nm + 1; i <= kMpM; i++) d.b0[i] = d.b0[nm];
    const int parts = std::min(4, k / 64);
    const dim3 nb(pair ? rows[0] / 8 : d.b0[nm], (n + 15) / 16);
    if (ns < 2 || ns > 4) {  // derived from the shape: a part's stages of 2 K tiles, at most 4 in flight (8 warps x 4 x 1 KiB fit 48 KiB)
        const int nst = (k / 64 / parts + kMpTS - 1) / kMpTS;
        ns = std::min(4, std::max(2, nst));
    }
    auto pipe = [&] {
        if (xq)
            ns == 2 ? mp_launch<2, true>(epi, nb, d, x, xs, k, n, parts, st) : ns == 3 ? mp_launch<3, true>(epi, nb, d, x, xs, k, n, parts, st)
                                                                                 : mp_launch<4, true>(epi, nb, d, x, xs, k, n, parts, st);
        else
            ns == 2 ? mp_launch<2, false>(epi, nb, d, x, xs, k, n, parts, st) : ns == 3 ? mp_launch<3, false>(epi, nb, d, x, xs, k, n, parts, st)
                                                                                  : mp_launch<4, false>(epi, nb, d, x, xs, k, n, parts, st);
    };
    if (mode > 0) {
        std::call_once(mp_once, [&] {
            atexit(mp_exit);
            fprintf(stderr, "stbl: STBL_QW_A16_PIPE: on (MXFP8 inputs at every row count; %d stages a warp)\n", ns);
        });
        mp_calls++;
    }
    pipe();
    return 1;
}

}  // namespace

extern "C" {

int stbl_qw_mxfp8_a16_pipe(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs,
                           int k, int n, int epi, const float *sg, int ns, int mode, cudaStream_t st) {
    return mp_entry(w, s, y, rows, nm, x, xs, nullptr, nullptr, k, n, epi, sg, ns, mode, st);
}

int stbl_qw_mxfp8_a16_pipe_pq(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const uint8_t *xq,
                              const uint8_t *xsc, int k, int n, int epi, const float *sg, int ns, cudaStream_t st) {
    return xq ? mp_entry(w, s, y, rows, nm, nullptr, 0, xq, xsc, k, n, epi, sg, ns, 0, st) : 0;
}

int stbl_qw_mxfp8_quant_act(const float *x, size_t xs, int k, int n, uint8_t *xq, uint8_t *xsc, cudaStream_t st) {
    if (n < 1 || k < 32 || k % 32 || mxpipe_hw() != 1 || ((uintptr_t)xq & 3)) return 0;
    launch(kq_mx8_quant, GRID(n * (k / 32), 256), 256, 0, st, x, xs, k, n, xq, xsc);
    return 1;
}

int stbl_qw_mxfp8_w8a8_multi(const uint8_t *const *w, const uint8_t *const *s, float *const *y, const int *rows, int nm, const float *x, size_t xs,
                             int k, int n, int epi, const float *sg, uint8_t *scratch, cudaStream_t st) {
    uint8_t *xq = scratch, *xsc = scratch + (size_t)n * k;
    if (!scratch || k % 64 || nm < 1 || nm > kMpM || !stbl_qw_mxfp8_quant_act(x, xs, k, n, xq, xsc, st)) return 0;
    return mp_entry(w, s, y, rows, nm, nullptr, 0, xq, xsc, k, n, epi, sg, 0, 0, st);
}

}  // extern "C"
