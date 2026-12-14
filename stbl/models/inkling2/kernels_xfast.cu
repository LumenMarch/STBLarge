// Inkling 2's routed experts, the streaming path (STBL_IK_XFAST=1, default off; models/inkling2/experts.cu): one launch a call of
// the core's ExpertOp::gemv (up to 16 matrices of one shape, each with up to 8 columns), every weight byte read once whatever the
// number of columns, through each warp's ring of shared-memory stages filled by 16-byte asynchronous copies (cp.async), the lines a
// few stages ahead prefetched into L2 (the reading of models/qwen4_exp/kq_stream.cuh and kernels_xpipe.cu's B units, whose NVFP4
// kernel read 229.9 GB/s against pure read's 235.1 on this machine). The work is split evenly over one wave of resident warps: each
// warp a run of consecutive units, its stages one flat sequence across them. Each output is the same operations in the same order as
// the default kernels' (kernels_mma.cu) for that column, so a column's bits do not depend on the columns beside it (a draft's
// verification takes a decode step's values):
//   NVFP4 (ik_xs4): ik_mm's arm 1 (the experts' arm 3: NVFP4's products and sums are exact): per K block of 64 one block-scaled
//     MMA from 0 (the column on A's row g, the weight rows on N, rows 8 .. 15 zero), the blocks' sums added in K order, then
//     bf16(fp32(fp32(amax / 1536) alpha) acc). A unit: 32 weight rows, a stage 2 K blocks of their codes and scales and the
//     columns' codes and scales.
//   MXFP8 (ik_xs8): ik_mx8_16's (the experts' arm 3, the official FP32 GEMM's order for one row): half a warp a row, lane l adding
//     fp32(code scale) x for k = l, l + 16, ... by fma from 0, then xor halving 8, 4, 2, 1; the columns' values fp32(code scale)
//     decoded once a call (ik_x8dec). A unit: 2 rows, a stage 256 values of each and their 8 scale bytes.
// A compile unit (sm_121a: block-scaled MMA).
#include "models/inkling2/kernels.h"
#include "ops/common.cuh"

#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200))
#define IK_XS_HW 1
#else
#define IK_XS_HW 0
#endif

__device__ int ik_xs_hw = IK_XS_HW;

namespace {

constexpr int kXsMats = 16;  // kMxBatch: matrices a call
struct XsJob {
    const uint8_t *w[kXsMats];    // matrix j: codes | scales [| alpha] as a cache slot holds them
    const void *x[kXsMats][8];    // its columns: NVFP4 the quantized rows (codes | scales | amax), MXFP8 the decoded fp32 rows
    float *y[kXsMats][8];
    int nc[kXsMats];
    int n, rows, k, upm, units, lead;  // matrices, their rows and k, units a matrix, units in all, L2 prefetch lead (stages)
};
static_assert(sizeof(XsJob) <= 4000, "the job is a kernel parameter");

// ---- the copies (kq_stream.cuh's, with the memory clobbers that keep shared-memory reads after the wait)
__device__ __forceinline__ void xs_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void xs_cp8(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void xs_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void xs_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
// L2 prefetch of each 128-byte line that starts within [a, a + bytes)
__device__ __forceinline__ void xs_pf(const uint8_t *a, int bytes) {
    const uintptr_t p0 = ((uintptr_t)a + 127) & ~(uintptr_t)127;
    for (uintptr_t p = p0; p < (uintptr_t)a + (uintptr_t)bytes; p += 128) pdl_prefetch((const void *)p);
}

// The warp's run of units: [u0, u1) of the job's units, an even share of every warp of the grid.
__device__ __forceinline__ void xs_run(const XsJob &j, int warps_per_block, long &u0, long &u1) {
    const long W = (long)gridDim.x * warps_per_block, w = (long)blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    u0 = w * j.units / W, u1 = (w + 1) * j.units / W;
}

// ---- NVFP4
__device__ __forceinline__ void xs_mma_fp4(float *c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if IK_XS_HW
    const uint32_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}

constexpr int kX4Warps = 4, kX4Rows = 32, kX4SK = 2, kX4NS = 4;
constexpr int kX4Pitch = kX4SK * 32 + 16;  // a row's code bytes of a stage in shared memory: 64 + 16, so rows g = 0 .. 7 fall on distinct banks
constexpr int kX4WS = kX4Rows * kX4Pitch;  // the stage's weight scales: [32][8]
constexpr int kX4XC = kX4WS + kX4Rows * 8;  // the columns' codes [8][kX4Pitch]
constexpr int kX4XS = kX4XC + 8 * kX4Pitch;  // the columns' scales [8][8]
constexpr int kX4Stage = kX4XS + 8 * 8;      // 3520 bytes
constexpr int kX4Warp = kX4NS * kX4Stage;
constexpr int kX4Smem = kX4Warps * kX4Warp;  // 56,320 bytes a block

// stage f of the warp's sequence (units u0 .., S stages a unit) into its slot; every lane commits a group (empty past the end)
__device__ __forceinline__ void x4_issue(const XsJob &j, uint8_t *ring, long u0, long f, long fend, int S, int lane) {
    if (f < fend) {
        const long u = u0 + f / S;
        const int s = (int)(f % S), mj = (int)(u / j.upm), r0 = (int)(u % j.upm) * kX4Rows;
        const int rb = j.k / 2, sr = j.k / 16;
        const uint8_t *w = j.w[mj];
        uint8_t *st = ring + (int)(f % kX4NS) * kX4Stage;
        const uint8_t *wc = w + (size_t)r0 * rb + s * 64;
#pragma unroll
        for (int i = lane; i < kX4Rows * 4; i += 32) xs_cp16(st + (i >> 2) * kX4Pitch + (i & 3) * 16, wc + (size_t)(i >> 2) * rb + (i & 3) * 16);
        xs_cp8(st + kX4WS + lane * 8, w + (size_t)j.rows * rb + (size_t)(r0 + lane) * sr + s * 8);
        const int nc = j.nc[mj];
        for (int i = lane; i < nc * 4; i += 32) xs_cp16(st + kX4XC + (i >> 2) * kX4Pitch + (i & 3) * 16, (const uint8_t *)j.x[mj][i >> 2] + s * 64 + (i & 3) * 16);
        if (lane < nc) xs_cp8(st + kX4XS + lane * 8, (const uint8_t *)j.x[mj][lane] + rb + s * 8);
    }
    xs_commit();
}

// L2 prefetch of stage f's weight lines (codes and scales; the lines that start within them, so each line once along a row)
__device__ __forceinline__ void x4_pf(const XsJob &j, long u0, long f, long fend, int S, int lane) {
    if (f >= fend) return;
    const long u = u0 + f / S;
    const int s = (int)(f % S), mj = (int)(u / j.upm), r0 = (int)(u % j.upm) * kX4Rows;
    const int rb = j.k / 2, sr = j.k / 16;
    const uint8_t *w = j.w[mj];
    xs_pf(w + (size_t)(r0 + lane) * rb + s * 64, 64);
    xs_pf(w + (size_t)j.rows * rb + (size_t)(r0 + lane) * sr + s * 8, 8);
}

__global__ void __launch_bounds__(kX4Warps * 32) ik_xs4(XsJob j) {
    extern __shared__ __align__(16) uint8_t ik_xs_sm[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint8_t *ring = ik_xs_sm + (threadIdx.x >> 5) * kX4Warp;
    long u0, u1;
    xs_run(j, kX4Warps, u0, u1);
    const int S = j.k / (64 * kX4SK);
    const long fend = (u1 - u0) * S;
    for (long f = 0; f < j.lead && f < fend; f++) x4_pf(j, u0, f, fend, S, lane);  // weights only: no kernel before writes them
    pdl_wait();
    for (int f = 0; f < kX4NS - 1; f++) x4_issue(j, ring, u0, f, fend, S, lane);
    const int rb = j.k / 2, sr = j.k / 16;
    float acc[4][2] = {};
    for (long f = 0; f < fend; f++) {
        x4_issue(j, ring, u0, f + kX4NS - 1, fend, S, lane);
        x4_pf(j, u0, f + j.lead, fend, S, lane);
        xs_wait<kX4NS - 1>();
        __syncwarp();
        const long u = u0 + f / S;
        const int s = (int)(f % S), mj = (int)(u / j.upm);
        const bool live = g < j.nc[mj];
        const uint8_t *st = ring + (int)(f % kX4NS) * kX4Stage;
#pragma unroll
        for (int kb = 0; kb < kX4SK; kb++) {
            const int o = kb * 32;
            const uint8_t *xr = st + kX4XC + g * kX4Pitch;
            const uint32_t a0 = live ? *(const uint32_t *)(xr + o + 4 * t) : 0u, a2 = live ? *(const uint32_t *)(xr + o + 16 + 4 * t) : 0u;
            const uint32_t sfa = live ? *(const uint32_t *)(st + kX4XS + g * 8 + kb * 4) : 0u;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint8_t *wr = st + (8 * i + g) * kX4Pitch;
                const uint32_t b0 = *(const uint32_t *)(wr + o + 4 * t), b1 = *(const uint32_t *)(wr + o + 16 + 4 * t);
                const uint32_t sfb = *(const uint32_t *)(st + kX4WS + (8 * i + g) * 8 + kb * 4);
                float c[4] = {0.f, 0.f, 0.f, 0.f};
                xs_mma_fp4(c, a0, a2, b0, b1, sfa, sfb);
                acc[i][0] = __fadd_rn(acc[i][0], c[0]), acc[i][1] = __fadd_rn(acc[i][1], c[1]);
            }
        }
        __syncwarp();
        if (s == S - 1) {  // the unit's outputs
            if (live) {
                const int r0 = (int)(u % j.upm) * kX4Rows;
                const uint8_t *w = j.w[mj];
                const float alpha = *(const float *)(w + (size_t)j.rows * rb + (size_t)j.rows * sr);
                const float xa = *(const float *)((const uint8_t *)j.x[mj][g] + rb + sr);
                const float sc = __fmul_rn(__fdiv_rn(xa, 1536.f), alpha);
                float *y = j.y[mj][g] + r0 + 2 * t;
#pragma unroll
                for (int i = 0; i < 4; i++) y[8 * i] = bf16r(__fmul_rn(sc, acc[i][0])), y[8 * i + 1] = bf16r(__fmul_rn(sc, acc[i][1]));
            }
#pragma unroll
            for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = 0.f;
        }
    }
    xs_wait<0>();  // no copy in flight past the end
}

// ---- MXFP8
__device__ __forceinline__ float xs_e4m3_v(uint32_t b) {  // kernels_mma.cu ik_e4m3_v
    const uint32_t e = (b >> 3) & 15, m = b & 7;
    const float v = e ? __uint_as_float(((e + 120) << 23) | (m << 20)) : __fmul_rn((float)m, 0x1p-9f);
    return (b & 0x80) ? -v : v;
}
__device__ __forceinline__ float xs_e8m0_v(uint32_t b) { return b ? __uint_as_float(b << 23) : 0x1p-127f; }  // ik_e8m0_v

constexpr int kX8Warps = 8, kX8NS = 8;
constexpr int kX8Pitch = 256 + 16;                // a row's 256 code bytes of a stage (+16: the two rows' words on distinct banks)
constexpr int kX8Stage = 2 * kX8Pitch + 2 * 8;    // the two rows' codes, then their 8 scale bytes each
constexpr int kX8Warp = kX8NS * kX8Stage;
constexpr int kX8Smem = kX8Warps * kX8Warp;       // 35,072 bytes a block

__device__ __forceinline__ void x8_issue(const XsJob &j, uint8_t *ring, long u0, long f, long fend, int S, int lane) {
    if (f < fend) {
        const long u = u0 + f / S;
        const int s = (int)(f % S), mj = (int)(u / j.upm), r = (int)(u % j.upm) * 2 + (lane >> 4), l = lane & 15;
        const uint8_t *w = j.w[mj];
        uint8_t *st = ring + (int)(f % kX8NS) * kX8Stage;
        xs_cp16(st + (lane >> 4) * kX8Pitch + l * 16, w + (size_t)r * j.k + s * 256 + l * 16);
        if (l == 0) xs_cp8(st + 2 * kX8Pitch + (lane >> 4) * 8, w + (size_t)j.rows * j.k + (size_t)r * (j.k / 32) + s * 8);
    }
    xs_commit();
}

__device__ __forceinline__ void x8_pf(const XsJob &j, long u0, long f, long fend, int S, int lane) {
    if (f >= fend) return;
    const long u = u0 + f / S;
    const int s = (int)(f % S), mj = (int)(u / j.upm), r = (int)(u % j.upm) * 2 + (lane >> 4), l = lane & 15;
    const uint8_t *w = j.w[mj];
    if (l < 2) pdl_prefetch(w + (size_t)r * j.k + s * 256 + l * 128);  // rows are 256-byte multiples: two whole lines
    else if (l == 2) xs_pf(w + (size_t)j.rows * j.k + (size_t)r * (j.k / 32) + s * 8, 8);
}

template <int MC>
__global__ void __launch_bounds__(kX8Warps * 32) ik_xs8(XsJob j) {
    extern __shared__ __align__(16) uint8_t ik_xs_sm[];
    const int lane = threadIdx.x & 31, h = lane >> 4, l = lane & 15;
    uint8_t *ring = ik_xs_sm + (threadIdx.x >> 5) * kX8Warp;
    long u0, u1;
    xs_run(j, kX8Warps, u0, u1);
    const int S = j.k / 256;
    const long fend = (u1 - u0) * S;
    for (long f = 0; f < j.lead && f < fend; f++) x8_pf(j, u0, f, fend, S, lane);
    pdl_wait();
    for (int f = 0; f < kX8NS - 1; f++) x8_issue(j, ring, u0, f, fend, S, lane);
    float acc[MC];
#pragma unroll
    for (int c = 0; c < MC; c++) acc[c] = 0.f;
    for (long f = 0; f < fend; f++) {
        x8_issue(j, ring, u0, f + kX8NS - 1, fend, S, lane);
        x8_pf(j, u0, f + j.lead, fend, S, lane);
        xs_wait<kX8NS - 1>();
        __syncwarp();
        const long u = u0 + f / S;
        const int s = (int)(f % S), mj = (int)(u / j.upm), nc = j.nc[mj];
        const uint8_t *st = ring + (int)(f % kX8NS) * kX8Stage;
        const uint8_t *sb = st + h * kX8Pitch, *sc = st + 2 * kX8Pitch + h * 8;
        const float *xf[MC];
#pragma unroll
        for (int c = 0; c < MC; c++) xf[c] = (const float *)j.x[mj][c < nc ? c : 0] + s * 256 + l;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            const float wv = __fmul_rn(xs_e4m3_v(sb[l + 16 * i]), xs_e8m0_v(sc[i >> 1]));
#pragma unroll
            for (int c = 0; c < MC; c++)
                if (c < nc) acc[c] = __fmaf_rn(__ldg(xf[c] + 16 * i), wv, acc[c]);
        }
        __syncwarp();
        if (s == S - 1) {
            const int r = (int)(u % j.upm) * 2 + h;
#pragma unroll
            for (int c = 0; c < MC; c++) {
                float a = acc[c];
                for (int off = 8; off > 0; off /= 2) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, off));
                if (l == 0 && c < nc) j.y[mj][c][r] = bf16r(a);
                acc[c] = 0.f;
            }
        }
    }
    xs_wait<0>();
}

// The columns' values: out[u][i] = fp32(e4m3(code i) e8m0(scale i / 32)) of the quantized rows src[u] (codes k | scales k / 32).
struct XdJob {
    const uint8_t *src[kXsMats * 8];
    int nu, k;
};
__global__ void ik_x8dec(float *out, XdJob d) {
    pdl_wait();
    const int u = blockIdx.y, i = blockIdx.x * 256 + threadIdx.x;
    if (i >= d.k) return;
    const uint8_t *q = d.src[u];
    out[(size_t)u * d.k + i] = __fmul_rn(xs_e4m3_v(q[i]), xs_e8m0_v(q[d.k + i / 32]));
}

int xs_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, ik_xs_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

// One wave of resident blocks (at most one block per `per_block` units), the kernel's shared-memory limit raised once.
template <typename K>
int xs_blocks(K kern, int threads, int smem, long units, int per_block, std::once_flag &once, int &resident) {
    std::call_once(once, [&] {
        int dev = 0, sms = 0, occ = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, threads, smem) != cudaSuccess)
            occ = 0;
        resident = occ * sms;
    });
    if (resident <= 0) return 0;
    const long want = (units + per_block - 1) / per_block;
    return (int)(want < resident ? want : resident);
}

// The L2 lead (stages ahead), as kq_stream.cuh ks_roll_d: an eighth of L2 in flight over the grid's warps.
int xs_lead(int stage_bytes, long warps) {
    static const int l2 = [] {
        int dev = 0, v = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, dev) == cudaSuccess ? v : 0;
    }();
    const long d = (long)l2 / 8 / ((long)stage_bytes * (warps > 0 ? warps : 1));
    return d < 1 ? 1 : d > 64 ? 64 : (int)d;
}

std::once_flag g_x4_once, g_x8_once[4];
int g_x4_res = 0, g_x8_res[4] = {};

}  // namespace

extern "C" {

int stbl_ik_xs(const void *const *w, const int *nc, const float *const *x, float *const *y, int n, int rows, int k, int fp4, float *xdec,
               cudaStream_t st) {
    if (n < 1 || n > kXsMats || xs_hw() != 1) return 0;
    if (fp4 ? (rows % kX4Rows || k % (64 * kX4SK)) : (rows % 2 || k % 256 || !xdec)) return 0;
    XsJob j = {};
    XdJob d = {};
    int widest = 0;
    for (int i = 0; i < n; i++) {
        if (nc[i] < 0 || nc[i] > 8 || ((uintptr_t)w[i] & 15)) return 0;
        if (!nc[i]) continue;
        const int m = j.n++;
        j.w[m] = (const uint8_t *)w[i], j.nc[m] = nc[i];
        widest = nc[i] > widest ? nc[i] : widest;
        for (int c = 0; c < nc[i]; c++) {
            const uint8_t *src = (const uint8_t *)x[i * 8 + c];
            if ((uintptr_t)src & 15) return 0;
            j.y[m][c] = y[i * 8 + c];
            if (fp4) {
                j.x[m][c] = src;
                continue;
            }
            int u = 0;  // the decoded row of this source (the experts of a position share its row)
            while (u < d.nu && d.src[u] != src) u++;
            if (u == d.nu) d.src[d.nu++] = src;
            j.x[m][c] = xdec + (size_t)u * k;
        }
    }
    if (!j.n) return 1;
    j.rows = rows, j.k = k;
    if (fp4) {
        j.upm = rows / kX4Rows, j.units = j.upm * j.n;
        const int b = xs_blocks(ik_xs4, kX4Warps * 32, kX4Smem, j.units, kX4Warps, g_x4_once, g_x4_res);
        if (!b) return 0;
        j.lead = xs_lead(kX4Rows * (64 * kX4SK / 2 + 8), (long)b * kX4Warps);
        launch(ik_xs4, b, kX4Warps * 32, kX4Smem, st, j);
        return 1;
    }
    j.upm = rows / 2, j.units = j.upm * j.n;
    const int mc = widest <= 1 ? 0 : widest <= 2 ? 1 : widest <= 4 ? 2 : 3;
    void (*const kern[4])(XsJob) = {ik_xs8<1>, ik_xs8<2>, ik_xs8<4>, ik_xs8<8>};
    const int b = xs_blocks(kern[mc], kX8Warps * 32, kX8Smem, j.units, kX8Warps, g_x8_once[mc], g_x8_res[mc]);
    if (!b) return 0;
    j.lead = xs_lead(2 * (256 + 8), (long)b * kX8Warps);
    d.k = k;
    launch(ik_x8dec, dim3(GRID(k, 256), d.nu), 256, 0, st, xdec, d);
    launch(kern[mc], b, kX8Warps * 32, kX8Smem, st, j);
    return 1;
}

}  // extern "C"
