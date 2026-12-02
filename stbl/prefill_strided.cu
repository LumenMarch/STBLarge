// STBL_PF_STRIDED (default 0; 0 and 1: the existing k_pf_strided): the layer-wise prefill's lane-strided GEMM
// (stbl_pf_strided, ops/prefill_tree.cu) as k_pf_strided_cp, every output bit for bit k_pf_strided's. A compile unit of
// its own, linked last (Makefile): its kernels, the switch and its counts, so that no other unit's code or layout changes;
// stbl_pf_strided asks it first (kernels.h).
//
// Why the outputs are the same. k_pf_strided gives output (row r, column c) as follows: lane l (0..31) of a warp runs the
// FMA chain a_l = fmaf(x_c[i], w_r[i], a_l) over i = l, l + 32, l + 64, ... < k in that order from a_l = 0 (w_r[i] the F32
// value, the BF16 value widened, or e4m3(code) * 2^s with the scale of the row's 32 x 32 tile), then warp_sum's xor
// butterfly (offsets 16, 8, 4, 2, 1), bf16r when round_out, stored once. k_pf_strided_cp computes every output with the
// same lane-to-value map, the same operands (copied bytes: the same bits), the same chain order, the same warp_sum and the
// same rounding; the FP8 product e4m3 * 2^s is the same expression. What changes is where the operands come from and
// when: the block's rows and columns of each 128-value stage of k are copied into shared memory by cp.async, kSxNS stages
// in flight, while its warps compute the stage before (k_pf_strided loads each value from global memory in the iteration
// that uses it); a block's warps share its rows (along columns) and its columns (along rows); a block of a small matrix
// (fewer than 64 rows) holds all its rows and one column per warp, so that it has warps enough. Columns past n and rows
// past rows read the last column / row as k_pf_strided does and are not stored.
// STBL_PF_STRIDED=2: on (shapes it does not take go to k_pf_strided). =3 (check): k_pf_strided gives the outputs, then
// k_pf_strided_cp computes them into scratch and every output is compared bit for bit (the stream is synchronized after
// each launch). At exit a line on stderr: the calls, how many ran the new kernel, and for =3 the outputs compared and how
// many differ; a difference also gets a line of its own at once.
#include "ops/common.cuh"

#include <stdio.h>
#include <string.h>

#include <algorithm>

namespace {

constexpr int kSxKC = 128;  // values of k per stage
constexpr int kSxNS = 3;    // stages in flight

__device__ __forceinline__ void pfs_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
#else
    memcpy(dst, src, 16);
#endif
}
__device__ __forceinline__ void pfs_commit() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void pfs_wait() {
#if defined(__CUDA_ARCH__)
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#endif
}

// A warp: 8 rows x NC columns, the chains of k_pf_strided. A block: nwr warps along rows (8 nwr rows) x blockDim.x / 32 /
// nwr along columns. Dynamic shared memory: kSxNS x (8 nwr rows x kSxKC values of W, then the block's columns x kSxKC
// floats). Needs k % 32 == 0, 16-byte aligned w and x, ldx % 4 == 0, and group_rows (> 0) a multiple of 8 nwr.
template <typename W, int NC, int TB>
__global__ void __launch_bounds__(TB) k_pf_strided_cp(float *y, const W *w, const uint8_t *scale, const float *x, int ldx, int ldy,
                                                      int rows, int k, int n, int round_out, int group_rows, int nwr) {
    extern __shared__ __align__(16) uint8_t pfs_sm[];
    constexpr int WB = kSxKC * (int)sizeof(W);  // bytes of a row's stage
    const int nwc = blockDim.x / 32 / nwr, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int wr = warp % nwr, wc = warp / nwr, BR = 8 * nwr, BC = NC * nwc;
    const int rb = blockIdx.y * BR, cb = blockIdx.x * BC, r0 = rb + 8 * wr, c0 = cb + NC * wc;
    const bool live = r0 < rows;
    uint8_t *ws = pfs_sm;                                     // [kSxNS][BR][WB]
    float *xs = (float *)(pfs_sm + (size_t)kSxNS * BR * WB);  // [kSxNS][BC][kSxKC]
    const float *xb = x + (group_rows > 0 ? (size_t)(rb / group_rows) * k : 0);
    const int nst = GRID(k, kSxKC);
    auto load = [&](int s) {
        const int k0 = s * kSxKC, kn = min(kSxKC, k - k0), wch = kn * (int)sizeof(W) / 16, xch = kn / 4;
        uint8_t *wd = ws + (size_t)(s % kSxNS) * BR * WB;
        float *xd = xs + (size_t)(s % kSxNS) * BC * kSxKC;
        for (int i = threadIdx.x; i < BR * wch; i += blockDim.x) {
            const int r = i / wch, q = i % wch;
            pfs_cp16(wd + (size_t)r * WB + q * 16, (const uint8_t *)(w + (size_t)min(rb + r, rows - 1) * k + k0) + q * 16);
        }
        for (int i = threadIdx.x; i < BC * xch; i += blockDim.x) {
            const int c = i / xch, q = i % xch;
            pfs_cp16(xd + (size_t)c * kSxKC + q * 4, xb + (size_t)min(cb + c, n - 1) * ldx + k0 + q * 4);
        }
    };
    float acc[8][NC];
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
    // FP8: the warp's 8 rows share one 32 x 32 scale tile (k_pf_strided's sr); the scales of a stage are read a stage ahead
    const uint8_t *sr = sizeof(W) == 1 ? scale + (size_t)(min(r0, rows - 1) / 32) * (k / 32) : nullptr;
    float sc[kSxKC / 32], sn[kSxKC / 32];
#pragma unroll
    for (int u = 0; u < kSxKC / 32; u++) sc[u] = sn[u] = 1.f;
    if constexpr (sizeof(W) == 1) {
        if (live) {
#pragma unroll
            for (int u = 0; u < kSxKC / 32; u++)
                if (32 * u < k) sc[u] = e8m0(sr[u]);
        }
    }
    for (int s = 0; s < kSxNS - 1; s++) {
        if (s < nst) load(s);
        pfs_commit();
    }
    for (int s = 0; s < nst; s++) {
        if (s + kSxNS - 1 < nst) load(s + kSxNS - 1);
        pfs_commit();
        if constexpr (sizeof(W) == 1) {
            if (live) {
#pragma unroll
                for (int u = 0; u < kSxKC / 32; u++) {
                    const int j = (s + 1) * (kSxKC / 32) + u;
                    if (j < k / 32) sn[u] = e8m0(sr[j]);
                }
            }
        }
        pfs_wait<kSxNS - 1>();
        __syncthreads();
        if (live) {
            const int kn = min(kSxKC, k - s * kSxKC);
            const uint8_t *wst = ws + (size_t)(s % kSxNS) * BR * WB + (size_t)(8 * wr) * WB;
            const float *xst = xs + (size_t)(s % kSxNS) * BC * kSxKC + (size_t)(NC * wc) * kSxKC;
#pragma unroll
            for (int u = 0; u < kSxKC / 32; u++) {
                if (32 * u >= kn) break;
                const int i = 32 * u + lane;
                float wv[8], xv[NC];
#pragma unroll
                for (int r = 0; r < 8; r++) {
                    const W *row = (const W *)(wst + (size_t)r * WB);
                    if constexpr (sizeof(W) == 1) wv[r] = e4m3_value(row[i]) * sc[u];
                    else wv[r] = to_f32(row[i]);
                }
#pragma unroll
                for (int c = 0; c < NC; c++) xv[c] = xst[(size_t)c * kSxKC + i];
#pragma unroll
                for (int r = 0; r < 8; r++)
#pragma unroll
                    for (int c = 0; c < NC; c++) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
            }
        }
        __syncthreads();  // the next load overwrites this stage's buffer
        if constexpr (sizeof(W) == 1) {
#pragma unroll
            for (int u = 0; u < kSxKC / 32; u++) sc[u] = sn[u];
        }
    }
    pfs_wait<0>();
    if (!live) return;
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = round_out ? bf16r(a) : a;
        }
}

// =3: outputs of y and z (column c at c * ldy, rows 0 .. rows - 1) whose bits differ, counted into cnt.
__global__ void k_pfs_cmp(const float *y, const float *z, int ldy, int rows, int n, unsigned long long *cnt) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    const size_t at = (size_t)(i / rows) * ldy + (size_t)(i % rows);
    if (__float_as_uint(y[at]) != __float_as_uint(z[at])) atomicAdd(cnt, 1ull);
}

// The switch's state (this compile unit only).
struct SxState {
    long long calls = 0, used = 0, check_calls = 0, unchecked = 0;
    unsigned long long outputs = 0, differ = 0;
    float *scratch = nullptr;
    size_t scratch_n = 0;
    unsigned long long *cnt = nullptr;
    int smem_max = -1, printed = 0, mode = 0;  // mode: the mode the exit line was registered under
    bool attr = false, exit_line = false;
} g_sx;

int g_pf_strided = [] {
    const char *e = getenv("STBL_PF_STRIDED");
    return e && e[0] ? atoi(e) : 0;
}();

void sx_exit_line() {
    if (g_sx.mode == 3 || g_sx.check_calls)
        fprintf(stderr, "stbl: STBL_PF_STRIDED=%d: calls %lld, new kernel %lld, existing kernel %lld; check: outputs %llu, differ %llu, unchecked calls %lld\n",
                g_sx.mode, g_sx.calls, g_sx.used, g_sx.calls - g_sx.used, g_sx.outputs, g_sx.differ, g_sx.unchecked);
    else
        fprintf(stderr, "stbl: STBL_PF_STRIDED=%d: calls %lld, new kernel %lld, existing kernel %lld\n", g_sx.mode, g_sx.calls, g_sx.used,
                g_sx.calls - g_sx.used);
}

// The launch shape for a call, or false when k_pf_strided_cp does not take it: nc (1 or 8), nwr, threads, shared bytes.
struct SxShape {
    int nc, nwr, threads;
    size_t smem;
};
bool sx_shape(const void *w, int wtype, const void *scale, const float *x, int ldx, int rows, int k, int n, int group_rows, SxShape &o) {
    if (k < 32 || k % 32 || n < 1 || rows < 1 || ldx % 4 || ((uintptr_t)w & 15) || ((uintptr_t)x & 15) || (wtype == 2 && !scale) ||
        wtype < 0 || wtype > 2)
        return false;
    if (g_sx.smem_max < 0) {
        int dev = 0, v = 0;
        g_sx.smem_max = cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess ? v : 0;
    }
    const size_t wb = (size_t)kSxKC * (wtype == 0 ? 4 : wtype == 1 ? 2 : 1);
    auto bytes = [&](int nwr, int cols) { return (size_t)kSxNS * ((size_t)8 * nwr * wb + (size_t)cols * kSxKC * 4); };
    if (rows < 64) {  // all the rows in a block, one column a warp, 24 warps at most
        o.nc = 1, o.nwr = GRID(rows, 8);
        const int nwc = std::max(1, 24 / o.nwr);
        o.threads = 32 * o.nwr * nwc, o.smem = bytes(o.nwr, nwc);
    } else {  // 8 columns a warp, two warps along columns, up to eight along rows
        o.nc = 8, o.nwr = 8;
        while (o.nwr > 1 && (bytes(o.nwr, 16) > (size_t)g_sx.smem_max || (group_rows > 0 && group_rows % (8 * o.nwr)))) o.nwr /= 2;
        o.threads = 32 * o.nwr * 2, o.smem = bytes(o.nwr, 16);
    }
    return o.smem <= (size_t)g_sx.smem_max && !(group_rows > 0 && group_rows % (8 * o.nwr));
}

void sx_attr() {
    if (g_sx.attr) return;
#define PFSA(W, NC, TB) cudaFuncSetAttribute(k_pf_strided_cp<W, NC, TB>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_sx.smem_max)
    PFSA(float, 1, 768), PFSA(__nv_bfloat16, 1, 768), PFSA(uint8_t, 1, 768), PFSA(float, 8, 512), PFSA(__nv_bfloat16, 8, 512), PFSA(uint8_t, 8, 512);
#undef PFSA
    g_sx.attr = true;
}

template <typename W, int NC, int TB>
void sx_go(const SxShape &o, float *y, const void *w, const void *scale, const float *x, int ldx, int ldy, int rows, int k, int n,
           int round_out, int group_rows, cudaStream_t st) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(GRID(n, o.nc * (o.threads / 32 / o.nwr)), GRID(rows, 8 * o.nwr)), cfg.blockDim = dim3(o.threads);
    cfg.dynamicSmemBytes = o.smem, cfg.stream = st, cfg.attrs = nullptr, cfg.numAttrs = 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, k_pf_strided_cp<W, NC, TB>, y, (const W *)w, (const uint8_t *)scale, x, ldx, ldy, rows, k, n,
                                             round_out, group_rows, o.nwr);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("STBL_PF_STRIDED: k_pf_strided_cp launch failed: ") + cudaGetErrorName(e) + " (rows " +
                                 std::to_string(rows) + ", k " + std::to_string(k) + ", n " + std::to_string(n) + ", " + std::to_string(o.smem) +
                                 " bytes of shared memory)");
}

void sx_launch(const SxShape &o, float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
               int n, int round_out, int group_rows, cudaStream_t st) {
    sx_attr();
    if (o.nc == 1) {
        if (wtype == 0) sx_go<float, 1, 768>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
        else if (wtype == 1) sx_go<__nv_bfloat16, 1, 768>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
        else sx_go<uint8_t, 1, 768>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    } else {
        if (wtype == 0) sx_go<float, 8, 512>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
        else if (wtype == 1) sx_go<__nv_bfloat16, 8, 512>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
        else sx_go<uint8_t, 8, 512>(o, y, w, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    }
}

}  // namespace

extern "C" {

void stbl_pf_strided_mode(int mode) { g_pf_strided = mode; }

int stbl_pf_strided_x(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k, int n,
                      int round_out, int group_rows, cudaStream_t st) {
    if (g_pf_strided != 2 && g_pf_strided != 3) return 0;
    if (!g_sx.exit_line) {
        atexit(sx_exit_line);
        g_sx.exit_line = true, g_sx.mode = g_pf_strided;
    }
    g_sx.calls++;
    SxShape o;
    if (!sx_shape(w, wtype, scale, x, ldx, rows, k, n, group_rows, o)) return 0;
    g_sx.used++;
    if (g_pf_strided == 3) return 3;
    sx_launch(o, y, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    return 2;
}

void stbl_pf_strided_x_check(float *y, const void *w, int wtype, const void *scale, const float *x, int ldx, int ldy, int rows, int k,
                             int n, int round_out, int group_rows, cudaStream_t st) {
    SxShape o;
    if (!sx_shape(w, wtype, scale, x, ldx, rows, k, n, group_rows, o)) return;
    g_sx.check_calls++;
    const size_t need = (size_t)(n - 1) * ldy + rows;
    if (need > g_sx.scratch_n) {
        if (g_sx.scratch) cudaFree(g_sx.scratch);
        g_sx.scratch = nullptr, g_sx.scratch_n = 0;
        if (cudaMalloc(&g_sx.scratch, need * 4) != cudaSuccess) {
            g_sx.scratch = nullptr;
            g_sx.unchecked++;
            cudaGetLastError();
            return;
        }
        g_sx.scratch_n = need;
    }
    if (!g_sx.cnt && cudaMalloc(&g_sx.cnt, 8) != cudaSuccess) {
        g_sx.cnt = nullptr;
        g_sx.unchecked++;
        cudaGetLastError();
        return;
    }
    cudaMemsetAsync(g_sx.cnt, 0, 8, st);
    sx_launch(o, g_sx.scratch, w, wtype, scale, x, ldx, ldy, rows, k, n, round_out, group_rows, st);
    const long long tot = (long long)rows * n;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)GRID(tot, 256)), cfg.blockDim = dim3(256), cfg.stream = st, cfg.attrs = nullptr, cfg.numAttrs = 0;
    const float *yc = y, *zc = g_sx.scratch;
    cudaLaunchKernelEx(&cfg, k_pfs_cmp, yc, zc, ldy, rows, n, g_sx.cnt);
    unsigned long long d = 0;
    if (cudaMemcpyAsync(&d, g_sx.cnt, 8, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
        g_sx.unchecked++;
        cudaGetLastError();
        return;
    }
    g_sx.outputs += (unsigned long long)tot, g_sx.differ += d;
    if (d && g_sx.printed < 5) {
        g_sx.printed++;
        fprintf(stderr, "stbl: STBL_PF_STRIDED=3: differ: call %lld (weights %s, rows %d, k %d, n %d, group rows %d): %llu of %lld outputs\n", g_sx.calls,
                wtype == 0 ? "f32" : wtype == 1 ? "bf16" : "fp8", rows, k, n, group_rows, d, tot);
    }
}

}  // extern "C"
