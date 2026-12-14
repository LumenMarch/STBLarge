// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: a layer's shared expert in one launch at n <= 8 positions (STBL_QW_SH_PIPE, default
// off; kq_nvfp4.h stbl_qw_shared_pipe): the gate (shared_expert_gate, one BF16 row), gate_proj and up_proj with SiLU(gate) * up, and
// down_proj times sigmoid(gate). Every output is the separate launches' bit for bit:
//   - the gate: the core's BF16 GEMV (kq_bf16.h): lane l's FMA chain over i = l, l + 32, ... from 0, warp_sum's butterfly, BF16;
//   - gate_proj, up_proj, down_proj: stbl_qw_mxfp8_w8a8_multi's (kernels_mxpipe.cu): the inputs quantized to MXFP8 per 32 values as
//     modelopt does, the block-scaled FP8 MMA per K block of 32, min(4, k / 64) K parts added in part order, one BF16 rounding; the
//     warps, rows and parts of kq_mxfp8_a16p (8 rows of gate_proj and of up_proj a unit, 16 rows of down_proj a unit) and mp_part's
//     text with the inputs quantized here (its "the same values" as the pre-quantized path);
//   - the steps between: stbl_qw_shared_act's and stbl_qw_shared_gate's (kq_dense_dev.cuh shared_act_val, shared_gate_val).
// What changes is the launches and the reads: a resident grid takes the units in order from one counter (the gate, gate / up's, then
// down's); a down unit copies its first weight stages, then waits for the count of done gate and gate / up units (acquire) and reads
// mid and the gate through L2; before pdl_wait each CTA prefetches its share of down_proj's weights (pre 1) or of all three (pre 2)
// into L2, so the memory reads go on across the gate / up -> down dependency and the previous kernel's tail. A compile unit (sm_121a:
// block-scaled MMA).
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_official.cuh"
#include "models/qwen4_exp/kq_stream.cuh"
#include "models/qwen4_exp/nvfp4_quant.cuh"

#include <stdio.h>

#include <algorithm>
#include <mutex>
#include <vector>

__device__ int kq_shpipe_hw = KQ_E2M1_HW;

namespace {

constexpr int kShTS = 2;                     // K tiles of 64 a stage (kernels_mxpipe.cu kMpTS)
constexpr int kShRow = kShTS * 64 + 16;      // a stage's row in shared memory
constexpr int kShStage = 8 * kShRow;
constexpr int kShScB = 8 * 128;              // a part's scale bytes of 8 rows (k <= 16384)
constexpr int kShRed = 128;
constexpr int kShNS = 4;                     // gate / up stages a warp (down: 2; both fit the buffer)
constexpr int kShWarpB = kShNS * kShStage + kShScB;

struct ShRun {
    const uint8_t *w[3], *s[3];  // gate_proj, up_proj, down_proj: E4M3 codes [rows][k], E8M0 scale bytes [rows][k / 32]
    const uint16_t *wg;          // shared_expert_gate: BF16 [D]
    const float *x;              // the input [n][xs]
    float *mid, *sg, *out;       // SiLU(gate) * up [n][I], the gate's output [n], the shared expert's output [n][D]
    int *ctr;                    // [0] units taken, [1] the gate and gate / up units done, [2] CTAs done; all 0 between launches
    size_t xs;
    int D, I, n, ngu, ndn, pre;
    int roll;                    // STBL_QW_L2_ROLL bit kQwRollSh: the stages a warp prefetches ahead into L2 (0: none)
};

// kernels_mxpipe.cu mp_mma_mxf8, the same text
__device__ __forceinline__ void sh_mma_mxf8(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
                                            uint32_t sfa, uint32_t sfb) {
#if KQ_E2M1_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}
__device__ __forceinline__ uint32_t sh_lds32(const uint8_t *p) { return *(const uint32_t *)p; }
// kernels_mxpipe.cu mp_quant8, the same text
__device__ __forceinline__ void sh_quant8(const float *x, uint32_t &a0, uint32_t &a2, uint32_t &sb) {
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
// kernels_mxpipe.cu mp_sum, the same text (the parts kShRed apart)
__device__ __forceinline__ float sh_sum(const float *red, int parts) {
    float v = red[0];
    if (parts > 1) {
        v = __fadd_rn(0.f, v);
        for (int p = 1; p < parts; p++) v = __fadd_rn(v, red[p * kShRed]);
    }
    return bf16r(v);
}
__device__ __forceinline__ int sh_ld_acquire(const int *p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// an input: kCG through L2 (mid and the gate, written in this launch), else a plain load (x, written before it)
template <bool kCG>
__device__ __forceinline__ float sh_ldx(const float *p) {
    if constexpr (kCG) return __ldcg(p);
    else return *p;
}

// kernels_mxpipe.cu mp_part<NS, false>: positions 0 .. n - 1 on the MMA's rows g, the inputs quantized here; wait() where mp_part
// calls pdl_wait() (after the first stages' copies).
template <int NS, bool kCG, class Wait>
__device__ __forceinline__ void sh_part(float *c, const uint8_t *w, const uint8_t *s, const float *x, size_t xs, int k, int n, int n0,
                                        bool live_rows, int kt0, int kt1, int lane, uint8_t *sm, int roll, Wait wait) {
    const int g = lane >> 2, t = lane & 3, nst = (kt1 - kt0 + kShTS - 1) / kShTS;
    const uint8_t *w0 = w + (size_t)n0 * k;
    uint8_t *sc = sm + NS * kShStage;
    auto issue = [&](int st) {  // stage st: tiles kt0 + 2 st, + 1 of the 8 rows
        uint8_t *d = sm + st % NS * kShStage;
        const int tl = kt1 - (kt0 + st * kShTS);
        ks_rows(d, kShRow, w0 + (size_t)(kt0 + st * kShTS) * 64, k, 8, (tl < kShTS ? tl : kShTS) * 64, lane);
    };
    auto ahead = [&](int st) {  // roll > 0: stage st's bytes into L2 (each stage from NS - 1 on, roll stages before its copy)
        const int tl = kt1 - (kt0 + st * kShTS);
        if (st < nst) ks_pf_rows(w0 + (size_t)(kt0 + st * kShTS) * 64, k, 8, (tl < kShTS ? tl : kShTS) * 64, lane);
    };
    if (live_rows) {
#pragma unroll
        for (int st = 0; st < NS - 1; st++) {
            if (st < nst) issue(st);
            ks_commit();
        }
        for (int st = NS - 1; st < NS - 1 + roll; st++) ahead(st);
    }
    wait();
    if (!live_rows) return;
    for (int i = lane; i < 8 * 2 * (kt1 - kt0); i += 32)  // the part's scale bytes of the 8 rows: [row][2 (kt - kt0) + h]
        sc[i / (2 * (kt1 - kt0)) * 128 + i % (2 * (kt1 - kt0))] = s[(size_t)(n0 + i / (2 * (kt1 - kt0))) * (k / 32) + kt0 * 2 + i % (2 * (kt1 - kt0))];
    const bool live = g < n;
    const float *xr = x + (size_t)(live ? g : 0) * xs;
    for (int st = 0; st < nst; st++) {
        if (st + NS - 1 < nst) issue(st + NS - 1);
        if (roll) ahead(st + NS - 1 + roll);
        ks_commit();
        ks_wait<NS - 1>();
        __syncwarp();
        const uint8_t *d = sm + st % NS * kShStage + g * kShRow;
        for (int j = 0; j < kShTS && kt0 + st * kShTS + j < kt1; j++) {
            const int kt = kt0 + st * kShTS + j;
#pragma unroll
            for (int h = 0; h < 2; h++) {  // K blocks of 32
                const int k0 = kt * 64 + h * 32, b = j * 64 + h * 32;
                uint32_t a0 = 0, a2 = 0, sfa = 127u;  // empty rows: codes 0, scale byte 127
                float xv[8];
#pragma unroll
                for (int i = 0; i < 4; i++)
                    xv[i] = live ? sh_ldx<kCG>(xr + k0 + 4 * t + i) : 0.f, xv[4 + i] = live ? sh_ldx<kCG>(xr + k0 + 16 + 4 * t + i) : 0.f;
                uint32_t q, r, sa;
                sh_quant8(xv, q, r, sa);
                if (live) a0 = q, a2 = r;
                if (live && (t & 1) == 0) sfa = sa;  // rows 8 .. 15 (odd t) empty
                sh_mma_mxf8(c, a0, 0u, a2, 0u, sh_lds32(d + b + 4 * t), sh_lds32(d + b + 16 + 4 * t), sfa, sc[g * 128 + 2 * (kt - kt0) + h]);
            }
        }
        __syncwarp();
    }
}

template <int kForm>
__global__ void __launch_bounds__(256) kq_shpipe(ShRun a) {
    __shared__ float red[8][kShRed];
    __shared__ int tk;
    extern __shared__ __align__(16) uint8_t sh_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, part = warp & 3, half = warp >> 2;
    uint8_t *sm = sh_sm + warp * kShWarpB;
    if (a.pre) {  // this CTA's share of the weights' 128-byte lines into L2 (resident weights: before pdl_wait)
        const size_t dn = (size_t)a.D * a.I;
        const uint8_t *rp[6] = {a.w[2], a.s[2], a.w[0], a.w[1], a.s[0], a.s[1]};
        const size_t rb[6] = {dn, dn / 32, dn, dn, dn / 32, dn / 32};
        for (int r = 0; r < (a.pre == 1 ? 2 : 6); r++) {
            const size_t lines = (rb[r] + 127) / 128, l0 = lines * blockIdx.x / gridDim.x, l1 = lines * (blockIdx.x + 1) / gridDim.x;
            for (size_t l = l0 + threadIdx.x; l < l1; l += blockDim.x) pdl_prefetch(rp[r] + l * 128);
        }
    }
    pdl_wait();
    const int nu = 1 + a.ngu + a.ndn, T1 = a.D / 64, P1 = T1 < 4 ? T1 : 4, T2 = a.I / 64, P2 = T2 < 4 ? T2 : 4;
    for (;;) {
        if (threadIdx.x == 0) tk = atomicAdd(a.ctr, 1);
        __syncthreads();
        const int u = tk;
        __syncthreads();
        if (u >= nu) break;
        if (u == 0) {  // the gate: warp c takes position c
            if (warp < a.n) {
                const float *xr = a.x + (size_t)warp * a.xs;
                float acc = 0.f;
                for (int i = lane; i < a.D; i += 32) acc = fmaf(xr[i], bfw(a.wg[i]), acc);
                const float v = warp_sum(acc);
                if (lane == 0) a.sg[warp] = bf16r(v);
            }
        } else if (u <= a.ngu) {  // rows 8 (u - 1) .. + 7 of gate_proj (warps 0 .. 3) and up_proj (4 .. 7): SiLU(gate) * up into mid
            const int r0 = (u - 1) * 8, kt0 = part * T1 / P1, kt1 = (part + 1) * T1 / P1;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            sh_part<kShNS, false>(c, a.w[half], a.s[half], a.x, a.xs, a.D, a.n, r0, part < P1, kt0, kt1, lane, sm, a.roll, [] {});
            red[warp][2 * lane] = c[0], red[warp][2 * lane + 1] = c[1];  // e = 8 g + 2 t + j: position g, row r0 + 2 t + j
            __syncthreads();
            if (threadIdx.x < 64) {
                const int e = threadIdx.x, g = e >> 3, row = r0 + (e & 7);
                if (g < a.n) a.mid[(size_t)g * a.I + row] = shared_act_val<kForm>(sh_sum(&red[0][e], P1), sh_sum(&red[4][e], P1));
            }
        } else {  // rows 16 (u - 1 - ngu) .. + 15 of down_proj (warps 4 h .. 4 h + 3: rows + 8 h ..) times sigmoid(gate) into out
            const int r0 = (u - 1 - a.ngu) * 16, n0 = r0 + half * 8, kt0 = part * T2 / P2, kt1 = (part + 1) * T2 / P2, need = 1 + a.ngu;
            const int *done = a.ctr + 1;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            sh_part<2, true>(c, a.w[2], a.s[2], a.mid, a.I, a.I, a.n, n0, part < P2, kt0, kt1, lane, sm, a.roll, [&] {
                if (lane == 0)
                    while (sh_ld_acquire(done) < need) __nanosleep(64);
                __syncwarp();
            });
            red[warp][2 * lane] = c[0], red[warp][2 * lane + 1] = c[1];
            __syncthreads();
            const int h = threadIdx.x >> 7, e = threadIdx.x & 127, g = e >> 3, row = r0 + h * 8 + (e & 7);
            if (e < 64 && g < a.n) a.out[(size_t)g * a.D + row] = shared_gate_val(__ldcg(a.sg + g), sh_sum(&red[h * 4][e], P2));
        }
        if (u <= a.ngu) {  // the gate and gate / up units: every thread's stores, then the count
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) atomicAdd(a.ctr + 1, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(a.ctr + 2, 1) == (int)gridDim.x - 1) {  // the last CTA: the counters back to 0
        a.ctr[0] = a.ctr[1] = a.ctr[2] = 0;
        __threadfence();
    }
}

int shpipe_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_shpipe_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

struct ShScratch {
    cudaStream_t st;
    int *ctr;
};
std::mutex sh_mu;
std::vector<ShScratch> sh_scr;
long sh_calls[9];
int sh_cfg_seen;
std::once_flag sh_once;
void sh_exit() {
    fprintf(stderr, "stbl: STBL_QW_SH_PIPE: calls");
    for (int n = 1; n <= 8; n++) fprintf(stderr, " n%d %ld", n, sh_calls[n]);
    fprintf(stderr, "\n");
}

}  // namespace

extern "C" int stbl_qw_shared_pipe(const uint8_t *const *w, const uint8_t *const *s, const void *wg, const float *x, size_t xs, int D, int I,
                                   int n, int act, float *mid, float *sg, float *out, int cls, const int *cfg, cudaStream_t st) {
    if (n < 1 || n > 8 || D < 64 || D % 64 || I < 64 || I % 64 || D > 16384 || I > 16384 || (act != kQwA16ActVllm && act != kQwA16ActHf) ||
        !wg || !mid || !sg || !out || shpipe_hw() != 1)
        return 0;
    for (int i = 0; i < 3; i++)
        if (!w[i] || !s[i] || ((uintptr_t)w[i] & 15)) return 0;
    std::lock_guard<std::mutex> lk(sh_mu);
    int *ctr = nullptr;
    for (const ShScratch &q : sh_scr) ctr = q.st == st ? q.ctr : ctr;
    if (!ctr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return 0;  // no allocation while capturing
        if (cudaMalloc(&ctr, 4 * sizeof(int)) != cudaSuccess || cudaMemset(ctr, 0, 4 * sizeof(int)) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess)
            return (void)cudaGetLastError(), 0;
        sh_scr.push_back({st, ctr});
    }
    ShRun a = {};
    for (int i = 0; i < 3; i++) a.w[i] = w[i], a.s[i] = s[i];
    a.wg = (const uint16_t *)wg, a.x = x, a.xs = xs, a.mid = mid, a.sg = sg, a.out = out, a.ctr = ctr;
    a.D = D, a.I = I, a.n = n, a.ngu = I / 8, a.ndn = D / 16;
    // cfg (the probe's; null: derived): {L2 prefetch 0 none / 1 down_proj / 2 all / -1 derived (1), CTAs a SM (> 0) or -CTAs in all
    // (0: every CTA the SMs keep)}
    a.pre = cfg && cfg[0] >= 0 ? std::min(cfg[0], 2) : 1;
    const int smem = 8 * kShWarpB;
    auto kern = act == kQwA16ActHf ? kq_shpipe<kHf> : kq_shpipe<kVllm>;
    // The limit is raised whatever the size: the 48 KiB default bounds the static (red, tk: 4,100 B) plus the dynamic bytes, and
    // 45,056 + 4,100 is over it. A form the device cannot launch (occupancy 0) is declined.
    static const int3 dv = [] {  // {SM count, resident CTAs a SM of either form}
        int dev = 0, sms = 0, o0 = 0, o1 = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (cudaFuncSetAttribute(kq_shpipe<kVllm>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * kShWarpB) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, kq_shpipe<kVllm>, 256, 8 * kShWarpB) != cudaSuccess)
            o0 = 0;
        if (cudaFuncSetAttribute(kq_shpipe<kHf>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * kShWarpB) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, kq_shpipe<kHf>, 256, 8 * kShWarpB) != cudaSuccess)
            o1 = 0;
        (void)cudaGetLastError();
        return make_int3(sms, o0, o1);
    }();
    const int sms = dv.x, occ = act == kQwA16ActHf ? dv.z : dv.y;
    if (occ < 1) return 0;
    const int c1 = cfg ? cfg[1] : 0, nu = 1 + a.ngu + a.ndn;
    int ctas = c1 < 0 ? -c1 : (c1 > 0 ? c1 : occ) * std::max(1, sms);
    ctas = std::max(1, std::min(ctas, nu));
    a.roll = kq_l2_roll & kQwRollSh ? ks_roll_d(8 * kShTS * 64, (long)ctas * 8) : 0;
    if (cls >= 0) {
        std::call_once(sh_once, [] {
            atexit(sh_exit);
            fprintf(stderr, "stbl: STBL_QW_SH_PIPE: on (the shared expert in one launch; the separate launches' outputs)\n");
        });
        sh_calls[n]++;
        if (!sh_cfg_seen) {
            sh_cfg_seen = 1;
            fprintf(stderr, "stbl: STBL_QW_SH_PIPE: D %d I %d: %d units, %d CTAs of 8 warps (%d a SM), %d B shared memory, L2 prefetch %d\n", D, I, nu,
                    ctas, occ, smem, a.pre);
        }
    }
    launch(kern, ctas, 256, smem, st, a);
    return 1;
}

// stbl_close, no model open (core/close_ledger.h stbl_ledger_on_idle): the per-stream counters freed. Returns how many.
extern "C" __attribute__((visibility("hidden"))) int stbl_qw_shpipe_forget() {
    std::lock_guard<std::mutex> lk(sh_mu);
    const int n = (int)sh_scr.size();
    for (const ShScratch &q : sh_scr)
        if (q.ctr) cudaFree(q.ctr);
    sh_scr.clear();
    return n;
}
