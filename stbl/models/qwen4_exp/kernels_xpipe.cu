// Qwen4Exp (qwen3.8-flash-next) NVFP4 checkpoint: a layer's routed experts in one launch, in the official arithmetic
// (STBL_QW_X_PIPE, default off; kq_nvfp4.h stbl_qw_xpipe_flush):
//   - the inputs quantized as modelopt quantizes them (kq_official.cuh): FC1's with gate's and with up's input_scale, FC2's with
//     down's; codes times codes exactly in the block-scaled MMA, FP32 accumulation, then alpha = input_scale * weight_scale_2
//     (the slot's official scalars) and one BF16 rounding per output (Transformers' grouped_mm output dtype);
//   - between FC1 and FC2 Transformers' rounding points: gate_up's output BF16, act_fn(gate) * up in BF16 (torch's silu: libdevice
//     expf, IEEE division), then the quantization; FC2's K in one chain (no slices). Each expert's FC2 row is BF16: the routed sum
//     (FP32 over the experts, one rounding) is the caller's.
// Organization (no arithmetic in it): a resident grid (the SMs times the CTAs a SM holds) works through one flat table of units,
// each warp taking the next unit from a counter (kq_xpipe: the order): A, a quarter of a pair's FC1 input quantized with gate's or
// with up's input_scale (8 units a pair); B, an
// expert's FC1 rows (a row block, a K part); C, a pair's FC1 output finished (the K parts added in part order, alpha, BF16), its
// SwiGLU and its quantization for FC2; D, an expert's FC2 rows. A unit waits on per-expert counters for what it reads, so the layer
// runs in one launch with no grid-wide barrier. Each warp streams its unit's weight rows, block scales and quantized inputs into
// shared memory with 16-byte asynchronous copies (kq_stream.cuh), NS stages in flight (XpJob::pre > 0: and prefetches the next unit's first weight
// lines into L2 when it takes the unit). With XpJob::rf a warp whose unit waits runs C / D units whose inputs are complete meanwhile
// (xp_help; the same outputs: which warp runs a unit does not change its arithmetic). Which sum order and tile (XpVar: the rows a unit, the weights on the MMA's M or N side, FC1's
// K parts) is a choice of this file: the outputs differ in the last bits between variants, so the engine keeps one (kXpDefVar) and
// the others are for the kernel probe. A compile unit (sm_121a: block-scaled MMA, e4m3 conversion).
// The same units serve every other call of the main model's experts (stbl_qw_xpipe_mats: a call's FC1 matrices, units A and B; its
// FC2 matrices, units C and D), so that a column's outputs are the same bits whatever the call that computes it: the layer-wise
// prefill, a forward's experts, the held layer here. XpJob::rules puts any of rules 3, 4, 6 back to the b12x kernels' value
// (kQwXOld*: their quantization, their alpha with FC2 by slices, their FC1 tail).
#include "ops/common.cuh"
#include "models/qwen4_exp/kq_dense_dev.cuh"
#include "models/qwen4_exp/kq_nvfp4.h"
#include "models/qwen4_exp/kq_official.cuh"
#include "models/qwen4_exp/kq_stream.cuh"
#include "models/qwen4_exp/nvfp4_quant.cuh"

#include <stdio.h>

#include <mutex>
#include <utility>
#include <vector>

__device__ int kq_xpipe_hw = KQ_E2M1_HW;

namespace {

// rt: 8-row MMA tiles a unit (rows 8 rt); sw: weights on the MMA's M side (16 rows a tile, rt even), positions on N; sp: FC1's K parts
struct XpVar {
    int rt;
    bool sw;
    int sp;
};
// (a constexpr function, not a table: device code may not read a non-scalar host constexpr variable)
__host__ __device__ constexpr XpVar xp_var(int v) {
    return v == 1 ? XpVar{1, false, 1} : v == 2 ? XpVar{8, false, 1} : v == 3 ? XpVar{4, true, 1} : v == 4 ? XpVar{8, true, 1}
         : v == 5 ? XpVar{2, true, 1}  : v == 6 ? XpVar{4, false, 2} : v == 7 ? XpVar{4, false, 4} : v == 8 ? XpVar{4, true, 2}
                                                                                                     : XpVar{4, false, 1};
}
constexpr int kXpNVar = 9;
// The engine's variant (every path: unset or STBL_QW_X_PIPE=1): 7, FC1 in 4 K parts, so that a unit (32 rows x 320 bytes) is all
// within the L2 prefetch when a warp takes it (kernel probe 4: 229.9 GB/s a position against pure read's 235.1; variant 0 210.6).
// Each FC1 output is ((P0 + P1) + P2) + P3, Pi one FP32 MMA chain over K blocks 10 i .. 10 i + 9 from 0; then alpha, one BF16 rounding.
constexpr int kXpDefVar = 7;
constexpr int kXpDefRf = 0;   // the engine's XpJob::rf
// STBL_QW_X_PIPE (mode): 1 the engine's variant; 2 .. 9 variants 1 .. 8; 10 variant 0 (the one before 7)
__host__ __device__ constexpr int xp_mode_var(int mode) { return mode == 1 ? kXpDefVar : mode == 10 ? 0 : mode - 1; }

constexpr int kXpMaxE = 96, kXpMaxP = 96;  // experts, pairs a launch (the job is a kernel parameter: under 4 KiB)
constexpr int kXpWarps = 4;                // warps a CTA
constexpr int kXpSK = 2;                   // K blocks of 64 a stage
constexpr int kXpRow = kXpSK * 32 + 16;    // a stage's code row in shared memory (+16 bytes: the 32 lanes' words on 32 banks)
constexpr int kXpAsB = 8 * 160;            // a warp's input scales of its unit, the whole K: [8][160]
constexpr int kXpR1 = 1280 + 160;          // a pair's quantized FC1 input (one input_scale): 1280 code bytes, 160 scale bytes
constexpr int kXpR2 = 320 + 48;            // FC2's: 320 code bytes, 40 scale bytes (+8 padding: 16-byte rows)
constexpr int kXpPre = 16384;              // L2 prefetch of a unit's first code bytes when a warp takes it (probe3: at 4 stages it helps)
constexpr int kXpOff = 4;                  // the slot's official scalars, floats from kQwSlotScalars: is_g, alpha_g, is_u, alpha_u, is_d, alpha_d
__host__ __device__ constexpr int xp_stage(int rows) { return rows * (kXpRow + 8) + 8 * kXpRow; }  // codes, scales [rows][8], inputs
template <int NS, int V>
__host__ __device__ constexpr int xp_warp_bytes() {
    return NS * xp_stage(8 * xp_var(V).rt) + kXpAsB;
}

struct XpJob {
    const uint8_t *slot[kXpMaxE];  // expert e's cache slot
    const float *x[kXpMaxP];       // pair p's FC1 input row
    float *g[kXpMaxP];             // its FC1 output row [1280] (gate, then up; BF16 values): FC2's SwiGLU input
    float *y[kXpMaxP];             // its FC2 output row [2560] (BF16 values)
    int16_t nc[kXpMaxE], pb[kXpMaxE];  // expert e's columns and first pair (pairs are numbered expert by expert)
    uint8_t pe[kXpMaxP];           // pair p's expert
    int ne, np, pre;               // experts, pairs, prefetch bytes
    int *ctr;                      // [0] the unit counter, [1] warps done, then A, B, C done by expert, C, D taken by expert ([ne] each); all 0
                                   // between launches
    uint8_t *q1, *q2;              // [np][2][kXpR1] (gate's, up's), [np][kXpR2]
    float *gp;                     // FC1's K-part sums [sp][np][1280] (sp > 1)
    int rf;                        // 1: a warp whose unit waits runs C / D units whose inputs are ready meanwhile (xp_help)
    unsigned long long *stat;      // the probe's (null in the engine): cycles waited, cycles in all, units run while waiting, warps
    int ph;                        // 0 the layer (A B C D); 1 FC1 only (A B, and C finishing the K parts when sp > 1); 2 FC2 only (C D)
    int mid;                       // ph 2: g[p] is the pair's SwiGLU row [640] (BF16 values), quantized as it is; 0: its FC1 row
    int rules;                     // kQwXOld* bits: those rules at the b12x kernels' value
    int tab;                       // the table's order (XpTabCfg packed, xp_tab_pack): which unit waits on which, never the arithmetic
#ifdef XP_ABLATE
    int abl;                       // the kernel probe's attribution (XpAbl bits); the engine is built without XP_ABLATE
#endif
};
// The kernel probe's attribution arms (built with -DXP_ABLATE only; each takes one part away, the outputs then mean nothing):
// kXpAblMma no shared-memory reads and MMAs (the weights still streamed in), kXpAblQuant no quantization in A / C units, kXpAblWrite
// no output writes, kXpAblWait no waiting on other units. kXpAblTime takes nothing away: the launch's timeline into stat[4 .. 7] (the
// first B unit's start, the last B unit's end, the last D unit's end, the first warp past pdl_wait; %globaltimer ns; stat then 8
// long, [4] and [7] set to all ones and [5], [6] to 0 before the launch).
enum { kXpAblMma = 1, kXpAblQuant = 2, kXpAblWrite = 4, kXpAblWait = 8, kXpAblTime = 16 };
#ifdef XP_ABLATE
#define XP_ABL(j, b) ((j).abl & (b))
constexpr int kXpNsMax = 6;
__device__ __forceinline__ unsigned long long xp_gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#else
#define XP_ABL(j, b) 0
constexpr int kXpNsMax = 4;
#endif
static_assert(sizeof(XpJob) <= 4000, "the job is a kernel parameter");

// ---- device helpers: one instruction each
// m16n8k64 block-scaled e2m1 MMA: A rows g (a0: k 8t .., a2: k 32 + 8t ..) and g + 8 (a1, a3); B column g (b0, b1); the A scales
// from lanes 4g (row g) and 4g + 1 (row g + 8), the B scales from lane 4g (selectors 0).
__device__ __forceinline__ void xp_mma(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa,
                                       uint32_t sfb) {
#if KQ_E2M1_HW
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%11, %12};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0), "r"(sfb));
#endif
}
__device__ __forceinline__ int xp_ld_acquire(const int *p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t xp_lds(const uint8_t *p) { return *(const uint32_t *)p; }
__device__ __forceinline__ float4 xp_ldcg(const float *p) { return __ldcg((const float4 *)p); }
__device__ __forceinline__ float xp_sc(const uint8_t *slot, int i) { return ((const float *)(slot + kQwSlotScalars))[kXpOff + i]; }
// the b12x kernels' scalars {a1_gs, alpha1, a2_gs, alpha2} (kQwXOld*)
__device__ __forceinline__ float xp_sco(const uint8_t *slot, int i) { return ((const float *)(slot + kQwSlotScalars))[i]; }
// FC1's tail, one value: Transformers' bf16(bf16(silu(gate)) * up) (torch's silu: libdevice expf, IEEE division); kQwXOldTail the
// b12x kernels' bf16(g * rcp.approx(1 + exp_fast(-g)) * u) (kernels_nvfp4.cu kq_exp_fast / kq_swiglu, the same text)
__device__ __forceinline__ float xp_exp_fast(float x) {
    float r;
    asm("{\n\t.reg .f32 t;\n\tmul.ftz.f32 t, %1, 0f3FB8AA3B;\n\tex2.approx.ftz.f32 %0, t;\n\t}" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float xp_act(float gv, float uv, bool old) {
    if (old) return bf16r(__fmul_rn(__fmul_rn(gv, kq_rcp_approx_ftz(__fadd_rn(1.f, xp_exp_fast(-gv)))), uv));
    return bf16r(__fmul_rn(bf16r(silu_torch(gv)), uv));
}

// The next unit of the table (lane 0 takes it, the warp gets it).
__device__ __forceinline__ int xp_take(int *ctr, int lane) {
    int u = 0;
    if (lane == 0) u = atomicAdd(ctr, 1);
    return __shfl_sync(0xffffffffu, u, 0);
}
// Wait until *p reaches n (lane 0 polls with acquire; the warp then reads what the producers wrote, through L2).
__device__ __forceinline__ void xp_need(const int *p, int n, int lane) {
    if (lane == 0)
        while (xp_ld_acquire(p) < n) __nanosleep(64);
    __syncwarp();
}
// lane 0 adds 1 to *p, the warp gets the old value
__device__ __forceinline__ int xp_claim(int *p, int lane) {
    int c = 0;
    if (lane == 0) c = atomicAdd(p, 1);
    return __shfl_sync(0xffffffffu, c, 0);
}
// A unit done: every lane's stores before the count (each lane fences, then lane 0 adds).
__device__ __forceinline__ void xp_done(int *p, int lane) {
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(p, 1);
}
// L2 prefetch of a unit's weights: each of its rows' first bytes of its K range (up to pre bytes in all), and its block scales.
template <bool kFc2, int V>
__device__ void xp_prefetch_unit(const XpJob &j, int v, int lane) {
    constexpr int rows = 8 * xp_var(V).rt, sp = kFc2 ? 1 : xp_var(V).sp, KB = kFc2 ? 320 : 1280, SB = kFc2 ? 40 : 160;
    constexpr int per = (kFc2 ? 2560 : 1280) / rows * sp;
    const int e = v / per, rb = v % per / sp, part = v % sp, row0 = rb * rows;
    const uint8_t *s = j.slot[e] + (kFc2 ? kQwSlotFc2 : kQwSlotGate) + (size_t)row0 * KB + part * (KB / sp);
    const int lines = ((j.pre / rows < KB / sp ? j.pre / rows : KB / sp) + 127) / 128;
    for (int i = lane; i < rows * lines; i += 32) pdl_prefetch(s + (size_t)(i / lines) * KB + i % lines * 128);
    if (j.pre > 0)
        for (int o = lane * 128; o < rows * SB; o += 32 * 128) pdl_prefetch(j.slot[e] + (kFc2 ? kQwSlotDownS : kQwSlotGateS) + (size_t)row0 * SB + o);
}

// A: unit a = 8 p + 4 h + k, pair p's FC1 input blocks of 16 40 k .. 40 k + 39 (of 160) quantized with gate's (h 0) or up's (h 1)
// input_scale (kQwXOldQuant: the b12x kernels' quantization by a1_gs, as they quantize it once for both). A block's codes and scale
// are a function of its 16 values and the scale only, so 8 units a pair give the bytes one would (and a B unit waits an eighth as long).
constexpr int kXpA = 8;  // A units a pair
__device__ void xp_quant1(const XpJob &j, int a, int lane) {
    if (XP_ABL(j, kXpAblQuant)) return;
    const int p = a / kXpA, h = a / 4 % 2, k = a % 4;
    const uint8_t *slot = j.slot[j.pe[p]];
    const bool oq = j.rules & kQwXOldQuant;
    {
        const float is = oq ? xp_sco(slot, 0) : xp_sc(slot, 2 * h);
        uint8_t *q = j.q1 + ((size_t)p * 2 + h) * kXpR1;
        for (int blk = 40 * k + lane; blk < 40 * k + 40; blk += 32) {
            float v[16];
            const float4 *xv = (const float4 *)(j.x[p] + blk * 16);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 t = xv[i];
                v[i * 4] = t.x, v[i * 4 + 1] = t.y, v[i * 4 + 2] = t.z, v[i * 4 + 3] = t.w;
            }
            uint32_t lo, hi, s;
            if (oq) kq_nvfp4_quant16(v, is, lo, hi, s);
            else ko_nvfp4_quant16(v, is, lo, hi, s);
            *(uint2 *)(q + blk * 8) = make_uint2(lo, hi);
            q[1280 + blk] = (uint8_t)s;
        }
    }
}

// The table's order (STBL_QW_X_TAB, stbl_qw_xpipe_set_tab; kXpTabs): which unit waits on which and when a warp takes it. Every choice
// gives the same bits: each output is still made by the same operations in the same order, only by another warp or at another time.
//   fin: FC1's K parts finished by the B unit that ends a row block's last part (a per row block counter), in part order as C would;
//        the C units then only take the SwiGLU and the quantization (sp > 1);
//   cs:  C units a pair (1 or 4: a quarter of the pair's gate and up rows and its FC2 input blocks each);
//   lc, ld: segment k holds expert k - lc's C units and expert k - ld's D units (flat: lc = ne, ld = 2 ne, every B, then every C,
//        then every D); la: expert k + la's A units go in segment k (kXpLaHead: every A unit at the table's head).
struct XpTabCfg {
    int fin, cs, lc, ld, la, flat;
};
constexpr int kXpLaHead = 15;
constexpr int kXpNTab = 10;
// (a constexpr function, not a table: device code may not read a non-scalar host constexpr variable)
__host__ __device__ constexpr XpTabCfg xp_tab_cfg(int t) {
    return t == 1 ? XpTabCfg{1, 1, 1, 2, kXpLaHead, 0} : t == 2 ? XpTabCfg{0, 4, 1, 2, kXpLaHead, 0} : t == 3 ? XpTabCfg{0, 1, 1, 3, kXpLaHead, 0}
         : t == 4 ? XpTabCfg{0, 1, 1, 4, kXpLaHead, 0} : t == 5 ? XpTabCfg{1, 1, 1, 3, kXpLaHead, 0} : t == 6 ? XpTabCfg{1, 1, 1, 2, 2, 0}
         : t == 7 ? XpTabCfg{1, 1, 1, 3, 2, 0}         : t == 8 ? XpTabCfg{0, 1, 1, 2, kXpLaHead, 1} : t == 9 ? XpTabCfg{0, 4, 1, 3, kXpLaHead, 0}
                  : XpTabCfg{0, 1, 1, 2, kXpLaHead, 0};
}
__host__ __device__ constexpr int xp_tab_pack(XpTabCfg c) { return c.fin | (c.cs == 4) << 1 | c.flat << 2 | c.lc << 4 | c.ld << 8 | c.la << 12; }
__device__ __forceinline__ XpTabCfg xp_tab_unpack(int t) { return {t & 1, t & 2 ? 4 : 1, t >> 4 & 15, t >> 8 & 15, t >> 12 & 15, t >> 2 & 1}; }
// the per row block counters of fin (after the 2 + 5 kXpMaxE of XpJob::ctr): expert e's row block rb at kXpCtrR + kXpRbMax e + rb
constexpr int kXpRbMax = 160;
constexpr int kXpCtrR = 2 + 5 * kXpMaxE;

// One FC1 output finished: pair p's row r, its K parts added in part order, times alpha, BF16 (kQwXOldTail: unrounded) into gp[r].
template <int SP>
__device__ __forceinline__ void xp_fin1(const XpJob &j, float *gp, int p, int r, float ag, float au, bool ot) {
    const float *pp = j.gp + (size_t)p * 1280 + r;
    float a = __ldcg(pp);
#pragma unroll
    for (int s = 1; s < SP; s++) a = __fadd_rn(a, __ldcg(pp + (size_t)s * j.np * 1280));
    const float v = __fmul_rn(r < 640 ? ag : au, a);
    gp[r] = ot ? v : bf16r(v);
}
// C: quarter h of nh (cs) of pair p: its FC1 outputs finished (sp > 1 without fin: the parts added in part order, times alpha, BF16;
// sp 1 or fin: B wrote them), gate rows 640 / nh h .., up rows 640 + 640 / nh h .., then bf16(bf16(silu(gate)) * up) of its FC2
// input blocks 40 / nh h .. quantized with down's input_scale (a block reads its 16 gate and 16 up rows only). ph 1: the finishing
// only; ph 2: no finishing (j.mid: the SwiGLU's row as it is).
template <int SP>
__device__ void xp_quant2(const XpJob &j, int p, int lane, int h = 0, int nh = 1, bool fin = false) {
    if (XP_ABL(j, kXpAblQuant)) return;
    const uint8_t *slot = j.slot[j.pe[p]];
    float *gp = j.g[p];
    const bool oq = j.rules & kQwXOldQuant, oa = j.rules & kQwXOldAlpha, ot = j.rules & kQwXOldTail;
    if (SP > 1 && j.ph != 2 && !fin) {
        const float ag = oa ? xp_sco(slot, 1) : xp_sc(slot, 1), au = oa ? xp_sco(slot, 1) : xp_sc(slot, 3);
        const int w = 640 / nh;
        for (int i = lane; i < 2 * w; i += 32) xp_fin1<SP>(j, gp, p, (i < w ? 0 : 640 - w) + w * h + i, ag, au, ot);
        __threadfence();
        __syncwarp();
    }
    if (j.ph == 1) return;
    const float is = oq ? xp_sco(slot, 2) : xp_sc(slot, 4);
    uint8_t *q = j.q2 + (size_t)p * kXpR2;
    for (int blk = 40 / nh * h + lane; blk < 40 / nh * (h + 1); blk += 32) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 t = xp_ldcg(gp + blk * 16 + i * 4);
            if (j.mid) {
                v[i * 4] = t.x, v[i * 4 + 1] = t.y, v[i * 4 + 2] = t.z, v[i * 4 + 3] = t.w;
                continue;
            }
            const float4 u = xp_ldcg(gp + 640 + blk * 16 + i * 4);
            v[i * 4] = xp_act(t.x, u.x, ot), v[i * 4 + 1] = xp_act(t.y, u.y, ot);
            v[i * 4 + 2] = xp_act(t.z, u.z, ot), v[i * 4 + 3] = xp_act(t.w, u.w, ot);
        }
        uint32_t lo, hi, s;
        if (oq) kq_nvfp4_quant16(v, is, lo, hi, s);
        else ko_nvfp4_quant16(v, is, lo, hi, s);
        *(uint2 *)(q + blk * 8) = make_uint2(lo, hi);
        q[320 + blk] = (uint8_t)s;
    }
}

// B / D: rows row0 .. row0 + 8 rt - 1 of expert e's FC1 (K part `part`) / FC2 for its nc columns. Stage s holds K blocks 2 s, 2 s + 1
// of the rows' codes, their block scales and the nc input rows; the unit's input scales (whole K) go with stage 0. Lane = 4 g + t.
// sw false: tile i is weight rows 8 i .. 8 i + 7 on N, the positions on M (rows g; rows 8 .. 15 zero). sw true: tile i is weight rows
// 16 i .. 16 i + 15 on M, the positions on N.
template <bool kFc2, int NS, int V>
__device__ void xp_unit(const XpJob &j, int e, int rb, int part, uint8_t *sm, int lane) {
    constexpr XpVar X = xp_var(V);
    constexpr int rows = 8 * X.rt, SP = kFc2 ? 1 : X.sp, K = kFc2 ? 640 : 2560, KB = K / 2, SB = K / 16, NST = K / 64 / kXpSK / SP;
    constexpr int RQ = kFc2 ? kXpR2 : 2 * kXpR1, SQ = kFc2 ? 48 : 160, ST = xp_stage(rows), WOff = rows * kXpRow, AOff = WOff + rows * 8;
    constexpr int NT = X.sw ? X.rt / 2 : X.rt;  // MMA tiles
    const uint8_t *slot = j.slot[e];
    const int nc = j.nc[e], p0 = j.pb[e], row0 = rb * rows, s0 = part * NST;
    const bool up = !kFc2 && row0 >= 640;
    const uint8_t *wc = slot + (kFc2 ? kQwSlotFc2 : kQwSlotGate) + (size_t)row0 * KB;
    const uint8_t *ws = slot + (kFc2 ? kQwSlotDownS : kQwSlotGateS) + (size_t)row0 * SB;
    const uint8_t *qa = (kFc2 ? j.q2 : j.q1 + (up ? kXpR1 : 0)) + (size_t)p0 * RQ;
    uint8_t *as = sm + NS * ST;
    ks_rows(as, 160, qa + KB, RQ, nc, SQ, lane);
    auto issue = [&](int s) {
        uint8_t *st = sm + s % NS * ST;
        ks_rows(st, kXpRow, wc + (s0 + s) * 64, KB, rows, 64, lane);
        for (int r = lane; r < rows; r += 32) ks_cp8(st + WOff + r * 8, ws + (size_t)r * SB + (s0 + s) * 8);
        ks_rows(st + AOff, kXpRow, qa + (s0 + s) * 64, RQ, nc, 64, lane);
    };
#pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < NST) issue(s);
        ks_commit();
    }
    const int g = lane >> 2, t = lane & 3;
    const bool live = g < nc;
    const bool oa = j.rules & kQwXOldAlpha, ot = j.rules & kQwXOldTail;
    const float alpha = kFc2 ? (oa ? xp_sco(slot, 3) : xp_sc(slot, 5)) : oa ? xp_sco(slot, 1) : xp_sc(slot, up ? 3 : 1);
    float c[NT][4];
#pragma unroll
    for (int i = 0; i < NT; i++) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    // every (weight row r, position q) output with its accumulator value (the constant from V: nvcc does not take a local captured
    // into a lambda as a constant expression)
    auto each = [&](auto f) {
#pragma unroll
        for (int i = 0; i < NT; i++) {
            if constexpr (xp_var(V).sw) {
                f(i * 16 + g, 2 * t, c[i][0]), f(i * 16 + g, 2 * t + 1, c[i][1]);
                f(i * 16 + g + 8, 2 * t, c[i][2]), f(i * 16 + g + 8, 2 * t + 1, c[i][3]);
            } else {
                f(i * 8 + 2 * t, g, c[i][0]), f(i * 8 + 2 * t + 1, g, c[i][1]);
            }
        }
    };
    for (int s = 0; s < NST; s++) {
        if (s + NS - 1 < NST) issue(s + NS - 1);
        ks_commit();
        ks_wait<NS - 1>();
        __syncwarp();
        const uint8_t *st = sm + s % NS * ST;
#pragma unroll
        for (int kl = 0; kl < kXpSK; kl++) {
            if (XP_ABL(j, kXpAblMma)) break;
            const int kb = (s0 + s) * kXpSK + kl;
            const uint32_t x0 = live ? xp_lds(st + AOff + g * kXpRow + kl * 32 + t * 4) : 0u;
            const uint32_t x2 = live ? xp_lds(st + AOff + g * kXpRow + kl * 32 + 16 + t * 4) : 0u;
            if constexpr (X.sw) {
                const uint32_t sfb = live ? xp_lds(as + g * 160 + kb * 4) : 0u;
#pragma unroll
                for (int i = 0; i < NT; i++) {
                    const uint8_t *w = st + (i * 16 + g) * kXpRow + kl * 32 + t * 4, *w8 = w + 8 * kXpRow;
                    const uint32_t sfa = xp_lds(st + WOff + (i * 16 + g + 8 * (t & 1)) * 8 + kl * 4);
                    xp_mma(c[i], xp_lds(w), xp_lds(w8), xp_lds(w + 16), xp_lds(w8 + 16), x0, x2, sfa, sfb);
                }
            } else {
                const uint32_t sfa = live && (t & 1) == 0 ? xp_lds(as + g * 160 + kb * 4) : 0u;  // rows 8 .. 15 (odd t) empty
#pragma unroll
                for (int i = 0; i < NT; i++) {
                    const uint8_t *w = st + (i * 8 + g) * kXpRow + kl * 32 + t * 4;
                    xp_mma(c[i], x0, 0u, x2, 0u, xp_lds(w), xp_lds(w + 16), sfa, xp_lds(st + WOff + (i * 8 + g) * 8 + kl * 4));
                }
            }
        }
        __syncwarp();  // the stage is read by every lane before a later issue refills it
        if (kFc2 && oa) {  // kQwXOldAlpha: a stage is a slice of 128 (2 K blocks): y = bf16(y + bf16(alpha2 * slice)), from 0
            each([&](int r, int q, float v) {
                if (q >= nc) return;
                float *o = j.y[p0 + q] + row0 + r;
                *o = bf16r(__fadd_rn(s == 0 ? 0.f : *o, bf16r(__fmul_rn(alpha, v))));
            });
#pragma unroll
            for (int i = 0; i < NT; i++) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
        }
    }
    if ((kFc2 && oa) || XP_ABL(j, kXpAblWrite)) return;
    // outputs: (weight row r, position q) <- value v (kQwXOldTail: FC1's fp32 unrounded)
    each([&](int r, int q, float v) {
        if (q >= nc) return;
        if (kFc2) j.y[p0 + q][row0 + r] = bf16r(__fmul_rn(alpha, v));
        else if (SP == 1) j.g[p0 + q][row0 + r] = ot ? __fmul_rn(alpha, v) : bf16r(__fmul_rn(alpha, v));
        else j.gp[((size_t)part * j.np + p0 + q) * 1280 + row0 + r] = v;
    });
}
// fin: after a B unit of expert e's row block rb (its K part written), the unit that ends the row block's last of SP parts finishes
// the row block's FC1 outputs for the expert's pairs (xp_fin1, as a C unit would) and sets the counter back to 0 (no other unit
// touches it in this launch). Every lane's part stores before the count (each lane fences, then lane 0 adds), as xp_done.
template <int SP, int RT>
__device__ void xp_fin_rb(const XpJob &j, int e, int rb, int lane) {
    constexpr int rows = 8 * RT;
    int *rc = j.ctr + kXpCtrR + kXpRbMax * e + rb;
    __threadfence();
    __syncwarp();
    int last = 0;
    if (lane == 0) last = atomicAdd(rc, 1) == SP - 1;
    if (!__shfl_sync(0xffffffffu, last, 0)) return;
    __threadfence();
    const uint8_t *slot = j.slot[e];
    const bool oa = j.rules & kQwXOldAlpha, ot = j.rules & kQwXOldTail;
    const float ag = oa ? xp_sco(slot, 1) : xp_sc(slot, 1), au = oa ? xp_sco(slot, 1) : xp_sc(slot, 3);
    const int p0 = j.pb[e];
    for (int i = lane; i < rows * j.nc[e]; i += 32) xp_fin1<SP>(j, j.g[p0 + i / rows], p0 + i / rows, rows * rb + i % rows, ag, au, ot);
    if (lane == 0) *rc = 0;
}

// rf: one C or D unit whose inputs are complete, taken from its expert's counter (C first: a C unit opens its expert's FC2); false
// when there is none. Such a unit never waits.
template <int NS, int V>
__device__ bool xp_help(const XpJob &j, int lane, uint8_t *sm) {
    constexpr XpVar X = xp_var(V);
    constexpr int U1 = 1280 / (8 * X.rt) * X.sp, U2 = 2560 / (8 * X.rt);
    int *cB = j.ctr + 2 + j.ne, *cC = cB + j.ne, *kC = cC + j.ne, *kD = kC + j.ne;
    const XpTabCfg tc = xp_tab_unpack(j.tab);
    const bool fin = tc.fin && X.sp > 1;
    for (int ph = 0; ph < 2; ph++) {
        if (j.ph == 1 && (ph == 1 || X.sp == 1 || fin)) continue;  // FC1 only: no D units, C units only to finish the K parts
        for (int e0 = 0; e0 < j.ne; e0 += 32) {
            const int e = e0 + lane;
            const bool ok = e < j.ne && (ph == 0 ? xp_ld_acquire(cB + e) >= U1 && *(volatile const int *)(kC + e) < tc.cs * j.nc[e]
                                                 : xp_ld_acquire(cC + e) >= tc.cs * j.nc[e] && *(volatile const int *)(kD + e) < U2);
            for (unsigned m = __ballot_sync(0xffffffffu, ok); m; m &= m - 1) {
                const int f = e0 + __ffs(m) - 1, c = xp_claim((ph == 0 ? kC : kD) + f, lane);
                if (c >= (ph == 0 ? tc.cs * j.nc[f] : U2)) continue;
                if (ph == 0) {
                    xp_need(cB + f, U1, lane);
                    xp_quant2<X.sp>(j, j.pb[f] + c / tc.cs, lane, c % tc.cs, tc.cs, fin);
                    xp_done(cC + f, lane);
                } else {
                    xp_need(cC + f, tc.cs * j.nc[f], lane);
                    xp_unit<true, NS, V>(j, f, c, 0, sm, lane);
                }
                return true;
            }
        }
    }
    return false;
}
// xp_need, and with rf the waiting warp runs ready units meanwhile (xp_help); w (with stat) adds the cycles waited, not counting the
// units run, and the units run.
template <int NS, int V>
__device__ void xp_wait(const XpJob &j, const int *p, int n, int lane, uint8_t *sm, unsigned long long *w) {
    if (XP_ABL(j, kXpAblWait)) return;
    if (!j.rf && !j.stat) return xp_need(p, n, lane);
    const long long t0 = clock64();
    long long helped = 0;
    for (;;) {
        int v = 0;
        if (lane == 0) v = xp_ld_acquire(p);
        if (__shfl_sync(0xffffffffu, v, 0) >= n) break;
        const long long h0 = clock64();
        if (j.rf && xp_help<NS, V>(j, lane, sm)) {
            helped += clock64() - h0, w[1]++;
            continue;
        }
        __nanosleep(64);
    }
    __syncwarp();
    w[0] += clock64() - t0 - helped;
}

// The table (XpJob::tab, xp_tab_cfg): the A units of experts 0 .. la - 1 (all of them with kXpLaHead), pair by pair, then segments
// k = 0 .. ne + ld - 1, each expert k's nB B units (its row blocks x K parts), expert k + la's A units, expert k - lc's C units (cs a
// pair) and expert k - ld's nD D units. Tab 0: every A at the head, lc 1, ld 2, so a C unit is taken a segment after its expert's B
// units and a D unit a segment after its expert's C units (an order with every B, then every C, then every D, flat, waits at the
// C / D boundary on the first expert's C units). ph 1: A, B (and C to finish the K parts unless fin); ph 2: C, D (a C unit then waits
// for nothing).
struct XpTab {
    int nA, nB, nD, hA, hC, fin, cs, lc, ld, la;
};
template <int V>
__device__ __forceinline__ XpTab xp_tab(const XpJob &j) {
    constexpr int U1 = 1280 / (8 * xp_var(V).rt) * xp_var(V).sp, U2 = 2560 / (8 * xp_var(V).rt);
    const XpTabCfg c = xp_tab_unpack(j.tab);
    const int fin = c.fin && xp_var(V).sp > 1, la = c.la == kXpLaHead ? j.ne : c.la, hA = j.ph != 2;
    const int nA = hA ? kXpA * (la < j.ne ? j.pb[la] : j.np) : 0;
    return {nA, j.ph == 2 ? 0 : U1, j.ph == 1 ? 0 : U2, hA, !(j.ph == 1 && (xp_var(V).sp == 1 || fin)), fin, c.cs,
            c.flat ? j.ne : c.lc, c.flat ? 2 * j.ne : c.ld, la};
}
// expert e's first pair (e = ne: the pairs)
__device__ __forceinline__ int xp_pbx(const XpJob &j, int e) { return e < j.ne ? j.pb[e] : j.np; }
__device__ __forceinline__ int xp_clamp(int k, int ne) { return k < 0 ? 0 : k < ne ? k : ne; }
// segment k's first unit, counted from the first B unit
__device__ __forceinline__ int xp_seg(const XpJob &j, const XpTab &T, int k) {
    const int kb = k < j.ne ? k : j.ne, kc = xp_clamp(k - T.lc, j.ne), kd = xp_clamp(k - T.ld, j.ne);
    const int na = T.hA && T.la < j.ne ? kXpA * (xp_pbx(j, xp_clamp(k + T.la, j.ne)) - j.pb[T.la]) : 0;
    return kb * T.nB + na + (T.hC ? T.cs * xp_pbx(j, kc) : 0) + kd * T.nD;
}
// unit u: its kind (0 A, 1 B, 2 C, 3 D, 4 none), expert (A: pair) and index among its expert's units of that kind (A: the unit)
struct XpUnit {
    int t, e, i;
};
__device__ __forceinline__ XpUnit xp_decode(const XpJob &j, const XpTab &T, int u) {
    if (u < T.nA) return {0, u / kXpA, u};
    const int r = u - T.nA;
    if (r >= xp_seg(j, T, j.ne + T.ld)) return {4, 0, 0};
    int lo = 0, hi = j.ne + T.ld - 1;  // the last k with xp_seg(k) <= r
    while (lo < hi) {
        const int m = (lo + hi + 1) / 2;
        if (xp_seg(j, T, m) <= r) lo = m;
        else hi = m - 1;
    }
    int o = r - xp_seg(j, T, lo);
    if (lo < j.ne) {
        if (o < T.nB) return {1, lo, o};
        o -= T.nB;
    }
    if (const int ea = lo + T.la; T.hA && ea < j.ne) {
        if (o < kXpA * j.nc[ea]) return {0, j.pb[ea] + o / kXpA, kXpA * j.pb[ea] + o};
        o -= kXpA * j.nc[ea];
    }
    if (const int ec = lo - T.lc; T.hC && ec >= 0 && ec < j.ne) {
        if (o < T.cs * j.nc[ec]) return {2, ec, o};
        o -= T.cs * j.nc[ec];
    }
    return {3, lo - T.ld, o};
}

// Before pdl_wait() a warp only prefetches weights (the B unit it would take first). Each warp takes its next unit when it starts
// one (so that its weights are on their way during the wait). rf: a C or D unit's place in the table takes the next untaken C / D
// unit of its expert (its expert's counter; past the last one the place is empty), so that units run early by xp_help are not run
// twice. No deadlock: a unit taken in table order waits only on units of smaller places (A before every B; an expert's B units a
// segment before its C units, those a segment before its D units: all taken, each by a warp that finishes it), and a unit taken by
// xp_help waits on nothing.
template <int NS, int V>
__global__ void __launch_bounds__(kXpWarps * 32) kq_xpipe(XpJob j) {
    constexpr XpVar X = xp_var(V);
    constexpr int U1 = 1280 / (8 * X.rt) * X.sp, U2 = 2560 / (8 * X.rt);
    extern __shared__ __align__(16) uint8_t xp_sm[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    uint8_t *sm = xp_sm + wid * xp_warp_bytes<NS, V>();
    const XpTab T = xp_tab<V>(j);
    if (const XpUnit x0 = xp_decode(j, T, T.nA + blockIdx.x * kXpWarps + wid); j.pre > 0 && x0.t == 1)
        xp_prefetch_unit<false, V>(j, x0.e * U1 + x0.i, lane);
    pdl_wait();
    const long long t0 = j.stat ? clock64() : 0;
#ifdef XP_ABLATE
    if ((j.abl & kXpAblTime) && lane == 0) atomicMin(j.stat + 7, xp_gtime());  // the timeline: the first warp past pdl_wait
#endif
    unsigned long long w[2] = {0, 0};
    int *cA = j.ctr + 2, *cB = cA + j.ne, *cC = cB + j.ne, *kC = cC + j.ne, *kD = kC + j.ne;
    XpUnit x = xp_decode(j, T, xp_take(j.ctr, lane));
    while (x.t != 4) {
        const XpUnit nx = xp_decode(j, T, xp_take(j.ctr, lane));
        if (j.pre > 0 && nx.t == 1) xp_prefetch_unit<false, V>(j, nx.e * U1 + nx.i, lane);
        if (j.pre > 0 && nx.t == 3) xp_prefetch_unit<true, V>(j, nx.e * U2 + nx.i, lane);
        const int e = x.e;
        if (x.t == 0) {
            xp_quant1(j, x.i, lane);
            xp_done(cA + j.pe[e], lane);
        } else if (x.t == 1) {
            xp_wait<NS, V>(j, cA + e, kXpA * j.nc[e], lane, sm, w);
#ifdef XP_ABLATE
            if ((j.abl & kXpAblTime) && lane == 0) atomicMin(j.stat + 4, xp_gtime());  // the timeline: the first B unit's start
#endif
            xp_unit<false, NS, V>(j, e, x.i / X.sp, x.i % X.sp, sm, lane);
            if constexpr (xp_var(V).sp > 1)
                if (T.fin) xp_fin_rb<xp_var(V).sp, xp_var(V).rt>(j, e, x.i / X.sp, lane);
            xp_done(cB + e, lane);
#ifdef XP_ABLATE
            if ((j.abl & kXpAblTime) && lane == 0) atomicMax(j.stat + 5, xp_gtime());  // the last B unit's end
#endif
        } else if (x.t == 2) {
            const int c = j.rf ? xp_claim(kC + e, lane) : x.i;
            if (c < T.cs * j.nc[e]) {
                if (j.ph != 2) xp_wait<NS, V>(j, cB + e, U1, lane, sm, w);
                xp_quant2<X.sp>(j, j.pb[e] + c / T.cs, lane, c % T.cs, T.cs, T.fin);
                xp_done(cC + e, lane);
            }
        } else {
            const int c = j.rf ? xp_claim(kD + e, lane) : x.i;
            if (c < U2) {
                xp_wait<NS, V>(j, cC + e, T.cs * j.nc[e], lane, sm, w);
                xp_unit<true, NS, V>(j, e, c, 0, sm, lane);
#ifdef XP_ABLATE
                if ((j.abl & kXpAblTime) && lane == 0) atomicMax(j.stat + 6, xp_gtime());  // the last D unit's end
#endif
            }
        }
        x = nx;
    }
    if (j.stat && lane == 0) {
        atomicAdd(j.stat, w[0]), atomicAdd(j.stat + 1, (unsigned long long)(clock64() - t0));
        atomicAdd(j.stat + 2, w[1]), atomicAdd(j.stat + 3, 1ull);
    }
    // the last warp out sets the counters back to 0 for the next launch (every other warp has taken its last unit and waits no more)
    __syncwarp();
    if (lane == 0) {
        __threadfence();
        if (atomicAdd(j.ctr + 1, 1) == (int)gridDim.x * kXpWarps - 1) {
            for (int i = 0; i < 2 + 5 * j.ne; i++) j.ctr[i] = 0;
            __threadfence();
        }
    }
}

#ifdef XP_ABLATE
// ---- The prefill's organization (the kernel probe only): one expert's 32 rows (variant 0's unit) for up to 16 kXpPfG of its pairs in
// one unit, the pairs on the MMA's M rows g and g + 8 in groups of 16, each stage's weight rows read once for every group. Each
// output's operands (its pair's quantized codes and scales, its weight row's), chain (K blocks in order from 0), alpha and rounding are
// xp_unit<kFc2, NS, 0>'s, so its bits are the decode units' wherever the MMA's rows are independent (PTX: D[i][j] from A's row i and
// B's column j only; the probe checks it on the machine, and that rows 0 .. 7 do not change when rows 8 .. 15 are filled).
constexpr int kXpPfG = 4;
template <bool kFc2, int NS>
__device__ void xp_unit_pf(const XpJob &j, int rb, int q0, int nq, uint8_t *sm, int lane) {
    constexpr int rows = 32, K = kFc2 ? 640 : 2560, KB = K / 2, SB = K / 16, NST = K / 64 / kXpSK, RQ = kFc2 ? kXpR2 : 2 * kXpR1;
    constexpr int ST = rows * (kXpRow + 8);  // a stage: codes [rows][kXpRow], scales [rows][8]
    const uint8_t *slot = j.slot[0];
    const int row0 = rb * rows, g = lane >> 2, t = lane & 3, ng = (nq + 15) / 16;
    const bool up = !kFc2 && row0 >= 640;
    const uint8_t *wc = slot + (kFc2 ? kQwSlotFc2 : kQwSlotGate) + (size_t)row0 * KB;
    const uint8_t *ws = slot + (kFc2 ? kQwSlotDownS : kQwSlotGateS) + (size_t)row0 * SB;
    const uint8_t *qa = kFc2 ? j.q2 : j.q1 + (up ? kXpR1 : 0);
    auto issue = [&](int s) {
        uint8_t *st = sm + s % NS * ST;
        ks_rows(st, kXpRow, wc + s * 64, KB, rows, 64, lane);
        for (int r = lane; r < rows; r += 32) ks_cp8(st + rows * kXpRow + r * 8, ws + (size_t)r * SB + s * 8);
    };
#pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < NST) issue(s);
        ks_commit();
    }
    const float alpha = kFc2 ? xp_sc(slot, 5) : xp_sc(slot, up ? 3 : 1);
    float c[kXpPfG][4][4];
#pragma unroll
    for (int m = 0; m < kXpPfG; m++)
#pragma unroll
        for (int i = 0; i < 4; i++) c[m][i][0] = c[m][i][1] = c[m][i][2] = c[m][i][3] = 0.f;
    for (int s = 0; s < NST; s++) {
        if (s + NS - 1 < NST) issue(s + NS - 1);
        ks_commit();
        ks_wait<NS - 1>();
        __syncwarp();
        const uint8_t *st = sm + s % NS * ST;
#pragma unroll
        for (int kl = 0; kl < kXpSK; kl++) {
            const int kb = s * kXpSK + kl;
            uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint8_t *w = st + (i * 8 + g) * kXpRow + kl * 32 + t * 4;
                b0[i] = xp_lds(w), b1[i] = xp_lds(w + 16), sfb[i] = xp_lds(st + rows * kXpRow + (i * 8 + g) * 8 + kl * 4);
            }
#pragma unroll
            for (int m = 0; m < kXpPfG; m++) {
                if (m >= ng) break;
                const bool la = 16 * m + g < nq, lb = 16 * m + 8 + g < nq;
                const uint8_t *ra = qa + (size_t)(q0 + 16 * m + g) * RQ, *rh = qa + (size_t)(q0 + 16 * m + 8 + g) * RQ;
                const uint32_t a0 = la ? xp_lds(ra + kb * 32 + t * 4) : 0u, a2 = la ? xp_lds(ra + kb * 32 + 16 + t * 4) : 0u;
                const uint32_t a1 = lb ? xp_lds(rh + kb * 32 + t * 4) : 0u, a3 = lb ? xp_lds(rh + kb * 32 + 16 + t * 4) : 0u;
                // row g's scales from lanes 4g (and 4g + 2), row g + 8's from 4g + 1 (and 4g + 3)
                const uint32_t sfa = (t & 1) ? (lb ? xp_lds(rh + KB + kb * 4) : 0u) : (la ? xp_lds(ra + KB + kb * 4) : 0u);
#pragma unroll
                for (int i = 0; i < 4; i++) xp_mma(c[m][i], a0, a1, a2, a3, b0[i], b1[i], sfa, sfb[i]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int m = 0; m < kXpPfG; m++)
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int q = 16 * m + g + 8 * (e >> 1), r = i * 8 + 2 * t + (e & 1);
                if (q < nq) (kFc2 ? j.y[q0 + q] : j.g[q0 + q])[row0 + r] = bf16r(__fmul_rn(alpha, c[m][i][e]));
            }
}
// one warp a unit: (row block, a chunk of 16 kXpPfG pairs); A / C: one warp a pair
template <bool kFc2, int NS>
__global__ void __launch_bounds__(kXpWarps * 32) kq_xpipe_pf(XpJob j) {
    extern __shared__ __align__(16) uint8_t xp_sm[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, u = blockIdx.x * kXpWarps + wid, ch = (j.np + 16 * kXpPfG - 1) / (16 * kXpPfG);
    pdl_wait();
    if (u >= (kFc2 ? 80 : 40) * ch) return;
    const int q0 = u % ch * 16 * kXpPfG, nq = j.np - q0 < 16 * kXpPfG ? j.np - q0 : 16 * kXpPfG;
    xp_unit_pf<kFc2, NS>(j, u / ch, q0, nq, xp_sm + wid * NS * 32 * (kXpRow + 8), lane);
}
__global__ void __launch_bounds__(kXpWarps * 32) kq_xpipe_pfq(XpJob j, int fc2) {
    const int lane = threadIdx.x & 31, p = blockIdx.x * kXpWarps + (threadIdx.x >> 5);
    pdl_wait();
    if (p >= j.np) return;
    if (fc2) xp_quant2<1>(j, p, lane);
    else
        for (int a = kXpA * p; a < kXpA * p + kXpA; a++) xp_quant1(j, a, lane);
}
#endif

// ---------------------------------------------------------------- host
int xpipe_hw() {
    static const int v = [] {
        int hw = -1;
        return cudaMemcpyFromSymbol(&hw, kq_xpipe_hw, sizeof hw) == cudaSuccess ? hw : -1;
    }();
    return v;
}

struct XpCfg {
    int ns = 0, ctas = 0, sms = 0;  // stages, CTAs a SM, SMs (ns 0: not usable)
};
template <int NS, int V>
int xp_occupancy() {
    const int smem = kXpWarps * xp_warp_bytes<NS, V>();
    int n = 0;
    if (cudaFuncSetAttribute(kq_xpipe<NS, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kq_xpipe<NS, V>, kXpWarps * 32, smem) != cudaSuccess)
        return (void)cudaGetLastError(), 0;
    return n;
}
template <int V>
void xp_cfg_var(XpCfg *c, int sms) {
    c[2] = {2, xp_occupancy<2, V>(), sms};
    c[3] = {3, xp_occupancy<3, V>(), sms};
    c[4] = {4, xp_occupancy<4, V>(), sms};
#ifdef XP_ABLATE
    if constexpr (V == 0) c[5] = {5, xp_occupancy<5, V>(), sms}, c[6] = {6, xp_occupancy<6, V>(), sms};
#endif
    for (int n = 2; n <= 4; n++)
        if (c[n].ctas > 0) c[0] = c[n];
}
template <int... V>
void xp_cfg_all(XpCfg (*c)[kXpNsMax + 1], int sms, std::integer_sequence<int, V...>) {
    (xp_cfg_var<V>(c[V], sms), ...);
}
// The stages a warp keeps in flight for variant v, from the device: the most of NS = 2 .. 4 whose shared memory still lets a SM hold
// a CTA (cudaOccupancyMaxActiveBlocksPerMultiprocessor), the grid its resident CTAs. A warp's depth decides the read rate more than
// the resident CTAs do (kernel probe, M = 8, 16 KiB prefetch: 2 stages 150.8 GB/s, 3 162.3, 4 203.5; pure read 233.5). ns_want: that one.
XpCfg xp_cfg(int v, int ns_want) {
    static XpCfg c[kXpNVar][kXpNsMax + 1];
    static std::once_flag once;
    std::call_once(once, [] {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return;
        xp_cfg_all(c, sms, std::make_integer_sequence<int, kXpNVar>());
    });
    if (v < 0 || v >= kXpNVar) return XpCfg();
    const XpCfg r = c[v][ns_want >= 2 && ns_want <= kXpNsMax ? ns_want : 0];
    return r.ctas > 0 ? r : XpCfg();
}

struct XpScratch {
    cudaStream_t st;
    int *ctr;
    uint8_t *q1, *q2;
    float *gp;
};
std::mutex xp_mu;
std::vector<XpScratch> xp_scr;
int xp_tab_sel = kQwXTabDef;  // STBL_QW_X_TAB (stbl_qw_xpipe_set_tab): every launch's table order
bool xp_tab_said = false;      // the order printed once (the load's line), then at each change

const XpScratch *xp_scratch(cudaStream_t st) {
    for (const XpScratch &s : xp_scr)
        if (s.st == st) return &s;
    XpScratch s{st, nullptr, nullptr, nullptr, nullptr};
    const size_t nctr = kXpCtrR + kXpRbMax * kXpMaxE;  // XpJob::ctr, then fin's per row block counters
    if (cudaMalloc(&s.ctr, nctr * sizeof(int)) != cudaSuccess || cudaMemset(s.ctr, 0, nctr * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&s.q1, (size_t)kXpMaxP * 2 * kXpR1) != cudaSuccess || cudaMalloc(&s.q2, (size_t)kXpMaxP * kXpR2) != cudaSuccess ||
        cudaMalloc(&s.gp, (size_t)4 * kXpMaxP * 1280 * sizeof(float)) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)
        return (void)cudaGetLastError(), nullptr;
    xp_scr.push_back(s);
    return &xp_scr.back();
}

// The held layer as a job: fc2[i] is fc1[i]'s expert (FC2 slot = FC1 slot + kQwSlotFc2), the same columns, FC2's input rows FC1's
// output rows. False (the layer runs as before) for anything else, or a job over the kernel's limits, or an unaligned slot.
bool xp_job(XpJob &j, const QwXMat *f1, int n1, const QwXMat *f2, int n2) {
    if (n1 < 1 || n1 != n2 || n1 > kXpMaxE) return false;
    j.ne = n1, j.np = 0;
    for (int e = 0; e < n1; e++) {
        const QwXMat &a = f1[e], &b = f2[e];
        const uint8_t *s = (const uint8_t *)a.w;
        if (a.nc < 1 || a.nc > 8 || b.nc != a.nc || (const uint8_t *)b.w != s + kQwSlotFc2 || ((uintptr_t)s & 15) || j.np + a.nc > kXpMaxP)
            return false;
        j.slot[e] = s, j.nc[e] = (int16_t)a.nc, j.pb[e] = (int16_t)j.np;
        for (int c = 0; c < a.nc; c++) {
            if (b.x[c] != a.y[c] || !a.x[c] || !a.y[c] || !b.y[c]) return false;
            j.x[j.np] = a.x[c], j.g[j.np] = a.y[c], j.y[j.np] = b.y[c], j.pe[j.np] = (uint8_t)e;
            j.np++;
        }
    }
    return true;
}

template <int V>
void xp_launch_v(const XpJob &j, const XpCfg &c, cudaStream_t st) {
    const dim3 grid(c.sms * c.ctas);
    switch (c.ns) {
    case 2: return launch(kq_xpipe<2, V>, grid, kXpWarps * 32, kXpWarps * xp_warp_bytes<2, V>(), st, j);
    case 3: return launch(kq_xpipe<3, V>, grid, kXpWarps * 32, kXpWarps * xp_warp_bytes<3, V>(), st, j);
#ifdef XP_ABLATE
    case 5: if constexpr (V == 0) return launch(kq_xpipe<5, V>, grid, kXpWarps * 32, kXpWarps * xp_warp_bytes<5, V>(), st, j); else return;
    case 6: if constexpr (V == 0) return launch(kq_xpipe<6, V>, grid, kXpWarps * 32, kXpWarps * xp_warp_bytes<6, V>(), st, j); else return;
#endif
    default: return launch(kq_xpipe<4, V>, grid, kXpWarps * 32, kXpWarps * xp_warp_bytes<4, V>(), st, j);
    }
}
template <int... V>
void xp_launch_any(int v, const XpJob &j, const XpCfg &c, cudaStream_t st, std::integer_sequence<int, V...>) {
    ((v == V ? xp_launch_v<V>(j, c, st) : void()), ...);
}
void xp_launch(int v, const XpJob &j, const XpCfg &c, cudaStream_t st) {
    xp_launch_any(v, j, c, st, std::make_integer_sequence<int, kXpNVar>());
}

struct XpStat {
    long flushes = 0, launched = 0, declined = 0;
    int mode = 0;
} xp_stat;
void xp_exit() {
    std::lock_guard<std::mutex> g(xp_mu);
    fprintf(stderr, "stbl: STBL_QW_X_PIPE=%d: flushes %ld (one launch %ld), declined %ld\n", xp_stat.mode, xp_stat.flushes, xp_stat.launched,
            xp_stat.declined);
}

// a job's scratch and the probe's settings
const XpScratch *xp_setup(XpJob &j, const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int pre, cudaStream_t st) {
    const XpScratch *s = nullptr;
    if (xpipe_hw() != 1 || !xp_job(j, fc1, n1, fc2, n2) || !(s = xp_scratch(st))) return (void)cudaGetLastError(), nullptr;
    j.ctr = s->ctr, j.q1 = s->q1, j.q2 = s->q2, j.gp = s->gp, j.pre = pre < 0 ? kXpPre : pre, j.rf = kXpDefRf, j.stat = nullptr;
    j.ph = 0, j.mid = 0, j.rules = 0, j.tab = xp_tab_pack(xp_tab_cfg(xp_tab_sel));
#ifdef XP_ABLATE
    j.abl = 0;
#endif
    return s;
}

// stbl_qw_xpipe_mats: matrix i's slot, or null (another layout: nc outside 1 .. 8, a null row, an unaligned slot or row)
const uint8_t *xp_mat_slot(const void *w, int nc, const float *const *x, float *const *y, bool fc2) {
    const uint8_t *s = (const uint8_t *)w - (fc2 ? kQwSlotFc2 : kQwSlotGate);
    if (!w || nc < 1 || nc > 8 || ((uintptr_t)s & 15)) return nullptr;
    for (int c = 0; c < nc; c++)
        if (!x[c] || !y[c] || ((uintptr_t)x[c] & 15)) return nullptr;
    return s;
}

__global__ void kq_xpipe_act2(float *mid, const float *gu, int cnt, int inter) {
    pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= cnt * inter) return;
    const int c = i / inter, k = i % inter;
    mid[i] = xp_act(gu[(size_t)c * 2 * inter + k], gu[(size_t)c * 2 * inter + inter + k], false);
}

struct XpMatStat {
    long calls[2] = {0, 0}, launches = 0;
    int mode = 0, rules = -1;
} xp_mstat;
void xp_mexit() {
    std::lock_guard<std::mutex> g(xp_mu);
    fprintf(stderr, "stbl: qwen experts (official kernels): FC1 calls %ld, FC2 calls %ld, launches %ld\n", xp_mstat.calls[0], xp_mstat.calls[1],
            xp_mstat.launches);
}

}  // namespace

extern "C" {

int stbl_qw_xpipe_flush(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int mode, int flags, int rules, cudaStream_t st) {
    (void)flags;
    std::lock_guard<std::mutex> lk(xp_mu);
    const int v = xp_mode_var(mode);
    const XpCfg c = xp_cfg(v, 0);
    if (!xp_stat.mode) {
        xp_stat.mode = mode;
        fprintf(stderr, "stbl: STBL_QW_X_PIPE: on, %d (variant %d: %d rows a unit, weights on %s, FC1 in %d K parts; %d stages a warp, %d CTAs of %d warps a SM x %d SMs)\n",
                mode, v, v >= 0 && v < kXpNVar ? 8 * xp_var(v).rt : 0, v >= 0 && v < kXpNVar && xp_var(v).sw ? "M" : "N",
                v >= 0 && v < kXpNVar ? xp_var(v).sp : 0, c.ns, c.ctas, kXpWarps, c.sms);
        atexit(xp_exit);
    }
    xp_stat.flushes++;
    XpJob j;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (!c.ns || cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone || !xp_setup(j, fc1, n1, fc2, n2, -1, st)) {
        (void)cudaGetLastError();
        xp_stat.declined++;
        return 0;
    }
    j.rules = rules;
    xp_launch(v, j, c, st);
    xp_stat.launched++;
    return 1;
}

int stbl_qw_xpipe_mats(const void *const *w, const int *nc, const float *const *x, float *const *y, int nm, int rows, int k, int flags,
                       int mode, int rules, cudaStream_t st) {
    const bool fc2 = rows == 2560 && k == 640;
    if ((!fc2 && !(rows == 1280 && k == 2560)) || nm < 0 || (flags & ~(kQwXPre | (fc2 ? kQwXSwiglu : 0))) || (rules & ~7)) return 0;
    std::lock_guard<std::mutex> lk(xp_mu);
    const int v = xp_mode_var(mode);
    const XpCfg c = xp_cfg(v, 0);
    if (!c.ns || xpipe_hw() != 1) return (void)cudaGetLastError(), 0;
    std::vector<const uint8_t *> sl(nm);
    for (int i = 0; i < nm; i++)
        if (!(sl[i] = xp_mat_slot(w[i], nc[i], x + i * 8, y + i * 8, fc2))) return 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess) return (void)cudaGetLastError(), 0;
    const XpScratch *s = nullptr;
    for (const XpScratch &e : xp_scr)
        if (e.st == st) s = &e;
    if (!s && (cs != cudaStreamCaptureStatusNone || !(s = xp_scratch(st)))) return (void)cudaGetLastError(), 0;  // no allocation while captured
    if (!xp_mstat.mode) {
        xp_mstat.mode = mode, xp_mstat.rules = rules;
        fprintf(stderr, "stbl: qwen experts (official kernels): variant %d (%d rows a unit, weights on %s, FC1 in %d K parts), rules back to b12x's: %d\n",
                v, 8 * xp_var(v).rt, xp_var(v).sw ? "M" : "N", xp_var(v).sp, rules);
        atexit(xp_mexit);
    }
    xp_mstat.calls[fc2]++;
    XpJob j;
    auto start = [&] {
        j.ctr = s->ctr, j.q1 = s->q1, j.q2 = s->q2, j.gp = s->gp, j.pre = kXpPre, j.rf = kXpDefRf, j.stat = nullptr;
        j.ph = fc2 ? 2 : 1, j.mid = fc2 && !(flags & kQwXSwiglu), j.rules = rules, j.ne = 0, j.np = 0, j.tab = xp_tab_pack(xp_tab_cfg(xp_tab_sel));
#ifdef XP_ABLATE
        j.abl = 0;
#endif
    };
    start();
    for (int i = 0; i <= nm; i++) {  // the matrices in order, as many a launch as the job holds
        if (j.ne && (i == nm || j.ne == kXpMaxE || j.np + nc[i] > kXpMaxP)) {
            xp_launch(v, j, c, st);
            xp_mstat.launches++;
            start();
        }
        if (i == nm) break;
        j.slot[j.ne] = sl[i], j.nc[j.ne] = (int16_t)nc[i], j.pb[j.ne] = (int16_t)j.np;
        for (int q = 0; q < nc[i]; q++, j.np++) {
            j.pe[j.np] = (uint8_t)j.ne;
            j.x[j.np] = fc2 ? nullptr : x[i * 8 + q];
            j.g[j.np] = fc2 ? (float *)x[i * 8 + q] : y[i * 8 + q];
            j.y[j.np] = fc2 ? y[i * 8 + q] : nullptr;
        }
        j.ne++;
    }
    return 1;
}

void stbl_qw_xpipe_act2(float *mid, const float *gu, int cnt, int inter, cudaStream_t st) {
    if (cnt > 0) launch(kq_xpipe_act2, dim3(GRID(cnt * inter, 256)), 256, 0, st, mid, gu, cnt, inter);
}

int stbl_qw_xpipe_test2(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf,
                        unsigned long long *stat, cudaStream_t st) {
    std::lock_guard<std::mutex> lk(xp_mu);
    XpJob j;
    XpCfg c = xp_cfg(var, ns);
    if (!c.ns || !xp_setup(j, fc1, n1, fc2, n2, pre, st)) return 0;
    if (rf >= 0) j.rf = rf != 0;
    j.stat = stat;
    if (ctas > 0) c.sms = 1, c.ctas = ctas;
    xp_launch(var, j, c, st);
    return c.ns * 1000 + c.sms * c.ctas;
}

#ifdef XP_ABLATE
// The kernel probe's attribution arms: stbl_qw_xpipe_test2 with XpJob::abl (kXpAbl* bits); ns up to 6 for variant 0.
int stbl_qw_xpipe_test3(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, int rf, int abl,
                        unsigned long long *stat, cudaStream_t st) {
    std::lock_guard<std::mutex> lk(xp_mu);
    XpJob j;
    XpCfg c = xp_cfg(var, ns);
    if (!c.ns || !xp_setup(j, fc1, n1, fc2, n2, pre, st)) return 0;
    if (rf >= 0) j.rf = rf != 0;
    j.stat = stat, j.abl = abl;
    if (ctas > 0) c.sms = 1, c.ctas = ctas;
    xp_launch(var, j, c, st);
    return c.ns * 1000 + c.sms * c.ctas;
}
// resident CTAs a SM for variant var with ns stages (0: does not fit)
int stbl_qw_xpipe_occ(int var, int ns) { return xp_cfg(var, ns).ctas; }

int stbl_qw_xpipe_pftest(const void *slot, const float *const *x, float *const *g, float *const *y, int np, int fc2, int mode, int ns,
                         cudaStream_t st) {
    if (np < 1 || np > kXpMaxP || !slot || ((uintptr_t)slot & 15) || (fc2 && !y)) return 0;
    if (mode == 0) {  // the decode path's units: matrices of 8 columns
        const int nm = (np + 7) / 8;
        std::vector<const void *> w1(nm), w2(nm);
        std::vector<int> nc(nm);
        std::vector<const float *> xs((size_t)nm * 8), gx((size_t)nm * 8);
        std::vector<float *> gs((size_t)nm * 8), ys((size_t)nm * 8);
        for (int i = 0; i < nm; i++) {
            nc[i] = np - 8 * i < 8 ? np - 8 * i : 8;
            w1[i] = (const uint8_t *)slot + kQwSlotGate, w2[i] = (const uint8_t *)slot + kQwSlotFc2;
            for (int c = 0; c < 8; c++) {
                const int p = 8 * i + (c < nc[i] ? c : nc[i] - 1);
                xs[i * 8 + c] = x[p], gs[i * 8 + c] = g[p], gx[i * 8 + c] = g[p], ys[i * 8 + c] = fc2 ? y[p] : nullptr;
            }
        }
        // variant 0's units (mode 10): xp_unit_pf is variant 0's organization (one FC1 chain); with the engine's variant 7 it would
        // take FC1's 4 K parts first
        if (!stbl_qw_xpipe_mats(w1.data(), nc.data(), xs.data(), gs.data(), nm, 1280, 2560, 0, 10, 0, st)) return 0;
        if (fc2 && !stbl_qw_xpipe_mats(w2.data(), nc.data(), gx.data(), ys.data(), nm, 2560, 640, kQwXSwiglu, 10, 0, st)) return 0;
        return 1;
    }
    std::lock_guard<std::mutex> lk(xp_mu);
    const XpScratch *s = xp_scratch(st);
    if (!s || xpipe_hw() != 1) return (void)cudaGetLastError(), 0;
    XpJob j{};
    j.slot[0] = (const uint8_t *)slot, j.ne = 1, j.np = np, j.nc[0] = (int16_t)np, j.pb[0] = 0;
    for (int p = 0; p < np; p++) j.x[p] = x[p], j.g[p] = g[p], j.y[p] = fc2 ? y[p] : nullptr, j.pe[p] = 0;
    j.ctr = s->ctr, j.q1 = s->q1, j.q2 = s->q2, j.gp = s->gp, j.pre = 0, j.rf = 0, j.stat = nullptr, j.ph = 0, j.mid = 0, j.rules = 0, j.abl = 0;
    j.tab = 0;
    ns = ns >= 2 && ns <= 4 ? ns : 4;
    const int ch = (np + 16 * kXpPfG - 1) / (16 * kXpPfG), smem = kXpWarps * ns * 32 * (kXpRow + 8);
    launch(kq_xpipe_pfq, dim3(GRID(np, kXpWarps)), kXpWarps * 32, 0, st, j, 0);
    for (int h = 0; h <= fc2; h++) {
        if (h) launch(kq_xpipe_pfq, dim3(GRID(np, kXpWarps)), kXpWarps * 32, 0, st, j, 1);
        const dim3 grid(GRID((h ? 80 : 40) * ch, kXpWarps));
        if (h) ns == 2 ? launch(kq_xpipe_pf<true, 2>, grid, kXpWarps * 32, smem, st, j) : ns == 3 ? launch(kq_xpipe_pf<true, 3>, grid, kXpWarps * 32, smem, st, j)
                                                                                                    : launch(kq_xpipe_pf<true, 4>, grid, kXpWarps * 32, smem, st, j);
        else ns == 2 ? launch(kq_xpipe_pf<false, 2>, grid, kXpWarps * 32, smem, st, j) : ns == 3 ? launch(kq_xpipe_pf<false, 3>, grid, kXpWarps * 32, smem, st, j)
                                                                                                   : launch(kq_xpipe_pf<false, 4>, grid, kXpWarps * 32, smem, st, j);
    }
    return 1;
}
#endif

int stbl_qw_xpipe_test(const QwXMat *fc1, int n1, const QwXMat *fc2, int n2, int var, int ns, int pre, int ctas, cudaStream_t st) {
    return stbl_qw_xpipe_test2(fc1, n1, fc2, n2, var, ns, pre, ctas, -1, nullptr, st);
}

int stbl_qw_xpipe_set_tab(int tab) {
    if (tab < 0 || tab >= kXpNTab) return 0;
    std::lock_guard<std::mutex> lk(xp_mu);
    if (tab != xp_tab_sel || !xp_tab_said) {
        xp_tab_said = true;
        const XpTabCfg c = xp_tab_cfg(tab);
        fprintf(stderr, "stbl: STBL_QW_X_TAB=%d (FC1's K parts finished in B %d, C units a pair %d, C %d / D %d segments after B%s, A units %d segments ahead, 15: at the head)\n",
                tab, c.fin, c.cs, c.lc, c.ld, c.flat ? " (flat: every B, every C, every D)" : "", c.la);
    }
    xp_tab_sel = tab;
    return 1;
}

int stbl_qw_xpipe_vars(int *rt, int *sw, int *sp, int max) {
    for (int v = 0; v < kXpNVar && v < max; v++) rt[v] = xp_var(v).rt, sw[v] = xp_var(v).sw, sp[v] = xp_var(v).sp;
    return kXpNVar;
}

// stbl_close, no model open (core/close_ledger.h stbl_ledger_on_idle): the per-stream scratch freed (each load makes new streams).
// Returns the streams' sets freed.
__attribute__((visibility("hidden"))) int stbl_qw_xpipe_forget() {
    std::lock_guard<std::mutex> lk(xp_mu);
    const int n = (int)xp_scr.size();
    for (const XpScratch &s : xp_scr)
        for (void *p : {(void *)s.ctr, (void *)s.q1, (void *)s.q2, (void *)s.gp})
            if (p) cudaFree(p);
    xp_scr.clear();
    return n;
}

}  // extern "C"
