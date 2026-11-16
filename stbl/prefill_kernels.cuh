// ---- layer-wise prefill: many positions per launch, each output bit for bit the decode kernels' ----------------------
// The matrix products below are GEMMs on the CUDA cores whose every output repeats the additions of the GEMV that decode
// uses for it (tensor-core MMAs add in an order the hardware fixes, which no GEMV here reproduces).

// One matrix of a tree GEMM: column c reads x + (xi ? xi[c] : c) * ldx and writes y + (yi ? yi[c] : c) * ldy.
struct PfMat {
    const uint8_t *w, *s;  // FP8: e4m3 [rows][k] and e8m0 [rows / 32][k / 32]; MXFP4: 17-byte blocks [rows][k / 32];
                           // MXFP4 as in the checkpoint: codes [rows][k / 2], e8m0 [rows][k / 32]
    const float *x;
    const int *xi;
    void *y;
    const int *yi;
    int n;
};

constexpr int kPfBC = 64;  // columns per block of the tree GEMM

// Block-tree GEMM, the arithmetic of k_gemv_fp8 / k_gemv_mxfp4 per column: per 32-value block the 32 products (exact)
// added by the xor-butterfly tree, times the block's power-of-two scale, the block sums added in block order. The first
// tree level is an FMA of one product onto the other (exact products, so the same rounding as their sum). Thread: TR
// consecutive rows, 16 columns; warps 2 along rows x 4 along columns; the columns' inputs pass through shared memory four
// blocks at a time and are read by every lane at once (broadcast). FMT 0: FP8 rows, 1: MXFP4 17-byte blocks, 2: MXFP4 in
// the checkpoint's layout (byte i of a block's 16 code bytes holds value 2i in its low nibble, 2i + 1 in its high one;
// the scales apart; w 16-byte and s 4-byte aligned): the same decoded values, so the same arithmetic.
// out_bf16: y is __nv_bfloat16 (values rounded to bf16 anyway). Needs k % 128 == 0, ldx % 4 == 0, 16-byte aligned x.
// KU: the four blocks of a stage unrolled (MXFP4 weights loaded as whole words); else one block per iteration (smaller code,
// MXFP4 weights byte by byte).
template <int FMT, int TR, bool KU, int MB = 1>  // MB: blocks per SM the registers are limited for
__global__ void __launch_bounds__(256, MB) k_pf_tree(const PfMat *mats, int rows, int k, int ldx, int ldy, int round_out,
                                                 int out_bf16) {
    constexpr int KB = 4, XP = KB * 32 + 4;  // blocks per stage, padded row of the staged inputs
    __shared__ __align__(16) float xs[kPfBC][XP];
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const PfMat &M = mats[blockIdx.z];
    const int c0 = blockIdx.x * kPfBC;
    if (c0 >= M.n) return;
    const int nc = min(kPfBC, M.n - c0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wr = warp & 1, wc = warp >> 1;
    const int rb = blockIdx.y * (64 * TR) + (wr * 32 + lane) * TR;  // the thread's first row
    const int nblk = k / 32;
    const bool live = rb < rows;
    const int rr = min(rb, rows - TR);
    float acc[TR][16];
#pragma unroll
    for (int r = 0; r < TR; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) acc[r][c] = 0.f;
    float4 xn[8];  // this thread's share of the next stage: float4 i = threadIdx.x + 256 u, column i / 32, part i % 32
    auto xload = [&](int kb0) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u, c = i / 32, q = i % 32;
            if (c < nc) {
                const int cg = c0 + c;
                xn[u] = *(const float4 *)(M.x + (size_t)(M.xi ? M.xi[cg] : cg) * ldx + (size_t)kb0 * 32 + q * 4);
            } else {
                xn[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    xload(0);
    for (int kb0 = 0; kb0 < nblk; kb0 += KB) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u;
            *(float4 *)&xs[i / 32][(i % 32) * 4] = xn[u];
        }
        __syncthreads();
        if (kb0 + KB < nblk) xload(kb0 + KB);
        uint32_t mw[TR][17];  // MXFP4: the 4 blocks of each row (68 bytes; FMT 2: their codes, then their 4 scales)
        if constexpr (FMT == 1 && KU) {
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const uint32_t *src = (const uint32_t *)(M.w + ((size_t)(rr + r) * nblk + kb0) * 17);
#pragma unroll
                for (int t = 0; t < 17; t++) mw[r][t] = __ldg(src + t);
            }
        }
        if constexpr (FMT == 2 && KU) {
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const uint4 *src = (const uint4 *)(M.w + ((size_t)(rr + r) * nblk + kb0) * 16);
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    const uint4 v = __ldg(src + t);
                    mw[r][4 * t] = v.x, mw[r][4 * t + 1] = v.y, mw[r][4 * t + 2] = v.z, mw[r][4 * t + 3] = v.w;
                }
                mw[r][16] = __ldg((const uint32_t *)(M.s + (size_t)(rr + r) * nblk + kb0));
            }
        }
#pragma unroll(KU ? KB : 1)
        for (int kbl = 0; kbl < KB; kbl++) {
            const int kb = kb0 + kbl;
            float wf[TR][32], sc[TR];
#pragma unroll
            for (int r = 0; r < TR; r++) {
                if constexpr (FMT == 0) {
                    const uint4 *wp = (const uint4 *)(M.w + (size_t)(rr + r) * k + (size_t)kb * 32);
                    const uint4 w0 = __ldg(wp), w1 = __ldg(wp + 1);
                    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] & 0xffffu), __NV_E4M3)));
                        const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] >> 16), __NV_E4M3)));
                        wf[r][q * 4] = lo.x, wf[r][q * 4 + 1] = lo.y, wf[r][q * 4 + 2] = hi.x, wf[r][q * 4 + 3] = hi.y;
                    }
                    sc[r] = e8m0(M.s[(size_t)((rr + r) / 32) * nblk + kb]);
                } else if constexpr (FMT == 2 && KU) {
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t b = (mw[r][kbl * 4 + (q >> 2)] >> ((q & 3) * 8)) & 0xffu;
                        wf[r][2 * q] = fp4[b & 15], wf[r][2 * q + 1] = fp4[b >> 4];
                    }
                    sc[r] = e8m0((uint8_t)(mw[r][16] >> (kbl * 8)));
                } else if constexpr (FMT == 2) {
                    const uint8_t *blk = M.w + ((size_t)(rr + r) * nblk + kb) * 16;
                    sc[r] = e8m0(__ldg(M.s + (size_t)(rr + r) * nblk + kb));
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t b = __ldg(blk + q);
                        wf[r][2 * q] = fp4[b & 15], wf[r][2 * q + 1] = fp4[b >> 4];
                    }
                } else if constexpr (KU) {
#pragma unroll
                    for (int j = 0; j < 17; j++) {
                        const int o = kbl * 17 + j;
                        const uint32_t b = (mw[r][o >> 2] >> ((o & 3) * 8)) & 0xffu;
                        if (j == 0) sc[r] = e8m0((uint8_t)b);
                        else wf[r][j - 1] = fp4[b & 15], wf[r][15 + j] = fp4[b >> 4];
                    }
                } else {
                    const uint8_t *blk = M.w + ((size_t)(rr + r) * nblk + kb) * 17;
                    sc[r] = e8m0(__ldg(blk));
#pragma unroll
                    for (int j = 1; j < 17; j++) {
                        const uint32_t b = __ldg(blk + j);
                        wf[r][j - 1] = fp4[b & 15], wf[r][15 + j] = fp4[b >> 4];
                    }
                }
            }
#pragma unroll
            for (int cc = 0; cc < 16; cc++) {
                const int c = wc * 16 + cc;
                if (c >= nc) continue;
                float xv[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 v = *(const float4 *)&xs[c][kbl * 32 + q * 4];
                    xv[q * 4] = v.x, xv[q * 4 + 1] = v.y, xv[q * 4 + 2] = v.z, xv[q * 4 + 3] = v.w;
                }
#pragma unroll
                for (int r = 0; r < TR; r++) {
                    float p[16];
#pragma unroll
                    for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i], wf[r][i], __fmul_rn(xv[i + 16], wf[r][i + 16]));
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1)
#pragma unroll
                        for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                    acc[r][cc] = __fadd_rn(acc[r][cc], __fmul_rn(p[0], sc[r]));
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
        const int c = wc * 16 + cc;
        if (c >= nc) continue;
        const int cg = c0 + c;
        const size_t at = (size_t)(M.yi ? M.yi[cg] : cg) * ldy;
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float v = round_out ? bf16r(acc[r][cc]) : acc[r][cc];
            if (out_bf16) ((__nv_bfloat16 *)M.y)[at + rb + r] = __float2bfloat16_rn(v);
            else ((float *)M.y)[at + rb + r] = v;
        }
    }
}

__device__ __forceinline__ void pf_cp16(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void pf_cp4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t)__cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void pf_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void pf_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// k_pf_tree (FMT 0 and 2, KU) with the weights of the next stage copied into shared memory (cp.async, two buffers) while
// the current stage computes, and the column checks per four columns: the same products, tree and block order, so the
// same values. Shared row s of a stage holds tile row (s % 64) * TR + s / 64 (a warp's lanes read consecutive rows; the
// row pitch WB + 16 bytes keeps their 16-byte reads apart). Dynamic shared memory: pf_tree2_smem(FMT, TR).
constexpr int pf_tree2_smem(int fmt, int tr, int ns = 2) {
    return kPfBC * (4 * 32 + 4) * 4 + ns * 64 * tr * ((fmt == 0 ? 128 : 64) + 16) + (fmt == 0 ? 0 : ns * 64 * tr * 4);
}
template <int FMT, int TR, int NS = 2>  // NS: weight stages in flight
__global__ void __launch_bounds__(256, 1) k_pf_tree2(const PfMat *mats, int rows, int k, int ldx, int ldy, int round_out,
                                                     int out_bf16) {
    constexpr int KB = 4, XP = KB * 32 + 4, RT = 64 * TR, WB = FMT == 0 ? 128 : 64, WP = WB + 16, CH = WB / 16;
    extern __shared__ __align__(16) uint8_t pf_sm[];
    float(*xs)[XP] = (float(*)[XP])pf_sm;
    uint8_t *ws = pf_sm + kPfBC * XP * 4;   // [NS][RT][WP]
    uint32_t *ss = (uint32_t *)(ws + NS * RT * WP);  // FMT 2: [NS][RT], the 4 blocks' scales of each row
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    const PfMat &M = mats[blockIdx.z];
    const int c0 = blockIdx.x * kPfBC;
    if (c0 >= M.n) return;
    const int nc = min(kPfBC, M.n - c0);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, wr = warp & 1, wc = warp >> 1;
    const int row0 = blockIdx.y * RT, rb = row0 + (wr * 32 + lane) * TR;  // the thread's first row
    const int nblk = k / 32;
    const bool live = rb < rows;
    const int rr = min(rb, rows - TR);
    const int ncw = nc - wc * 16;  // this warp's columns (16 at most; <= 0: none)
    float acc[TR][16];
#pragma unroll
    for (int r = 0; r < TR; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) acc[r][c] = 0.f;
    float4 xn[8];
    auto xload = [&](int kb0) {
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u, c = i / 32, q = i % 32;
            if (c < nc) {
                const int cg = c0 + c;
                xn[u] = *(const float4 *)(M.x + (size_t)(M.xi ? M.xi[cg] : cg) * ldx + (size_t)kb0 * 32 + q * 4);
            } else {
                xn[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto wload = [&](int kb0, int b) {
#pragma unroll
        for (int i = threadIdx.x; i < RT * CH; i += 256) {
            const int s = i / CH, q = i % CH, g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
            const uint8_t *src = FMT == 0 ? M.w + (size_t)g * k + (size_t)kb0 * 32 + q * 16 : M.w + ((size_t)g * nblk + kb0) * 16 + q * 16;
            pf_cp16(ws + ((size_t)b * RT + s) * WP + q * 16, src);
        }
        if constexpr (FMT == 2) {
            for (int s = threadIdx.x; s < RT; s += 256) {
                const int g = min(row0 + (s % 64) * TR + s / 64, rows - 1);
                pf_cp4(ss + b * RT + s, M.s + (size_t)g * nblk + kb0);
            }
        }
        pf_commit();
    };
    xload(0);
#pragma unroll
    for (int st = 0; st < NS - 1; st++) {
        if (st * KB < nblk) wload(st * KB, st);
        else pf_commit();
    }
    for (int kb0 = 0, b = 0; kb0 < nblk; kb0 += KB, b = b + 1 == NS ? 0 : b + 1) {
        __syncthreads();  // the previous stage's xs and buffer (b + NS - 1) % NS are read
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int i = threadIdx.x + 256 * u;
            *(float4 *)&xs[i / 32][(i % 32) * 4] = xn[u];
        }
        const int nx = kb0 + (NS - 1) * KB;  // the stage read now
        if (nx < nblk) wload(nx, b == 0 ? NS - 1 : b - 1);
        else pf_commit();
        if (kb0 + KB < nblk) xload(kb0 + KB);
        pf_wait<NS - 1>();
        __syncthreads();
        if (ncw <= 0) continue;
#pragma unroll
        for (int kbl = 0; kbl < KB; kbl++) {
            const int kb = kb0 + kbl;
            float wf[TR][32], sc[TR];
#pragma unroll
            for (int r = 0; r < TR; r++) {
                const int s = r * 64 + wr * 32 + lane;
                const uint8_t *src = ws + ((size_t)b * RT + s) * WP + kbl * (WB / KB);
                if constexpr (FMT == 0) {
                    const uint4 w0 = *(const uint4 *)src, w1 = *(const uint4 *)(src + 16);
                    const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] & 0xffffu), __NV_E4M3)));
                        const float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[q] >> 16), __NV_E4M3)));
                        wf[r][q * 4] = lo.x, wf[r][q * 4 + 1] = lo.y, wf[r][q * 4 + 2] = hi.x, wf[r][q * 4 + 3] = hi.y;
                    }
                    sc[r] = e8m0(M.s[(size_t)((rr + r) / 32) * nblk + kb]);
                } else {
                    const uint4 v = *(const uint4 *)src;
                    const uint32_t mv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int q = 0; q < 16; q++) {
                        const uint32_t bt = (mv[q >> 2] >> ((q & 3) * 8)) & 0xffu;
                        wf[r][2 * q] = fp4[bt & 15], wf[r][2 * q + 1] = fp4[bt >> 4];
                    }
                    sc[r] = e8m0((uint8_t)(ss[b * RT + s] >> (kbl * 8)));
                }
            }
#pragma unroll
            for (int c4 = 0; c4 < 16; c4 += 4) {
                if (c4 >= ncw) break;
#pragma unroll
                for (int cc = c4; cc < c4 + 4; cc++) {
                    const int c = wc * 16 + cc;
                    float xv[32];
#pragma unroll
                    for (int q = 0; q < 8; q++) {
                        const float4 v = *(const float4 *)&xs[c][kbl * 32 + q * 4];
                        xv[q * 4] = v.x, xv[q * 4 + 1] = v.y, xv[q * 4 + 2] = v.z, xv[q * 4 + 3] = v.w;
                    }
#pragma unroll
                    for (int r = 0; r < TR; r++) {
                        float p[16];
#pragma unroll
                        for (int i = 0; i < 16; i++) p[i] = __fmaf_rn(xv[i], wf[r][i], __fmul_rn(xv[i + 16], wf[r][i + 16]));
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1)
#pragma unroll
                            for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                        acc[r][cc] = __fadd_rn(acc[r][cc], __fmul_rn(p[0], sc[r]));
                    }
                }
            }
        }
    }
    if (!live) return;
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
        const int c = wc * 16 + cc;
        if (c >= nc) continue;
        const int cg = c0 + c;
        const size_t at = (size_t)(M.yi ? M.yi[cg] : cg) * ldy;
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float v = round_out ? bf16r(acc[r][cc]) : acc[r][cc];
            if (out_bf16) ((__nv_bfloat16 *)M.y)[at + rb + r] = __float2bfloat16_rn(v);
            else ((float *)M.y)[at + rb + r] = v;
        }
    }
}

// Lane-strided GEMM, the arithmetic of k_gemv_bf16 / k_gemv_f32 / k_gemv_wide_n / k_gemv_fp8w_n / k_hc_dot per column:
// lane l's FMA chain over the values l, l + 32, ... in order, then the warp's xor-butterfly. A warp computes 8 rows x 8
// columns, its lanes the 32 chains of each; the block's 8 warps take 8 row groups of the same 8 columns. Weights: W =
// float, __nv_bfloat16, or uint8_t (e4m3 with an e8m0 scale per 32 x 32 tile, value e4m3 * 2^s, the BF16 copy's value).
// Column c reads x + c * ldx (+ (r / group_rows) * k for row r when group_rows > 0) and writes y + c * ldy + r.
template <typename W, int NC>  // NC columns per warp
__global__ void __launch_bounds__(256) k_pf_strided(float *y, const W *w, const uint8_t *scale, const float *x, int ldx,
                                                    int ldy, int rows, int k, int n, int round_out, int group_rows) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.y * 8 + warp) * 8, c0 = blockIdx.x * NC;
    if (r0 >= rows) return;
    float acc[8][NC] = {};
    const float *xc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) xc[c] = x + (size_t)min(c0 + c, n - 1) * ldx + (group_rows > 0 ? (size_t)(r0 / group_rows) * k : 0);
    const W *wr[8];
#pragma unroll
    for (int r = 0; r < 8; r++) wr[r] = w + (size_t)min(r0 + r, rows - 1) * k;
    // FP8: the 8 rows share one 32 x 32 scale tile (rows % 8 == 0 within a tile), one scale per 32 values
    const uint8_t *sr = sizeof(W) == 1 ? scale + (size_t)(min(r0, rows - 1) / 32) * (k / 32) : nullptr;
    for (int i = lane; i < k; i += 32) {
        float wv[8], xv[NC];
        float s = 1.f;
        if constexpr (sizeof(W) == 1) s = e8m0(sr[i / 32]);
#pragma unroll
        for (int r = 0; r < 8; r++) {
            if constexpr (sizeof(W) == 1) wv[r] = e4m3_value(wr[r][i]) * s;
            else wv[r] = to_f32(wr[r][i]);
        }
#pragma unroll
        for (int c = 0; c < NC; c++) xv[c] = xc[c][i];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = fmaf(xv[c], wv[r], acc[r][c]);
    }
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float a = warp_sum(acc[r][c]);
            if (lane == (r * NC + c) % 32 && r0 + r < rows && c0 + c < n) y[(size_t)(c0 + c) * ldy + r0 + r] = round_out ? bf16r(a) : a;
        }
}

// k_hc_dot_pos's sum of squares of position blockIdx.x (x [n_pos][n]) into part[p * 65 + mix].
__global__ void __launch_bounds__(256) k_pf_hc_sq(float *part, const float *x, int n, int mix) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float ws[8];
    x += (size_t)blockIdx.x * n;
    float s = 0.f;
#pragma unroll 40
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
    s = warp_sum(s);
    if (lane == 0) ws[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)blockDim.x / 32; w++) t += ws[w];
        part[(size_t)blockIdx.x * 65 + mix] = t;
    }
}

// k_hc_mixes with the dot products in part [position][65] instead of g_hc_part (same code).
__global__ void k_pf_hc_mixes(float *pre, float *post, float *comb, const float *part, const float *scale, const float *base,
                              int hc, int dim, int iters, float norm_eps, float hc_eps) {
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int n = hc * dim, mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x <= mix) mixes[threadIdx.x] = part[(size_t)blockIdx.x * 65 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x, j = lane / hc, k = lane % hc;
    const float sq = rsqrtf(mixes[mix] / n + norm_eps);
    if (lane < hc) {
        pre[lane] = 1.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane] * sq, scale[0]), base[lane]))) + hc_eps;
        post[lane] = 2.f / (1.f + expf(-__fadd_rn(__fmul_rn(mixes[lane + hc] * sq, scale[1]), base[lane + hc])));
    }
    const bool on = lane < hc * hc;
    float c = on ? __fadd_rn(__fmul_rn(mixes[2 * hc + lane] * sq, scale[2]), base[2 * hc + lane]) : 0.f;
    float mx = -INFINITY;
    for (int q = 0; q < hc; q++) mx = fmaxf(mx, __shfl_sync(0xffffffffu, c, j * hc + q));
    c = expf(c - mx);
    float sum = 0.f;
    for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
    c = c / sum + hc_eps;
    for (int it = 0; it < iters; it++) {
        if (it > 0) {
            sum = 0.f;
            for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, j * hc + q);
            c /= sum + hc_eps;
        }
        sum = 0.f;
        for (int q = 0; q < hc; q++) sum += __shfl_sync(0xffffffffu, c, q * hc + k);
        c /= sum + hc_eps;
    }
    if (on) comb[lane] = c;
}

// k_swiglu with one weight per n-long row (row blockIdx.y).
__global__ void k_pf_swiglu(float *out, const float *g, const float *u, const float *weights, float limit, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float weight = weights[blockIdx.y];
    const size_t at = (size_t)blockIdx.y * n;
    out += at, g += at, u += at;
    float gv = g[i], uv = u[i];
    if (limit > 0) { uv = fminf(fmaxf(uv, -limit), limit); gv = fminf(gv, limit); }
    out[i] = bf16r(gv / (1.f + expf(-gv)) * uv * weight);
}

// k_moe_sum with the expert outputs kept in bf16 (they are bf16 values).
__global__ void k_pf_moe_sum(float *out, const __nv_bfloat16 *eo, const float *shared, int n, int K, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * dim) return;
    const int j = i / dim, d = i % dim;
    float v = 0.f;
    for (int r = 0; r < K; r++) v += __bfloat162float(eo[((size_t)j * K + r) * dim + d]);
    out[i] = bf16r(v + shared[i]);
}

// k_compress_pool for group blockIdx.y: rows y * ratio .. of kv / score ([.][width]), out + y * width.
__global__ void k_pf_compress_pool(float *out, const float *kv, const float *score, int ratio, int width) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    out += (size_t)blockIdx.y * width, kv += (size_t)blockIdx.y * ratio * width, score += (size_t)blockIdx.y * ratio * width;
    float mx = -INFINITY;
    for (int r = 0; r < ratio; r++) mx = fmaxf(mx, score[(size_t)r * width + c]);
    float sum = 0.f, acc = 0.f;
    for (int r = 0; r < ratio; r++) sum += expf(score[(size_t)r * width + c] - mx);
    for (int r = 0; r < ratio; r++) acc += kv[(size_t)r * width + c] * (expf(score[(size_t)r * width + c] - mx) / sum);
    out[c] = bf16r(acc);
}

// k_engram_gate for position blockIdx.y (h + y * hc * dim, kv + y * (hc + 1) * dim).
__global__ void k_pf_engram_gate(float *h, const float *kv, const float *qw, const float *kw, int dim, int hc, float eps,
                                 float inv_sqrt_dim) {
    const int j = blockIdx.x;
    h += (size_t)blockIdx.y * hc * dim, kv += (size_t)blockIdx.y * (hc + 1) * dim;
    float *hj = h + (size_t)j * dim;
    const float *key = kv + (size_t)j * dim, *value = kv + (size_t)hc * dim;
    __shared__ float part[3][8];
    float hh = 0.f, kk = 0.f, dot = 0.f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float w = qw[(size_t)j * dim + i] * kw[(size_t)j * dim + i];
        hh += hj[i] * hj[i];
        kk += key[i] * key[i];
        dot += hj[i] * w * key[i];
    }
    hh = warp_sum(hh); kk = warp_sum(kk); dot = warp_sum(dot);
    if ((threadIdx.x & 31) == 0) { part[0][threadIdx.x / 32] = hh; part[1][threadIdx.x / 32] = kk; part[2][threadIdx.x / 32] = dot; }
    __syncthreads();
    __shared__ float gate;
    if (threadIdx.x == 0) {
        float a = 0, b = 0, c = 0;
        for (int w = 0; w < (int)blockDim.x / 32; w++) { a += part[0][w]; b += part[1][w]; c += part[2][w]; }
        const float rstd = rsqrtf(a / dim + eps) * rsqrtf(b / dim + eps);
        const float d = c * rstd * inv_sqrt_dim;
        gate = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) hj[i] = bf16r(hj[i] + gate * value[i]);
}

// k_index_score for query blockIdx.y (q + y * heads * d, w + y * heads; its n[y] keys, scores at score + y * lds), one
// thread per key: the 32 lane chains of the warp version (FMA over i = l, l + 32, ...) and its butterfly, in registers.
// Needs d == 128.
__global__ void __launch_bounds__(256) k_pf_index_score(float *score, size_t lds, const float *q, const float *k,
                                                        const float *w, const int *n, int heads) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d]
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x, nk = n[y];
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
    __syncthreads();
    if (t >= nk) return;
    float kr[d];
#pragma unroll
    for (int i = 0; i < d; i += 4) {
        const float4 v = *(const float4 *)(k + (size_t)t * d + i);
        kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
    }
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        const float *qh = qs + h * d;
        float a[32];
#pragma unroll
        for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
        for (int u = 1; u < 4; u++)
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
        const float s = bf16r(a[0]);
        acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
    }
    score[(size_t)y * lds + t] = bf16r(acc);
}

// k_pf_index_score for the nq queries of a decode forward in one launch: each thread reads its key once and scores it for every
// query y whose n[y] keys include it, query after query, each with k_pf_index_score's arithmetic (so the same scores);
// 128 threads per block for more blocks per SM (one key's registers per thread). STBL_IDX_SHARE.
__global__ void __launch_bounds__(128) k_pf_index_score_q(float *score, size_t lds, const float *q, const float *k,
                                                          const float *w, const int *n, int heads, int nq) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d] of the current query
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    int nk = 0;
    for (int y = 0; y < nq; y++) nk = max(nk, n[y]);
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    float kr[d];
    if (t < nk) {
#pragma unroll
        for (int i = 0; i < d; i += 4) {
            const float4 v = *(const float4 *)(k + (size_t)t * d + i);
            kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
        }
    }
    for (int y = 0; y < nq; y++) {
        __syncthreads();
        for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
        __syncthreads();
        if (t >= n[y]) continue;
        float acc = 0.f;
        for (int h = 0; h < heads; h++) {
            const float *qh = qs + h * d;
            float a[32];
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
            for (int u = 1; u < 4; u++)
#pragma unroll
                for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
            const float s = bf16r(a[0]);
            acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
        }
        score[(size_t)y * lds + t] = bf16r(acc);
    }
}

// k_index_topk for query blockIdx.x: s + x * lds with nn[x] scores, picks + x * pstride (same code).
__global__ void k_pf_index_topk(int *picks, int pstride, const float *s, size_t lds, const int *nn, int k, int offset) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int n = nn[blockIdx.x];
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    __shared__ int hist[256], wg[32], we[32];
    __shared__ unsigned prefix;
    __shared__ int need;
    if (threadIdx.x == 0) prefix = 0, need = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned key = fkey(s[i]);
            if ((key & hi) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            while (hist[b] < need) need -= hist[b--];
            prefix |= (unsigned)b << shift;
        }
        __syncthreads();
    }
    const unsigned T = prefix;
    const int quota = need, lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    int base_g = 0, base_e = 0;
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int i = c0 + threadIdx.x;
        const unsigned key = i < n ? fkey(s[i]) : 0u;
        const bool gt = i < n && key > T, eq = i < n && key == T;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = offset + i;
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

// The official select_candidate_blocks on the device (candidate_mask's arithmetic): query blockIdx.y's n[y] scores (s + y *
// lds) as blocks of `block`, each scored by its maximum, the block of the newest position pinned to +inf, into bs + y * ldb
// (nb[y] blocks); then k_pf_index_topk picks the top `blocks` of them (lowest index first among equals).
__global__ void k_pf_block_max(float *bs, size_t ldb, int *nb, const float *s, size_t lds, const int *n, int block) {
    const int y = blockIdx.y, b = blockIdx.x * blockDim.x + threadIdx.x, ny = n[y], nby = (ny + block - 1) / block;
    if (b == 0) nb[y] = nby;
    if (b >= nby) return;
    float mx = -INFINITY;
    for (int i = b * block; i < min(ny, (b + 1) * block); i++) mx = fmaxf(mx, s[(size_t)y * lds + i]);
    bs[(size_t)y * ldb + b] = b == (ny - 1) / block ? INFINITY : mx;
}

// keep + y * ldk (cleared before): 1 for the picked blocks (picks + y * pstride, min(nb[y], blocks) of them) scored above
// -inf.
__global__ void k_pf_cand_set(uint8_t *keep, size_t ldk, const int *picks, int pstride, const float *bs, size_t ldb,
                              const int *nb, int blocks) {
    const int y = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < min(nb[y], blocks)) {
        const int b = picks[(size_t)y * pstride + i];
        if (bs[(size_t)y * ldb + b] > -INFINITY) keep[(size_t)y * ldk + b] = 1;
    }
}

// s[t] = -inf where the candidate block of t is not kept (query y's n[y] scores).
__global__ void k_pf_cand_mask(float *s, size_t lds, const uint8_t *keep, size_t ldk, const int *n, int block) {
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n[y] && !keep[(size_t)y * ldk + t / block]) s[(size_t)y * lds + t] = -INFINITY;
}

// STBL_IDX_CAND: the candidate list of query blockIdx.x (m[y] > 0: past the candidate threshold), the blocks of its n[y]
// keys kept in keep + y * ldk, in ascending order into blist + y * blocks and their count into bcnt[y] (m[y] = 0: none,
// such a query reads all its keys). 1024 threads, each over a contiguous run of blocks: count, exclusive scan, write.
__global__ void __launch_bounds__(1024) k_pf_cand_list(int *blist, int *bcnt, const uint8_t *keep, size_t ldk, const int *n,
                                                      const int *m, int block, int blocks) {
    const int y = blockIdx.x, nb = m[y] > 0 ? (n[y] + block - 1) / block : 0, per = (nb + 1023) / 1024;
    const uint8_t *kp = keep + (size_t)y * ldk;
    const int b0 = min(nb, (int)threadIdx.x * per), b1 = min(nb, b0 + per);
    int cnt = 0;
    for (int b = b0; b < b1; b++) cnt += kp[b] != 0;
    __shared__ int ws[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = cnt;
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(~0u, x, o);
        if (lane >= o) x += v;
    }
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int v = ws[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(~0u, v, o);
            if (lane >= o) v += u;
        }
        ws[lane] = v;
    }
    __syncthreads();
    int r = x - cnt + (w ? ws[w - 1] : 0);
    if (threadIdx.x == 1023) bcnt[y] = min(r + cnt, blocks);
    for (int b = b0; b < b1 && r < blocks; b++)
        if (kp[b]) blist[(size_t)y * blocks + r++] = b;
}

// Keys a query reads with STBL_IDX_CAND: its candidate list's (bl, cnt blocks of its n keys; every listed block is full but
// the newest), or all n when it has no list (cand false).
__device__ inline int cand_len(bool cand, const int *bl, int cnt, int n, int block) {
    if (!cand) return n;
    return cnt ? (cnt - 1) * block + min(block, n - bl[cnt - 1] * block) : 0;
}

// k_pf_index_score over query blockIdx.y's candidate list (k_pf_cand_list; m[y] = 0: all its keys): score + y * lds holds
// the scores of its listed keys in list order (key bl[t / block] * block + t % block), each with k_pf_index_score's code
// for one key. d == 128.
__global__ void __launch_bounds__(256) k_pf_index_score_list(float *score, size_t lds, const float *q, const float *k,
                                                             const float *w, const int *n, const int *m, const int *blist,
                                                             const int *bcnt, int block, int blocks, int heads) {
    constexpr int d = 128;
    extern __shared__ __align__(16) float qs[];  // [heads][d]
    const int y = blockIdx.y, t = blockIdx.x * blockDim.x + threadIdx.x;
    const int *bl = blist + (size_t)y * blocks;
    const bool cand = m[y] > 0;
    const int nk = cand_len(cand, bl, bcnt[y], n[y], block);
    if ((int)blockIdx.x * (int)blockDim.x >= nk) return;
    for (int i = threadIdx.x; i < heads * d; i += blockDim.x) qs[i] = q[(size_t)y * heads * d + i];
    __syncthreads();
    if (t >= nk) return;
    const size_t key = cand ? (size_t)bl[t / block] * block + t % block : (size_t)t;
    float kr[d];
#pragma unroll
    for (int i = 0; i < d; i += 4) {
        const float4 v = *(const float4 *)(k + key * d + i);
        kr[i] = v.x, kr[i + 1] = v.y, kr[i + 2] = v.z, kr[i + 3] = v.w;
    }
    float acc = 0.f;
    for (int h = 0; h < heads; h++) {
        const float *qh = qs + h * d;
        float a[32];
#pragma unroll
        for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l], kr[l], 0.f);
#pragma unroll
        for (int u = 1; u < 4; u++)
#pragma unroll
            for (int l = 0; l < 32; l++) a[l] = __fmaf_rn(qh[l + 32 * u], kr[l + 32 * u], a[l]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int l = 0; l < o; l++) a[l] = __fadd_rn(a[l], a[l + o]);
        const float s = bf16r(a[0]);
        acc += bf16r(fmaxf(s, 0.f) * w[(size_t)y * heads + h]);
    }
    score[(size_t)y * lds + t] = bf16r(acc);
}

// k_pf_index_topk's ordered pass: picks[g + min(e, quota)] = out(i) for each i < n with cls(i) = 2 (above the threshold)
// and the first quota with cls(i) = 1 (at it), g / e counting those before i.
template <class C, class O>
__device__ void topk_place(int *picks, int n, int quota, C cls, O out) {
    __shared__ int wg[32], we[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1;
    int base_g = 0, base_e = 0;
    for (int c0 = 0; c0 < n; c0 += blockDim.x) {
        const int i = c0 + threadIdx.x, ci = i < n ? cls(i) : 0;
        const bool gt = ci == 2, eq = ci == 1;
        const unsigned bg = __ballot_sync(~0u, gt), be = __ballot_sync(~0u, eq);
        if (lane == 0) wg[w] = __popc(bg), we[w] = __popc(be);
        __syncthreads();
        int g = base_g, e = base_e;
        for (int v = 0; v < w; v++) g += wg[v], e += we[v];
        g += __popc(bg & below), e += __popc(be & below);
        if (gt || (eq && e < quota)) picks[g + min(e, quota)] = out(i);
        for (int v = 0; v < nw; v++) base_g += wg[v], base_e += we[v];
        __syncthreads();
    }
}

// k_pf_index_topk over query blockIdx.x's candidate list (scores s + x * lds from k_pf_index_score_list), each pick mapped
// back to its key; the list is ascending, so the picks equal k_pf_index_topk's over all nn[x] scores with the unlisted
// ones at -inf (k_pf_cand_mask) whenever at least k listed scores are above -inf. Otherwise (a candidate query, mm[x] > 0)
// the full row's threshold is -inf: every listed score above it, then the lowest keys at -inf (unlisted, or listed with a
// -inf score) up to k, as k_pf_index_topk picks them from the masked row.
__global__ void k_pf_index_topk_list(int *picks, int pstride, const float *s, size_t lds, const int *nn, const int *mm,
                                     const int *blist, const int *bcnt, const uint8_t *keep, size_t ldk, int block, int blocks,
                                     int k, int offset) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int *bl = blist + (size_t)blockIdx.x * blocks;
    const bool cand = mm[blockIdx.x] > 0;
    const int nf = nn[blockIdx.x], cnt = bcnt[blockIdx.x], n = cand_len(cand, bl, cnt, nf, block);
    auto key_of = [&](int i) { return offset + (cand ? bl[i / block] * block + i % block : i); };
    const unsigned K0 = fkey(-INFINITY);
    __shared__ int hist[256];
    __shared__ unsigned prefix;
    __shared__ int need;
    if (!(cand && n <= k)) {
        if (n <= k) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = key_of(i);
            return;
        }
        if (threadIdx.x == 0) prefix = 0, need = k;
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
            __syncthreads();
            const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const unsigned key = fkey(s[i]);
                if ((key & hi) == prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int b = 255;
                while (hist[b] < need) need -= hist[b--];
                prefix |= (unsigned)b << shift;
            }
            __syncthreads();
        }
        const unsigned T = prefix;
        if (!cand || T > K0) {
            topk_place(picks, n, need, [&](int i) { const unsigned key = fkey(s[i]); return key > T ? 2 : key == T ? 1 : 0; }, key_of);
            return;
        }
        __syncthreads();
    }
    // fallback: the masked full row's threshold is -inf
    if (nf <= k) {
        for (int i = threadIdx.x; i < nf; i += blockDim.x) picks[i] = offset + i;
        return;
    }
    if (threadIdx.x == 0) need = 0;
    __syncthreads();
    int g = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) g += fkey(s[i]) > K0;
    atomicAdd(&need, g);
    __syncthreads();
    const uint8_t *kp = keep + (size_t)blockIdx.x * ldk;
    topk_place(picks, nf, k - need, [&](int i) {
        const int b = i / block;
        if (!kp[b]) return 1;
        int lo = 0, hi = cnt;  // the list position of block b
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (bl[mid] < b) lo = mid + 1;
            else hi = mid;
        }
        const unsigned key = fkey(s[lo * block + i % block]);
        return key > K0 ? 2 : key == K0 ? 1 : 0;
    }, [&](int i) { return offset + i; });
}

// STBL_IDX_TOPK_MB: rows of more than kTopkMbMin scores pick in segments of kTopkSeg, one block of kTopkSegThreads each.
constexpr int kTopkSeg = 16384, kTopkMbMin = 32768, kTopkSegThreads = 512;

// k_pf_index_topk's picks over n elements (key(i): fkey of element i's score, out(i): its pick), for any block size: the
// k largest keys, the lowest i first among equals, written in ascending i (n <= k: all). The histogram adds are combined
// per warp (__match_any_sync); the counts are the same.
template <class K, class O>
__device__ void topk_radix(int *picks, int n, int k, K key, O out) {
    if (n <= k) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) picks[i] = out(i);
        return;
    }
    __shared__ int hist[256];
    __shared__ unsigned prefix;
    __shared__ int need;
    if (threadIdx.x == 0) prefix = 0, need = k;
    const int lane = threadIdx.x & 31;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned hi = shift == 24 ? 0u : 0xffffffffu << (shift + 8), pre = prefix;
        for (int c0 = 0; c0 < n; c0 += blockDim.x) {
            const int i = c0 + threadIdx.x;
            const unsigned kv = i < n ? key(i) : 0u;
            const bool act = i < n && (kv & hi) == pre;
            const unsigned am = __ballot_sync(~0u, act);
            if (act) {
                const unsigned b = (kv >> shift) & 255, peers = __match_any_sync(am, b);
                if (lane == __ffs(peers) - 1) atomicAdd(&hist[b], __popc(peers));
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 255;
            while (hist[b] < need) need -= hist[b--];
            prefix |= (unsigned)b << shift;
        }
        __syncthreads();
    }
    const unsigned T = prefix;
    const int quota = need;
    topk_place(picks, n, quota, [&](int i) { const unsigned kv = key(i); return kv > T ? 2 : kv == T ? 1 : 0; }, out);
}

// STBL_IDX_TOPK_MB, first launch: segment blockIdx.x (kTopkSeg scores from x * kTopkSeg) of query blockIdx.y's nn[y]
// scores (s + y * lds) when nn[y] > kTopkMbMin: its top min(k, kTopkSeg) by topk_radix, as row indices in ascending order at
// cand + (y * nseg + x) * min(k, kTopkSeg).
__global__ void __launch_bounds__(kTopkSegThreads) k_pf_topk_seg(int *cand, int nseg, const float *s, size_t lds,
                                                                 const int *nn, int k) {
    const int y = blockIdx.y, n = nn[y], s0 = blockIdx.x * kTopkSeg;
    if (n <= kTopkMbMin || s0 >= n) return;
    const float *r = s + (size_t)y * lds + s0;
    topk_radix(cand + ((size_t)y * nseg + blockIdx.x) * min(k, kTopkSeg), min(kTopkSeg, n - s0), k,
               [&](int i) { return fkey(r[i]); }, [&](int i) { return s0 + i; });
}

// Second launch: query blockIdx.x's picks (picks + x * pstride), those of k_pf_index_topk. Past kTopkMbMin scores the top k
// of its segments' picks: each segment holds its own top k, so they hold the row's, in ascending index order (every
// segment but the last has min(k, kTopkSeg) picks, so they are contiguous); otherwise topk_radix over the row.
__global__ void __launch_bounds__(1024) k_pf_topk_merge(int *picks, int pstride, const float *s, size_t lds, const int *nn,
                                                        int k, int offset, const int *cand, int nseg) {
    picks += (size_t)blockIdx.x * pstride, s += (size_t)blockIdx.x * lds;
    const int n = nn[blockIdx.x];
    if (n <= kTopkMbMin) {
        topk_radix(picks, n, k, [&](int i) { return fkey(s[i]); }, [&](int i) { return offset + i; });
        return;
    }
    const int kc = min(k, kTopkSeg), ns = (n + kTopkSeg - 1) / kTopkSeg, m = (ns - 1) * kc + min(kc, n - (ns - 1) * kTopkSeg);
    const int *c = cand + (size_t)blockIdx.x * nseg * kc;
    topk_radix(picks, m, k, [&](int i) { return fkey(s[c[i]]); }, [&](int i) { return offset + c[i]; });
}

// Sparse attention rows of query z0 + z of a prefill chunk (positions first, first + 1, ...): AttnBatch with the whole
// chunk's window rows in kvs and the scores in sc [query][kAttnMax].
struct AttnPf {
    const float *win, *kv2, *kvs;
    const int *picks;
    float *sc;
    int w, first, z0, ktop, ratio, pstride, d;
    int pos, nwin, npick;
    const int *pk;
    __device__ void at(int z) {
        pos = first + z0 + z;
        nwin = min(w, pos + 1);
        npick = ratio ? min(ktop, (pos + 1) / ratio) : 0;
        pk = picks + (size_t)(z0 + z) * pstride;
    }
    __device__ int count() const { return nwin + npick; }
    __device__ const float *slot(int s) const {
        const int p = pos - (pos - s) % w;
        return p >= first ? kvs + (size_t)(p - first) * d : win + (size_t)s * d;
    }
    __device__ const float *row(int t) const {
        if (t < nwin) return slot(t);
        const int r = pk[t - nwin];
        return r < 0 ? nullptr : r < w ? slot(r) : kv2 + (size_t)(r - w) * d;
    }
    __device__ float *scores(int z) const { return sc + (size_t)z * kAttnMax; }
};

// k_rope for n rows, row y at position p0 + y * pstep of the table (x + y * xstride).
__global__ void k_pf_rope(float *x, size_t xstride, const float *table, int p0, int pstep, int heads, int width, int rope,
                          int inverse) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = rope / 2;
    if (i >= heads * pairs) return;
    x += blockIdx.y * xstride;
    const float *cos_sin = table + ((size_t)p0 + (size_t)blockIdx.y * pstep) * rope;
    const int h = i / pairs, p = i % pairs;
    float *v = x + (size_t)h * width + (width - rope) + 2 * p;
    const float c = cos_sin[2 * p], s = inverse ? -cos_sin[2 * p + 1] : cos_sin[2 * p + 1];
    const float a = v[0], b = v[1];
    v[0] = bf16r(a * c - b * s);
    v[1] = bf16r(a * s + b * c);
}

// bf16 <-> fp32 copies of bf16 values (exact).
__global__ void k_pf_to_bf16(__nv_bfloat16 *out, const float *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
__global__ void k_pf_from_bf16(float *out, const __nv_bfloat16 *in, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}

// k_attn_out_list with HB heads per block (each kv value loaded serves them all): the same products, exps and sums per head.
// k_attn_scores with each thread taking four neighbouring lanes' chains (STBL_PF_SCORES2): thread t of an 8-thread group
// holds values 4t .. 4t + 3 of each 32 of the pick's row (one 16-byte load each), runs lanes 4t .. 4t + 3's FMA chains
// over them in order for each head, then the warp butterfly's additions in its order (xor 16, 8, 4 across the group, xor
// 2, 1 within the thread). The block's 32 groups take its picks in turn. Needs d % 128 == 0, d <= 512.
template <class R, int PB>
__global__ void __launch_bounds__(256) k_pf_scores2(R rows, const float *q, size_t qstride, int d, float scale) {
    extern __shared__ __align__(16) float qs2[];  // [kScoreHeads][d]
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    if ((int)blockIdx.y * PB >= n_idx) return;
    q += blockIdx.z * qstride;
    float *g_sc = rows.scores(blockIdx.z);
    const int h0 = blockIdx.x * kScoreHeads, g = threadIdx.x >> 3, t = threadIdx.x & 7, nc = d / 32;
    for (int i = threadIdx.x; i < kScoreHeads * d; i += blockDim.x) qs2[i] = q[(size_t)h0 * d + i];
    __syncthreads();
    const int t_end = min(n_idx, (int)(blockIdx.y + 1) * PB);
    for (int p = blockIdx.y * PB + g; p < t_end; p += 32) {
        const float *row = rows.row(p);
        float4 v[16];
#pragma unroll
        for (int c = 0; c < 16; c++) v[c] = row && c < nc ? *(const float4 *)(row + c * 32 + 4 * t) : make_float4(0.f, 0.f, 0.f, 0.f);
        for (int hh = 0; hh < kScoreHeads; hh++) {
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int c = 0; c < 16; c++)
                if (c < nc) {
                    const float4 qv = *(const float4 *)&qs2[hh * d + c * 32 + 4 * t];
                    a[0] = fmaf(qv.x, v[c].x, a[0]), a[1] = fmaf(qv.y, v[c].y, a[1]);
                    a[2] = fmaf(qv.z, v[c].z, a[2]), a[3] = fmaf(qv.w, v[c].w, a[3]);
                }
#pragma unroll
            for (int u = 0; u < 4; u++)
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) a[u] += __shfl_xor_sync(0xffffffffu, a[u], o);
            const float s = (a[0] + a[2]) + (a[1] + a[3]);
            if (t == 0) g_sc[(size_t)(h0 + hh) * n_idx + p] = row ? s * scale : -INFINITY;
        }
    }
}

template <class R, int HB, int DPT = 1>  // DPT: output dims per thread (STBL_PF_ATTN2: 2, the same additions per dim)
__global__ void __launch_bounds__(kAttnDims + 32) k_pf_attn_out(float *out, size_t ostride, R rows, const float *sink, int d) {
    extern __shared__ __align__(16) float sm[];
    rows.at(blockIdx.z);
    const int n_idx = rows.count();
    out += blockIdx.z * ostride;
    const float *g_sc = rows.scores(blockIdx.z);
    float *sc = sm;                                      // [head][pick] scores, then exps
    float *pr = sc + HB * n_idx;                         // [listed pick][head] bf16(exp)
    const float **row = (const float **)(pr + HB * n_idx);  // [listed pick] kv row
    int *tl = (int *)(row + n_idx);                      // [listed pick] its index t
    __shared__ float red[HB][2];
    __shared__ int n_list;
    const int h0 = blockIdx.x * HB, lane = threadIdx.x & 31, warp = threadIdx.x / 32, nwarp = blockDim.x / 32;
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = g_sc[(size_t)h0 * n_idx + t];
    __syncthreads();
    for (int hh = warp; hh < HB; hh += nwarp - 1) {  // the last warp builds the list
        if (warp == nwarp - 1) break;
        const float *s = sc + hh * n_idx;
        float mx = -1e30f;
        for (int t = lane; t < n_idx; t += 32) mx = fmaxf(mx, s[t]);
        mx = warp_max(mx);
        if (lane == 0) red[hh][1] = mx;
    }
    if (warp == nwarp - 1) {
        int base = 0;
        for (int t0 = 0; t0 < n_idx; t0 += 32) {
            const int t = t0 + lane;
            const float *rw = t < n_idx ? rows.row(t) : nullptr;
            const unsigned m = __ballot_sync(0xffffffffu, rw != nullptr);
            if (rw) {
                const int p = base + __popc(m & ((1u << lane) - 1));
                row[p] = rw;
                tl[p] = t;
            }
            base += __popc(m);
        }
        if (lane == 0) n_list = base;
    }
    __syncthreads();
    for (int t = threadIdx.x; t < HB * n_idx; t += blockDim.x) sc[t] = expf(sc[t] - red[t / n_idx][1]);
    __syncthreads();
    const int nl = n_list;
    for (int e = threadIdx.x; e < nl * HB; e += blockDim.x) {
        const int p = e / HB, hh = e % HB;
        pr[e] = bf16r(sc[hh * n_idx + tl[p]]);
    }
    __syncthreads();
    const int i = (blockIdx.y * kAttnDims + threadIdx.x) * DPT;
    float a[HB][DPT] = {};
    if (threadIdx.x >= kAttnDims) {  // the extra warp: the sums of exps
        if (lane < HB) {
            const float *s = sc + lane * n_idx;
            float sum = 0.f;
            for (int t = 0; t < n_idx; t++) sum += s[t];
            red[lane][0] = sum + expf(sink[h0 + lane] - red[lane][1]);
        }
    } else if (i < d) {
        auto ld = [&](int p, float *v) {
            if constexpr (DPT == 2) {
                const float2 t2 = *(const float2 *)(row[p] + i);
                v[0] = t2.x, v[1] = t2.y;
            } else {
                v[0] = row[p][i];
            }
        };
        int p = 0;
        for (; p + 32 <= nl; p += 32) {
            float v[32][DPT];
#pragma unroll
            for (int u = 0; u < 32; u++) ld(p + u, v[u]);
#pragma unroll
            for (int u = 0; u < 32; u++) {
                const float *q = pr + (size_t)(p + u) * HB;
#pragma unroll
                for (int hh = 0; hh < HB; hh++)
#pragma unroll
                    for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[u][e];
            }
        }
        for (; p < nl; p++) {
            float v[DPT];
            ld(p, v);
            const float *q = pr + (size_t)p * HB;
#pragma unroll
            for (int hh = 0; hh < HB; hh++)
#pragma unroll
                for (int e = 0; e < DPT; e++) a[hh][e] += q[hh] * v[e];
        }
    }
    __syncthreads();
    if (threadIdx.x < kAttnDims && i < d)
#pragma unroll
        for (int hh = 0; hh < HB; hh++)
#pragma unroll
            for (int e = 0; e < DPT; e++) out[(size_t)(h0 + hh) * d + i + e] = bf16r(a[hh][e] / red[hh][0]);
}

// Embedding rows: h[j] = hc copies of row (tokens ? tokens[j] : j) of table (bf16).
__global__ void k_pf_embed(float *h, const __nv_bfloat16 *table, const int *tokens, int dim, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const size_t row = tokens ? (size_t)tokens[blockIdx.y] : blockIdx.y;
    const float v = __bfloat162float(table[row * dim + i]);
    for (int j = 0; j < hc; j++) h[((size_t)blockIdx.y * hc + j) * dim + i] = v;
}

// Tensor-core comparison (measurement only): block sums of one 32-value block by mma.sync m16n8k32 e4m3 (fp32
// accumulate from zero), 16 rows x 8 columns per warp; a [tile][16][32] e4m3 rows, b [tile][8][32] e4m3 columns.
__global__ void k_pf_mma_blocksum(float *out, const uint8_t *a, const uint8_t *b, int tiles) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (warp >= tiles) return;
    const uint8_t *A = a + (size_t)warp * 16 * 32, *B = b + (size_t)warp * 8 * 32;
    const int g = lane / 4, t = lane % 4;
    uint32_t ra[4], rb[2];
    ra[0] = *(const uint32_t *)(A + g * 32 + t * 4);
    ra[1] = *(const uint32_t *)(A + (g + 8) * 32 + t * 4);
    ra[2] = *(const uint32_t *)(A + g * 32 + 16 + t * 4);
    ra[3] = *(const uint32_t *)(A + (g + 8) * 32 + 16 + t * 4);
    rb[0] = *(const uint32_t *)(B + g * 32 + t * 4);
    rb[1] = *(const uint32_t *)(B + g * 32 + 16 + t * 4);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
    float *o = out + (size_t)warp * 16 * 8;
    o[g * 8 + t * 2] = c[0], o[g * 8 + t * 2 + 1] = c[1], o[(g + 8) * 8 + t * 2] = c[2], o[(g + 8) * 8 + t * 2 + 1] = c[3];
}

// The tree block sums of the same tiles (k_gemv_fp8's products and butterfly), to compare with the MMA's.
__global__ void k_pf_tree_blocksum(float *out, const uint8_t *a, const uint8_t *b, int tiles) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * 128) return;
    const int tile = i / 128, r = i % 128 / 8, c = i % 8;
    const uint8_t *A = a + ((size_t)tile * 16 + r) * 32, *B = b + ((size_t)tile * 8 + c) * 32;
    float p[32];
    for (int j = 0; j < 32; j++) p[j] = __fmul_rn(e4m3_value(A[j]), e4m3_value(B[j]));
    for (int o = 16; o > 0; o >>= 1)
        for (int j = 0; j < o; j++) p[j] = __fadd_rn(p[j], p[j + o]);
    out[i] = p[0];
}

// FP8 MMA throughput (measurement only): each warp issues 4 x iters independent m16n8k32 e4m3 MMAs.
__global__ void k_pf_mma_rate(float *out, int iters) {
    const uint32_t ra[4] = {0x38383838u ^ threadIdx.x, 0x30303030u, 0x28282828u, 0x38303830u}, rb[2] = {0x38383838u, 0x30383038u};
    float c[4][4] = {};
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int q = 0; q < 4; q++)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c[q][0]), "+f"(c[q][1]), "+f"(c[q][2]), "+f"(c[q][3])
                         : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]), "r"(rb[0]), "r"(rb[1]));
    float s = 0.f;
    for (int q = 0; q < 4; q++) s += c[q][0] + c[q][1] + c[q][2] + c[q][3];
    if (s == 12345.f) out[0] = s;
}

// FP32 FMA throughput (measurement only): 8 independent chains per thread.
__global__ void k_pf_ffma_rate(float *out, int iters) {
    float a[8];
    for (int q = 0; q < 8; q++) a[q] = threadIdx.x * 1e-3f + q;
    for (int it = 0; it < iters; it++)
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = fmaf(a[q], 0.999f, 0.5f);
    float s = 0.f;
    for (int q = 0; q < 8; q++) s += a[q];
    if (s == 12345.f) out[0] = s;
}
