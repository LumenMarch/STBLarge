// STBL_PF_XSUM_FP8 (1: on, with STBL_PF_XSUM 1 or 2; 0: off; DeepSeek-V4.1-Flash's recipe sets 1 when not set, stbl_pf_ds_defaults):
// STBL_PF_XSUM's routed-expert GEMMs with one FP8 tensor-core MMA per block of 32 (mma.sync.m16n8k32.f32.e4m3.e4m3, the
// accumulator from 0) in place of the three s8 MMAs of the limbs. Included by ops/prefill_xsum.cu inside its anonymous namespace
// (after the GEMM's tile, before quant()): it uses that file's PfMat, XsArgs, XsOut, g_xs, prmt, cp16, cp4, cp_commit, cp_wait,
// tree_block_l, finite32, kBM / kBN / kKB / kWP / kFix / kOffS and common.cuh's pow2_ceil, bf16r, e4m3_round, e8m0, warp_max,
// kFp4.
//
// It differs from STBL_PF_XSUM's kernels (k_xs_quant, k_xs_gemm) in three places only; the rest is theirs line for line (the flags,
// the fallback, the grid, the two stages in flight, the output):
//   1. The quantization k_x8_quant: q, and the flag (B > 2^24, a value not finite, a block it cannot write as integers; with
//      STBL_PF_XSUM_OVF also B U >= 2^128), by the same code as k_xs_quant / k_xs_quant_ov; it writes each value's E4M3 code
//      c = e4m3(clamp(v / s)) (q = c s, the same expression as k_xs_quant's q), one byte, in place of the three limbs, and s per block
//      in place of t / 2 (-1: flagged).
//   2. The GEMM's weight fragments: an E2M1 code into the E4M3 byte of the same value (dec4e; E4M3 holds all 16 E2M1 values);
//      the inputs' fragments: one byte per value (not three limbs).
//   3. Per block one FP8 MMA gives D, and the block's value is fmul(fmul(D, s), the weight block's scale).
// Why the outputs are STBL_PF_XSUM's bit for bit. A block it computes has B <= 2^24 (the same flags, the same test), and there
// i2f(S) * (t / 2) = sum q_i f_i exactly (ops/prefill_xsum.cu's head). When D is the exact sum sum c_i f_i, D s = sum q_i f_i exactly
// (s a power of two, the product a binary32 value), so both multiply the same value by the same scale and add it in the same block
// order. That D is the exact sum is the hardware's: the PTX ISA says the .e4m3 mma accumulates in "at least single precision" and
// leaves the order, the rounding and subnormal inputs unspecified. It was measured on this machine's GPU (sm_121): every one of the
// 254 x 16 single products, every pair of products, blocks at the bound 2^24 and real expert weights times real activations,
// about 33.5 million outputs in the bound, all exact. Flagged blocks take the fallback of STBL_PF_XSUM, unchanged (the stage's tree
// values up front; more than kFix in a stage: the tile again on the first version's path), with its tree (tree_block_l<L1>: the first
// level of STBL_PF_TREE_DEC as k_xs_gemm_d).
// The codes take the limbs' buffers (one byte per value of their three) and s the t / 2 buffers (ops/prefill_xsum.cu, quant / gemm).
// The GEMM is the variant for two CTAs an SM (48,768 bytes of shared memory, __launch_bounds__(256, 2)).

// 4 E2M1 codes (the low 16 bits; code j in bits 4j..4j+3) -> 4 E4M3 bytes of the same values: the magnitudes {0, .5, 1, 1.5, 2, 3,
// 4, 6} by the low 3 bits from the table {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C}, the sign (prmt's sign mode gives a byte
// mask of 0xff, as in dec4) into bit 7.
__device__ __forceinline__ uint32_t dec4e(uint32_t h) {
    const uint32_t sel = h & 0x7777u, m = prmt(h, h << 4, 0x9D8Cu);
    return prmt(0x3C383000u, 0x4C484440u, sel) | (m & 0x80808080u);
}

#if defined(ES_EMU) && !defined(__CUDA_ARCH__)
// The CPU emulation (host checks): the block from the m16n8k32 fragments, its exact sum (double: E4M3 x E4M3 products are multiples
// of 2^-18 below 2^23 in sum, 53 bits hold it) rounded to binary32 once. Whether the hardware does so only the GPU can say; this
// checks the kernel's loads, fallback and output.
inline float x8_e4v(uint32_t c) {
    __nv_fp8_e4m3 v;
    v.__x = (uint8_t)c;
    return (float)v;
}
inline void x8_emu_mma(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    EmuWarp &w = emu_warp();
    const int lane = emu_lane();
    memcpy(w.a[lane], a, 16), memcpy(w.b[lane], b, 8);
    emu_warp_phase();
    float A[16][32], B[32][8];
    for (int l = 0; l < 32; l++) {
        const int g = l / 4, t = l % 4;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) A[g + 8 * (i & 1)][4 * t + j + 16 * (i >> 1)] = x8_e4v(w.a[l][i] >> (8 * j) & 0xffu);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 4; j++) B[4 * t + j + 16 * i][g] = x8_e4v(w.b[l][i] >> (8 * j) & 0xffu);
    }
    const int g = lane / 4, t = lane % 4;
    for (int i = 0; i < 4; i++) {
        const int r = g + 8 * (i >> 1), col = 2 * t + (i & 1);
        double s = 0;
        for (int kk = 0; kk < 32; kk++) s += (double)A[r][kk] * (double)B[kk][col];
        d[i] = (float)s;
    }
    emu_warp_phase();
}
#endif

__device__ __forceinline__ void mma_e4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH__)
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(0.f));
#elif defined(ES_EMU)
    x8_emu_mma(d, a, b);
#else
    for (int i = 0; i < 4; i++) d[i] = (float)(a[i] ^ b[i & 1]);
#endif
}

// ---------------------------------------------------------------- the quantization: k_xs_quant line for line to the flag, then the codes and s
// OV (STBL_PF_XSUM_OVF): the flag of k_xs_quant_ov (B U >= 2^128 too); else k_xs_quant's.
template <bool OV>
__global__ void k_x8_quant(float *dst, const float *src, int nblocks, int k, uint8_t *L, float *th, unsigned long long *flagged) {
    pdl_wait();
    const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float v = src[(size_t)b * 32 + lane];
    const float amax = fmaxf(warp_max(fabsf(v)), 1e-4f);
    const float s = pow2_ceil(amax * (1.0f / 448.0f));
    const float q = bf16r(e4m3_round(fminf(fmaxf(v / s, -448.f), 448.f)) * s);
    const uint8_t code = __nv_fp8_e4m3(fminf(fmaxf(v / s, -448.f), 448.f)).__x;  // e4m3_round's conversion (the code, not the value)
    dst[(size_t)b * 32 + lane] = q;
    const float m = warp_max(fabsf(q));
    const int eb = (int)((__float_as_uint(m) >> 23) & 0xffu);
    bool ok = finite32(q) && finite32(m);
    int X = 0;
    float t = 0.f;
    if (ok && m != 0.f) {
        ok = eb >= 19;
        const float u = __fmul_rn(q, __uint_as_float((uint32_t)max(271 - eb, 1) << 23));  // q 2^(144 - eb): exact
        X = __float2int_rn(u);
        ok = ok && __int2float_rn(X) == u && X < 262144 && X > -262144;
        t = __uint_as_float((uint32_t)max(eb - 18, 1) << 23);  // 2^(eb - 145) = t / 2
    }
    if (!ok) X = 0;
    int tz = X ? __ffs(X) - 1 : 32, sum = X < 0 ? -X : X;
    for (int o = 16; o > 0; o >>= 1) {
        tz = min(tz, __shfl_xor_sync(0xffffffffu, tz, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const bool all_ok = __all_sync(0xffffffffu, ok);
    const bool flag = !all_ok || 12LL * sum > (1LL << (24 + tz)) || (OV && eb > 246 && 12LL * sum >= (1LL << (273 - eb)));
    (void)t;
    const int nb = k / 32, row = b / nb, kb = b % nb;
    L[(size_t)row * k + (size_t)kb * 32 + lane] = flag ? (uint8_t)0 : code;
    if (lane == 0) {
        th[(size_t)row * nb + kb] = flag ? -1.f : s;
        if (flag) atomicAdd(flagged, 1ull);
    }
}

// ---------------------------------------------------------------- the GEMM: xs_tile's, the inputs one code each (kLP8), one FP8 MMA
constexpr int kLP8 = 128 + 16;
constexpr int kOffL8 = kOffS + kBM * 4, kOffT8 = kOffL8 + kBN * kLP8, kOffX8 = kOffT8 + kBN * 16, kOffI8 = kOffX8 + kFix * 128,
              kOffK8 = kOffI8 + kBN * kKB, kOffC8 = kOffK8 + 16, kStage8 = kOffC8 + 16;
constexpr int kOffF8 = 2 * kStage8, kOffP8 = kOffF8 + kFix * kBM * 4, kSmem8 = kOffP8 + 64;
static_assert(kOffL8 % 16 == 0 && kOffX8 % 16 == 0 && kStage8 % 16 == 0 && kOffF8 % 16 == 0, "x8: 16-byte alignment of the staged arrays");

template <bool OBF, bool INL, int L1 = 0>
__device__ __forceinline__ bool x8_tile(const XsArgs &a, int rt, int ct, int z) {
    extern __shared__ __align__(16) uint8_t sm[];
    const PfMat &M = a.mats[z];
    const int c0 = ct * kBN, r0 = rt * kBM, nblk = a.k / 32, nst = nblk / kKB;
    const size_t xoff = (size_t)(M.x - a.xbase) / (size_t)a.ldx;  // the matrix's first input row
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp & 3, wn = warp >> 2;
    const uint8_t *L8 = (const uint8_t *)a.L;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[i][j][q] = 0.f;
    auto in_row = [&](int c) { return (size_t)(M.xi ? M.xi[c] : c); };
    const int e = threadIdx.x, ecl = e >> 2, ekb = e & 3;
    const size_t erow = INL ? 0 : (xoff + in_row(min(c0 + ecl, M.n - 1))) * nblk + ekb;
    float *fx = (float *)(sm + kOffF8);
    const float *fp4 = (const float *)(sm + kOffP8);
    auto load = [&](int s, int buf, float tv) {
        const int kb0 = s * kKB;
        uint8_t *base = sm + buf * kStage8;
        for (int i = threadIdx.x; i < kBM * 4; i += 256) {
            const int r = i >> 2, q = i & 3;
            cp16(base + r * kWP + q * 16, M.w + ((size_t)(r0 + r) * nblk + kb0) * 16 + q * 16);
        }
        for (int i = threadIdx.x; i < kBM; i += 256) cp4(base + kOffS + i * 4, M.s + (size_t)(r0 + i) * nblk + kb0);
        for (int i = threadIdx.x; i < kBN * 8; i += 256) {
            const int cl = i >> 3, q = i & 7;
            const size_t row = xoff + in_row(min(c0 + cl, M.n - 1));
            cp16(base + kOffL8 + cl * kLP8 + q * 16, L8 + row * a.k + (size_t)kb0 * 32 + q * 16);
        }
        if constexpr (INL) {
            for (int i = threadIdx.x; i < kBN; i += 256) {
                const size_t row = xoff + in_row(min(c0 + i, M.n - 1));
                cp16(base + kOffT8 + i * 16, a.th + row * nblk + kb0);
            }
        } else {
            if (c0 + ecl >= M.n) tv = 0.f;  // a column past the matrix's (a copy of its last, never written): no slot
            ((float *)(base + kOffT8))[e] = tv;
            if (tv < 0.f) {
                const int j = atomicAdd((int *)(base + kOffC8), 1);
                if (j < kFix) {
                    base[kOffI8 + e] = (uint8_t)j, base[kOffK8 + j] = (uint8_t)ekb;
                    const float *x = M.x + in_row(min(c0 + ecl, M.n - 1)) * a.ldx + (size_t)(kb0 + ekb) * 32;
                    for (int q = 0; q < 8; q++) cp16(base + kOffX8 + j * 128 + q * 16, x + q * 4);
                }
            }
        }
        cp_commit();
    };
    float tn = 0.f;
    if constexpr (!INL) {
        if (threadIdx.x < 16) ((float *)(sm + kOffP8))[threadIdx.x] = kFp4[threadIdx.x];
        if (threadIdx.x == 0) *(int *)(sm + kOffC8) = 0, *(int *)(sm + kStage8 + kOffC8) = 0;
        __syncthreads();
        load(0, 0, a.th[erow]);
        if (nst > 1) tn = a.th[erow + kKB];
    } else {
        load(0, 0, 0.f);
    }
    for (int s = 0, buf = 0; s < nst; s++, buf ^= 1) {
        const int kb0 = s * kKB;
        if (s + 1 < nst) {
            load(s + 1, buf ^ 1, tn);
            if (!INL && s + 2 < nst) tn = a.th[erow + (size_t)(s + 2) * kKB];
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        uint8_t *base = sm + buf * kStage8;
        if constexpr (!INL) {
            const int nf = *(const int *)(base + kOffC8);
            if (nf > kFix) {
                cp_wait<0>();
                __syncthreads();
                if (threadIdx.x == 0) atomicAdd(a.st + (OBF ? 5 : 2), 1ull);
                return false;
            }
            if (nf) {
                for (int i = threadIdx.x; i < nf * kBM; i += 256) {
                    const int j = i / kBM, rl = i % kBM, kbl = base[kOffK8 + j];
                    fx[i] = tree_block_l<L1>(base + rl * kWP + kbl * 16, (const float *)(base + kOffX8 + j * 128), e8m0(base[kOffS + rl * 4 + kbl]), fp4);
                }
                if (threadIdx.x == 0) atomicAdd(a.st + (OBF ? 3 : 0), 1ull), atomicAdd(a.st + (OBF ? 4 : 1), (unsigned long long)nf);
                __syncthreads();
            }
        }
#pragma unroll 1
        for (int kbl = 0; kbl < kKB; kbl++) {
            uint32_t A[2][4];
            float ws[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                const int ra = wm * 32 + mt * 16 + g;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const uint8_t *wr = base + (ra + 8 * h) * kWP + kbl * 16;
                    const uint32_t w0 = *(const uint32_t *)(wr + (t >> 1) * 4), w1 = *(const uint32_t *)(wr + 8 + (t >> 1) * 4);
                    A[mt][h] = dec4e((t & 1) ? w0 >> 16 : w0 & 0xffffu);
                    A[mt][2 + h] = dec4e((t & 1) ? w1 >> 16 : w1 & 0xffffu);
                    ws[mt][h] = e8m0(base[kOffS + (ra + 8 * h) * 4 + kbl]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int cb = wn * 32 + nt * 8;
                const uint8_t *lb = base + kOffL8 + (cb + g) * kLP8 + kbl * 32 + t * 4;
                const uint32_t B[2] = {*(const uint32_t *)lb, *(const uint32_t *)(lb + 16)};
                const float th0 = *(const float *)(base + kOffT8 + (cb + 2 * t) * 16 + kbl * 4);
                const float th1 = *(const float *)(base + kOffT8 + (cb + 2 * t + 1) * 16 + kbl * 4);
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    float d[4];
                    mma_e4(d, A[mt], B);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float sv = (i & 1) ? th1 : th0, sc = ws[mt][i >> 1];
                        const int cl = cb + 2 * t + (i & 1), rl = wm * 32 + mt * 16 + g + (i >> 1) * 8;
                        float f;
                        if constexpr (INL) {
                            if (sv < 0.f || !finite32(sc)) {
                                const int col = c0 + cl;
                                f = col < M.n ? tree_block_l<L1>(base + rl * kWP + kbl * 16, M.x + in_row(col) * a.ldx + (size_t)(kb0 + kbl) * 32, sc, kFp4) : 0.f;
                            } else {
                                f = __fmul_rn(__fmul_rn(d[i], sv), sc);
                            }
                        } else {
                            if (sv < 0.f) {
                                f = fx[base[kOffI8 + cl * kKB + kbl] * kBM + rl];
                            } else {
                                f = __fmul_rn(__fmul_rn(d[i], sv), sc);
                            }
                        }
                        acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], f);
                    }
                }
            }
        }
        if (!INL && threadIdx.x == 0) *(int *)(base + kOffC8) = 0;
        __syncthreads();
    }
    char *y = (char *)M.y;  // where it writes: xs_tile's (XsOut; =2 sends the outputs to scratch)
    if (a.out.mode == 1) {
        if ((const char *)M.y >= a.out.b0 && (const char *)M.y < a.out.b0 + a.out.span) y = a.out.a0 + ((const char *)M.y - a.out.b0);
        else if ((const char *)M.y >= a.out.b1 && (const char *)M.y < a.out.b1 + a.out.span) y = a.out.a1 + ((const char *)M.y - a.out.b1);
    }
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int row = r0 + wm * 32 + mt * 16 + g + (i >> 1) * 8, col = c0 + wn * 32 + nt * 8 + 2 * t + (i & 1);
                if (col >= M.n) continue;
                const float v = bf16r(acc[mt][nt][i]);
                const size_t at = (a.out.mode == 2 ? xoff + col : (size_t)(M.yi ? M.yi[col] : col)) * a.ldy + row;
                char *yy = a.out.mode == 2 ? a.out.a2 : y;
                if (OBF) ((__nv_bfloat16 *)yy)[at] = __float2bfloat16_rn(v);
                else ((float *)yy)[at] = v;
            }
    return true;
}
template <bool OBF, int L1>
__device__ __noinline__ void x8_tile_tree(XsArgs a, int rt, int ct, int z) {
    x8_tile<OBF, true, L1>(a, rt, ct, z);
}
// MB: the CTAs an SM its registers are bounded for (1: as k_xs_gemm; 2: with 48,768 bytes of shared memory two CTAs fit; the engine
// launches 2). L1: the flagged blocks' tree (0 tree_block; 1 / 2 tree_block_d, STBL_PF_TREE_DEC).
template <bool OBF, int MB, int L1 = 0>
__global__ void __launch_bounds__(256, MB) k_x8_gemm(XsArgs a) {
    pdl_wait();
    const int rt = a.order ? blockIdx.y : blockIdx.x, ct = a.order ? blockIdx.x : blockIdx.y, z = blockIdx.z;
    if (ct * kBN >= a.mats[z].n) return;
    if (!x8_tile<OBF, false, L1>(a, rt, ct, z)) x8_tile_tree<OBF, L1>(a, rt, ct, z);
}

void x8_quant(float *dst, const float *src, size_t n, int k, uint8_t *L, float *th, unsigned long long *flagged, cudaStream_t st) {
    const int nb = (int)(n / 32);
    if (g_xs.ovf) launch(k_x8_quant<true>, GRID(nb, 8), 256, 0, st, dst, src, nb, k, L, th, flagged);
    else launch(k_x8_quant<false>, GRID(nb, 8), 256, 0, st, dst, src, nb, k, L, th, flagged);
}
// The GEMM's shared memory (kSmem8), granted once (the instances of STBL_PF_TREE_DEC's L1); not granted: the tree GEMM runs (as smem_ok),
// with a line.
bool x8_smem_ok() {
    static int ok = -1;
    if (ok < 0) {
        const int l1 = stbl_pf_tree_dec();
#define X8A(OBF, L) (cudaFuncSetAttribute(k_x8_gemm<OBF, 2, L>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem8) == cudaSuccess)
        ok = l1 == 1 ? X8A(false, 1) && X8A(true, 1) : l1 == 2 ? X8A(false, 2) && X8A(true, 2) : X8A(false, 0) && X8A(true, 0);
#undef X8A
        if (!ok) {
            cudaGetLastError();
            fprintf(stderr, "stbl: xsum fp8: the FP8 GEMM's %d bytes of shared memory were not granted; the tree GEMM runs\n", kSmem8);
        }
    }
    return ok;
}
// gemm()'s grid (g_xs.order: 0 row tiles fastest), output (XsOut) and counts (g_xs.cnt + 8, XsArgs::st); L the codes [row][k], th s
// (flagged: -1).
void x8_gemm(const void *mats, int nmats, int max_cols, int rows, int k, int ldx, int ldy, int obf, const float *xbase, const uint8_t *L, const float *th,
             const XsOut &out, cudaStream_t st) {
    const int order = g_xs.order;
    const dim3 grid = order ? dim3(GRID(max_cols, kBN), rows / kBM, nmats) : dim3(rows / kBM, GRID(max_cols, kBN), nmats);
    const XsArgs a = {(const PfMat *)mats, rows, k, ldx, ldy, order, xbase, th, (const int8_t *)L, g_xs.cnt + 8, out};
    const int l1 = stbl_pf_tree_dec();  // STBL_PF_TREE_DEC: the flagged blocks' tree as decode's
    if (l1 == 1) obf ? launch(k_x8_gemm<true, 2, 1>, grid, 256, kSmem8, st, a) : launch(k_x8_gemm<false, 2, 1>, grid, 256, kSmem8, st, a);
    else if (l1 == 2) obf ? launch(k_x8_gemm<true, 2, 2>, grid, 256, kSmem8, st, a) : launch(k_x8_gemm<false, 2, 2>, grid, 256, kSmem8, st, a);
    else if (obf) launch(k_x8_gemm<true, 2>, grid, 256, kSmem8, st, a);
    else launch(k_x8_gemm<false, 2>, grid, 256, kSmem8, st, a);
}
