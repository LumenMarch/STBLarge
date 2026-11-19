// split_engine.py: stbl/kernels.cu lines 109-180, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// ---- GEMV ---------------------------------------------------------------------------------------
// y[r] = sum_k x[k] * W[r][k]. One warp per output row; 8 rows per 256-thread block.

// Each lane takes one 32-value block at a time (two 16-byte loads) and adds its products by the
// xor-butterfly tree; the warp adds the block sums in block order. These are the additions of one
// warp per block (products summed by warp_sum, block sums added in order), bit for bit. Needs k % 32 == 0
// and 16-byte aligned rows (k % 16 == 0, w 16-byte aligned).
__device__ __forceinline__ void gemv_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k,
                                         int round_out, int bx) {
    const int r = bx * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r < rows && lane < k / 32) pdl_prefetch(w + (size_t)r * k + (size_t)lane * 32);
    pdl_wait();
    if (r >= rows) return;
    const uint8_t *wr = w + (size_t)r * k;
    const uint8_t *sr = scale + (size_t)(r / 32) * (k / 32);
    const int nblk = k / 32;
    float acc = 0.f;
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0);
        float bs = 0.f;
        if (lane < nb) {
            const int kb = kb0 + lane;
            const uint4 w0 = ((const uint4 *)(wr + (size_t)kb * 32))[0], w1 = ((const uint4 *)(wr + (size_t)kb * 32))[1];
            const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            const float4 *xv = (const float4 *)(x + (size_t)kb * 32);
            float p[32];
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 xq = xv[q];
                p[q * 4] = __fmul_rn(xq.x, e4m3_value(wv[q] & 0xff));
                p[q * 4 + 1] = __fmul_rn(xq.y, e4m3_value((wv[q] >> 8) & 0xff));
                p[q * 4 + 2] = __fmul_rn(xq.z, e4m3_value((wv[q] >> 16) & 0xff));
                p[q * 4 + 3] = __fmul_rn(xq.w, e4m3_value(wv[q] >> 24));
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
            bs = p[0] * e8m0(sr[kb]);  // exact: the scale is a power of two
        }
        for (int b = 0; b < nb; b++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, bs, b));
    }
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}
__global__ void k_gemv_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows, int k, int round_out) {
    gemv_fp8(y, w, scale, x, rows, k, round_out, blockIdx.x);
}

// STBL_GEMV_MERGE: up to 3 matrices of one type and k that read the same input, one after another in a launch's grid
// (blocks b0[i] .. b0[i + 1] - 1 are matrix i's, numbered from 0 as in its own launch; b0[nm..3] = the grid size).
struct GemvM {
    float *y[3];
    const void *w[3];
    const uint8_t *s[3];
    int rows[3], round_out[3], b0[4];
};
struct GemvSel {  // this block's matrix, picked with constant indices (a runtime index would copy g to the stack)
    float *y;
    const void *w;
    const uint8_t *s;
    int rows, round_out, bx;
};
__device__ __forceinline__ GemvSel gm_pick(const GemvM &g, int b = blockIdx.x) {
    if (b >= g.b0[2]) return {g.y[2], g.w[2], g.s[2], g.rows[2], g.round_out[2], b - g.b0[2]};
    if (b >= g.b0[1]) return {g.y[1], g.w[1], g.s[1], g.rows[1], g.round_out[1], b - g.b0[1]};
    return {g.y[0], g.w[0], g.s[0], g.rows[0], g.round_out[0], b};
}
__global__ void k_gemv_fp8_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_fp8(m.y, (const uint8_t *)m.w, m.s, x, m.rows, k, m.round_out, m.bx);
}
