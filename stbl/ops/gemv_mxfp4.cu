// split_engine.py: stbl/kernels.cu lines 181-240, moved verbatim (S1 of the generic-engine migration).
// A compile unit (S10): its kernels and the C entry points that launch them (kernels.h).
#include "ops/common.cuh"

namespace {

// MXFP4 rows as packed blocks of 17 bytes: E8M0 scale, then 16 bytes holding values 0..15 in the low
// nibbles and 16..31 in the high nibbles. One warp per row: the warp stages 32 blocks (544 bytes) at a
// time in shared memory with 8-byte loads, then each lane sums one block. The additions are those of
// one warp per block (products added by the xor-butterfly tree, block sums added in block order), so
// the result matches the validated one-warp-per-block kernel bit for bit. Needs k % 256 == 0 and w
// 8-byte aligned, so that every row and every 32-block chunk starts 8-byte aligned. The value table
// sits in shared memory: lanes index it with different codes, which constant memory would serialize.
// Matrix blockIdx.y of the batch: y = W x, all of the same shape.
struct MxBatch {
    float *y[kMxBatch];
    const uint8_t *w[kMxBatch];
    const float *x[kMxBatch];
};

__global__ void k_gemv_mxfp4(MxBatch b, int rows, int k, int l2_on) {
    pdl_wait();
    const uint64_t pol = l2_pol_ef(l2_on);
    __shared__ uint2 stage[8][68];
    __shared__ float fp4[16];
    if (threadIdx.x < 16) fp4[threadIdx.x] = kFp4[threadIdx.x];
    __syncthreads();
    float *y = b.y[blockIdx.y];
    const uint8_t *w = b.w[blockIdx.y];
    const float *x = b.x[blockIdx.y];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, r = blockIdx.x * 8 + warp;
    if (r >= rows) return;
    const int nblk = k / 32;
    const uint8_t *wr = w + (size_t)r * nblk * 17;
    const uint8_t *sb = (const uint8_t *)stage[warp];
    float acc = 0.f;
    for (int kb0 = 0; kb0 < nblk; kb0 += 32) {
        const int nb = min(32, nblk - kb0), words = nb * 17 / 8;
        const uint2 *src = (const uint2 *)(wr + (size_t)kb0 * 17);
        for (int i = lane; i < words; i += 32) stage[warp][i] = ld_u2_ef(src + i, pol);
        __syncwarp();
        float bs = 0.f;
        if (lane < nb) {
            const uint8_t *blk = sb + lane * 17;
            const float4 *xv = (const float4 *)(x + (size_t)(kb0 + lane) * 32);
            float p[32];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 lo = xv[q], hi = xv[q + 4];
                const uint8_t b0 = blk[1 + q * 4], b1 = blk[2 + q * 4], b2 = blk[3 + q * 4], b3 = blk[4 + q * 4];
                p[q * 4] = __fmul_rn(lo.x, fp4[b0 & 15]), p[q * 4 + 1] = __fmul_rn(lo.y, fp4[b1 & 15]);
                p[q * 4 + 2] = __fmul_rn(lo.z, fp4[b2 & 15]), p[q * 4 + 3] = __fmul_rn(lo.w, fp4[b3 & 15]);
                p[16 + q * 4] = __fmul_rn(hi.x, fp4[b0 >> 4]), p[17 + q * 4] = __fmul_rn(hi.y, fp4[b1 >> 4]);
                p[18 + q * 4] = __fmul_rn(hi.z, fp4[b2 >> 4]), p[19 + q * 4] = __fmul_rn(hi.w, fp4[b3 >> 4]);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
            bs = p[0] * e8m0(blk[0]);  // exact: the scale is a power of two
        }
        for (int b = 0; b < nb; b++) acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, bs, b));
        __syncwarp();
    }
    if (lane == 0) y[r] = bf16r(acc);
}

}  // namespace

extern "C" {

void stbl_gemv_mxfp4(float *y, const void *w, const float *x, int rows, int k, cudaStream_t st) {
    stbl_gemv_mxfp4_batch(&y, &w, &x, 1, rows, k, st);
}
void stbl_gemv_mxfp4_batch(float *const *y, const void *const *w, const float *const *x, int n, int rows, int k,
                           cudaStream_t st) {
    MxBatch b;
    for (int j = 0; j < n; j++) b.y[j] = y[j], b.w[j] = (const uint8_t *)w[j], b.x[j] = x[j];
    launch(k_gemv_mxfp4, dim3(GRID(rows, 8), n), 256, 0, st, b, rows, k, l2_policy_on());
}

}  // extern "C"
