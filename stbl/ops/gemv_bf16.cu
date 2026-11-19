// split_engine.py: stbl/kernels.cu lines 957-979, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// group_rows > 0: row r reads x + (r / group_rows) * k (the block-diagonal wo_a einsum).
__device__ __forceinline__ void gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                                          int group_rows, int bx) {
    pdl_wait();
    const int r = bx * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const __nv_bfloat16 *wr = w + (size_t)r * k;
    if (group_rows > 0) x += (size_t)(r / group_rows) * k;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < k; i += 32) acc += x[i] * __bfloat162float(wr[i]);
    acc = warp_sum(acc);
    if (lane == 0) y[r] = round_out ? bf16r(acc) : acc;
}
__global__ void k_gemv_bf16(float *y, const __nv_bfloat16 *w, const float *x, int rows, int k, int round_out,
                            int group_rows) {
    gemv_bf16(y, w, x, rows, k, round_out, group_rows, blockIdx.x);
}
__global__ void k_gemv_bf16_m(GemvM g, const float *x, int k) {
    const GemvSel m = gm_pick(g);
    gemv_bf16(m.y, (const __nv_bfloat16 *)m.w, x, m.rows, k, m.round_out, 0, m.bx);
}
