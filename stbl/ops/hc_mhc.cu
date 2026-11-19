// split_engine.py: stbl/kernels.cu lines 1034-1267, moved verbatim (S1 of the generic-engine migration).
// split_engine.py: not a compile unit: stbl/kernels.cu includes it in the original order, inside the anonymous namespace.

// Hyper-connection mixes: mixes[m] = (hc_fn[m] . x) * rsqrt(mean(x^2) + eps) over the flattened
// hc*dim stream, then the official hc_split_sinkhorn. One block of 256 threads.
// The mix dot products, one block per row (its first warp: lane-strided sums, then the warp tree), and
// as row `mix` the sum of squares (256 threads, warp sums added in order): the order of the validated
// single-block kernel, spread over mix + 1 blocks. One result buffer: the engine runs one stream.
__device__ float g_hc_part[8 * 65];  // [position][row]; blockIdx.y / blockIdx.x of the kernels below

__global__ void k_hc_dot(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    x += (size_t)blockIdx.y * n;
    float *part_out = g_hc_part + blockIdx.y * 65;
    __shared__ float part[8];
    const int m = blockIdx.x, lane = threadIdx.x & 31;
    if (m < mix) {
        if (threadIdx.x >= 32) return;
        float a = 0.f;
#pragma unroll 16
        for (int i = lane; i < n; i += 32) a += fn[(size_t)m * n + i] * x[i];  // unrolled: the loads go out together
        a = warp_sum(a);
        if (lane == 0) part_out[m] = a;
        return;
    }
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += x[i] * x[i];
    s = warp_sum(s);
    if (lane == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.f;
        for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
        part_out[mix] = t;
    }
}

// k_hc_dot's sums with fn read once for all positions and the loads spread over the whole block: block m < mix takes row m
// of fn for the NP positions, the row and the positions' x passing through shared memory kHcChunk values at a time (every
// thread keeping the next chunks in flight in registers) while warp p adds position p's products (each lane its values
// i = lane + 32t, in order, as before); block mix + p is position p's sum of squares, as before. Needs n % 4 == 0 and
// 16-byte aligned fn and x.
constexpr int kHcChunk = 1024;

// block b of k_hc_dot_pos (also block b of k_hc_fused); its shared memory comes from the kernel (HcSmem)
template <int NP>
struct HcSmem {
    float4 sf[kHcChunk / 4], sx[NP][kHcChunk / 4];
    float part[8];
};
template <int NP>
__device__ __forceinline__ void hc_dot_block(HcSmem<NP> &sm, const float *x, const float *fn, int n, int mix, int b) {
    constexpr int A = 12 / (1 + NP) > 2 ? 12 / (1 + NP) : 2;  // chunks in flight
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (b >= mix) {
        const int p = b - mix;
        auto &part = sm.part;
        x += (size_t)p * n;
        float s = 0.f;
#pragma unroll 40
        for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(x[i], x[i], s);
        s = warp_sum(s);
        if (lane == 0) part[warp] = s;
        __syncthreads();
        if (threadIdx.x == 0) {
            float t = 0.f;
            for (int w = 0; w < (int)blockDim.x / 32; w++) t += part[w];
            g_hc_part[p * 65 + mix] = t;
        }
        return;
    }
    const int m = b;
    auto &sf = sm.sf;
    auto &sx = sm.sx;
    const float4 *f4 = (const float4 *)(fn + (size_t)m * n), *x4 = (const float4 *)x;
    const int n4 = n / 4;
    float4 rf[A], rx[A][NP];
    auto load = [&](int d, int c4) {
        const int i = c4 + threadIdx.x;  // kHcChunk / 4 == blockDim.x: one float4 of each per thread
        if (i < n4) {
            rf[d] = f4[i];
#pragma unroll
            for (int p = 0; p < NP; p++) rx[d][p] = x4[(size_t)p * n4 + i];
        }
    };
#pragma unroll
    for (int d = 0; d < A; d++) load(d, d * kHcChunk / 4);
    float a = 0.f;
    for (int c0 = 0; c0 < n; c0 += A * kHcChunk) {
#pragma unroll
        for (int d = 0; d < A; d++) {
            const int cc = c0 + d * kHcChunk;
            if (cc >= n) break;
            __syncthreads();
            sf[threadIdx.x] = rf[d];
#pragma unroll
            for (int p = 0; p < NP; p++) sx[p][threadIdx.x] = rx[d][p];
            __syncthreads();
            load(d, (cc + A * kHcChunk) / 4);
            if (warp < NP) {
                const float *pf = (const float *)sf, *px = (const float *)sx[warp];
                const int cnt = min(kHcChunk, n - cc);
#pragma unroll 16
                for (int i = lane; i < cnt; i += 32) a = fmaf(pf[i], px[i], a);
            }
        }
    }
    if (warp < NP) {
        a = warp_sum(a);
        if (lane == 0) g_hc_part[warp * 65 + m] = a;
    }
}

template <int NP>
__global__ void __launch_bounds__(256) k_hc_dot_pos(const float *x, const float *fn, int n, int mix) {
    pdl_wait();
    __shared__ HcSmem<NP> sm;
    hc_dot_block<NP>(sm, x, fn, n, mix, blockIdx.x);
}

// generic: deepseek
// stbl_lens_pre: rows 0 .. hc - 1 of fn (row hc: the sum of squares) dotted with each position's x, block (c, r) over column
// chunk c of kLensCh, into g_lens_part[position][r][c].
constexpr int kLensCh = 32;
// generic: deepseek
__device__ float g_lens_part[8 * 5 * kLensCh];
// generic: deepseek
__global__ void __launch_bounds__(256) k_lens_dot(const float *x, const float *fn, int n, int hc, int np) {
    pdl_wait();
    const int r = blockIdx.y, len = n / kLensCh, c0 = blockIdx.x * len, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const float *f = fn + (size_t)r * n;
    float a[8] = {};
    for (int i = c0 + threadIdx.x; i < c0 + len; i += blockDim.x) {
        const float w = r < hc ? f[i] : 0.f;
#pragma unroll
        for (int p = 0; p < 8; p++)
            if (p < np) {
                const float v = x[(size_t)p * n + i];
                a[p] = fmaf(r < hc ? w : v, v, a[p]);
            }
    }
    __shared__ float part[8][8];
#pragma unroll
    for (int p = 0; p < 8; p++) {
        const float s = warp_sum(a[p]);
        if (lane == 0) part[warp][p] = s;
    }
    __syncthreads();
    if ((int)threadIdx.x < np) {
        float t = 0.f;
        for (int w = 0; w < 8; w++) t += part[w][threadIdx.x];
        g_lens_part[(threadIdx.x * 5 + r) * kLensCh + blockIdx.x] = t;
    }
}
// generic: deepseek
__global__ void k_lens_pre(float *pre, const float *scale, const float *base, int n, int hc, int np, float norm_eps,
                           float hc_eps) {
    pdl_wait();
    const int t = threadIdx.x;
    if (t >= np * hc) return;
    const int p = t / hc, k = t % hc;
    const float *d = g_lens_part + (size_t)(p * 5 + k) * kLensCh, *q = g_lens_part + (size_t)(p * 5 + hc) * kLensCh;
    float a = 0.f, s = 0.f;
    for (int c = 0; c < kLensCh; c++) a += d[c], s += q[c];
    const float sq = rsqrtf(s / n + norm_eps);
    pre[p * hc + k] = 1.f / (1.f + expf(-(a * sq * scale[0] + base[k]))) + hc_eps;
}

// k_hc_mixes's arithmetic for one position by one warp from mixes (its dot products and sum of squares): lane j * hc + k
// holds comb[j][k] and gathers its row or column by shuffles, adding in index order like the serial loops of the
// reference. HC: hc known at compile time (0: hc_rt), so the shuffles of a sum go out together.
template <int HC>
__device__ __forceinline__ void hc_sinkhorn_warp(float *pre, float *post, float *comb, const float *mixes, const float *scale,
                                                 const float *base, int hc_rt, int dim, int iters, float norm_eps, float hc_eps) {
    const int hc = HC ? HC : hc_rt, n = hc * dim, mix = (2 + hc) * hc;
    const int lane = threadIdx.x & 31, j = lane / hc, k = lane % hc;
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

__global__ void k_hc_mixes(float *pre, float *post, float *comb, const float *scale, const float *base, int hc,
                           int dim, int iters, float norm_eps, float hc_eps) {
    pdl_wait();
    pre += blockIdx.x * hc, post += blockIdx.x * hc, comb += blockIdx.x * hc * hc;
    const int mix = (2 + hc) * hc;
    __shared__ float mixes[65];
    if ((int)threadIdx.x <= mix) mixes[threadIdx.x] = g_hc_part[blockIdx.x * 65 + threadIdx.x];
    __syncthreads();
    if (threadIdx.x >= 32) return;  // one warp from here
    hc_sinkhorn_warp<0>(pre, post, comb, mixes, scale, base, hc, dim, iters, norm_eps, hc_eps);
}

// hc_pre: out[d] = bf16(sum_j pre[j] * x[j][d]). Like torch: each product rounded, summed in j order
// (no FMA contraction), so the result matches the reference bit for bit.
__global__ void k_hc_pre(float *out, const float *x, const float *pre, int hc, int dim) {
    pdl_wait();
    out += (size_t)blockIdx.y * dim, x += (size_t)blockIdx.y * hc * dim, pre += blockIdx.y * hc;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float s = 0.f;
    for (int j = 0; j < hc; j++) s = __fadd_rn(s, __fmul_rn(pre[j], x[(size_t)j * dim + d]));
    out[d] = bf16r(s);
}

// hc_post: out[j][d] = bf16(post[j] * x[d] + sum_i comb[i][j] * res[i][d]), rounded step by step like
// torch (see hc_pre).
__global__ void k_hc_post(float *out, const float *x, const float *res, const float *post, const float *comb,
                          int hc, int dim) {
    pdl_wait();
    const size_t p = blockIdx.y;
    out += p * hc * dim, x += p * dim, res += p * hc * dim, post += p * hc, comb += p * hc * hc;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hc * dim) return;
    const int j = i / dim, d = i % dim;
    float s = 0.f;
    for (int a = 0; a < hc; a++) s = __fadd_rn(s, __fmul_rn(comb[a * hc + j], res[(size_t)a * dim + d]));
    out[i] = bf16r(__fadd_rn(__fmul_rn(post[j], x[d]), s));
}
