// Strictly causal CED Layer-20 Token-Peek Rank-R Bilinear + Linear Probe (ops/l20_probe.cu).
// Evaluates draft pairs j = 1..n_pairs using ONLY h_20[j-1] (mean across hc streams) and e(x_j).
// Compact INT8 weights (~696 KB at R=64, H=5120) stay L2-resident on GB10 (~12-20 us per forward).
#include "ops/common.cuh"

namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__global__ void __launch_bounds__(256)
k_l20_probe_eval(float *__restrict__ out_logits, const float *__restrict__ h, const float *__restrict__ emb,
                 const int8_t *__restrict__ A_i8, const float *__restrict__ A_sc,
                 const int8_t *__restrict__ B_i8, const float *__restrict__ B_sc,
                 const float *__restrict__ wh, const float *__restrict__ we,
                 const float *__restrict__ margins, float w_m, float bias,
                 int hc, int dim, int rank) {
    extern __shared__ float smem[];
    float *sh_h = smem;
    float *sh_e = smem + dim;
    float *sh_red = smem + 2 * dim;  // [32]: 8 slots each for h2, e2, lin, uv

    const int p = (int)blockIdx.x;  // evaluates draft x_{p+1} using h_20[p] and emb[p+1]
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    const float *hp = h + (size_t)p * hc * dim;
    const float *ep = emb + (size_t)(p + 1) * dim;
    const float inv_hc = 1.0f / (float)hc;

    float s_h2 = 0.f, s_e2 = 0.f;
    for (int c = tid; c < dim; c += 256) {
        float hm = 0.f;
#pragma unroll 4
        for (int a = 0; a < hc; a++) hm += hp[(size_t)a * dim + c];
        hm *= inv_hc;
        const float ev = ep[c];
        sh_h[c] = hm;
        sh_e[c] = ev;
        s_h2 += hm * hm;
        s_e2 += ev * ev;
    }
    s_h2 = warp_sum(s_h2);
    s_e2 = warp_sum(s_e2);
    if (lane == 0) {
        sh_red[warp] = s_h2;
        sh_red[8 + warp] = s_e2;
    }
    __syncthreads();
    if (tid == 0) {
        float th = 0.f, te = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) { th += sh_red[w]; te += sh_red[8 + w]; }
        sh_red[24] = rsqrtf(th / (float)dim + 1e-6f);
        sh_red[25] = rsqrtf(te / (float)dim + 1e-6f);
    }
    __syncthreads();

    const float inv_rh = sh_red[24], inv_re = sh_red[25];
    float s_lin = 0.f;
    for (int c = tid; c < dim; c += 256) {
        const float hn = sh_h[c] * inv_rh;
        const float en = sh_e[c] * inv_re;
        sh_h[c] = hn;
        sh_e[c] = en;
        if (wh) s_lin += wh[c] * hn;
        if (we) s_lin += we[c] * en;
    }
    s_lin = warp_sum(s_lin);
    if (lane == 0) sh_red[16 + warp] = s_lin;
    __syncthreads();

    // Rank-R INT8 bilinear <A * sh_h, B * sh_e>: 8 warps split rank rows
    float w_uv = 0.f;
    const int dim4 = dim >> 2;
    for (int r = warp; r < rank; r += 8) {
        const char4 *ar4 = (const char4 *)(A_i8 + (size_t)r * dim);
        const char4 *br4 = (const char4 *)(B_i8 + (size_t)r * dim);
        const float4 *sh_h4 = (const float4 *)sh_h;
        const float4 *sh_e4 = (const float4 *)sh_e;
        float u = 0.f, v = 0.f;
        for (int i = lane; i < dim4; i += 32) {
            const char4 a = ar4[i];
            const char4 b = br4[i];
            const float4 hv = sh_h4[i];
            const float4 ev = sh_e4[i];
            u += (float)a.x * hv.x + (float)a.y * hv.y + (float)a.z * hv.z + (float)a.w * hv.w;
            v += (float)b.x * ev.x + (float)b.y * ev.y + (float)b.z * ev.z + (float)b.w * ev.w;
        }
        u = warp_sum(u) * A_sc[r];
        v = warp_sum(v) * B_sc[r];
        if (lane == 0) w_uv += u * v;
    }
    if (lane == 0) sh_red[warp] = w_uv;
    __syncthreads();

    if (tid == 0) {
        float tot_uv = 0.f, tot_lin = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            tot_uv += sh_red[w];
            tot_lin += sh_red[16 + w];
        }
        const float m_term = margins ? (w_m * margins[p]) : 0.f;
        out_logits[p] = tot_uv + tot_lin + m_term + bias;
    }
}

__global__ void k_l20_extract_bf16(uint16_t *__restrict__ h_out, uint16_t *__restrict__ e_out,
                                   const float *__restrict__ h, const float *__restrict__ emb,
                                   int hc, int dim) {
    const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;
    const int p = (int)blockIdx.y;
    const float *hp = h + (size_t)p * hc * dim;
    float hm = 0.f;
    for (int a = 0; a < hc; a++) hm += hp[(size_t)a * dim + c];
    hm /= (float)hc;
    h_out[(size_t)p * dim + c] = f32_to_bf16_rn(hm);
    e_out[(size_t)p * dim + c] = f32_to_bf16_rn(emb[(size_t)(p + 1) * dim + c]);
}

}  // namespace

extern "C" {

void stbl_l20_probe_eval(float *out_logits, const float *h, const float *emb,
                         const int8_t *A_i8, const float *A_sc,
                         const int8_t *B_i8, const float *B_sc,
                         const float *wh, const float *we,
                         const float *margins, float w_m, float bias,
                         int hc, int dim, int rank, int n_pairs, cudaStream_t st) {
    if (n_pairs <= 0 || dim <= 0 || (dim & 3) != 0) return;
    const size_t smem = (size_t)(2 * dim + 32) * sizeof(float);
    k_l20_probe_eval<<<(unsigned)n_pairs, 256, smem, st>>>(
        out_logits, h, emb, A_i8, A_sc, B_i8, B_sc, wh, we, margins, w_m, bias, hc, dim, rank);
}

void stbl_l20_extract_bf16(uint16_t *h_out, uint16_t *e_out, const float *h, const float *emb,
                           int hc, int dim, int n_pairs, cudaStream_t st) {
    if (n_pairs <= 0 || dim <= 0) return;
    k_l20_extract_bf16<<<dim3(GRID(dim, 256), (unsigned)n_pairs), 256, 0, st>>>(h_out, e_out, h, emb, hc, dim);
}

}  // extern "C"
