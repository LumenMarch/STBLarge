// Kernel seams of a chain of dependent decode GEMVs: plain stream launches, one CUDA graph, and both with
// Programmatic Dependent Launch (PDL). No model is loaded: L layers of the FP8 GEMV of k_gemv_fp8_cv<1> (same body) at
// decode shapes, x 5120 -> 8192 (40 MiB of codes) -> small elementwise kernel -> 8192 -> 5120 (40 MiB), every layer its
// own weights (far past the 24 MiB L2). PDL modes (the kernel body and its additions unchanged, only where the waits are):
//   1: cudaGridDependencySynchronize first, then trigger the next launch
//   2: the first weight chunk is loaded, then the wait, then trigger (inputs only after the wait)
//   3: as 2, but the trigger after the outputs are written
// Each variant's final output is compared bit for bit with the plain stream's; a graph captured from PDL launches
// lists its kernel-to-kernel edges by type. Reference: one GEMV over all layers' 8192 x 5120 weights at once (steady
// bandwidth), so a chain's loss over its bytes at that bandwidth is the seams plus the kernels' ramp-up and tails.
// usage: bench_pdl [layers = 8] [reps = 40]   (uses the GPU: run alone on the machine)
// Build: nvcc -O3 -std=c++17 -arch=sm_121 -o bench_pdl bench_pdl.cu
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <vector>

#define CK(x)                                                                              \
    do {                                                                                   \
        cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                           \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                       \
        }                                                                                  \
    } while (0)

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float e8m0(uint8_t s) { return __uint_as_float((uint32_t)s << 23); }
__device__ __forceinline__ float e4m3_value(uint8_t c) {
    __nv_fp8_e4m3 v;
    v.__x = c;
    return (float)v;
}

// k_gemv_fp8_cv<1> of stbl/kernels.cu, with the PDL waits of mode P around its first loads.
template <int P>
__global__ void __launch_bounds__(256, 2) k_fp8(float *y, const uint8_t *w, const uint8_t *scale, const float *x, int rows,
                                                int k, int round_out) {
    constexpr int NC = 1, NB = 16, XQ = (NC * NB * 8 + 255) / 256;
    __shared__ float ps[8][NC][33];
    __shared__ __align__(16) float xs[NC * NB * 36];
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31, h = lane / NB, li = lane % NB;
    const int rb = (blockIdx.x * 8 + warp) * 2, nblk = k / 32, rr = min(rb + h, rows - 1);
    const uint8_t *wr = w + (size_t)rr * k + 32 * li, *sr = scale + (size_t)(rr / 32) * nblk + li;
    uint4 nx[2] = {};
    uint8_t ns = 0;
    auto load = [&](int kb0) {
        if (li < nblk - kb0) {
            const uint4 *q = (const uint4 *)(wr + (size_t)kb0 * 32);
            nx[0] = __ldcs(q), nx[1] = __ldcs(q + 1), ns = sr[kb0];
        }
    };
    float4 xn[XQ];
    auto xload = [&](int kb0) {
        const int nb = min(NB, nblk - kb0);
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) xn[t] = *(const float4 *)(x + (size_t)c * k + (size_t)(kb0 + j / 8) * 32 + j % 8 * 4);
        }
    };
    float acc = 0.f;
    if constexpr (P == 0) {
        xload(0);
        load(0);
    } else if constexpr (P == 1) {
        cudaGridDependencySynchronize();
        cudaTriggerProgrammaticLaunchCompletion();
        xload(0);
        load(0);
    } else {
        load(0);
        cudaGridDependencySynchronize();
        if constexpr (P == 2) cudaTriggerProgrammaticLaunchCompletion();
        xload(0);
    }
    for (int kb0 = 0; kb0 < nblk; kb0 += NB) {
        const int nb = min(NB, nblk - kb0);
        const uint32_t wv[8] = {nx[0].x, nx[0].y, nx[0].z, nx[0].w, nx[1].x, nx[1].y, nx[1].z, nx[1].w};
        const float s = e8m0(ns);
        if (kb0 + NB < nblk) load(kb0 + NB);
        __syncthreads();
#pragma unroll
        for (int t = 0; t < XQ; t++) {
            const int i = threadIdx.x + 256 * t, c = i / (nb * 8), j = i % (nb * 8);
            if (i < NC * nb * 8) *(float4 *)&xs[(c * NB + j / 8) * 36 + j % 8 * 4] = xn[t];
        }
        if (kb0 + NB < nblk) xload(kb0 + NB);
        __syncthreads();
        if (li < nb) {
            float wf[32];
#pragma unroll
            for (int q = 0; q < 8; q++)
#pragma unroll
                for (int b = 0; b < 4; b++) wf[q * 4 + b] = e4m3_value((wv[q] >> (8 * b)) & 0xff);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const float *xb = &xs[(c * NB + li) * 36];
                float p[32];
#pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 xq = *(const float4 *)(xb + q * 4);
                    p[q * 4] = __fmul_rn(xq.x, wf[q * 4]), p[q * 4 + 1] = __fmul_rn(xq.y, wf[q * 4 + 1]);
                    p[q * 4 + 2] = __fmul_rn(xq.z, wf[q * 4 + 2]), p[q * 4 + 3] = __fmul_rn(xq.w, wf[q * 4 + 3]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                    for (int i = 0; i < o; i++) p[i] = __fadd_rn(p[i], p[i + o]);
                ps[warp][c][lane] = p[0] * s;
            }
        }
        __syncwarp();
        if (lane < 2 * NC) {
            const float *q = &ps[warp][lane % NC][lane / NC * NB];
#pragma unroll 8
            for (int bb = 0; bb < nb; bb++) acc = __fadd_rn(acc, q[bb]);
        }
    }
    const int r = rb + lane / NC;
    if (lane < 2 * NC && r < rows) y[(size_t)(lane % NC) * rows + r] = round_out ? bf16r(acc) : acc;
    if constexpr (P == 3) cudaTriggerProgrammaticLaunchCompletion();
}

// A small elementwise kernel between the GEMVs (as swiglu_q / norm): y = bf16(x * a).
template <int P>
__global__ void k_small(float *y, const float *x, float a, int n) {
    if constexpr (P != 0) cudaGridDependencySynchronize();
    if constexpr (P == 1 || P == 2) cudaTriggerProgrammaticLaunchCompletion();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16r(x[i] * a);
    if constexpr (P == 3) cudaTriggerProgrammaticLaunchCompletion();
}

__global__ void k_fill(uint8_t *p, size_t n, uint32_t seed, uint32_t mask, uint32_t base) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        p[i] = (uint8_t)(base + (h & mask));
    }
}

static const int D = 5120, F = 8192;
static int L = 8;
static std::vector<uint8_t *> w1, s1, w2, s2;  // per layer: D -> F (rows F, k D), F -> D (rows D, k F)
static float *xa, *xb, *xc;                   // x (D), mid (F), mid2 (F)

template <int P>
static void launch_fp8(cudaStream_t st, bool pdl, float *y, const uint8_t *w, const uint8_t *s, const float *x, int rows, int k) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((rows + 15) / 16), cfg.blockDim = dim3(256), cfg.stream = st, cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&cfg, k_fp8<P>, y, w, s, x, rows, k, 1));
}

template <int P>
static void launch_small(cudaStream_t st, bool pdl, float *y, const float *x, float a, int n) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((n + 255) / 256), cfg.blockDim = dim3(256), cfg.stream = st, cfg.attrs = at, cfg.numAttrs = pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&cfg, k_small<P>, y, x, a, n));
}

// The chain: per layer fp8 D -> F, [small F -> F], fp8 F -> D. The first kernel is a plain launch (its predecessor
// is outside the chain); every later one a PDL launch when pdl.
template <int P>
static void chain(cudaStream_t st, bool pdl, bool small) {
    for (int l = 0; l < L; l++) {
        launch_fp8<P>(st, pdl && l > 0, xb, w1[l], s1[l], xa, F, D);
        if (small) launch_small<P>(st, pdl, xc, xb, 0.5f, F);
        launch_fp8<P>(st, pdl, xa, w2[l], s2[l], small ? xc : xb, D, F);
    }
}

static float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    if (argc > 1) L = atoi(argv[1]);
    const int reps = argc > 2 ? atoi(argv[2]) : 40;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    int rt, drv;
    CK(cudaRuntimeGetVersion(&rt));
    CK(cudaDriverGetVersion(&drv));
    printf("bench_pdl: %s sm_%d%d, %d SMs, L2 %d MiB, runtime %d, driver %d, %d layers, %d reps\n", pr.name, pr.major, pr.minor,
           pr.multiProcessorCount, pr.l2CacheSize >> 20, rt, drv, L, reps);
    // weights: codes e4m3 without NaN (bit pattern & 0x77), scales 2^-7 .. 2^0; all layers' F x D codes contiguous
    // (the reference GEMV reads them as one matrix of L F rows)
    uint8_t *w1all, *s1all;
    CK(cudaMalloc(&w1all, (size_t)L * F * D));
    CK(cudaMalloc(&s1all, (size_t)L * F / 32 * D / 32));
    k_fill<<<1024, 256>>>(w1all, (size_t)L * F * D, 1, 0x77, 0);
    k_fill<<<256, 256>>>(s1all, (size_t)L * F / 32 * D / 32, 2, 7, 120);
    for (int l = 0; l < L; l++) {
        w1.push_back(w1all + (size_t)l * F * D), s1.push_back(s1all + (size_t)l * F / 32 * D / 32);
        uint8_t *w, *s;
        CK(cudaMalloc(&w, (size_t)D * F));
        CK(cudaMalloc(&s, (size_t)D / 32 * F / 32));
        k_fill<<<1024, 256>>>(w, (size_t)D * F, 10 + l, 0x77, 0);
        k_fill<<<64, 256>>>(s, (size_t)D / 32 * F / 32, 100 + l, 7, 120);
        w2.push_back(w), s2.push_back(s);
    }
    float *x0, *yref;
    CK(cudaMalloc(&xa, D * 4));
    CK(cudaMalloc(&x0, D * 4));
    CK(cudaMalloc(&xb, F * 4));
    CK(cudaMalloc(&xc, F * 4));
    CK(cudaMalloc(&yref, (size_t)L * F * 4));
    {
        std::vector<float> h(D);
        for (int i = 0; i < D; i++) h[i] = ((i * 7919) % 2001 - 1000) / 1000.f;
        CK(cudaMemcpy(x0, h.data(), D * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaDeviceSynchronize());
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    const double chain_bytes = 2.0 * L * ((double)F * D + (double)F / 32 * D / 32);

    // reference: one GEMV over L F rows
    float ref_us;
    {
        std::vector<float> t;
        for (int r = 0; r < reps + 3; r++) {
            CK(cudaEventRecord(a, st));
            launch_fp8<0>(st, false, yref, w1all, s1all, x0, L * F, D);
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (r >= 3) t.push_back(ms * 1000);
        }
        ref_us = median(t);
        const double bytes = (double)L * F * D + (double)L * F / 32 * D / 32;
        printf("reference one GEMV %d x %d: %.1f us, %.1f GB/s\n", L * F, D, ref_us, bytes / ref_us / 1e3);
    }
    const double bw = ((double)L * F * D + (double)L * F / 32 * D / 32) / ref_us * 1e-6;  // bytes per us... GB/s * 1e-3
    // single kernels alone (event-timed, includes one launch each)
    {
        std::vector<float> t1, t2;
        for (int r = 0; r < reps + 3; r++) {
            float ms;
            CK(cudaEventRecord(a, st));
            launch_fp8<0>(st, false, xb, w1[r % L], s1[r % L], x0, F, D);
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&ms, a, b));
            if (r >= 3) t1.push_back(ms * 1000);
            CK(cudaEventRecord(a, st));
            launch_fp8<0>(st, false, xa, w2[r % L], s2[r % L], xb, D, F);
            CK(cudaEventRecord(b, st));
            CK(cudaEventSynchronize(b));
            CK(cudaEventElapsedTime(&ms, a, b));
            if (r >= 3) t2.push_back(ms * 1000);
        }
        const double b1 = (double)F * D * (1 + 1.0 / 1024);
        printf("alone (event-timed): fp8 %dx%d %.1f us (%.1f GB/s), fp8 %dx%d %.1f us (%.1f GB/s); at the reference bandwidth %.1f us\n",
               F, D, median(t1), b1 / median(t1) / 1e3, D, F, median(t2), b1 / median(t2) / 1e3, b1 / bw / 1e6);
    }

    std::vector<float> want;
    auto result = [&]() {
        std::vector<float> h(D);
        CK(cudaMemcpy(h.data(), xa, D * 4, cudaMemcpyDeviceToHost));
        return h;
    };
    struct V {
        const char *name;
        int p;
        bool pdl, graph;
    };
    const V vs[] = {{"stream", 0, false, false},       {"stream+pdl1", 1, true, false},  {"stream+pdl2", 2, true, false},
                    {"stream+pdl3", 3, true, false},   {"graph", 0, false, true},        {"graph+pdl1", 1, true, true},
                    {"graph+pdl2", 2, true, true},     {"graph+pdl3", 3, true, true},    {"graph(pdl kernels, no attr)", 2, false, true}};
    for (int small = 0; small < 2; small++) {
        const int nk = L * (small ? 3 : 2);
        printf("\nchain: %d layers x (fp8 %dx%d%s, fp8 %dx%d) = %d kernels, %d seams, %.1f MB; at the reference bandwidth %.1f us\n",
               L, F, D, small ? ", small" : "", D, F, nk, nk - 1, chain_bytes / 1e6, chain_bytes / bw / 1e6);
        float base_us = 0;
        for (const V &v : vs) {
            auto run_chain = [&]() {
                switch (v.p) {
                    case 0: chain<0>(st, v.pdl, small); break;
                    case 1: chain<1>(st, v.pdl, small); break;
                    case 2: chain<2>(st, v.pdl, small); break;
                    default: chain<3>(st, v.pdl, small); break;
                }
            };
            cudaGraphExec_t ge = nullptr;
            int nprog = 0, nedge = 0;
            if (v.graph) {
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                run_chain();
                CK(cudaStreamEndCapture(st, &g));
                size_t ne = 0;
                CK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne));
                std::vector<cudaGraphNode_t> fr(ne), to(ne);
                std::vector<cudaGraphEdgeData> ed(ne);
                CK(cudaGraphGetEdges(g, fr.data(), to.data(), ed.data(), &ne));
                nedge = (int)ne;
                for (auto &e : ed) nprog += e.type == cudaGraphDependencyTypeProgrammatic;
                CK(cudaGraphInstantiate(&ge, g, 0));
                CK(cudaGraphDestroy(g));
            }
            std::vector<float> t;
            for (int r = 0; r < reps + 3; r++) {
                CK(cudaMemcpyAsync(xa, x0, D * 4, cudaMemcpyDeviceToDevice, st));
                CK(cudaEventRecord(a, st));
                if (ge) CK(cudaGraphLaunch(ge, st));
                else run_chain();
                CK(cudaEventRecord(b, st));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                if (r >= 3) t.push_back(ms * 1000);
            }
            CK(cudaGetLastError());
            const auto h = result();
            if (want.empty() || (!small && v.p == 0 && !v.graph && !v.pdl)) want = h;
            const bool same = memcmp(h.data(), want.data(), D * 4) == 0;
            const float us = median(t);
            if (!base_us) base_us = us;
            std::sort(t.begin(), t.end());
            printf("  %-28s %8.1f us (p10 %.1f p90 %.1f)  %6.1f GB/s  loss over bytes %6.1f us = %5.2f us/seam  vs stream %+6.2f us/seam  %s",
                   v.name, us, t[t.size() / 10], t[t.size() * 9 / 10], chain_bytes / us / 1e3, us - chain_bytes / bw / 1e6,
                   (us - chain_bytes / bw / 1e6) / (nk - 1), (us - base_us) / (nk - 1), same ? "bit-same" : "DIFFER");
            if (v.graph) printf("  edges %d, programmatic %d", nedge, nprog);
            printf("\n");
            if (ge) CK(cudaGraphExecDestroy(ge));
        }
        want.clear();
    }
    return 0;
}
