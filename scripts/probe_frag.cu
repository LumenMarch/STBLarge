// Does the GPU's read rate depend on where in memory a buffer landed (the size of the free physical blocks it was carved
// from)? A stand-alone probe, run alone on the machine (it uses the GPU; no root needed). Three parts:
//   1. blocks: the 16-byte streaming read of scripts/probe_bw.cu (strided, __ldcs, 256 threads) over 3 x 1 GiB cudaMalloc
//      buffers rotated, for 96 .. 1536 blocks; the best of 6 launches.
//   2. ring: one 8 GiB cudaMalloc read in 256 MiB chunks (each far larger than the L2, so cold), 3 rounds; each chunk's best
//      rate: the spread over the places of one big allocation.
//   3. small: COUNT x SIZE separate cudaMallocs (default 512 x 8 MiB, as the engine's per-tensor weights), each read alone right
//      after a 96 MiB L2 flush (median of 5, the launch's own cost taken out): the rate by allocation order.
// /proc/buddyinfo is printed before the allocations and after each part.
// usage: probe_frag [COUNT [SIZE_MIB]]     build: nvcc -O2 -std=c++17 -arch=sm_121 probe_frag.cu -o probe_frag
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <vector>

__global__ void k_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    const size_t step = (size_t)gridDim.x * blockDim.x;
#pragma unroll 8
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += step) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

static unsigned *g_out;
static cudaEvent_t g_a, g_b;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));   \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

static double ms_read(const void *p, size_t bytes, int blocks) {  // one launch, event-timed
    CK(cudaEventRecord(g_a));
    k_read<<<blocks, 256>>>((const uint4 *)p, bytes / 16, g_out);
    CK(cudaEventRecord(g_b));
    CK(cudaEventSynchronize(g_b));
    float t;
    CK(cudaEventElapsedTime(&t, g_a, g_b));
    return t;
}

static void buddy(const char *when) {
    printf("buddyinfo %s:\n", when);
    FILE *f = fopen("/proc/buddyinfo", "r");
    char l[512];
    while (f && fgets(l, sizeof l, f)) printf("  %s", l);
    if (f) fclose(f);
    fflush(stdout);
}

static void dist(const char *what, std::vector<double> g) {
    std::sort(g.begin(), g.end());
    if (g.empty()) return;
    printf("%s: n %zu  min %.1f  p10 %.1f  median %.1f  p90 %.1f  max %.1f GB/s\n", what, g.size(), g.front(), g[g.size() / 10],
           g[g.size() / 2], g[g.size() * 9 / 10], g.back());
}

int main(int argc, char **argv) {
    const int count = argc > 1 ? atoi(argv[1]) : 512;
    const size_t small = (size_t)(argc > 2 ? atoi(argv[2]) : 8) << 20;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    printf("probe_frag: %s, %d SMs, L2 %d MiB\n", pr.name, pr.multiProcessorCount, pr.l2CacheSize >> 20);
    CK(cudaMalloc(&g_out, 4));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    buddy("before the probe's allocations");

    // ---- 1. blocks ----
    const size_t gib = (size_t)1 << 30;
    void *b3[3];
    for (void *&p : b3) {
        CK(cudaMalloc(&p, gib));
        CK(cudaMemset(p, 1, gib));
    }
    for (int blocks : {96, 144, 192, 288, 384, 576, 768, 1536}) {
        double best = 0;
        for (int r = 0; r < 6; r++) best = std::max(best, gib / (ms_read(b3[r % 3], gib, blocks) * 1e-3) / 1e9);
        printf("blocks %d x 256 threads, 3 x 1 GiB rotated: %.1f GB/s\n", blocks, best);
        fflush(stdout);
    }
    buddy("after part 1 (3 x 1 GiB)");

    // ---- 2. ring ----
    const size_t ring = 8 * gib, chunk = (size_t)256 << 20;
    void *rp;
    CK(cudaMalloc(&rp, ring));
    CK(cudaMemset(rp, 1, ring));
    const int nc = (int)(ring / chunk);
    std::vector<double> best(nc, 0);
    for (int round = 0; round < 3; round++)
        for (int c = 0; c < nc; c++)
            best[c] = std::max(best[c], chunk / (ms_read((uint8_t *)rp + c * chunk, chunk, 4 * pr.multiProcessorCount) * 1e-3) / 1e9);
    printf("ring 8 GiB in %d chunks of 256 MiB (each chunk's best of 3 rounds):", nc);
    for (double g : best) printf(" %.1f", g);
    printf("\n");
    dist("ring chunks", best);
    {
        double t = 0;
        for (int c = 0; c < nc; c++) t += ms_read((uint8_t *)rp + c * chunk, chunk, 4 * pr.multiProcessorCount);
        printf("ring 8 GiB one round in chunk order: %.1f GB/s\n", ring / (t * 1e-3) / 1e9);
    }
    buddy("after part 2 (8 GiB)");
    CK(cudaFree(rp));

    // ---- 3. small allocations, by order ----
    void *flush;
    const size_t fb = (size_t)96 << 20;
    CK(cudaMalloc(&flush, fb + 4096));
    std::vector<void *> sp(count);
    for (void *&p : sp) {
        CK(cudaMalloc(&p, small));
        CK(cudaMemset(p, 1, small));
    }
    const int blocks = 4 * pr.multiProcessorCount;
    auto cold = [&](const void *p, size_t bytes) {
        std::vector<double> t;
        for (int r = 0; r < 5; r++) {
            ms_read(flush, fb, blocks);
            t.push_back(ms_read(p, bytes, blocks));
        }
        std::sort(t.begin(), t.end());
        return t[2];
    };
    const double base = cold((uint8_t *)flush + fb, 4096);
    std::vector<double> g;
    printf("small: %d x %zu MiB cudaMallocs, cold reads (launch cost %.2f us taken out), by allocation order:\n", count, small >> 20,
           base * 1e3);
    for (int i = 0; i < count; i++) {
        g.push_back(small / ((cold(sp[i], small) - base) * 1e-3) / 1e9);
        printf(" %d:%.1f", i, g.back());
        if (i % 16 == 15) printf("\n");
    }
    printf("\n");
    for (int q = 0; q < 4; q++)
        dist(q == 0 ? "small, first quarter" : q == 1 ? "small, second quarter" : q == 2 ? "small, third quarter" : "small, last quarter",
             std::vector<double>(g.begin() + q * count / 4, g.begin() + (q + 1) * count / 4));
    dist("small, all", g);
    buddy("after part 3");
    return 0;
}
