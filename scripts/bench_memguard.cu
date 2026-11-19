// STBL_MEMGUARD's micro-benchmark: what unmapping and mapping bands of host NUMA memory (cuMemCreate on the host NUMA
// node, as STBL_DIRECT_SLOT's expert cache) costs, and whether it gets in the way of kernels, PDL chains and CUDA graph
// replays. Run alone on the machine (it uses the GPU and up to GiB + 1 of memory).
//
// usage: bench_memguard [GiB=16] [band MiB=128] [bands to cycle=32]
//   A  one mapping of GiB against bands of band MiB: set-up time, the CPU mappings (/proc/self/maps lines), the GPU's
//      streaming read bandwidth over all of it (16-byte loads, best of 5)
//   B  idle: cuMemUnmap per band (the handle released at map time: the memory goes with the mapping) and cuMemCreate +
//      cuMemMap + cuMemSetAccess + cuMemRelease per band, median / max in us; MemFree before / after unmapping
//   C  implicit synchronisation: a kernel reading band 0 for about 100 ms on a non-blocking stream; while it runs, the host
//      unmaps / maps another band: the host call's time, and the kernel's time against a run without (if a call waited for
//      the kernel, its time is about the kernel's rest)
//   D  a CUDA graph of 64 PDL-chained kernels (programmatic stream serialization, each waits on the one before and adds 1):
//      replay time alone; with an unmap + map of another band between replays (no synchronisation); with an unmap + map
//      while a replay is in flight; and the chain's count checked after every replay (PDL order kept)
// Prints "bench ..." lines; exit 1 on a CUDA error or a wrong count.
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <string>
#include <tuple>
#include <vector>

#define CK(x)                                                                                 \
    do {                                                                                      \
        cudaError_t e_ = (x);                                                                 \
        if (e_ != cudaSuccess) fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)), exit(1); \
    } while (0)
#define CU(x)                                                          \
    do {                                                               \
        CUresult r_ = (x);                                             \
        if (r_ != CUDA_SUCCESS) fprintf(stderr, "%s: %d\n", #x, (int)r_), exit(1); \
    } while (0)

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static long long meminfo(const char *name) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    long long v = -1;
    while (f && fgets(line, sizeof line, f))
        if (!strncmp(line, name, strlen(name)) && line[strlen(name)] == ':') v = atoll(line + strlen(name) + 1) * 1024;
    if (f) fclose(f);
    return v;
}

static int maps_lines() {
    FILE *f = fopen("/proc/self/maps", "r");
    int n = 0;
    for (int c; f && (c = fgetc(f)) != EOF;) n += c == '\n';
    if (f) fclose(f);
    return n;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[v.size() / 2];
}

__global__ void k_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

__global__ void k_read_reps(const uint4 *p, size_t n, int reps, unsigned *out) {
    unsigned acc = 0;
    for (int r = 0; r < reps; r++)
        for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
            const uint4 v = __ldcs(p + i);
            acc ^= v.x ^ v.y ^ v.z ^ v.w ^ r;
        }
    if (acc == 0x12345678u) *out = acc;
}

__global__ void k_step(unsigned *c, long long spin) {
    cudaGridDependencySynchronize();  // the step before has added its 1
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const long long t0 = clock64();
        while (clock64() - t0 < spin) {
        }
        atomicAdd(c, 1u);
    }
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
}

struct Host {
    CUmemAllocationProp prop = {};
    CUmemAccessDesc ad[2] = {};
    size_t gran = 0;
    Host() {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, prop.location.id = 0;
        CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        ad[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE, ad[0].location.id = 0, ad[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ad[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA, ad[1].location.id = 0, ad[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    }
    // maps [at, at + len) of the reserved range: one handle, released at once (freed with the mapping)
    void map(CUdeviceptr base, size_t at, size_t len) {
        CUmemGenericAllocationHandle h;
        CU(cuMemCreate(&h, len, &prop, 0));
        CU(cuMemMap(base + at, len, 0, h, 0));
        CU(cuMemRelease(h));
        CU(cuMemSetAccess(base + at, len, ad, 2));
    }
};

static double read_bw(CUdeviceptr p, size_t bytes, unsigned *out) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double best = 0;
    for (int r = 0; r < 5; r++) {
        CK(cudaEventRecord(a));
        k_read<<<48 * 8, 512>>>((const uint4 *)p, bytes / 16, out);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::max(best, bytes / (ms * 1e-3) / 1e9);
    }
    return best;
}

int main(int argc, char **argv) {
    const double gib = argc > 1 ? atof(argv[1]) : 16;
    const size_t band_req = (size_t)(argc > 2 ? atoi(argv[2]) : 128) << 20;
    const int cycle = argc > 3 ? atoi(argv[3]) : 32;
    CK(cudaSetDevice(0));
    CU(cuInit(0));
    CK(cudaFree(0));
    Host H;
    const size_t band = std::max(H.gran, band_req / H.gran * H.gran);
    const size_t total = ((size_t)(gib * (1ull << 30)) + band - 1) / band * band;
    const int nb = (int)(total / band);
    unsigned *out;
    CK(cudaMalloc(&out, 4));
    printf("bench granularity %zu, band %zu MiB, total %.2f GiB, %d bands\n", H.gran, band >> 20, total / double(1ull << 30), nb);

    // A: one mapping
    {
        const int l0 = maps_lines();
        double t = now();
        CUdeviceptr p;
        CU(cuMemAddressReserve(&p, total, H.gran, 0, 0));
        H.map(p, 0, total);
        t = now() - t;
        const int l1 = maps_lines();
        const double bw = read_bw(p, total, out);
        printf("bench A one mapping: set-up %.3f s, maps lines +%d, read %.1f GB/s\n", t, l1 - l0, bw);
        CU(cuMemUnmap(p, total));
        CU(cuMemAddressFree(p, total));
    }
    // A: bands
    CUdeviceptr base;
    CU(cuMemAddressReserve(&base, total, H.gran, 0, 0));
    {
        const int l0 = maps_lines();
        double t = now();
        for (int b = 0; b < nb; b++) H.map(base, (size_t)b * band, band);
        t = now() - t;
        const int l1 = maps_lines();
        const double bw = read_bw(base, total, out);
        printf("bench A bands: set-up %.3f s (%.0f us a band), maps lines +%d, read %.1f GB/s\n", t, t * 1e6 / nb, l1 - l0, bw);
    }
    // B: idle unmap / map
    {
        const int k = std::min(cycle, nb - 1);
        std::vector<double> tu, tm;
        const long long f0 = meminfo("MemFree");
        for (int i = 0; i < k; i++) {
            const double t = now();
            CU(cuMemUnmap(base + (size_t)(nb - 1 - i) * band, band));
            tu.push_back((now() - t) * 1e6);
        }
        const long long f1 = meminfo("MemFree");
        for (int i = 0; i < k; i++) {
            const double t = now();
            H.map(base, (size_t)(nb - 1 - i) * band, band);
            tm.push_back((now() - t) * 1e6);
        }
        const long long f2 = meminfo("MemFree");
        printf("bench B idle: unmap median %.0f us max %.0f us; map median %.0f us max %.0f us (%d bands); MemFree %+.2f GiB after "
               "unmapping %.2f GiB, %+.2f GiB after mapping again\n", median(tu), *std::max_element(tu.begin(), tu.end()),
               median(tm), *std::max_element(tm.begin(), tm.end()), k, (f1 - f0) / double(1ull << 30),
               k * band / double(1ull << 30), (f2 - f1) / double(1ull << 30));
        printf("bench B read after the cycle: %.1f GB/s\n", read_bw(base, total, out));
    }
    // C: implicit synchronisation with a running kernel
    {
        cudaStream_t s1;
        CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        const int reps = std::max(1, (int)(0.1 * 230e9 / band));  // about 100 ms at 230 GB/s
        auto kernel = [&](int what) {  // 0 alone, 1 an unmap while it runs, 2 a map while it runs (the band unmapped first)
            const size_t at = (size_t)(nb - 1) * band;
            if (what == 2) CU(cuMemUnmap(base + at, band));
            CK(cudaEventRecord(a, s1));
            k_read_reps<<<48 * 8, 512, 0, s1>>>((const uint4 *)base, band / 16, reps, out);
            CK(cudaEventRecord(b, s1));
            double host = 0;
            const double t = now();
            while (cudaEventQuery(a) == cudaErrorNotReady) {
            }
            const double started = now();
            if (what == 1) CU(cuMemUnmap(base + at, band));
            if (what == 2) H.map(base, at, band);
            host = (now() - started) * 1e3;
            const bool still = cudaEventQuery(b) == cudaErrorNotReady;
            CK(cudaEventSynchronize(b));
            const double whole = (now() - t) * 1e3;
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (what == 1) H.map(base, at, band);
            return std::make_tuple((double)ms, host, still, whole);
        };
        kernel(0);
        for (int what = 0; what < 3; what++) {
            std::vector<double> ks, hs;
            int still = 0;
            for (int r = 0; r < 5; r++) {
                auto [k, h, s, w] = kernel(what);
                ks.push_back(k), hs.push_back(h), still += s;
            }
            static const char *const names[] = {"alone", "cuMemUnmap while it runs", "cuMemCreate + map while it runs"};
            printf("bench C %s: kernel %.2f ms (median of 5), host call %.3f ms, kernel still running after the call %d / 5\n",
                   names[what], median(ks), median(hs), still);
        }
        CK(cudaStreamDestroy(s1));
    }
    // D: a graph of PDL-chained kernels
    {
        cudaStream_t st;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        unsigned *cnt;
        CK(cudaMalloc(&cnt, 4));
        CK(cudaMemset(cnt, 0, 4));
        const int K = 64;
        const long long spin = 2000 * 50;  // about 50 us at 2 GHz
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(1), cfg.blockDim = dim3(128), cfg.stream = st, cfg.attrs = at, cfg.numAttrs = 1;
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < K; i++) CK(cudaLaunchKernelEx(&cfg, k_step, cnt, spin));
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        unsigned expect = 0;
        bool count_ok = true;
        const size_t at_band = (size_t)(nb - 1) * band;
        auto replay = [&](int mode) {  // 0 alone, 1 unmap + map before it (no sync), 2 unmap + map while it is in flight
            if (mode == 1) {
                CU(cuMemUnmap(base + at_band, band));
                H.map(base, at_band, band);
            }
            CK(cudaEventRecord(a, st));
            CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(b, st));
            double host = 0;
            if (mode == 2) {
                const double t = now();
                CU(cuMemUnmap(base + at_band, band));
                H.map(base, at_band, band);
                host = (now() - t) * 1e3;
            }
            CK(cudaEventSynchronize(b));
            float ms;
            CK(cudaEventElapsedTime(&ms, a, b));
            expect += K;
            unsigned got;
            CK(cudaMemcpy(&got, cnt, 4, cudaMemcpyDeviceToHost));
            count_ok &= got == expect;
            return std::make_pair((double)ms, host);
        };
        for (int i = 0; i < 5; i++) replay(0);
        for (int mode = 0; mode < 3; mode++) {
            std::vector<double> ms, hs;
            double first = 0;
            for (int r = 0; r < 50; r++) {
                auto [m, h] = replay(mode);
                if (!r) first = m;
                ms.push_back(m), hs.push_back(h);
            }
            static const char *const names[] = {"alone", "unmap + map between replays", "unmap + map during a replay"};
            printf("bench D %s: replay %.3f ms median, %.3f ms max, first %.3f ms; host unmap + map during it %.3f ms\n", names[mode],
                   median(ms), *std::max_element(ms.begin(), ms.end()), first, median(hs));
        }
        printf("bench D PDL chain count %s (%u)\n", count_ok ? "right after every replay" : "WRONG", expect);
        if (!count_ok) return 1;
    }
    for (int b = 0; b < nb; b++) CU(cuMemUnmap(base + (size_t)b * band, band));
    CU(cuMemAddressFree(base, total));
    printf("bench done\n");
    return 0;
}
