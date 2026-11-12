// Read bandwidth ceiling of the GPU on data much larger than L2, and how the memory is mapped (huge pages).
//
// usage: probe_bw FILE [GiB per buffer = 2]   (run alone on the machine: it uses the GPU and, for the traffic rows, reads the SSD)
// 3 buffers per memory kind, rotated between launches. Sweeps: threads per block x blocks, bytes per load (4 / 8 / 16),
// __ldcs against plain loads, access pattern (strided: thread t reads element t, t + T, ...: a warp's loads are
// consecutive, as the GEMV kernels read; chunk: each thread its own contiguous range; block: each block its own range,
// strided inside), memory kind (cudaMalloc, cudaMallocHost, aligned_alloc + MADV_HUGEPAGE + cudaHostRegister, the same
// with MADV_NOHUGEPAGE), and the best pattern beside concurrent traffic: O_DIRECT reads of FILE into pinned memory
// (ssd), those plus their copy to device memory on another stream (ssd+copy), and device-to-device copies alone (copy).
// Prints /proc/self/smaps_rollup's huge page lines and the kernel's THP mode (read only).
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

template <class T> __device__ __forceinline__ unsigned fold(T v);
template <> __device__ __forceinline__ unsigned fold(unsigned v) { return v; }
template <> __device__ __forceinline__ unsigned fold(uint2 v) { return v.x ^ v.y; }
template <> __device__ __forceinline__ unsigned fold(uint4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

// pattern 0 strided over the grid, 1 one contiguous range per thread, 2 one range per block (strided inside)
template <class T, int CS, int PAT>
__global__ void k_read(const T *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    const size_t threads = (size_t)gridDim.x * blockDim.x, g = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (PAT == 0) {
#pragma unroll 8
        for (size_t i = g; i < n; i += threads) acc ^= fold(CS ? __ldcs(p + i) : p[i]);
    } else if (PAT == 1) {
        const size_t per = n / threads;
#pragma unroll 8
        for (size_t i = g * per; i < (g + 1) * per; i++) acc ^= fold(CS ? __ldcs(p + i) : p[i]);
    } else {
        const size_t per = n / gridDim.x, b0 = blockIdx.x * per;
#pragma unroll 8
        for (size_t i = b0 + threadIdx.x; i < b0 + per; i += blockDim.x) acc ^= fold(CS ? __ldcs(p + i) : p[i]);
    }
    if (acc == 0x12345678u) *out = acc;
}

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void smaps(const char *what) {
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    char l[256];
    long rss = 0, anon = 0, shm = 0, file = 0;
    while (f && fgets(l, sizeof l, f)) {
        sscanf(l, "Rss: %ld", &rss), sscanf(l, "AnonHugePages: %ld", &anon), sscanf(l, "ShmemPmdMapped: %ld", &shm);
        sscanf(l, "FilePmdMapped: %ld", &file);
    }
    if (f) fclose(f);
    printf("smaps after %s: Rss %ld MiB, AnonHugePages %ld MiB, ShmemPmdMapped %ld MiB, FilePmdMapped %ld MiB\n", what, rss >> 10,
           anon >> 10, shm >> 10, file >> 10);
}

// the mappings of at least 256 MiB with their huge page lines (which mapping a buffer landed in, and its page size)
static void big_maps() {
    FILE *f = fopen("/proc/self/smaps", "r");
    char l[512], head[512] = "";
    long size = 0, kps = 0, anon = 0, rss = 0;
    auto flush = [&] {
        if (size >= 256 * 1024) printf("  map %s    Size %ld MiB Rss %ld MiB KernelPageSize %ld kB AnonHugePages %ld MiB\n", head, size >> 10, rss >> 10, kps, anon >> 10);
    };
    while (f && fgets(l, sizeof l, f)) {
        unsigned long a, b;
        if (sscanf(l, "%lx-%lx ", &a, &b) == 2 && strchr(l, '-') && l[0] != ' ' && !strstr(l, "kB")) {
            flush();
            l[strcspn(l, "\n")] = 0;
            strcpy(head, l), size = kps = anon = rss = 0;
        }
        sscanf(l, "Size: %ld", &size), sscanf(l, "KernelPageSize: %ld", &kps), sscanf(l, "AnonHugePages: %ld", &anon), sscanf(l, "Rss: %ld", &rss);
    }
    flush();
    if (f) fclose(f);
}

struct Bufs {
    const char *kind;
    void *p[3];
};

static unsigned *g_out;
static size_t g_bytes;
static int g_sms;

template <class T, int CS, int PAT>
static double bw(const Bufs &b, int blocks, int threads, int reps = 6) {
    const size_t n = g_bytes / sizeof(T);
    double best = 0;
    for (int r = 0; r < reps; r++) {
        cudaDeviceSynchronize();
        const double t0 = now();
        k_read<T, CS, PAT><<<blocks, threads>>>((const T *)b.p[r % 3], n, g_out);
        cudaDeviceSynchronize();
        best = std::max(best, g_bytes / (now() - t0) / 1e9);
    }
    return best;
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: probe_bw FILE [GiB]\n"), 2;
    g_bytes = (size_t)((argc > 2 ? atof(argv[2]) : 2) * (1ull << 30));
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    g_sms = pr.multiProcessorCount;
    printf("probe_bw: %s, %d SMs, L2 %d MiB, %.1f GiB per buffer x 3\n", pr.name, g_sms, pr.l2CacheSize >> 20, g_bytes / 1073741824.0);
    for (const char *f : {"/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/defrag"}) {
        char l[128] = "";
        if (FILE *h = fopen(f, "r")) { fgets(l, sizeof l, h), fclose(h); }
        printf("%s: %s", f, l);
    }
    cudaMalloc(&g_out, 4);
    smaps("start");
    std::vector<Bufs> kinds;
    {
        Bufs b{"cudaMalloc"};
        for (auto &p : b.p) { if (cudaMalloc(&p, g_bytes) != cudaSuccess) return puts("cudaMalloc failed"), 1; cudaMemset(p, 1, g_bytes); }
        cudaDeviceSynchronize();
        kinds.push_back(b), smaps("3 x cudaMalloc + memset");
    }
    {
        Bufs b{"cudaMallocHost"};
        for (auto &p : b.p) { if (cudaMallocHost(&p, g_bytes) != cudaSuccess) return puts("cudaMallocHost failed"), 1; memset(p, 1, g_bytes); }
        kinds.push_back(b), smaps("3 x cudaMallocHost + memset");
    }
    for (int huge = 1; huge >= 0; huge--) {
        Bufs b{huge ? "registered+MADV_HUGEPAGE" : "registered+MADV_NOHUGEPAGE"};
        bool ok = true;
        for (auto &p : b.p) {
            p = aligned_alloc(2 << 20, g_bytes);
            const int e = madvise(p, g_bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
            memset(p, 1, g_bytes);
            const cudaError_t r = cudaHostRegister(p, g_bytes, cudaHostRegisterDefault);
            if (e || r != cudaSuccess) printf("%s: madvise %d, cudaHostRegister %s\n", b.kind, e, cudaGetErrorString(r)), ok = false;
        }
        smaps(b.kind);
        if (ok) kinds.push_back(b);
    }
    big_maps();

    const Bufs &dev = kinds[0];
    printf("\n1. grid (cudaMalloc, 16-byte __ldcs, strided): GB/s by threads per block (rows) and blocks (columns, x SMs)\n      ");
    const int mult[] = {1, 2, 3, 4, 6, 8, 16};
    for (int m : mult) printf("%7dx", m);
    double top = 0;
    int tb = 0, tt = 0;
    for (int th : {64, 128, 256, 512, 1024}) {
        printf("\n  %4d", th);
        for (int m : mult) {
            const double v = bw<uint4, 1, 0>(dev, g_sms * m, th, 4);
            printf("  %6.1f", v);
            if (v > top) top = v, tb = g_sms * m, tt = th;
        }
    }
    printf("\n  best %.1f GB/s at %d blocks x %d threads\n", top, tb, tt);
    printf("\n2. load width / __ldcs / pattern at %d x %d (cudaMalloc): GB/s\n", tb, tt);
#define ROW(T, name)                                                                                                        \
    printf("  %-8s ldcs strided %6.1f  chunk %6.1f  block %6.1f | plain strided %6.1f  chunk %6.1f  block %6.1f\n", name,     \
           bw<T, 1, 0>(dev, tb, tt), bw<T, 1, 1>(dev, tb, tt), bw<T, 1, 2>(dev, tb, tt), bw<T, 0, 0>(dev, tb, tt),          \
           bw<T, 0, 1>(dev, tb, tt), bw<T, 0, 2>(dev, tb, tt));
    ROW(unsigned, "4-byte") ROW(uint2, "8-byte") ROW(uint4, "16-byte")
    printf("  the GEMV kernels' shape (256 threads, 16-byte, strided, blocks = rows / 8 e.g. 640): ldcs %.1f plain %.1f\n",
           bw<uint4, 1, 0>(dev, 640, 256), bw<uint4, 0, 0>(dev, 640, 256));
    printf("\n3. memory kind at %d x %d, 16-byte __ldcs strided / chunk: GB/s\n", tb, tt);
    for (const Bufs &b : kinds) printf("  %-28s %6.1f / %6.1f\n", b.kind, bw<uint4, 1, 0>(b, tb, tt), bw<uint4, 1, 1>(b, tb, tt));

    printf("\n4. beside traffic (cudaMalloc, %d x %d, 16-byte __ldcs strided): GB/s read, with the traffic's own rate\n", tb, tt);
    const int fd = open(argv[1], O_RDONLY | O_DIRECT);
    const size_t fsz = fd >= 0 ? (size_t)lseek(fd, 0, SEEK_END) : 0, piece = 8 << 20;
    cudaStream_t s2;
    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    for (int mode = 0; mode < 4; mode++) {  // 0 none, 1 ssd, 2 ssd + copy, 3 device-to-device copy
        if ((mode == 1 || mode == 2) && fsz < 64 * piece) continue;
        std::atomic<bool> stop{false};
        std::atomic<size_t> moved{0};
        std::vector<std::thread> th;
        const int nt = mode == 3 ? 1 : mode ? 4 : 0;
        for (int t = 0; t < nt; t++)
            th.emplace_back([&, t] {
                void *pin, *d;
                cudaMallocHost(&pin, piece), cudaMalloc(&d, 64 * piece);
                cudaStream_t s;
                cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
                for (size_t i = t; !stop; i += 4) {
                    if (mode == 3) {
                        cudaMemcpyAsync((char *)d + (i / 4 % 32) * piece, (char *)dev.p[2] + (i % 64) * piece, piece, cudaMemcpyDeviceToDevice, s);
                    } else {
                        if (pread(fd, pin, piece, (i * piece) % (fsz - piece) / 4096 * 4096) != (ssize_t)piece) break;
                        if (mode == 2) cudaMemcpyAsync((char *)d + (i / 4 % 64) * piece, pin, piece, cudaMemcpyHostToDevice, s);
                    }
                    if (mode >= 2) cudaStreamSynchronize(s);
                    moved += piece;
                }
                cudaFreeHost(pin), cudaFree(d);
            });
        if (nt) usleep(300000);
        const size_t m0 = moved;
        const double t0 = now();
        double sum = 0;
        int cnt = 0;
        const size_t n = g_bytes / 16;
        while (now() - t0 < 3.0) {  // only buffers 0 and 1: mode 3 copies out of buffer 2
            const double a = now();
            k_read<uint4, 1, 0><<<tb, tt>>>((const uint4 *)dev.p[cnt % 2], n, g_out);
            cudaStreamSynchronize(0);
            sum += g_bytes / (now() - a) / 1e9, cnt++;
        }
        const double rate = (moved - m0) / (now() - t0) / 1e9;
        stop = true;
        for (auto &x : th) x.join();
        printf("  %-10s read %6.1f GB/s (mean of %d), traffic %5.2f GB/s\n",
               mode == 0 ? "none" : mode == 1 ? "ssd" : mode == 2 ? "ssd+copy" : "copy", sum / cnt, cnt, rate);
    }
    return 0;
}
