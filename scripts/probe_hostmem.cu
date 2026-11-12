// Which memory can an expert read land in directly (O_DIRECT, no staging copy), and how fast do GPU kernels read it?
//
// usage: probe_hostmem FILE [GiB]   (run alone on the machine: it uses the GPU and reads the SSD)
// For each allocation kind (cudaMalloc, cudaMallocHost, aligned_alloc + cudaHostRegister, plain pageable mmap,
// cudaMallocManaged): allocation time, an O_DIRECT pread of 64 MiB from FILE into it (ok / errno, GB/s), and the GPU's
// streaming read bandwidth over the whole buffer (16-byte loads, as the expert GEMVs do), best of 5.
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

__global__ void k_read(const uint4 *p, size_t n, unsigned *out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) *out = acc;
}

__global__ void k_write(uint4 *p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = make_uint4((unsigned)i, 1, 2, 3);
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: probe_hostmem FILE [GiB]\n"), 2;
    const size_t bytes = (size_t)(argc > 2 ? atof(argv[2]) : 4) * (1ull << 30);
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    int v[8];
    cudaDeviceGetAttribute(&v[0], cudaDevAttrPageableMemoryAccess, 0);
    cudaDeviceGetAttribute(&v[1], cudaDevAttrPageableMemoryAccessUsesHostPageTables, 0);
    cudaDeviceGetAttribute(&v[2], cudaDevAttrCanUseHostPointerForRegisteredMem, 0);
    cudaDeviceGetAttribute(&v[3], cudaDevAttrDirectManagedMemAccessFromHost, 0);
    cudaDeviceGetAttribute(&v[4], cudaDevAttrConcurrentManagedAccess, 0);
    cudaDeviceGetAttribute(&v[5], cudaDevAttrHostNativeAtomicSupported, 0);
    cudaDeviceGetAttribute(&v[6], cudaDevAttrIntegrated, 0);
    cudaDeviceGetAttribute(&v[7], cudaDevAttrHostRegisterSupported, 0);
    printf("probe: %s sm_%d%d; pageableMemoryAccess %d usesHostPageTables %d hostPtrForRegistered %d directManagedFromHost %d "
           "concurrentManaged %d hostNativeAtomic %d integrated %d hostRegister %d\n",
           pr.name, pr.major, pr.minor, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
    const int fd = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0) return perror("open"), 1;
    unsigned *out;
    cudaMalloc(&out, 4);
    const char *names[] = {"cudaMalloc", "cudaMallocHost", "hostRegister", "pageable", "managed", "pageable-thp", "register-thp", "managed-pref"};
    for (int kind = 0; kind < 8; kind++) {
        void *h = nullptr, *d = nullptr;
        const double t0 = now();
        cudaError_t e = cudaSuccess;
        if (kind == 0) e = cudaMalloc(&d, bytes), h = d;
        if (kind == 1) e = cudaMallocHost(&h, bytes), d = h;
        if (kind == 2) {
            h = aligned_alloc(1 << 21, bytes);
            memset(h, 0, bytes);
            e = cudaHostRegister(h, bytes, cudaHostRegisterDefault);
            if (e == cudaSuccess) e = cudaHostGetDevicePointer(&d, h, 0);
        }
        if (kind == 3) {
            h = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            memset(h, 0, bytes);
            d = h;
        }
        if (kind == 4 || kind == 7) e = cudaMallocManaged(&d, bytes), h = d;
        if (kind == 7 && e == cudaSuccess) {
            cudaMemLocation loc{cudaMemLocationTypeDevice, 0};
            cudaMemAdvise(d, bytes, cudaMemAdviseSetPreferredLocation, loc);
            cudaMemPrefetchAsync(d, bytes, loc, 0, 0);
            e = cudaDeviceSynchronize();
        }
        if (kind == 5 || kind == 6) {  // 2 MiB transparent huge pages (THP madvise mode)
            h = mmap(nullptr, bytes + (2u << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            h = (void *)(((uintptr_t)h + (2u << 20) - 1) & ~(uintptr_t)((2u << 20) - 1));
            madvise(h, bytes, MADV_HUGEPAGE);
            memset(h, 0, bytes);
            d = h;
            if (kind == 6) {
                e = cudaHostRegister(h, bytes, cudaHostRegisterDefault);
                if (e == cudaSuccess) e = cudaHostGetDevicePointer(&d, h, 0);
            }
        }
        const double ta = now() - t0;
        if (e != cudaSuccess) {
            printf("probe: %-14s alloc failed: %s\n", names[kind], cudaGetErrorString(e));
            cudaGetLastError();
            continue;
        }
        // O_DIRECT read of 64 MiB at a 1 GiB file offset into the buffer's middle (kind 0: expected to fail)
        const size_t rb = 64ull << 20;
        const double t1 = now();
        ssize_t got = 0;
        int err = 0;
        for (int rep = 0; rep < 4 && got >= 0; rep++) {
            got = pread(fd, (char *)h + (bytes / 2 & ~((size_t)(1 << 21) - 1)) + rep * rb, rb, (off_t)(1ull << 30) + rep * rb);
            if (got < 0) err = errno;
        }
        const double tr = now() - t1;
        // the GPU writes, then reads the whole buffer; best of 5
        k_write<<<1024, 256>>>((uint4 *)d, bytes / 16);
        e = cudaDeviceSynchronize();
        double best = 1e9;
        for (int rep = 0; rep < 5 && e == cudaSuccess; rep++) {
            const double t2 = now();
            k_read<<<pr.multiProcessorCount * 8, 256>>>((const uint4 *)d, bytes / 16, out);
            e = cudaDeviceSynchronize();
            best = std::min(best, now() - t2);
        }
        // a small buffer read 50 times (the L2 / cached case: 8 MiB, as one expert part)
        double best_s = 1e9;
        for (int rep = 0; rep < 50 && e == cudaSuccess; rep++) {
            const double t2 = now();
            k_read<<<pr.multiProcessorCount * 4, 256>>>((const uint4 *)d, (8ull << 20) / 16, out);
            e = cudaDeviceSynchronize();
            best_s = std::min(best_s, now() - t2);
        }
        printf("probe: %-14s alloc %.2f s for %.1f GiB; O_DIRECT pread %s (%.2f GB/s); GPU read %.1f GB/s; 8 MiB re-read %.1f GB/s%s%s\n",
               names[kind], ta, bytes / 1073741824.0, got < 0 ? strerror(err) : "ok", got < 0 ? 0.0 : 4 * rb / tr / 1e9,
               bytes / best / 1e9, (8ull << 20) / best_s / 1e9, e == cudaSuccess ? "" : " GPU error: ", e == cudaSuccess ? "" : cudaGetErrorString(e));
        cudaGetLastError();
        if (kind == 0) cudaFree(d);
        if (kind == 1) cudaFreeHost(h);
        if (kind == 2) cudaHostUnregister(h), free(h);
        if (kind == 3) munmap(h, bytes);
        if (kind == 4 || kind == 7) cudaFree(d);
        if (kind == 6) cudaHostUnregister(h);
        if (kind >= 5 && kind != 7) {
            FILE *sm = fopen("/proc/self/smaps_rollup", "r");
            char line[256];
            while (sm && fgets(line, sizeof line, sm))
                if (!strncmp(line, "AnonHugePages", 13)) printf("probe: %-14s %s", names[kind], line);
            if (sm) fclose(sm);
            munmap(h, bytes);  // (leaks the alignment head; a probe)
        }
    }
    return 0;
}
