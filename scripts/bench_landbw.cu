// The routed experts' MXFP4 kernels beside landing copies: a controlled micro-benchmark of how much the landing
// traffic (pinned stage -> cache slot) slows them, by copy method, piece size and rate. No model is loaded: a pool of
// 112 random experts in the checkpoint's layout (2.1 GB, rotated, far past the 24 MiB L2) goes through
// stbl_gemv_mxfp4_cols_split at the decode shapes (gate + up: 16 x 2304 x 5120, down: 8 x 5120 x 2304), while another
// stream copies pieces (codes, then scales = codes / 16, as land_copy) from 32 rotating pinned stages to a 1 GiB device
// region: by the copy engine (cudaMemcpyAsync, as the engine lands), device to device, or a copy kernel of B blocks;
// paced to a rate (GB/s of codes + scales) or back to back (4 in flight). SSD modes read FILE with O_DIRECT on 4 threads
// into pinned stages (and copy each piece as it comes). Every kernel and copy is timed by events against one origin,
// so each kernel's overlap with the copies (the union of copy intervals) is known.
// usage: bench_landbw FILE [seconds per mode = 1.5]   (uses the GPU and reads FILE: run alone on the machine)
// Build: nvcc -O2 -std=c++17 -arch=sm_121 -o bench_landbw bench_landbw.cu -I../stbl -L../stbl -lstbl -Xlinker -rpath=../stbl
#include <cuda_runtime.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

#include "kernels.h"

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));           \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

static const int ROWS = 2304, DIM = 5120, NE = 112, PER = 8, NSTAGE = 32;
static const size_t CODES = (size_t)ROWS * DIM / 2, MAT = CODES + CODES / 16, EXP = 3 * MAT, DREG = 1ull << 30;

__global__ void k_fill(uint8_t *p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ seed;
        h ^= h >> 15, h *= 0x2c1b3c6du, h ^= h >> 12;
        p[i] = i % MAT < CODES ? (uint8_t)h : (uint8_t)(118 + h % 10);  // codes; E8M0 scales near 1
    }
}
__global__ void k_fillf(float *p, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = (float)((i * 2654435761u >> 8) % 2001) / 1000.f - 1.f;
}
__global__ void k_copy(uint4 *d, const uint4 *s, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) d[i] = __ldcs(s + i);
}

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

enum Meth { NONE, CE, D2D, KC, SSD, SSDCE, SSDKC };
struct Mode {
    const char *name;
    Meth m;
    double rate;  // GB/s of codes + scales; 0: back to back
    size_t piece;  // codes bytes per piece
    int nb;        // copy kernel blocks
    int cols;      // columns per matrix (0: no kernels, the copies alone)
};
struct Iv {
    cudaEvent_t a, b;
    double bytes;
};

static uint8_t *g_pool, *g_dreg, *g_dsrc;
static float *g_x, *g_xd, *g_y, *g_yd;
static int g_fd = -1;
static size_t g_fsz;

static cudaEvent_t ev() {
    cudaEvent_t e;
    CK(cudaEventCreate(&e));
    return e;
}

// queues one piece's copy (codes, then scales) on st
static void copy_piece(const Mode &md, uint8_t *dst, const uint8_t *src, cudaStream_t st) {
    const size_t sc = md.piece / 16;
    if (md.m == KC || md.m == SSDKC) {
        k_copy<<<md.nb, 256, 0, st>>>((uint4 *)dst, (const uint4 *)src, md.piece / 16);
        k_copy<<<std::max(1, md.nb / 4), 256, 0, st>>>((uint4 *)(dst + md.piece), (const uint4 *)(src + md.piece), sc / 16);
    } else {
        const cudaMemcpyKind k = md.m == D2D ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        CK(cudaMemcpyAsync(dst, src, md.piece, k, st));
        CK(cudaMemcpyAsync(dst + md.piece, src + md.piece, sc, k, st));
    }
}

static void run(const Mode &md, double secs) {
    cudaStream_t cs;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    const size_t ptot = md.piece + md.piece / 16, nd = DREG / ptot;
    std::atomic<bool> stop{false}, go{false};
    std::mutex mu;
    std::vector<Iv> kiv, civ;
    std::vector<std::thread> th;
    const int nt = md.m >= SSD ? 4 : md.m == NONE ? 0 : 1;
    std::atomic<size_t> seq{0};
    for (int t = 0; t < nt; t++)
        th.emplace_back([&, t] {
            cudaStream_t s;
            CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
            const int ns = md.m >= SSD ? 2 : NSTAGE;
            std::vector<uint8_t *> stg(ns);
            for (auto &p : stg) {
                CK(cudaMallocHost(&p, (ptot + 8191) & ~(size_t)4095));
                memset(p, 7, ptot);
            }
            std::vector<Iv> mine;
            std::vector<cudaEvent_t> ends;
            while (!go) std::this_thread::yield();
            const double t0 = now();
            double issued = 0;
            for (size_t i = 0; !stop; i++) {
                if (md.rate > 0) {
                    const double at = t0 + issued / (md.rate * 1e9);
                    while (now() < at && !stop) usleep(20);
                }
                const int back = md.m >= SSD ? 2 : 4;  // in flight
                if (ends.size() >= (size_t)back) CK(cudaEventSynchronize(ends[ends.size() - back]));
                uint8_t *src = md.m == D2D ? g_dsrc + (i % 64) * ptot : stg[i % ns];
                if (md.m >= SSD) {
                    const size_t len = (ptot + 4095) & ~(size_t)4095, j = seq++;
                    const off_t off = (off_t)((j * len) % (g_fsz - len) / 4096 * 4096);
                    if (pread(g_fd, src, len, off) != (ssize_t)len) break;
                    if (md.m == SSD) {
                        Iv v{nullptr, nullptr, (double)ptot};
                        mine.push_back(v);  // no copy: counted only
                        issued += ptot;
                        continue;
                    }
                }
                Iv v{ev(), ev(), (double)ptot};
                CK(cudaEventRecord(v.a, s));
                copy_piece(md, g_dreg + ((i * nt + t) % nd) * ptot, src, s);
                CK(cudaEventRecord(v.b, s));
                mine.push_back(v), ends.push_back(v.b);
                issued += ptot;
            }
            CK(cudaStreamSynchronize(s));
            for (auto &p : stg) cudaFreeHost(p);
            std::lock_guard<std::mutex> lk(mu);
            civ.insert(civ.end(), mine.begin(), mine.end());
            cudaStreamDestroy(s);
        });
    cudaEvent_t org = ev();
    CK(cudaEventRecord(org, cs));
    CK(cudaStreamSynchronize(cs));
    go = true;
    const double h0 = now();
    if (md.cols == 0) {
        while (now() - h0 < secs) usleep(1000);
    } else {
        std::vector<const void *> w(2 * PER), s(2 * PER);
        std::vector<int> nc(2 * PER, md.cols);
        std::vector<const float *> x(2 * PER * 8), xd(PER * 8);
        std::vector<float *> y(2 * PER * 8), yd(PER * 8);
        for (int j = 0; j < 2 * PER; j++)
            for (int c = 0; c < 8; c++) x[j * 8 + c] = g_x + (size_t)c * DIM, y[j * 8 + c] = g_y + ((size_t)j * 8 + c) * ROWS;
        for (int j = 0; j < PER; j++)
            for (int c = 0; c < 8; c++) xd[j * 8 + c] = g_xd + ((size_t)j * 8 + c) * ROWS, yd[j * 8 + c] = g_yd + ((size_t)j * 8 + c) * DIM;
        for (int step = 0; now() - h0 < secs; step++) {
            for (int j = 0; j < PER; j++) {
                const uint8_t *e = g_pool + (size_t)((step * PER + j) % NE) * EXP;
                w[2 * j] = e, s[2 * j] = e + CODES, w[2 * j + 1] = e + MAT, s[2 * j + 1] = e + MAT + CODES;
            }
            Iv a{ev(), ev(), 2.0 * PER * MAT};
            CK(cudaEventRecord(a.a, cs));
            stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc.data(), x.data(), y.data(), 2 * PER, ROWS, DIM, cs);
            CK(cudaEventRecord(a.b, cs));
            for (int j = 0; j < PER; j++) {
                const uint8_t *e = g_pool + (size_t)((step * PER + j) % NE) * EXP + 2 * MAT;
                w[j] = e, s[j] = e + CODES;
            }
            Iv b{ev(), ev(), 1.0 * PER * MAT};
            CK(cudaEventRecord(b.a, cs));
            stbl_gemv_mxfp4_cols_split(w.data(), s.data(), nc.data(), xd.data(), yd.data(), PER, DIM, ROWS, cs);
            CK(cudaEventRecord(b.b, cs));
            kiv.push_back(a), kiv.push_back(b);
            if (kiv.size() > 16) CK(cudaEventSynchronize(kiv[kiv.size() - 16].b));  // the host stays ~8 steps ahead
        }
    }
    stop = true;
    for (auto &t : th) t.join();
    CK(cudaDeviceSynchronize());
    CK(cudaGetLastError());
    auto at = [&](cudaEvent_t e) {
        float ms;
        CK(cudaEventElapsedTime(&ms, org, e));
        return (double)ms;
    };
    // copy intervals (ms) and their union
    std::vector<std::pair<double, double>> cp, un;
    double cbytes = 0, cdur = 0;
    for (const Iv &v : civ) {
        cbytes += v.bytes;
        if (!v.a) continue;
        cp.push_back({at(v.a), at(v.b)}), cdur += cp.back().second - cp.back().first;
    }
    std::sort(cp.begin(), cp.end());
    for (auto &c : cp)
        if (!un.empty() && c.first <= un.back().second) un.back().second = std::max(un.back().second, c.second);
        else un.push_back(c);
    double ubusy = 0;
    for (auto &u : un) ubusy += u.second - u.first;
    const double span = md.cols ? at(kiv.back().b) - at(kiv.front().a) : secs * 1e3;
    // kernels: GB/s overall and by overlap bins
    const double edges[] = {0.05, 0.5, 0.95, 2};
    double kb = 0, kd = 0, under = 0, bb[4] = {}, bd[4] = {};
    int bn[4] = {};
    for (const Iv &v : kiv) {
        const double s = at(v.a), e = at(v.b), d = e - s;
        double o = 0;
        auto it = std::lower_bound(un.begin(), un.end(), std::make_pair(s, -1e30));
        if (it != un.begin()) --it;
        for (; it != un.end() && it->first < e; ++it) o += std::max(0.0, std::min(e, it->second) - std::max(s, it->first));
        kb += v.bytes, kd += d, under += o;
        int bi = 0;
        while (o / d > edges[bi]) bi++;
        bb[bi] += v.bytes, bd[bi] += d, bn[bi]++;
    }
    printf("%-26s", md.name);
    if (md.cols) {
        printf(" kernel %6.1f GB/s (%5d) | under copies %3.0f%% |", kb / kd / 1e6, (int)kiv.size(), 100 * under / std::max(kd, 1e-9));
        for (int i = 0; i < 4; i++)
            if (bn[i]) printf(" %s %6.1f (%4d)", i == 0 ? "<5%" : i == 1 ? "<50%" : i == 2 ? "<95%" : ">95%", bb[i] / bd[i] / 1e6, bn[i]);
            else printf(" %s %6s (%4d)", i == 0 ? "<5%" : i == 1 ? "<50%" : i == 2 ? "<95%" : ">95%", "-", 0);
    }
    const double crate = cbytes / (md.cols ? span : secs * 1e3) / 1e6;
    printf(" | copies %6.2f GB/s, busy %3.0f%%, %6.1f GB/s while busy, %5.1f us per piece (%d)\n", crate,
           100 * ubusy / span, ubusy > 0 ? cbytes / ubusy / 1e6 : 0.0, cp.empty() ? 0.0 : 1e3 * cdur / cp.size(), (int)civ.size());
    fflush(stdout);
    for (Iv &v : kiv) cudaEventDestroy(v.a), cudaEventDestroy(v.b);
    for (Iv &v : civ)
        if (v.a) cudaEventDestroy(v.a), cudaEventDestroy(v.b);
    cudaEventDestroy(org);
    cudaStreamDestroy(cs);
}

int main(int argc, char **argv) {
    if (argc < 2) return fprintf(stderr, "usage: bench_landbw FILE [seconds per mode]\n"), 2;
    const double secs = argc > 2 ? atof(argv[2]) : 1.5;
    g_fd = open(argv[1], O_RDONLY | O_DIRECT);
    g_fsz = g_fd >= 0 ? (size_t)lseek(g_fd, 0, SEEK_END) : 0;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    printf("bench_landbw: %s, %d SMs, L2 %d MiB; pool %d experts x %.1f MB; %.1f s per mode; file %.1f GB\n", pr.name,
           pr.multiProcessorCount, pr.l2CacheSize >> 20, NE, EXP / 1e6, secs, g_fsz / 1e9);
    CK(cudaMalloc(&g_pool, NE * EXP));
    CK(cudaMalloc(&g_dreg, DREG));
    CK(cudaMalloc(&g_dsrc, 64 * (8ull << 20) * 17 / 16));
    CK(cudaMalloc(&g_x, 8ull * DIM * 4));
    CK(cudaMalloc(&g_xd, (size_t)PER * 8 * ROWS * 4));
    CK(cudaMalloc(&g_y, 2ull * PER * 8 * ROWS * 4));
    CK(cudaMalloc(&g_yd, (size_t)PER * 8 * DIM * 4));
    k_fill<<<1024, 256>>>(g_pool, NE * EXP, 1);
    k_fill<<<1024, 256>>>(g_dsrc, 64 * (8ull << 20) * 17 / 16, 2);
    k_fillf<<<256, 256>>>(g_x, 8ull * DIM);
    k_fillf<<<256, 256>>>(g_xd, (size_t)PER * 8 * ROWS);
    CK(cudaDeviceSynchronize());
    const size_t M2 = 2 << 20;
    const Mode modes[] = {
        // the copies alone
        {"alone CE 2M", CE, 0, M2, 0, 0},
        {"alone D2D 2M", D2D, 0, M2, 0, 0},
        {"alone KC48 2M", KC, 0, M2, 48, 0},
        {"alone KC8 2M", KC, 0, M2, 8, 0},
        {"alone KC2 2M", KC, 0, M2, 2, 0},
        {"alone SSD", SSD, 0, M2, 0, 0},
        {"alone SSD+CE", SSDCE, 0, M2, 0, 0},
        // kernels, 1 column: none, CE by rate, piece size, other methods, SSD
        {"c1 none", NONE, 0, M2, 0, 1},
        {"c1 CE 2M @2", CE, 2, M2, 0, 1},
        {"c1 CE 2M @4", CE, 4, M2, 0, 1},
        {"c1 CE 2M @8", CE, 8, M2, 0, 1},
        {"c1 CE 2M @12", CE, 12, M2, 0, 1},
        {"c1 CE 2M max", CE, 0, M2, 0, 1},
        {"c1 CE 256K @8", CE, 8, 256 << 10, 0, 1},
        {"c1 CE 1M @8", CE, 8, 1 << 20, 0, 1},
        {"c1 CE 8M @8", CE, 8, 8 << 20, 0, 1},
        {"c1 D2D 2M @8", D2D, 8, M2, 0, 1},
        {"c1 D2D 2M max", D2D, 0, M2, 0, 1},
        {"c1 KC48 2M @8", KC, 8, M2, 48, 1},
        {"c1 KC48 2M max", KC, 0, M2, 48, 1},
        {"c1 KC8 2M @8", KC, 8, M2, 8, 1},
        {"c1 KC8 2M max", KC, 0, M2, 8, 1},
        {"c1 KC2 2M @8", KC, 8, M2, 2, 1},
        {"c1 KC2 2M max", KC, 0, M2, 2, 1},
        {"c1 SSD", SSD, 0, M2, 0, 1},
        {"c1 SSD+CE", SSDCE, 0, M2, 0, 1},
        {"c1 SSD+KC8", SSDKC, 0, M2, 8, 1},
        {"c1 none (again)", NONE, 0, M2, 0, 1},
        // 2 columns
        {"c2 none", NONE, 0, M2, 0, 2},
        {"c2 CE 2M @8", CE, 8, M2, 0, 2},
        {"c2 CE 2M max", CE, 0, M2, 0, 2},
        {"c2 SSD+CE", SSDCE, 0, M2, 0, 2},
    };
    for (const Mode &md : modes) {
        if (md.m >= SSD && g_fsz < (64ull << 20)) {
            printf("%-26s skipped (no file)\n", md.name);
            continue;
        }
        run(md, secs);
    }
    return 0;
}
