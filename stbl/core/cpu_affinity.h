// Heterogeneous big.LITTLE CPU core affinity for DGX Spark GB10 (STBL_CPU_AFFINITY=1, default on).
// Dynamically discovers P-cores vs E-cores from /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq
// within the process's allowed cpuset (respecting Docker/cgroup CPU limits), and isolates:
//   - main inference/CUDA-submission thread & its std::async/row_batch_read workers -> P-core pool (all P-cores except uring's)
//     (avoids single-core inheritance bottleneck for child async/multi-ring workers while banning E-core migration)
//   - io_uring NVMe expert reader spinning thread -> dedicated p_cores[1] (unless STBL_IO_CPU is explicitly set)
//   - prefetch / parallel I/O workers             -> p_cores[2..]
//   - housekeeping (APST keepalive, MemGuard)     -> e_cores[0]
// Pure OS thread scheduling: 0-ULP mathematical identity, zero-cost no-op on homogeneous CPUs.
#pragma once

#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct CpuTopo {
    bool active = false;
    std::vector<int> p_cores;
    std::vector<int> e_cores;
    cpu_set_t p_main_mask{};  // all P-cores except p_cores[1] (reserved for spinning io_uring reader)
    int max_khz = 0;
    int min_khz = 0;

    static const CpuTopo &get() {
        static const CpuTopo topo = init();
        return topo;
    }

    static bool pin_current_to(int cpu) {
        if (cpu < 0) return false;
        static thread_local int tl_pinned = -1;
        if (tl_pinned == cpu) return true;
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        if (pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0) {
            tl_pinned = cpu;
            return true;
        }
        return false;
    }

    static bool pin_current_to_p_pool() {
        const CpuTopo &t = get();
        if (!t.active) return false;
        static thread_local bool tl_pinned_pool = false;
        if (tl_pinned_pool) return true;
        if (pthread_setaffinity_np(pthread_self(), sizeof(t.p_main_mask), &t.p_main_mask) == 0) {
            tl_pinned_pool = true;
            return true;
        }
        return false;
    }

   private:
    static int read_cpu_max_khz(int cpu) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
        FILE *fp = fopen(path, "r");
        if (!fp) return -1;
        int khz = -1;
        if (fscanf(fp, "%d", &khz) != 1) khz = -1;
        fclose(fp);
        return khz;
    }

    static CpuTopo init() {
        CpuTopo t;
        const char *env = getenv("STBL_CPU_AFFINITY");
        if (env && env[0] && atoi(env) == 0) return t;

        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) return t;

        struct Info { int cpu; int khz; };
        std::vector<Info> infos;
        int hi = 0, lo = 1 << 30;
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (!CPU_ISSET(c, &allowed)) continue;
            int khz = read_cpu_max_khz(c);
            if (khz > 0) {
                hi = std::max(hi, khz);
                lo = std::min(lo, khz);
            }
            infos.push_back({c, khz});
        }
        if (hi <= 0 || lo >= hi) return t;  // homogeneous or frequency info unavailable

        const int cutoff = (int)((int64_t)hi * 9 / 10);
        for (const auto &in : infos) {
            if (in.khz >= cutoff) t.p_cores.push_back(in.cpu);
            else if (in.khz > 0) t.e_cores.push_back(in.cpu);
        }
        if (t.p_cores.size() < 2 || t.e_cores.empty()) {
            t.p_cores.clear();
            t.e_cores.clear();
            return t;
        }
        CPU_ZERO(&t.p_main_mask);
        for (size_t i = 0; i < t.p_cores.size(); i++) {
            if (i != 1) CPU_SET(t.p_cores[i], &t.p_main_mask);  // reserve p_cores[1] for spinning io_uring reader
        }
        t.max_khz = hi;
        t.min_khz = lo;
        t.active = true;
        fprintf(stderr,
                "stbl: STBL_CPU_AFFINITY=1: %zu P-cores (%.2f GHz) + %zu E-cores (%.2f GHz) "
                "-> main_pool=%zu P-cores, uring=cpu%d, housekeep=cpu%d\n",
                t.p_cores.size(), hi / 1e6, t.e_cores.size(), lo / 1e6,
                t.p_cores.size() - 1, t.p_cores[1], t.e_cores[0]);
        return t;
    }
};

inline void cpu_pin_main() {
    CpuTopo::pin_current_to_p_pool();
}

inline int cpu_topo_uring_cpu() {
    const CpuTopo &t = CpuTopo::get();
    return t.active ? t.p_cores[1] : -1;
}

inline void cpu_pin_uring() {
    const int c = cpu_topo_uring_cpu();
    if (c >= 0) CpuTopo::pin_current_to(c);
}

inline void cpu_pin_prefetch(int idx) {
    const CpuTopo &t = CpuTopo::get();
    if (!t.active) return;
    if (t.p_cores.size() > 2) {
        const size_t avail = t.p_cores.size() - 2;
        CpuTopo::pin_current_to(t.p_cores[2 + ((size_t)idx % avail)]);
    } else {
        CpuTopo::pin_current_to(t.p_cores[0]);
    }
}

inline void cpu_pin_io_worker(int idx) {
    const CpuTopo &t = CpuTopo::get();
    if (!t.active) return;
    const size_t p_avail = t.p_cores.size() > 2 ? (t.p_cores.size() - 2) : 0;
    if ((size_t)idx < p_avail) {
        CpuTopo::pin_current_to(t.p_cores[2 + (size_t)idx]);
    } else if (!t.e_cores.empty()) {
        CpuTopo::pin_current_to(t.e_cores[((size_t)idx - p_avail) % t.e_cores.size()]);
    }
}

inline void cpu_pin_housekeep() {
    const CpuTopo &t = CpuTopo::get();
    if (t.active && !t.e_cores.empty()) CpuTopo::pin_current_to(t.e_cores[0]);
}
