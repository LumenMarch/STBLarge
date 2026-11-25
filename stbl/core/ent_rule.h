// STBL_ENT's decode-thread rule (core/ent_store.cu, ent_threads at the load): which CPUs the decode threads take and how many.
// Host code without CUDA, included at file scope by stbl/model.cu and by the unit test scripts/ent/rule_test.cpp (a stand-in
// sysfs). Every function is static inline (one copy per compile unit, as core/ent_format.h).
//   CPUs     the lowest kind of core by cpu_capacity, the higher kinds left to the engine's own threads; at least kEngineCpus of the
//            process's CPUs are always left out (with no cpu_capacity, or one kind: the lowest-numbered kEngineCpus).
//   threads  ceil(needed decoded GB/s / (a core's GB/s x kUtilTarget)), at most the group's CPUs: needed = the drive's calibrated
//            speed / the derived files' bytes on the drive per checkpoint byte; a core's GB/s from the load's self-test (the engine's
//            decode, stbl_ent_decode_subs, on kTestPieces real pieces, every CPU of the group at once).
// The process's CPUs are sched_getaffinity's (a container, a cgroup or taskset may narrow them): the group is taken among those only.
// The self-test reads its pieces with the page cache dropped after (POSIX_FADV_DONTNEED), decodes into its own buffers (never a
// cache slot), and frees them before it returns; it runs after the cache's slots are sized. It sets the thread count only.
// Where the constants come from: kCapGap, kEngineCpus and kUtilTarget were set on one machine (a DGX Spark, GB10: 10 X925 +
// 10 A725) from stblarge-glment-thr-1124. Known limit: when the lowest kind is too slow for the drive, the threads are capped at
// its CPUs; there is no step that adds CPUs of the next kind (on that machine adding big cores made generation slower, T10 against T8;
// another machine may differ).
#pragma once
#include <math.h>
#include <stdio.h>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace entrule {

// One kind of core: sorted by cpu_capacity (the kernel's relative compute per CPU), a CPU more than this ratio above the one below
// it starts the next kind. A DGX Spark (GB10): A725 718 / 731 (1.8% apart), X925 997..1024 (2.7% apart), the two kinds 36% apart.
constexpr double kCapGap = 1.15;

// CPUs always left out of the decode group. How they are counted: the engine's threads busy during generation are its main thread
// (launches the kernels, waits on the GPU) and the io_uring reader (polls the completions, lands the pieces), neither pinned: 2;
// plus 1 for the rest (the CUDA driver's threads, the memory guard, the system). Why it matters (stblarge-glment-thr-1124): decode
// threads on the big cores those threads used slowed the reader's landing poll from 1-2 us to 16-128 us and generation 10-15%.
constexpr int kEngineCpus = 3;

// The decode pool's utilisation target. A queueing margin, not a property of the model or the format: pieces come in bursts (a
// layer's experts at once), and a pool 80-88% busy still kept a demand piece 0.13-0.5 ms behind others (82-85% busy: 0.5-2 ms),
// 1-8 times a piece's own decode (stblarge-glment-thr-1124, STBL_ENT_STATS). The self-test runs alone, so the pool's real
// utilisation at this target is a little higher (in the engine a core decoded about 7% less than alone, same run).
constexpr double kUtilTarget = 0.7;

// The self-test's size: coded pieces read once (spread over the derived files), passes over them per CPU after one to warm.
// About 25 ms on a DGX Spark's small cores (8 x 2 MiB x 3 at about 2 GB/s), plus the reads.
constexpr int kTestPieces = 8, kTestPasses = 2;

struct Group {
    std::vector<int> cpus;  // ascending
    std::string why;
};

// (capacity, cpu), ordered as std::pair<int, int>: a type of its own, as std::vector<std::pair<int, int>>'s growth here would be a
// second user of that template and stop GCC inlining it into pf_pass in stbl/model.cu (fncmp 11-25)
struct CapCpu {
    int first, second;
    bool operator<(const CapCpu &o) const { return first != o.first ? first < o.first : second < o.second; }
};

// cpu's capacity under sysfs (/sys/devices/system/cpu), -1 when not given
static inline int capacity(const std::string &sysfs, int cpu) {
    FILE *f = fopen((sysfs + "/cpu" + std::to_string(cpu) + "/cpu_capacity").c_str(), "r");
    if (!f) return -1;
    int k = -1;
    if (fscanf(f, "%d", &k) != 1) k = -1;
    fclose(f);
    return k > 0 ? k : -1;
}

// The decode CPUs among `allowed` (the process's CPUs).
static inline Group pick_group(const std::string &sysfs, std::vector<int> allowed) {
    std::sort(allowed.begin(), allowed.end());
    allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
    const int n = (int)allowed.size();
    Group g;
    if (n <= kEngineCpus) {
        g.cpus = allowed;
        g.why = std::to_string(n) + " CPUs, shared with the engine";
        return g;
    }
    std::vector<CapCpu> cap;  // (capacity, cpu)
    bool all = true;
    for (int c : allowed) {
        const int k = capacity(sysfs, c);
        all &= k > 0;
        cap.push_back({k, c});
    }
    int kinds = 1, low = n;  // kinds; the lowest kind: cap[0 .. low)
    if (!all)
        for (auto &x : cap) x.first = 0;  // capacities not known for every CPU: none used
    else {
        std::sort(cap.begin(), cap.end());
        for (int i = 1; i < n; i++)
            if (cap[i].first > cap[i - 1].first * kCapGap) {
                if (kinds++ == 1) low = i;
            }
    }
    char b[160];
    if (!all) snprintf(b, sizeof b, "no cpu_capacity for every CPU: one kind");
    else if (kinds == 1) snprintf(b, sizeof b, "cpu_capacity %d..%d: one kind", cap[0].first, cap[n - 1].first);
    else snprintf(b, sizeof b, "cpu_capacity: the lowest of %d kinds (%d..%d)", kinds, cap[0].first, cap[low - 1].first);
    g.why = b;
    // the candidates, the ones to leave out last: lowest capacity first, then the highest-numbered
    std::vector<CapCpu> cand(cap.begin(), cap.begin() + low);
    std::sort(cand.begin(), cand.end(), [](const CapCpu &x, const CapCpu &y) {
        return x.first != y.first ? x.first < y.first : x.second > y.second;
    });
    const int drop = std::max(0, kEngineCpus - (n - low));  // > 0: too few CPUs outside the kind
    for (int i = 0; i < low - drop; i++) g.cpus.push_back(cand[i].second);
    std::sort(g.cpus.begin(), g.cpus.end());
    if (drop) g.why += ", " + std::to_string(drop) + " of them left to the engine";
    return g;
}

// The decode threads: needed decoded GB/s over a core's GB/s at kUtilTarget, 1 .. the group's CPUs (no self-test number: all of them).
static inline int threads(double need_gbps, double core_gbps, int group) {
    if (group < 1) group = 1;
    if (!(need_gbps > 0)) return 1;
    if (!(core_gbps > 0)) return group;
    const int t = (int)ceil(need_gbps / (core_gbps * kUtilTarget));
    return std::max(1, std::min(t, group));
}

}  // namespace entrule
