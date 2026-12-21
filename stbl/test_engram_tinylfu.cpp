// Standalone host unit test for EngramCache TinyLFU admission filter (stbl/core/engram_cache.h).
// Build & run: g++ -std=c++17 -O2 -pthread stbl/test_engram_tinylfu.cpp -o /tmp/test_engram_tinylfu && /tmp/test_engram_tinylfu
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

static inline void cpu_pin_housekeep() {}
#include "core/engram_cache.h"

static void fill_payload(uint8_t *buf, int li, uint64_t row_id) {
    uint64_t x = ((uint64_t)(uint32_t)li << 48) ^ (row_id * 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < EngramCache::kRowBytes; i++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        buf[i] = (uint8_t)((x * 0x2545f4914f6cdd1dULL) >> 56);
    }
}

static bool check_payload(const uint8_t *buf, int li, uint64_t row_id) {
    uint8_t exp[EngramCache::kRowBytes];
    fill_payload(exp, li, row_id);
    return memcmp(buf, exp, EngramCache::kRowBytes) == 0;
}

static void test_budget_accounting() {
    EngramCache c;
    c.init(256, 264, true);
    assert(c.enabled());
    assert(c.tinylfu);
    assert(c.sketch_bytes() == 64ULL * 4ULL * 16384ULL);  // 4.00 MiB exact
    assert(c.total_bytes() <= 256ULL * 1024ULL * 1024ULL);
    printf("PASS test_budget_accounting: sets=%zu rows=%zu sketch=%.2f MiB total=%.2f MiB\n",
           c.num_sets, c.num_sets * EngramCache::kWays,
           (double)c.sketch_bytes() / (1024.0 * 1024.0),
           (double)c.total_bytes() / (1024.0 * 1024.0));
}

static void test_scan_resistance_and_byte_identity() {
    constexpr size_t kSets = 512;
    constexpr size_t kHot = 1024;
    constexpr size_t kScan = 20000;  // ~10x capacity (2048 rows) 1-shot cold scan!

    auto run = [&](bool tinylfu) {
        EngramCache c;
        c.init_sets(kSets, EngramCache::kRowBytes, tinylfu, 256);
        uint8_t buf[EngramCache::kRowBytes], out[EngramCache::kRowBytes];
        // Populate hot working set via realistic repeated accesses (4 rounds)
        for (int r = 0; r < 4; r++) {
            for (size_t i = 0; i < kHot; i++) {
                if (c.get(0, i, out)) {
                    assert(check_payload(out, 0, i));
                } else {
                    fill_payload(buf, 0, i);
                    c.put(0, i, buf);
                }
            }
        }
        // Baseline hot residency before scan (bounded only by 4-way set collisions)
        size_t hot_before = 0;
        for (size_t i = 0; i < kHot; i++) {
            if (c.get(0, i, out)) {
                assert(check_payload(out, 0, i));
                hot_before++;
            }
        }
        // Flood with 10x capacity 1-shot cold prefill rows
        for (size_t i = 0; i < kScan; i++) {
            const uint64_t cold_id = 1000000ULL + i;
            if (!c.get(1, cold_id, out)) {
                fill_payload(buf, 1, cold_id);
                c.put(1, cold_id, buf);
            } else {
                assert(check_payload(out, 1, cold_id));
            }
        }
        // Measure surviving hot working set + verify 0-ULP exact bytes on every hit
        size_t hot_hits = 0;
        for (size_t i = 0; i < kHot; i++) {
            if (c.get(0, i, out)) {
                assert(check_payload(out, 0, i));
                hot_hits++;
            }
        }
        printf("  mode tinylfu=%d: hot_before=%zu hot_after=%zu/%zu (%.1f%% retained) inserts=%llu rejected=%llu\n",
               tinylfu ? 1 : 0, hot_before, hot_hits, kHot, 100.0 * (double)hot_hits / (double)hot_before,
               (unsigned long long)c.inserts.load(), (unsigned long long)c.rejected.load());
        return std::make_pair(hot_hits, c.rejected.load());
    };

    auto [lru_hits, lru_rej] = run(false);
    auto [lfu_hits, lfu_rej] = run(true);
    assert(lru_rej == 0);
    assert(lru_hits < kHot / 10);           // plain LRU collapses under 10x scan
    assert(lfu_hits > (kHot * 90) / 100);   // TinyLFU preserves >90% of hot set
    assert(lfu_rej > kScan / 4);            // TinyLFU rejects cold scans whenever victim is hot
    printf("PASS test_scan_resistance_and_byte_identity\n");
}

static void test_prewarm_survival() {
    EngramCache c;
    c.init_sets(512, EngramCache::kRowBytes, true, 256);
    uint8_t buf[EngramCache::kRowBytes], out[EngramCache::kRowBytes];
    constexpr size_t kPre = 1024;
    for (size_t i = 0; i < kPre; i++) {
        fill_payload(buf, 0, i);
        assert(c.put_prewarm(0, i, buf));
    }
    // Immediate cold scan before any live hit on prewarmed rows
    for (size_t i = 0; i < 16000; i++) {
        const uint64_t cold_id = 500000ULL + i;
        fill_payload(buf, 1, cold_id);
        c.put(1, cold_id, buf);
    }
    size_t survived = 0;
    for (size_t i = 0; i < kPre; i++) {
        if (c.get(0, i, out)) {
            assert(check_payload(out, 0, i));
            survived++;
        }
    }
    printf("PASS test_prewarm_survival: survived=%zu/%zu (%.1f%%) rejected=%llu\n",
           survived, kPre, 100.0 * (double)survived / (double)kPre, (unsigned long long)c.rejected.load());
    assert(survived > (kPre * 90) / 100);
}

static void test_aging_workload_shift() {
    // Small sketch so aging triggers quickly; verify a genuinely new hot set overtakes a stale one.
    EngramCache c;
    c.init_sets(128, EngramCache::kRowBytes, true, 16);
    uint8_t buf[EngramCache::kRowBytes], out[EngramCache::kRowBytes];
    constexpr size_t kSet = 384;  // 75% of 512 capacity
    // Phase 1: old hot set accessed 6x each
    for (size_t i = 0; i < kSet; i++) {
        fill_payload(buf, 0, i);
        c.put(0, i, buf);
        for (int r = 0; r < 5; r++) c.get(0, i, out);
    }
    // Phase 2: new hot set accessed repeatedly across aging windows
    for (int round = 0; round < 16; round++) {
        for (size_t i = 0; i < kSet; i++) {
            const uint64_t id = 20000ULL + i;
            if (!c.get(1, id, out)) {
                fill_payload(buf, 1, id);
                c.put(1, id, buf);
            } else {
                assert(check_payload(out, 1, id));
            }
        }
    }
    size_t new_hits = 0;
    for (size_t i = 0; i < kSet; i++) {
        const uint64_t id = 20000ULL + i;
        if (c.get(1, id, out)) {
            assert(check_payload(out, 1, id));
            new_hits++;
        }
    }
    printf("PASS test_aging_workload_shift: new_hot=%zu/%zu (%.1f%%)\n",
           new_hits, kSet, 100.0 * (double)new_hits / (double)kSet);
    assert(new_hits > (kSet * 85) / 100);
}

static void test_multithreaded_stress() {
    EngramCache c;
    c.init(4, EngramCache::kRowBytes, true);
    std::atomic<bool> bad{false};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; t++) {
        th.emplace_back([&, t] {
            uint8_t buf[EngramCache::kRowBytes], out[EngramCache::kRowBytes];
            uint64_t rng = 0x123456789abcdefULL ^ (uint64_t)(t + 1) * 0x9e3779b97f4a7c15ULL;
            for (int i = 0; i < 20000; i++) {
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const int li = (int)(rng & 1);
                // 70% hot keys [0..2047], 30% cold keys
                const uint64_t rid = (rng % 10 < 7) ? (rng % 2048) : (100000ULL + (rng % 50000));
                if (c.get(li, rid, out)) {
                    if (!check_payload(out, li, rid)) bad.store(true);
                } else {
                    fill_payload(buf, li, rid);
                    c.put(li, rid, buf);
                }
            }
        });
    }
    for (auto &t : th) t.join();
    assert(!bad.load());
    printf("PASS test_multithreaded_stress: hits=%llu misses=%llu inserts=%llu rejected=%llu\n",
           (unsigned long long)c.hits.load(), (unsigned long long)c.misses.load(),
           (unsigned long long)c.inserts.load(), (unsigned long long)c.rejected.load());
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_budget_accounting();
    test_scan_resistance_and_byte_identity();
    test_prewarm_survival();
    test_aging_workload_shift();
    test_multithreaded_stress();
    printf("ALL ENGRAM TINYLFU TESTS PASSED 100%%!\n");
    return 0;
}
