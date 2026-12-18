// Position-independent Engram RAM hot cache (4-way set-associative, exact 264 B raw rows -> 0-ULP),
// NVMe APST keepalive thread (STBL_NVME_APST_MS), and /dev/cpu_dma_latency=0 helper (STBL_CPU_DMA_LATENCY).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace before core/row_table.h.
#pragma once

struct EngramCache {
    static constexpr size_t kRowBytes = 264;
    static constexpr size_t kWays = 4;
    static constexpr size_t kStripes = 64;
    static constexpr uint64_t kEmpty = ~0ULL;

    size_t num_sets = 0;
    size_t row_bytes = kRowBytes;
    std::vector<uint64_t> tags;   // [num_sets * 4]
    std::vector<uint8_t> lru;     // [num_sets]: packed 4 x 2-bit way order (bits 0..1 = MRU, bits 6..7 = LRU)
    std::vector<uint16_t> freq;   // [num_sets * 4]: saturating hit count per slot for hot-ID manifest export
    std::vector<uint8_t> data;    // [num_sets * 4 * row_bytes]
    std::mutex stripes[kStripes];
    std::atomic<uint64_t> hits{0}, misses{0}, inserts{0}, prewarmed{0};

    bool enabled() const { return num_sets > 0; }

    void init(size_t budget_mib, size_t rb = kRowBytes) {
        row_bytes = rb;
        if (budget_mib == 0 || rb == 0) {
            num_sets = 0;
            tags.clear();
            lru.clear();
            freq.clear();
            data.clear();
            return;
        }
        const size_t set_bytes = kWays * (rb + sizeof(uint64_t) + sizeof(uint16_t)) + 1;
        const size_t budget_bytes = budget_mib * (1024ULL * 1024ULL);
        num_sets = std::max<size_t>(1, budget_bytes / set_bytes);
        tags.assign(num_sets * kWays, kEmpty);
        lru.assign(num_sets, 0xE4u);  // [3, 2, 1, 0]: way 0 MRU .. way 3 LRU
        freq.assign(num_sets * kWays, 0);
        data.resize(num_sets * kWays * rb);
        hits.store(0, std::memory_order_relaxed);
        misses.store(0, std::memory_order_relaxed);
        inserts.store(0, std::memory_order_relaxed);
        prewarmed.store(0, std::memory_order_relaxed);
    }

    static inline uint64_t make_key(int li, uint64_t row_id) {
        return ((uint64_t)(uint32_t)li << 48) | (row_id & 0x0000ffffffffffffULL);
    }

    inline size_t set_of(uint64_t key) const {
        // SplitMix64 finalizer + Lemire fast-range into [0, num_sets)
        uint64_t h = key;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return (size_t)(((unsigned __int128)h * num_sets) >> 64);
    }

    // Move way `w` (0..3) to MRU (bits 0..1) of packed LRU byte `ord`.
    static inline uint8_t lru_touch(uint8_t ord, unsigned w) {
        unsigned a[4] = {ord & 3u, (ord >> 2) & 3u, (ord >> 4) & 3u, (ord >> 6) & 3u};
        int pos = 3;
        for (int i = 0; i < 4; i++) {
            if (a[i] == w) {
                pos = i;
                break;
            }
        }
        for (int i = pos; i > 0; i--) a[i] = a[i - 1];
        a[0] = w;
        return (uint8_t)(a[0] | (a[1] << 2) | (a[2] << 4) | (a[3] << 6));
    }

    bool get(int li, uint64_t row_id, uint8_t *dst) {
        if (!num_sets) return false;
        const uint64_t key = make_key(li, row_id);
        const size_t s = set_of(key);
        std::lock_guard<std::mutex> lk(stripes[s & (kStripes - 1)]);
        uint64_t *st = &tags[s * kWays];
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == key) {
                memcpy(dst, &data[(s * kWays + w) * row_bytes], row_bytes);
                lru[s] = lru_touch(lru[s], w);
                uint16_t &f = freq[s * kWays + w];
                if (f < 65535u) f++;
                hits.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
        }
        misses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void put(int li, uint64_t row_id, const uint8_t *src) {
        if (!num_sets) return;
        const uint64_t key = make_key(li, row_id);
        const size_t s = set_of(key);
        std::lock_guard<std::mutex> lk(stripes[s & (kStripes - 1)]);
        uint64_t *st = &tags[s * kWays];
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == key) {
                lru[s] = lru_touch(lru[s], w);
                uint16_t &f = freq[s * kWays + w];
                if (f < 65535u) f++;
                return;
            }
        }
        unsigned victim = (lru[s] >> 6) & 3u;
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == kEmpty) {
                victim = w;
                break;
            }
        }
        st[victim] = key;
        freq[s * kWays + victim] = 1;
        memcpy(&data[(s * kWays + victim) * row_bytes], src, row_bytes);
        lru[s] = lru_touch(lru[s], victim);
        inserts.fetch_add(1, std::memory_order_relaxed);
    }

    // Prewarm insertion: fills empty slots (or LRU slot if none empty) without overwriting already-present live rows.
    bool put_prewarm(int li, uint64_t row_id, const uint8_t *src) {
        if (!num_sets) return false;
        const uint64_t key = make_key(li, row_id);
        const size_t s = set_of(key);
        std::lock_guard<std::mutex> lk(stripes[s & (kStripes - 1)]);
        uint64_t *st = &tags[s * kWays];
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == key) return false;
        }
        unsigned victim = (lru[s] >> 6) & 3u;
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == kEmpty) {
                victim = w;
                break;
            }
        }
        st[victim] = key;
        freq[s * kWays + victim] = 1;
        memcpy(&data[(s * kWays + victim) * row_bytes], src, row_bytes);
        lru[s] = lru_touch(lru[s], victim);
        prewarmed.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Export occupied cache keys ordered hottest-first (descending freq, then MRU order, then ascending key).
    // Returns total occupied count; writes up to `cap` keys if `out != nullptr`.
    int export_hot_keys(uint64_t *out, int cap) const {
        if (!num_sets) return 0;
        struct Entry { uint32_t score; uint64_t key; };
        std::vector<Entry> all;
        all.reserve(std::min<size_t>(num_sets * kWays, 1048576));
        for (size_t s = 0; s < num_sets; s++) {
            std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(stripes[s & (kStripes - 1)]));
            const uint8_t ord = lru[s];
            uint8_t rank[4] = {};
            for (unsigned pos = 0; pos < 4; pos++) rank[(ord >> (pos * 2)) & 3u] = (uint8_t)(3u - pos);
            for (unsigned w = 0; w < kWays; w++) {
                const uint64_t k = tags[s * kWays + w];
                if (k == kEmpty) continue;
                const uint32_t sc = ((uint32_t)freq[s * kWays + w] << 2) | (uint32_t)rank[w];
                all.push_back({sc, k});
            }
        }
        if (out && cap > 0 && !all.empty()) {
            const size_t n = std::min<size_t>(all.size(), (size_t)cap);
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.score != b.score ? a.score > b.score : a.key < b.key;
            };
            if (n < all.size()) std::partial_sort(all.begin(), all.begin() + n, all.end(), cmp);
            else std::sort(all.begin(), all.end(), cmp);
            for (size_t i = 0; i < n; i++) out[i] = all[i].key;
        }
        return (int)all.size();
    }

    void log_stats() const {
        if (!num_sets) return;
        const uint64_t h = hits.load(std::memory_order_relaxed);
        const uint64_t m = misses.load(std::memory_order_relaxed);
        const uint64_t ins = inserts.load(std::memory_order_relaxed);
        const uint64_t pw = prewarmed.load(std::memory_order_relaxed);
        if (h + m > 0 || pw > 0) {
            fprintf(stderr, "stbl: engram RAM cache (%zu sets x 4 ways = %zu rows): hits=%llu misses=%llu (%.2f%% hit) inserts=%llu prewarmed=%llu\n",
                    num_sets, num_sets * kWays, (unsigned long long)h, (unsigned long long)m,
                    (h + m) ? 100.0 * (double)h / (double)(h + m) : 0.0, (unsigned long long)ins, (unsigned long long)pw);
        }
    }
};

// Background 4 KiB O_DIRECT heartbeat to prevent NVMe APST idle sleep latency cliffs on GB10 Samsung OEM SSDs.
struct NvmeKeepalive {
    int dfd = -1;
    int period_ms = 0;
    std::atomic<bool> stop_flag{false};
    std::atomic<uint64_t> last_io_ns{0};
    std::atomic<uint64_t> pings{0};
    std::thread thr;

    static inline uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void touch() { last_io_ns.store(now_ns(), std::memory_order_relaxed); }

    void start(int direct_fd, int period_millis) {
        stop();
        if (direct_fd < 0 || period_millis <= 0) return;
        dfd = direct_fd;
        period_ms = period_millis;
        stop_flag.store(false, std::memory_order_relaxed);
        touch();
        thr = std::thread([this] {
            cpu_pin_housekeep();
            void *buf = nullptr;
            if (posix_memalign(&buf, 4096, 4096) != 0 || !buf) return;
            const uint64_t period_ns = (uint64_t)period_ms * 1000000ULL;
            while (!stop_flag.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(std::min(period_ms, 2)));
                if (stop_flag.load(std::memory_order_relaxed)) break;
                const uint64_t t = now_ns();
                const uint64_t prev = last_io_ns.load(std::memory_order_relaxed);
                if (t > prev && (t - prev) >= period_ns) {
                    const ssize_t r = pread(dfd, buf, 4096, 0);
                    (void)r;
                    last_io_ns.store(now_ns(), std::memory_order_relaxed);
                    pings.fetch_add(1, std::memory_order_relaxed);
                }
            }
            free(buf);
        });
    }

    void stop() {
        stop_flag.store(true, std::memory_order_relaxed);
        if (thr.joinable()) thr.join();
        dfd = -1;
        period_ms = 0;
    }

    ~NvmeKeepalive() { stop(); }
};

// Best-effort /dev/cpu_dma_latency=0 pin to avoid deep CPU C-state wake jitter during NVMe polling.
struct CpuDmaLatency {
    int fd = -1;
    void enable() {
        if (fd >= 0) return;
        int f = ::open("/dev/cpu_dma_latency", O_WRONLY);
        if (f >= 0) {
            int32_t zero = 0;
            if (::write(f, &zero, sizeof(zero)) == (ssize_t)sizeof(zero)) {
                fd = f;
            } else {
                ::close(f);
            }
        }
    }
    void disable() {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }
    ~CpuDmaLatency() { disable(); }
};
