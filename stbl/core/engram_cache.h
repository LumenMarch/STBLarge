// Position-independent Engram RAM hot cache (4-way set-associative, exact 264 B raw rows -> 0-ULP),
// NVMe APST keepalive thread (STBL_NVME_APST_MS), and /dev/cpu_dma_latency=0 helper (STBL_CPU_DMA_LATENCY).
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace before core/row_table.h.
#pragma once

struct EngramCache {
    static constexpr size_t kRowBytes = 264;
    static constexpr size_t kWays = 4;
    static constexpr size_t kStripes = 64;
    static constexpr uint64_t kEmpty = ~0ULL;

    // 4-hash Count-Min Sketch TinyLFU admission filter (one independent sketch per lock stripe: zero extra locks).
    // Saturating uint8_t counters halve every 10 * counters.size() observations so workload shifts adapt smoothly.
    struct TinyLfuSketch {
        std::vector<uint8_t> counters;
        size_t width = 0;  // power of 2 per hash row; counters.size() == 4 * width
        size_t samples = 0;

        bool active() const { return width >= 16; }
        size_t bytes() const { return counters.size(); }

        void reset() {
            counters.clear();
            counters.shrink_to_fit();
            width = 0;
            samples = 0;
        }

        void init(size_t row_width) {
            size_t w = 16;
            while (w < row_width && w < 65536) w <<= 1;
            width = w;
            counters.assign(w * 4, 0);
            samples = 0;
        }

        static inline uint64_t hash_key(uint64_t key) {
            uint64_t h = key ^ 0x9e3779b97f4a7c15ULL;
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            h *= 0x94d049bb133111ebULL;
            h ^= h >> 31;
            return h;
        }

        inline uint8_t estimate(uint64_t key) const {
            if (!active()) return 0;
            const uint64_t h = hash_key(key);
            const uint32_t h1 = (uint32_t)h;
            const uint32_t h2 = (uint32_t)(h >> 32) | 1u;
            const size_t mask = width - 1;
            uint8_t mn = 255;
            for (size_t i = 0; i < 4; i++) {
                const uint8_t v = counters[i * width + ((size_t)(h1 + (uint32_t)i * h2) & mask)];
                if (v < mn) mn = v;
            }
            return mn;
        }

        inline void observe(uint64_t key) {
            if (!active()) return;
            if (++samples >= counters.size() * 10) {
                for (uint8_t &c : counters) c >>= 1;
                samples = 0;
            }
            const uint64_t h = hash_key(key);
            const uint32_t h1 = (uint32_t)h;
            const uint32_t h2 = (uint32_t)(h >> 32) | 1u;
            const size_t mask = width - 1;
            for (size_t i = 0; i < 4; i++) {
                uint8_t &c = counters[i * width + ((size_t)(h1 + (uint32_t)i * h2) & mask)];
                if (c < 255) c++;
            }
        }
    };

    size_t num_sets = 0;
    size_t row_bytes = kRowBytes;
    bool tinylfu = false;
    std::vector<uint64_t> tags;   // [num_sets * 4]
    std::vector<uint8_t> lru;     // [num_sets]: packed 4 x 2-bit way order (bits 0..1 = MRU, bits 6..7 = LRU)
    std::vector<uint16_t> freq;   // [num_sets * 4]: saturating hit count per slot for hot-ID manifest export
    std::vector<uint8_t> data;    // [num_sets * 4 * row_bytes]
    TinyLfuSketch sketches[kStripes];
    std::mutex stripes[kStripes];
    std::atomic<uint64_t> hits{0}, misses{0}, inserts{0}, rejected{0}, prewarmed{0};

    bool enabled() const { return num_sets > 0; }

    size_t sketch_bytes() const {
        size_t b = 0;
        for (size_t i = 0; i < kStripes; i++) b += sketches[i].bytes();
        return b;
    }

    size_t total_bytes() const {
        return tags.size() * sizeof(uint64_t) + lru.size() * sizeof(uint8_t) +
               freq.size() * sizeof(uint16_t) + data.size() + sketch_bytes();
    }

    void init_sets(size_t sets, size_t rb, bool enable_tinylfu, size_t sketch_row_width = 0) {
        row_bytes = rb;
        tinylfu = false;
        for (size_t i = 0; i < kStripes; i++) sketches[i].reset();
        if (sets == 0 || rb == 0) {
            num_sets = 0;
            tags.clear();
            lru.clear();
            freq.clear();
            data.clear();
            return;
        }
        num_sets = sets;
        tags.assign(num_sets * kWays, kEmpty);
        lru.assign(num_sets, 0xE4u);  // [3, 2, 1, 0]: way 0 MRU .. way 3 LRU
        freq.assign(num_sets * kWays, 0);
        data.resize(num_sets * kWays * rb);
        if (enable_tinylfu) {
            const size_t rows_per_stripe = std::max<size_t>(16, (num_sets * kWays + kStripes - 1) / kStripes);
            const size_t w = sketch_row_width ? sketch_row_width : rows_per_stripe;
            for (size_t i = 0; i < kStripes; i++) sketches[i].init(w);
            tinylfu = true;
        }
        hits.store(0, std::memory_order_relaxed);
        misses.store(0, std::memory_order_relaxed);
        inserts.store(0, std::memory_order_relaxed);
        rejected.store(0, std::memory_order_relaxed);
        prewarmed.store(0, std::memory_order_relaxed);
    }

    void init(size_t budget_mib, size_t rb = kRowBytes, bool enable_tinylfu = false) {
        if (budget_mib == 0 || rb == 0) {
            init_sets(0, rb, false);
            return;
        }
        const size_t set_bytes = kWays * (rb + sizeof(uint64_t) + sizeof(uint16_t)) + 1;
        size_t budget_bytes = budget_mib * (1024ULL * 1024ULL);
        size_t sketch_w = 0;
        bool use_lfu = false;
        if (enable_tinylfu) {
            const size_t est_sets = std::max<size_t>(1, budget_bytes / set_bytes);
            const size_t rows_per_stripe = std::max<size_t>(16, (est_sets * kWays + kStripes - 1) / kStripes);
            size_t w = 16;
            while (w < rows_per_stripe && w < 65536) w <<= 1;
            const size_t sk_bytes = kStripes * 4 * w;
            if (budget_bytes > sk_bytes + set_bytes) {
                budget_bytes -= sk_bytes;
                sketch_w = w;
                use_lfu = true;
            }
        }
        const size_t sets = std::max<size_t>(1, budget_bytes / set_bytes);
        init_sets(sets, rb, use_lfu, sketch_w);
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
        const size_t st_idx = s & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes[st_idx]);
        uint64_t *st = &tags[s * kWays];
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == key) {
                memcpy(dst, &data[(s * kWays + w) * row_bytes], row_bytes);
                lru[s] = lru_touch(lru[s], w);
                uint16_t &f = freq[s * kWays + w];
                if (f < 65535u) f++;
                if (tinylfu) sketches[st_idx].observe(key);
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
        const size_t st_idx = s & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes[st_idx]);
        if (tinylfu) sketches[st_idx].observe(key);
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
        bool has_empty = false;
        for (unsigned w = 0; w < kWays; w++) {
            if (st[w] == kEmpty) {
                victim = w;
                has_empty = true;
                break;
            }
        }
        if (!has_empty && tinylfu) {
            const uint8_t cand_f = sketches[st_idx].estimate(key);
            const uint8_t vic_f = sketches[st_idx].estimate(st[victim]);
            if (cand_f < vic_f) {
                // Reject colder one-shot scan row; give surviving hot victim a second-chance MRU touch.
                lru[s] = lru_touch(lru[s], victim);
                rejected.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        st[victim] = key;
        freq[s * kWays + victim] = 1;
        memcpy(&data[(s * kWays + victim) * row_bytes], src, row_bytes);
        lru[s] = lru_touch(lru[s], victim);
        inserts.fetch_add(1, std::memory_order_relaxed);
    }

    // Prewarm insertion: fills empty slots (or LRU slot if none empty) without overwriting already-present live rows.
    // Under TinyLFU, seeds frequency=4 so manifest hot rows resist hash-collision noise during immediate 1-shot cold scans
    // while still aging out cleanly if unused across subsequent halving windows.
    bool put_prewarm(int li, uint64_t row_id, const uint8_t *src) {
        if (!num_sets) return false;
        const uint64_t key = make_key(li, row_id);
        const size_t s = set_of(key);
        const size_t st_idx = s & (kStripes - 1);
        std::lock_guard<std::mutex> lk(stripes[st_idx]);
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
        if (tinylfu) {
            for (int r = 0; r < 4; r++) sketches[st_idx].observe(key);
        }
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
        const uint64_t rej = rejected.load(std::memory_order_relaxed);
        const uint64_t pw = prewarmed.load(std::memory_order_relaxed);
        if (h + m > 0 || pw > 0) {
            fprintf(stderr, "stbl: engram RAM cache (%zu sets x 4 ways = %zu rows, tinylfu=%d): hits=%llu misses=%llu (%.2f%% hit) inserts=%llu rejected=%llu prewarmed=%llu\n",
                    num_sets, num_sets * kWays, tinylfu ? 1 : 0, (unsigned long long)h, (unsigned long long)m,
                    (h + m) ? 100.0 * (double)h / (double)(h + m) : 0.0,
                    (unsigned long long)ins, (unsigned long long)rej, (unsigned long long)pw);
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
