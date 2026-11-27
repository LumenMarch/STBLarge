// V1-style unit test of STBL_MEMGUARD (core/memguard.h, core/memguard.cu), CPU only (the hostcheck stubs): the /proc parsers,
// the judgement on sample series shaped like measured runs, the band / slot geometry, which bands a shrink or a growth
// picks, and the cache's bookkeeping through mg_shrink / mg_grow on a stbl_model built by hand (no slot that is not fully
// mapped is ever free or holds an expert; take_slot never hands one out; the coldest experts go). Prints one line per check
// and exits 1 when one fails.
//   memguard
#include <cuda.h>
#include <stdint.h>

#include <set>
#include <vector>

// cuMemUnmap recorded (the hostcheck stub is a template; an exact non-template match wins)
static std::vector<std::pair<unsigned long long, unsigned long long>> g_unmaps;
CUresult cuMemUnmap(CUdeviceptr p, uint64_t n) {
    g_unmaps.push_back({p, n});
    return 0;
}

#include "model.cu"

static int bad = 0, checks = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        checks++;                                \
        printf("%s: ", (cond) ? "ok" : "FAIL");  \
        printf(__VA_ARGS__);                     \
        printf("\n");                            \
        bad += !(cond);                          \
    } while (0)

static const double GiB = 1ull << 30, MiB = 1 << 20;

static MgSample smp(double t, double free_gib, double avail_gib = 20, double swap_free_gib = 14, int64_t pswpin = 0,
                    int64_t majflt = 0, double vmswap_mib = 0, int64_t psi_some = 0) {
    MgSample s;
    s.t = t;
    s.mem_free = (int64_t)(free_gib * GiB), s.mem_avail = (int64_t)(avail_gib * GiB), s.swap_free = (int64_t)(swap_free_gib * GiB);
    s.pswpin = pswpin, s.pswpout = 0, s.psi_some = psi_some, s.psi_full = 0;
    s.self_majflt = majflt, s.self_swap = (int64_t)(vmswap_mib * MiB);
    return s;
}

static void test_parsers() {
    MgSample s;
    mg_parse_meminfo("MemTotal:       127598700 kB\nMemFree:        61877924 kB\nMemAvailable:   112288384 kB\n"
                     "SwapCached:        12 kB\nSwapTotal:      16777212 kB\nSwapFree:       15517160 kB\n", s);
    CHECK(s.mem_free == 61877924ll * 1024 && s.mem_avail == 112288384ll * 1024 && s.swap_free == 15517160ll * 1024,
          "meminfo MemFree / MemAvailable / SwapFree");
    mg_parse_vmstat("nr_free_pages 1\npswpin 5107773\npswpout 8242296\npgmajfault 4013625\n", s);
    CHECK(s.pswpin == 5107773 && s.pswpout == 8242296, "vmstat pswpin / pswpout");
    mg_parse_psi("some avg10=0.00 avg60=0.00 avg300=0.00 total=85763580\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=85548982\n", s);
    CHECK(s.psi_some == 85763580 && s.psi_full == 85548982, "PSI totals");
    MgSample n;
    mg_parse_psi("", n);
    CHECK(n.psi_some == -1 && n.psi_full == -1, "PSI absent (no CONFIG_PSI): -1");
    CHECK(mg_parse_majflt("4242 (python3 run (x).py) S 1 2 3 4 5 6 777 8 99 10 11 12") == 99, "stat majflt after a name with spaces and parentheses");
    mg_parse_status("Name:\tpython3\nVmRSS:\t  123 kB\nVmSwap:\t    2048 kB\n", s);
    CHECK(s.self_swap == 2048 * 1024, "status VmSwap");
    MgSample k;
    mg_parse_status("Name:\tkthread\n", k);
    CHECK(k.self_swap == -1, "status without VmSwap: -1");
    const MgSample live = mg_sample(0);  // this machine (Linux: real numbers; macOS: no /proc, all -1)
    printf("info: this machine: MemFree %lld, VmSwap %lld, majflt %lld, PSI some %lld\n", (long long)live.mem_free,
           (long long)live.self_swap, (long long)live.self_majflt, (long long)live.psi_some);
}

// Runs a series through the judge with the given live / full bytes; returns the verdicts that act.
static std::vector<std::pair<double, MgVerdict>> run(const MgCfg &c, const std::vector<MgSample> &ss, int64_t live, int64_t full,
                                                     bool apply = false) {
    MgJudge j;
    std::vector<std::pair<double, MgVerdict>> out;
    const int64_t band = 128 << 20;
    for (const MgSample &s : ss) {
        const MgVerdict v = mg_judge(c, j, s, live, full, band);
        if (v.bytes) {
            out.push_back({s.t, v});
            if (apply) live = std::min(full, live - v.bytes), mg_acted(j, s.t, v);
        }
    }
    return out;
}

static double first_of(const std::vector<std::pair<double, MgVerdict>> &v, int why, double after = -1) {
    for (auto &x : v)
        if (x.second.why == why && x.first > after) return x.first;
    return -1;
}

static void test_judge() {
    MgCfg c1;
    c1.mode = 1;
    MgCfg c2 = c1;
    c2.mode = 2;
    const int64_t full = (int64_t)(103.4 * GiB);
    std::vector<MgSample> ss;
    // a normal turbo run (s13h): MemFree about 2 GiB, the engine never swapped, a few system swap-ins
    for (int i = 0; i < 400; i++) ss.push_back(smp(i * 0.25, 2.0 + 0.2 * sin(i * 0.1), 6, 14.8, i * 3, i / 10));
    CHECK(run(c1, ss, full, full).empty() && run(c2, ss, full, full).empty(), "normal turbo run (free ~2 GiB, no engine swap): nothing, modes 1 and 2");
    ss.clear();
    // stress2 / engdec turbo: MemFree on the watermarks (0.64 - 1.0 GiB), other pages swapped in (5,262 in 117 rounds), the
    // engine never swapped, its major faults 500/s
    for (int i = 0; i < 2400; i++) ss.push_back(smp(i * 0.25, 0.64 + 0.36 * (i % 7) / 6.0, 2.7, 14.8, i * 2, i * 125));
    CHECK(run(c1, ss, full, full).empty(), "MemFree 0.64 - 1.0 GiB for 10 min, engine not swapped, 500 faults/s: mode 1 nothing");
    ss.clear();
    // the TMA first launch (scalesm): free down to 1.65 GiB, 1600 other swap-ins/s
    for (int i = 0; i < 400; i++) ss.push_back(smp(i * 0.25, 1.65, 4, 14.5, i * 400, 0));
    CHECK(run(c1, ss, full, full).empty() && run(c2, ss, full, full).empty(), "free 1.65 GiB (above the line), 1600 swap-ins/s: nothing, modes 1 and 2");
    ss.clear();
    // pfmem: the engine swapped out (VmSwap +511 MiB in ~5 s) with MemFree 0.8 GiB
    for (int i = 0; i < 40; i++) ss.push_back(smp(i * 0.25, 0.8, 5, 14, i * 100, 0, i * 25.0));
    auto v = run(c1, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgSelf && fabs(v[0].second.bytes - 1.2 * GiB) < 1e6 && v[0].first >= 1.0 && v[0].first <= 2.25,
          "pfmem-like: engine swapped out at free 0.8 GiB: shrink by 1.2 GiB (to the 2 GiB target) at %.2f s",
          v.empty() ? -1 : v[0].first);
    v = run(c1, ss, full, full, true);
    bool spaced = true;
    for (size_t i = 1; i < v.size(); i++) spaced &= v[i].first - v[i - 1].first >= c1.cooldown_s;
    CHECK(v.size() >= 2 && spaced, "the same lack, acted on: the next shrink waits out the cooldown (%zu shrinks in 10 s)", v.size());
    ss.clear();
    // stress2 lbw114: the engine's VmSwap +116 MiB over the last minute at MemFree 0.76 GiB
    for (int i = 0; i < 240; i++) ss.push_back(smp(i * 0.25, 0.76, 3, 14, i * 160, i * 100, 313 + i * 116.0 / 240));
    v = run(c1, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgSelf, "stress2 lbw114-like: VmSwap +116 MiB in a minute at free 0.76 GiB: shrink");
    ss.clear();
    // the engine's pages coming back in (VmSwap down 40 MiB/s) at free 0.9 GiB
    for (int i = 0; i < 20; i++) ss.push_back(smp(i * 0.25, 0.9, 5, 14, i * 2600, i * 2600, 400 - i * 10.0));
    v = run(c1, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgSelf, "engine swapped back in at free 0.9 GiB: shrink");
    ss.clear();
    for (int i = 0; i < 20; i++) ss.push_back(smp(i * 0.25, 6.0, 9, 14, i * 2600, i * 2600, 400 - i * 10.0));
    CHECK(run(c1, ss, full, full).empty(), "the same at free 6 GiB (recovery): nothing (shrinking would not help)");
    ss.clear();
    // code pages thrashing: 8000 major faults/s, no swap, free 0.7 GiB
    for (int i = 0; i < 20; i++) ss.push_back(smp(i * 0.25, 0.7, 2, 14, 0, i * 2000));
    v = run(c1, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgSelf, "8000 engine major faults/s at free 0.7 GiB: shrink");
    ss.clear();
    // other processes swapping hard (8000 pages/s) at free 0.7 GiB, the engine untouched
    for (int i = 0; i < 20; i++) ss.push_back(smp(i * 0.25, 0.7, 4, 12, i * 2000, 0, 0, i * 50000));
    CHECK(run(c1, ss, full, full).empty(), "others swapped at free 0.7 GiB: mode 1 (turbo) nothing");
    v = run(c2, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgOthers, "others swapped at free 0.7 GiB: mode 2 (agent) shrinks");
    ss.clear();
    // stress2 agent mode: MemFree 9.6 GiB, others swapped a little
    for (int i = 0; i < 400; i++) ss.push_back(smp(i * 0.25, 9.6, 13.4, 14.8, i * 4, 0));
    MgCfg c2a = c2;
    c2a.grow_avail = 16 * GiB;  // agent: the load's 15 GiB headroom + 1
    CHECK(run(c2a, ss, full, full).empty() && run(c2a, ss, full - (int64_t)(2 * GiB), full).empty(),
          "agent mode, free 9.6 / available 13.4 GiB: nothing (no growth into the agent's 15 GiB headroom either)");
    ss.clear();
    // about to run out: MemAvailable 0.6 + SwapFree 0.5 GiB, judged at once (no window needed)
    ss.push_back(smp(0, 0.3, 0.6, 0.5));
    v = run(c1, ss, full, full);
    CHECK(!v.empty() && v[0].second.why == kMgOom, "MemAvailable + SwapFree 1.1 GiB: shrink at the first sample, mode 1");
    ss.clear();
    for (int i = 0; i < 20; i++) ss.push_back(smp(i * 0.25, 0.3, 0.6, 0.5, 0, 0, i * 30.0));
    CHECK(run(c1, ss, (int64_t)(0.25 * full), full).empty(), "at the floor (25%% of the load's cache): nothing more");
    // growth: 30 s quiet, MemAvailable 12 GiB (grow_avail 5), live 90 of 103.4 GiB
    ss.clear();
    for (int i = 0; i < 200; i++) ss.push_back(smp(i * 0.25, 0.8, 12.0));
    v = run(c1, ss, (int64_t)(90 * GiB), full);
    CHECK(!v.empty() && v[0].second.why == kMgGrow && v[0].second.bytes == -(int64_t)(2 * GiB) && fabs(v[0].first - 30) < 1e-9,
          "quiet 30 s, MemAvailable 12 GiB (MemFree on the watermarks): grow by 2 GiB (the step) at %.2f s", v.empty() ? -1 : v[0].first);
    CHECK(run(c1, ss, full, full).empty(), "at the load's size: never grows");
    ss.clear();
    for (int i = 0; i < 200; i++) ss.push_back(smp(i * 0.25, 4.0, 5.1));
    CHECK(run(c1, ss, (int64_t)(90 * GiB), full).empty(), "MemAvailable 5.1 GiB (less than a band above 5): no growth");
    ss.clear();
    // turbo: running at MemAvailable 2.7 GiB with the full cache, an episode, then 4.0 GiB: grows back (keeps 3.2), though
    // below the load's headroom + 1 (5 GiB)
    for (int i = 0; i < 400; i++) {
        const double t = i * 0.25;
        ss.push_back(t < 40 ? smp(t, 0.9, 2.7) : t < 45 ? smp(t, 0.7, 2.0, 14, 0, 0, (t - 40) * 40) : smp(t, 0.9, 4.0, 14, 0, 0, 200));
    }
    v = run(c1, ss, full, full, true);
    CHECK(first_of(v, kMgSelf) >= 40 && first_of(v, kMgGrow) >= 44 + 30 - 1e-9,
          "turbo at MemAvailable 2.7 GiB: an episode shrinks (%.2f s), MemAvailable 4.0 after it grows back (%.2f s)",
          first_of(v, kMgSelf), first_of(v, kMgGrow));
    ss.clear();
    for (int i = 0; i < 240; i++) ss.push_back(smp(i * 0.25, i < 40 ? 0.8 : 3.0, 12, 14, 0, 0, i < 40 ? i * 30.0 : 1200.0));
    v = run(c1, ss, (int64_t)(90 * GiB), full, true);
    CHECK(!v.empty() && v[0].second.why == kMgSelf && first_of(v, kMgGrow) >= 9.75 + 30 - 1e-9,
          "10 s of engine swapping, then calm: shrinks first, growth only 30 s after the last lack (at %.2f s)", first_of(v, kMgGrow));
    // seesaw: every growth brings the engine's swapping back; the quiet time doubles each round
    {
        MgJudge j;
        int64_t live = (int64_t)(90 * GiB);
        double vm = 0, swap_until = 10;
        std::vector<double> grows;
        for (int i = 0; i < 4 * 1200; i++) {
            const double t = i * 0.25;
            const bool swapping = t < swap_until;
            if (swapping) vm += 2;
            const MgVerdict x = mg_judge(c1, j, smp(t, swapping ? 0.8 : 3.0, 12, 14, 0, 0, vm), live, full, 128 << 20);
            if (!x.bytes) continue;
            live = std::min(full, live - x.bytes);
            mg_acted(j, t, x);
            if (x.why == kMgGrow) grows.push_back(t), swap_until = t + 5;  // the growth makes it swap again for 5 s
        }
        bool doubling = grows.size() >= 3;
        for (size_t i = 2; i < grows.size(); i++) doubling &= grows[i] - grows[i - 1] > 1.6 * (grows[i - 1] - grows[i - 2]);
        std::string gaps;
        for (size_t i = 1; i < grows.size(); i++) gaps += " " + std::to_string((int)(grows[i] - grows[i - 1]));
        CHECK(doubling, "growth that brings swapping back: the gaps between growths roughly double (%zu growths in 20 min, gaps%s s)",
              grows.size(), gaps.c_str());
    }
    MgCfg c0;
    ss.clear();
    for (int i = 0; i < 40; i++) ss.push_back(smp(i * 0.25, 0.2, 0.3, 0.1, 0, 0, i * 100.0));
    CHECK(run(c0, ss, full, full).empty(), "mode 0: never");
}

static void test_geometry() {
    bool ok = true;
    int cases = 0;
    for (uint64_t sb : {18800640ull, 2ull << 20, 3ull << 20, 300ull << 20, 4096ull * 4097})
        for (uint64_t band : {2ull << 20, 64ull << 20, 128ull << 20, 1ull << 30})
            for (int slots : {1, 7, 100, 333}) {
                MgGeom g;
                g.slots = slots, g.slot_bytes = sb, g.band = band;
                const uint64_t gran = 2 << 20;
                g.total = (slots * sb + gran - 1) / gran * gran;
                for (int s = 0; s < slots; s++)
                    for (int b = 0; b < g.nb(); b++) {
                        const bool touch = (uint64_t)s * sb < g.band_at(b) + g.band_len(b) && (uint64_t)(s + 1) * sb > g.band_at(b);
                        const bool says = b >= g.band_lo(s) && b <= g.band_hi(s);
                        const bool says2 = s >= g.slot_lo(b) && s <= g.slot_hi(b);
                        ok &= touch == says && touch == says2;
                    }
                uint64_t sum = 0;
                for (int b = 0; b < g.nb(); b++) sum += g.band_len(b);
                ok &= sum == g.total;
                cases++;
            }
    CHECK(ok, "band / slot geometry against brute force (%d shapes)", cases);
}

static void test_pick() {
    MgGeom g;
    g.slots = 200, g.slot_bytes = 18800640, g.band = 128 << 20;
    g.total = (g.slots * g.slot_bytes + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    std::vector<int8_t> st(g.slots, kSlotHeld);
    std::vector<double> score(g.slots);
    for (int s = 0; s < g.slots; s++) score[s] = 1000 - s;  // slot 199 coldest
    const int busy_band = g.band_lo(195);
    st[195] = kSlotBusy;  // the coldest full band has a busy slot: never that one
    std::vector<char> mapped(g.nb(), 1);
    const std::vector<float> warm = mg_warmth(score);
    auto bands = mg_pick_shrink(g, mapped, st, warm, 128 << 20);
    int want = -1;  // brute force: the eligible band of the least cost per byte
    double want_c = 0;
    for (int b = 0; b < g.nb(); b++) {
        double c = 0;
        bool ok = true;
        for (int s = g.slot_lo(b); s <= g.slot_hi(b); s++) ok &= st[s] != kSlotBusy, c += 0.01 + warm[s];
        c /= g.band_len(b);
        if (ok && (want < 0 || c < want_c)) want = b, want_c = c;
    }
    CHECK(bands.size() == 1 && bands[0] == want && bands[0] != busy_band && !mapped[want],
          "shrink picks the band of the least cost per byte without a busy slot (band %d, brute force %d, busy %d)",
          bands.empty() ? -1 : bands[0], want, busy_band);
    st[195] = kSlotHeld;
    std::vector<char> m2(g.nb(), 1);
    bands = mg_pick_shrink(g, m2, st, mg_warmth(score), 3ull << 30);
    uint64_t got = 0;
    for (int b : bands) got += g.band_len(b);
    std::set<int> bs(bands.begin(), bands.end());
    bool tail = true;  // the coldest are the highest slots: the bands taken are the top ones
    for (int b = 0; b < g.nb(); b++) tail &= bs.count(b) == (b >= g.nb() - (int)bands.size());
    CHECK(got >= (3ull << 30) && got < (3ull << 30) + (128ull << 20) && tail, "3 GiB: whole bands, the coldest run (%zu bands)", bands.size());
    std::vector<int8_t> busy(g.slots, kSlotBusy);
    std::vector<char> m3(g.nb(), 1);
    CHECK(mg_pick_shrink(g, m3, busy, mg_warmth(score), 1 << 30).empty(), "every slot busy: nothing picked");
    // growth: from m2 (top bands out), one band back: the one that gives back the most slots
    std::vector<char> m4 = m2;
    const auto gb = mg_pick_grow(g, m4, 128 << 20);
    int before = 0, after = 0;
    for (int s = 0; s < g.slots; s++) before += mg_usable(g, m2, s), after += mg_usable(g, m4, s);
    CHECK(gb.size() == 1 && after - before >= 6, "growth by a band gives back %d slots", after - before);
    std::vector<char> m5 = m2;
    mg_pick_grow(g, m5, 1ull << 40);
    int all = 0;
    for (int s = 0; s < g.slots; s++) all += mg_usable(g, m5, s);
    CHECK(all == g.slots, "growth by everything maps every band again");
}

// A model with a cache of `slots` slots, `held` of them holding experts (key = slot number; the LRU front the warmest:
// key 0), the rest free; the guard in mode 1 over it (no sampler thread).
static stbl_model *make(int slots, int held) {
    stbl_model *m = new stbl_model();
    m->c.experts = 1 << 21;  // every key below is expert (key) of group 0, as the eviction scan's copy indexes them
    m->xg.resize(1);
    m->ec.slots = slots, m->ec.slot_bytes = 18800640;
    m->ds_use.assign(slots, 0);  // as load sizes it (take_slot reads it on both read paths)
    m->ec.mem = (uint8_t *)(uintptr_t)(1ull << 40);
    for (int s = 0; s < held; s++) {
        const uint64_t key = (uint64_t)s;
        m->ec.lru.push_back(key);
        m->ec.where[key] = {s, std::prev(m->ec.lru.end())};
    }
    m->next_slot = held;  // never used: the rest
    evs_open(m);          // as the load: the eviction scan's copy (built from the list at the first scan)
    m->mg = new MemGuard();
    MemGuard &mg = *m->mg;
    mg.cfg.mode = 1;
    mg.g.slots = slots, mg.g.slot_bytes = m->ec.slot_bytes, mg.g.band = 128 << 20;
    mg.g.total = ((uint64_t)slots * mg.g.slot_bytes + (2 << 20) - 1) / (2 << 20) * (2 << 20);
    mg.base = (CUdeviceptr)(uintptr_t)m->ec.mem;
    mg.mapped.assign(mg.g.nb(), 1);
    mg.full = mg.live = mg.low = (int64_t)mg.g.total;
    return m;
}

// Every free slot and every cached expert's slot is fully mapped; no slot twice; the counts add up.
static bool consistent(const stbl_model *m, const char *what) {
    const MemGuard &mg = *m->mg;
    std::vector<int> seen(m->ec.slots, 0);
    bool ok = true;
    for (int s : m->free_slots) ok &= mg_usable(mg.g, mg.mapped, s), seen[s]++;
    for (int s = m->next_slot; s < m->ec.slots; s++) ok &= mg_usable(mg.g, mg.mapped, s), seen[s]++;
    for (auto &kv : m->ec.where) ok &= mg_usable(mg.g, mg.mapped, kv.second.first), seen[kv.second.first]++;
    int usable = 0, once = 0;
    for (int s = 0; s < m->ec.slots; s++) {
        usable += mg_usable(mg.g, mg.mapped, s);
        ok &= seen[s] <= 1;
        once += seen[s] == 1;
    }
    ok &= once == usable && m->ec.where.size() == m->ec.lru.size();
    if (!ok) printf("  (%s: usable %d, listed %d)\n", what, usable, once);
    return ok;
}

static void test_bookkeeping() {
    stbl_model *m = make(600, 500);
    MemGuard &mg = *m->mg;
    g_unmaps.clear();
    mg.free_at_judge = (int64_t)(0.8 * GiB);
    mg_shrink(m, (uint64_t)(1.2 * GiB), kMgSelf);
    const int64_t freed = mg.full - mg.live;
    bool inrange = true;
    int64_t sum = 0;
    for (auto &u : g_unmaps) {
        const int b = (int)((u.first - mg.base) / mg.g.band);
        inrange &= u.first >= mg.base && (u.first - mg.base) % mg.g.band == 0 && u.second == mg.g.band_len(b) && !mg.mapped[b];
        sum += (int64_t)u.second;
    }
    CHECK(freed >= (int64_t)(1.2 * GiB) && freed < (int64_t)(1.2 * GiB) + (128 << 20) && sum == freed,
          "shrink 1.2 GiB: %lld MiB in %zu cuMemUnmap calls", (long long)(freed >> 20), g_unmaps.size());
    CHECK(inrange, "each cuMemUnmap is one whole band of the cache, marked unmapped");
    CHECK(consistent(m, "after shrink"), "after the shrink: every free or cached slot fully mapped, each slot in one list");
    // the never-used slots (500..599) are the cheapest: taken first, so no expert should have gone for 1.2 GiB
    CHECK(mg.evicted == 0 && m->ec.where.size() == 500, "the free slots go first (evicted %llu)", (unsigned long long)mg.evicted);
    mg_shrink(m, 2ull << 30, kMgSelf);
    std::set<uint64_t> left;
    for (auto &kv : m->ec.where) left.insert(kv.first);
    uint64_t cold_gone = 0, warm_gone = 0;
    for (uint64_t k = 0; k < 500; k++)
        if (!left.count(k)) (k >= 250 ? cold_gone : warm_gone)++;
    CHECK(mg.evicted > 0 && warm_gone == 0 && cold_gone == mg.evicted,
          "next 2 GiB: experts evicted from the cold half only (%llu cold, %llu warm)", (unsigned long long)cold_gone,
          (unsigned long long)warm_gone);
    CHECK(consistent(m, "after second shrink"), "after the second shrink: consistent");
    // the engine keeps taking slots: never one that is not mapped
    bool ok = true;
    uint64_t next_key = 1u << 20;
    for (int i = 0; i < 3000; i++) {
        const int s = take_slot(m);
        ok &= mg_usable(mg.g, mg.mapped, s);
        m->ec.lru.push_front(next_key);
        m->ec.where[next_key] = {s, m->ec.lru.begin()};
        evs_front(m, next_key++, s);  // as the engine's call sites: every change of the list is followed by its hook
    }
    CHECK(ok && consistent(m, "after takes"), "3000 take_slot calls after the shrinks: only mapped slots");
    // a slot pinned by STBL_WAVE (busy): its band stays
    const int pin_slot = m->ec.where.begin()->second.first;
    m->wave_pin.push_back(m->ec.where.begin()->first);
    std::vector<char> before = mg.mapped;
    mg_shrink(m, 1ull << 40, kMgSelf);  // as much as it can
    CHECK(mg_usable(mg.g, mg.mapped, pin_slot) && consistent(m, "after shrink all"),
          "shrink of everything: the pinned slot's bands stay mapped; consistent");
    m->wave_pin.clear();
    mg_grow(m, 1ull << 40);
    CHECK(mg.live == mg.full && consistent(m, "after grow") && mg_live_slots(m) == m->ec.slots,
          "grow of everything: every band mapped again, every slot usable (%d)", mg_live_slots(m));
    ok = true;
    for (int i = 0; i < 2000; i++) {
        const int s = take_slot(m);
        ok &= mg_usable(mg.g, mg.mapped, s);
        m->ec.lru.push_front(next_key);
        m->ec.where[next_key] = {s, m->ec.lru.begin()};
        evs_front(m, next_key++, s);  // as the engine's call sites: every change of the list is followed by its hook
    }
    CHECK(ok && consistent(m, "after takes 2"), "2000 more take_slot calls: consistent");
    // the eviction's own order with STBL_EVICT_TAIL: decayed use counts decide the warmth, not recency
    stbl_model *m2 = make(300, 300);
    m2->ev_tail = 1024;
    m2->ev_freq.assign((size_t)m2->c.experts, 0.0);
    for (int s = 0; s < 300; s++) m2->ev_freq[s] = s < 150 ? 1.0 : 50.0;  // the most recent half (keys 0..149) used least
    m2->mg->free_at_judge = 0;
    mg_shrink(m2, 1ull << 30, kMgSelf);
    bool low_only = true;
    std::string gone;
    for (uint64_t k = 0; k < 300; k++)
        if (!m2->ec.where.count(k)) low_only &= k < 150, gone += " " + std::to_string(k);
    if (!low_only) printf("  (evicted:%s)\n", gone.c_str());
    CHECK(low_only && m2->mg->evicted > 0 && consistent(m2, "ev_tail"),
          "with decayed use counts: the least used go though recently used (%llu evicted)", (unsigned long long)m2->mg->evicted);
}

int main() {
    test_parsers();
    test_judge();
    test_geometry();
    test_pick();
    test_bookkeeping();
    printf("%d checks, %d failed\n", checks, bad);
    return bad ? 1 : 0;
}
