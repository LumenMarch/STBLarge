// STBL_GDEC: the x64 layout on the CPU (core/entx_format.h, with STBL_GDEC_XDEC=1 core/entx_fast.h's variant; the GPU-decode microbenchmark's encoder / decoder as is,
// md5 8e183ce0) and ent's helpers the x64 store needs, compiled by the host
// compiler at -O3 as stbl/ent_decode.cpp (the NEON join), linked last; core/gdec_store.cu reaches them through these C
// functions, so that ent's inline functions keep their callers in stbl/model.cu.
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "core/crc32c.h"
#include "core/entx_fast.h"
#include "core/entx_format.h"
#include "core/gdec_api.h"

namespace {

// The median by an insertion sort (no std::sort: its instances share their names with stbl/model.cu's, so linking both could swap model.cu's copies).
double gdec_median(std::vector<double> &d) {
    if (d.empty()) return 0;
    for (size_t i = 1; i < d.size(); i++)
        for (size_t j = i; j > 0 && d[j] < d[j - 1]; j--) std::swap(d[j], d[j - 1]);
    return d[d.size() / 2];
}

long long gdec_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Until *v may have changed: ldaxr arms the exclusive monitor on v's line and wfe sleeps the core (clock-gated) until an event: a
// store to that line by another CPU, an sev, or the kernel's timer event stream. Both are EL0 instructions (Linux runs user space
// with WFE untrapped); not aarch64 or wfe off: a yield.
inline void gdec_wait_change(std::atomic<int> *v, int wfe) {
#if defined(__aarch64__)
    if (wfe) {
        int x;
        asm volatile("ldaxr %w0, [%1]" : "=&r"(x) : "r"(v) : "memory");
        if (!x) asm volatile("wfe" ::: "memory");
        return;
    }
    asm volatile("yield" ::: "memory");
#else
    (void)v, (void)wfe;
    std::this_thread::yield();
#endif
}

thread_local int gdec_slot = -1;  // the decode thread's number among the copied decode threads (STBL_GDEC_AWAKE)
int g_xdec = 0;                   // STBL_GDEC_XDEC

}  // namespace

extern "C" {

// STBL_GDEC_AWAKE: the first `want` decode threads to ask (slots in order of their first wait) wait awake.
int stbl_gdec_awake_role(GdecAwake *a) {
    if (gdec_slot < 0) gdec_slot = a->slots.fetch_add(1, std::memory_order_relaxed);
    return gdec_slot < a->want.load(std::memory_order_relaxed) ? 1 : 0;
}

// Waits awake: until a work item is queued (hit), stop, or this thread is no longer one of the wanted (back). The time is counted
// apart from the decode's core time (ns).
void stbl_gdec_awake_wait(GdecAwake *a) {
    const long long t0 = gdec_ns();
    for (;;) {
        if (a->nq->load(std::memory_order_acquire) > 0) {
            a->hit.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        if (a->stop.load(std::memory_order_relaxed)) break;
        if (gdec_slot >= a->want.load(std::memory_order_relaxed)) {
            a->back.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        gdec_wait_change(a->nq, a->wfe);
    }
    a->ns.fetch_add((uint64_t)(gdec_ns() - t0), std::memory_order_relaxed);
}

// The load's measure of an awake waiter's reaction: a thread on cpu waits as stbl_gdec_awake_wait does on a counter that is raised
// every 2 ms; write -> running, the median of rounds in us (0: none taken).
double stbl_gdec_awake_us(int cpu, int wfe, int rounds) {
    std::atomic<int> v{0}, quit{0};
    std::atomic<long long> seen{0};
    std::thread th([&] {
#ifdef __linux__
        if (cpu >= 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpu, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
#else
        (void)cpu;
#endif
        while (!quit.load()) {
            if (v.load(std::memory_order_acquire)) {
                seen.store(gdec_ns());
                v.store(0, std::memory_order_release);
            }
            gdec_wait_change(&v, wfe);
        }
    });
    std::vector<double> d;
    for (int r = 0; r < rounds; r++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        seen.store(0);
        const long long t0 = gdec_ns();
        v.store(1, std::memory_order_release);
        const long long until = t0 + 100000000;
        while (!seen.load() && gdec_ns() < until) std::this_thread::yield();
        if (seen.load()) d.push_back((seen.load() - t0) / 1e3);
        while (v.load() && gdec_ns() < until) std::this_thread::yield();
    }
    quit.store(1);
    v.fetch_add(0);  // a store to the line: the waiter's wfe ends
    th.join();
    return gdec_median(d);
}

void stbl_gdec_set_xdec(int on) { g_xdec = on; }

// The load's measure of the decode threads' wake-up (STBL_GDEC_SPIN_US's default): a thread on cpu sleeps on a condition variable,
// is notified every 2 ms, and the time from the notify to its running is taken; the median of rounds, in us (0: none taken).
double stbl_gdec_wake_us(int cpu, int rounds) {
    auto now = [] { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    std::mutex mu;
    std::condition_variable cv;
    int seq = 0;
    bool stop = false;
    std::atomic<long long> woke{0};
    std::atomic<int> seen{0};
    std::thread th([&] {
#ifdef __linux__
        if (cpu >= 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpu, &cs);
            pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
#else
        (void)cpu;
#endif
        std::unique_lock<std::mutex> lk(mu);
        for (int k = 0;;) {
            cv.wait(lk, [&] { return stop || seq != k; });
            if (stop) return;
            woke.store(now()), k = seq, seen.store(k);
        }
    });
    std::vector<double> d;
    for (int r = 1; r <= rounds; r++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        long long t0;
        {
            std::lock_guard<std::mutex> lk(mu);
            seq = r, t0 = now();
        }
        cv.notify_one();
        const long long until = now() + 100000000;
        while (seen.load() != r && now() < until) std::this_thread::yield();
        if (seen.load() == r) d.push_back((woke.load() - t0) / 1e3);
    }
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_one();
    th.join();
    return gdec_median(d);
}

int stbl_entx_header(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, void *hdr) {
    return entx::header(p, bytes, S, nr, *(ent::PieceHdr *)hdr) ? 1 : 0;
}

void stbl_entx_decode_units(const uint8_t *piece, const void *hdr, const void *table, uint32_t S, uint32_t nr, int u0, int u1, uint8_t *out,
                            uint8_t *tmp) {
    const ent::PieceHdr &h = *(const ent::PieceHdr *)hdr;
    const ent::Table &t = *(const ent::Table *)table;
    if (g_xdec) {
        for (int u = u0; u < u1; u++) entxf::decode_unit(piece, h, t, S, nr, u, out, tmp, true, true);
        return;
    }
    for (int u = u0; u < u1; u++) entx::decode_unit(piece, h, t, S, nr, u, out, tmp);
}

int stbl_entx_decode(const uint8_t *p, uint64_t bytes, uint32_t S, uint32_t nr, const void *tables, int ntables, uint8_t *out, uint8_t *tmp) {
    return entx::decode(p, bytes, S, nr, (const ent::Table *)tables, ntables, out, tmp) ? 1 : 0;
}

int stbl_entx_build_table(const uint8_t *len16, void *table) { return ent::build_table(len16, *(ent::Table *)table) ? 1 : 0; }

uint32_t stbl_entx_crc32c(const void *p, uint64_t n) { return stblcrc::crc32c(0, p, n); }
uint32_t stbl_crc32c_update(uint32_t crc, const void *p, uint64_t n) { return stblcrc::crc32c(crc, p, n); }

// STBL_GDEC_P7: a matrix's escapes (the 7-bit form, its rows' x64 bases) from its last piece: the last sub-block's esc0 + the escapes
// that sub-block's decode holds. piece: the piece's header (its first 144 bytes) and its last sub-block in place (the bytes between
// may be anything: only sub-block 31 is read); out: 2 MiB (unit 31 lands at its place), tmp: 64 Ki + 16. ~0u: not an x64 piece.
uint32_t stbl_p7c_tail_escapes(const uint8_t *piece, uint64_t bytes, uint32_t S, uint32_t lgk, const void *tables, int ntables, uint8_t *out,
                               uint8_t *tmp) {
    ent::PieceHdr h;
    if (bytes < sizeof h) return ~0u;
    memcpy(&h, piece, sizeof h);
    const uint32_t nr = entx::kSub >> lgk, sub = h.off[entx::kNSub - 1];
    if (h.magic != (entx::kMagicX | S) || h.n != entx::kVals || h.nsub != entx::kNSub || S < 32 || (int)h.table >= ntables ||
        (uint64_t)sub + 4 * S + 4 + nr > bytes)
        return ~0u;
    entx::decode_unit(piece, h, ((const ent::Table *)tables)[h.table], S, nr, (int)entx::kNSub - 1, out, tmp);
    const uint8_t *base = piece + sub + 4 * S + 4, *v = out + (size_t)(entx::kNSub - 1) * entx::kSub;
    uint32_t esc0, n = 0;
    memcpy(&esc0, piece + sub + 2 * S, 4);
    for (uint32_t i = 0; i < entx::kSub; i++) n += ((uint32_t)((v[i] >> 3) & 15) - base[i >> lgk]) >= 7;
    return esc0 + n;
}

// STBL_GDEC_P7's load scan: matrix i's escapes (stbl_p7c_tail_escapes) from its last piece at off[i] of file fi[i] (coded len[i]
// bytes; log2 row length lgk[i]), on `threads` threads (0: one a CPU), buffered preads of the piece's first 4 KiB and its last
// sub-block only.
// 0, or -1 - i for the first matrix that failed (a read, or not an x64 piece).
int stbl_p7c_scan(int nfiles, const char *const *paths, int n, const int *fi, const uint64_t *off, const uint32_t *len, const uint8_t *lgk,
                  uint32_t S, const void *tables, int ntables, int threads, uint32_t *escapes) {
    std::vector<int> fd(nfiles, -1);
    int bad = 0;
    for (int f = 0; f < nfiles; f++)
        if ((fd[f] = open(paths[f], O_RDONLY)) < 0) bad = 1;
    std::atomic<int> next{0}, fail{n};
    auto run = [&] {
        std::vector<uint8_t> buf(entx::kVals + 2 * 4096 + 64, 0), out(entx::kVals), tmp(entx::kSub + 16);
        for (int i; (i = next.fetch_add(1)) < n;) {
            const uint64_t up = ((uint64_t)len[i] + 4095) / 4096 * 4096;
            uint32_t o31 = 0;
            bool ok = up <= entx::kVals && pread(fd[fi[i]], buf.data(), 4096, (off_t)off[i]) == 4096;
            if (ok) memcpy(&o31, buf.data() + 16 + 4 * (entx::kNSub - 1), 4);
            const uint64_t a = (uint64_t)o31 / 4096 * 4096;
            ok = ok && o31 < len[i] && (a < 4096 || pread(fd[fi[i]], buf.data() + a, up - a, (off_t)(off[i] + a)) == (ssize_t)(up - a));
            if (ok && a < 4096 && up > 4096) ok = pread(fd[fi[i]], buf.data() + 4096, up - 4096, (off_t)(off[i] + 4096)) == (ssize_t)(up - 4096);
            const uint32_t e = ok ? stbl_p7c_tail_escapes(buf.data(), len[i], S, lgk[i], tables, ntables, out.data(), tmp.data()) : ~0u;
            if (e == ~0u) {
                int f = fail.load();
                while (i < f && !fail.compare_exchange_weak(f, i)) {
                }
            }
            escapes[i] = e;
        }
    };
    if (threads <= 0) threads = (int)std::max(1u, std::thread::hardware_concurrency());
    if (!bad) {
        std::vector<std::thread> th;
        for (int t = 1; t < threads; t++) th.emplace_back(run);
        run();
        for (std::thread &t : th) t.join();
    }
    for (int f = 0; f < nfiles; f++)
        if (fd[f] >= 0) close(fd[f]);
    return bad ? -1 - n : fail.load() < n ? -1 - fail.load() : 0;
}

// STBL_CACHE_CHECK with STBL_GDEC_P7: rows 0 .. nr - 1 of a 7-bit matrix (p7::decode_rows; rowoff into exc as stored) into out
void stbl_p7c_decode_rows(const uint8_t *codes, const uint8_t *base, const uint32_t *rowoff, const uint8_t *exc, int k, int nr, uint8_t *out) {
    p7::decode_rows(codes, base, rowoff, exc, k, 0, nr, out);
}

// STBL_GDEC_P7: a piece stored as is (FP8 rows 0 .. nr - 1 of k) in the 7-bit form: codes / base / rowoff (+ esc0, the matrix's escapes
// before the piece; nr + 1 entries: p7::encode_rows also writes rowoff[nr]) / exc (the piece's escapes from 0; nr k + 1 bytes of room). Returns its escapes. stbl_p7c_count_piece: only those.
uint32_t stbl_p7c_encode_piece(const uint8_t *fp8, int k, int nr, uint32_t esc0, uint8_t *codes, uint8_t *base, uint32_t *rowoff, uint8_t *exc) {
    const uint32_t n = p7::encode_rows(fp8, k, 0, nr, codes, base, rowoff, nullptr, exc, 0);
    for (int r = 0; r < nr; r++) rowoff[r] += esc0;
    return n;
}
uint32_t stbl_p7c_count_piece(const uint8_t *fp8, int k, int nr) { return (uint32_t)p7::count_escapes(fp8, nr, k); }

// STBL_GDEC_P7's load: a matrix's escapes through the end of derived piece idx of the file at path (len: its pieces' index words, bit 31
// stored as is; stride: an expert's bytes, dseg_at / seg_lgk: its ns segments' offsets and log2 row lengths): the pieces stored as
// is back from idx counted from their bytes, then the coded piece before them by its last sub-block (or 0 at the segment's start).
// ~0u on a failed read or a piece that is not one.
uint32_t stbl_p7c_through(const char *path, const uint32_t *len, uint64_t idx, uint64_t stride, const uint64_t *dseg_at, int ns,
                          const uint32_t *seg_lgk, uint32_t S, const void *tables, int ntables) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return ~0u;
    std::vector<uint8_t> buf(entx::kVals + 2 * 4096 + 64, 0), out(entx::kVals), tmp(entx::kSub + 16);
    uint64_t total = 0;
    bool ok = true;
    for (uint64_t i = idx;; i--) {
        const uint64_t rem = i * entx::kVals % stride;
        int p = 0;
        while (p + 1 < ns && dseg_at[p + 1] <= rem) p++;
        const uint64_t q = (rem - dseg_at[p]) / entx::kVals;
        const uint32_t v = len[i], k = 1u << seg_lgk[p];
        if (v & 0x80000000u) {
            ok = pread(fd, buf.data(), entx::kVals, (off_t)(i * entx::kVals)) == (ssize_t)entx::kVals;
            if (!ok) break;
            total += stbl_p7c_count_piece(buf.data(), (int)k, (int)(entx::kVals / k));
            if (!q) break;
            continue;
        }
        const uint64_t up = ((uint64_t)v + 4095) / 4096 * 4096;
        ok = up <= entx::kVals && pread(fd, buf.data(), up, (off_t)(i * entx::kVals)) == (ssize_t)up;
        const uint32_t n = ok ? stbl_p7c_tail_escapes(buf.data(), v, S, seg_lgk[p], tables, ntables, out.data(), tmp.data()) : ~0u;
        ok = n != ~0u;
        total += ok ? n : 0;
        break;
    }
    close(fd);
    return ok && total < ~0u ? (uint32_t)total : ~0u;
}

}  // extern "C"
