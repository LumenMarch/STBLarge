// STBL_HEAD_ROWS (core/head_rows.h): the output head's rows from the drive. A compile unit of its own (its state stays out of
// model.cu), compiled as safetensors.cpp is and linked after everything else.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/head_rows.h"
#include "kernels.h"

namespace {

#define HK(x)                                                                                                                  \
    do {                                                                                                                       \
        cudaError_t e_ = (x);                                                                                                  \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("STBL_HEAD_ROWS: " #x ": ") + cudaGetErrorString(e_));     \
    } while (0)

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

struct Screen {  // one screened call
    int n = 0, rows = 0, ranges = 0, misses = 0, split = 0;
    float read_us = 0, post_us = 0, all_us = 0;  // post: from the candidates on the host to the kernels queued
};
struct FullHead {  // one full head
    int n = 0;
    float ms = 0;
    double bytes = 0;
    bool fallback = false;  // right after a screen of the same positions with a position past the cap
};
constexpr uint64_t kAlign = 4096;  // O_DIRECT: offsets, lengths and the buffer at 4 KiB (any device's logical block)
constexpr int kReadParts = 8;      // a chunk's read as this many concurrent reads (queue depth for the drive)

struct HeadRows {
    int mode = 0;                // 0 off, 1 on, 2 on and checked against the device copy
    const void *head = nullptr;  // what the engine passes as the head
    const void *real = nullptr;  // mode 2: the device copy
    void *vr = nullptr;          // mode 1: the address range of head
    size_t vr_bytes = 0;
    int fd = -1, dfd = -1;  // buffered (rows: the page cache is their cache) and O_DIRECT (full heads; -1: none, buffered then)
    uint64_t off = 0;
    int rows = 0, k = 0, cap = 0, npos = 0;
    size_t rb = 0;                       // bytes per row
    uint8_t *buf = nullptr;              // pinned [cap][rb]: a call's rows (the kernels read it in place) or a chunk of the head
    const void *buf_dev = nullptr;
    int *hc = nullptr;                   // pinned: count[n], then cand[n][cap], read back
    int *cw = nullptr;                   // pinned [npos][cap]: each candidate's row in buf
    const int *cw_dev = nullptr;
    float *tmp = nullptr;                // device [npos][cap]: a chunk's outputs
    bool nowait = true, busy = false;
    const float *last_x = nullptr;  // the last screen's input and positions, and whether a position was past the cap
    int last_n = 0;
    bool last_over = false;
    std::vector<int> u;
    std::vector<Screen> sc;
    std::vector<FullHead> fu;
    std::vector<Screen> sf;  // stbl_hr_fin's calls (sampling's candidates)
    // mode 2
    int *ref = nullptr, *out2 = nullptr, *out3 = nullptr;  // device [npos][4]
    float *y2 = nullptr;                                     // device [npos][rows]
    unsigned long long c_scr = 0, c_pos = 0, c_vals = 0, c_bad = 0, c_full = 0, c_logits = 0, c_full_bad = 0;
    unsigned long long c_fin_vals = 0, c_fin_bad = 0;  // stbl_hr_fin's
};
HeadRows g;

bool read_all(int fd, uint8_t *dst, size_t len, uint64_t at) {
    while (len) {
        const ssize_t r = pread(fd, dst, len, (off_t)at);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        dst += r, len -= (size_t)r, at += (uint64_t)r;
    }
    return true;
}

// Rows u[0..U) (sorted, distinct) into buf[0..U): a run of consecutive rows is one read. A run the page cache holds whole
// (RWF_NOWAIT) is a hit; the others are asked for together (POSIX_FADV_WILLNEED), then read.
void read_rows(const int *u, int U, Screen &s) {
    std::vector<std::pair<int, int>> miss;  // (first index, rows)
    for (int i = 0; i < U;) {
        int j = i + 1;
        while (j < U && u[j] == u[j - 1] + 1) j++;
        s.ranges++;
        bool hit = false;
#ifdef RWF_NOWAIT
        if (g.nowait) {
            struct iovec v = {g.buf + (size_t)i * g.rb, (size_t)(j - i) * g.rb};
            const ssize_t r = preadv2(g.fd, &v, 1, (off_t)(g.off + (uint64_t)u[i] * g.rb), RWF_NOWAIT);
            if (r == (ssize_t)v.iov_len) hit = true;
            else if (r < 0 && errno != EAGAIN && errno != EINTR) g.nowait = false;  // not supported: plain reads from here on
        }
#endif
        if (!hit) miss.push_back({i, j - i});
        i = j;
    }
#ifdef POSIX_FADV_WILLNEED
    if (miss.size() > 1)
        for (const auto &m : miss) posix_fadvise(g.fd, (off_t)(g.off + (uint64_t)u[m.first] * g.rb), (off_t)(m.second * g.rb), POSIX_FADV_WILLNEED);
#endif
    for (const auto &m : miss)
        if (!read_all(g.fd, g.buf + (size_t)m.first * g.rb, (size_t)m.second * g.rb, g.off + (uint64_t)u[m.first] * g.rb))
            throw std::runtime_error("STBL_HEAD_ROWS: a row read failed");
    s.misses += (int)miss.size();
}

int slot_of(int row) { return (int)(std::lower_bound(g.u.begin(), g.u.end(), row) - g.u.begin()); }

// The screen's candidates on the device (count[n], cand[n][cap]: k_screen_select's) → their rows from the drive into buf and the
// screen's last two kernels on them, into out and val: all positions at once when their rows fit buf, else one by one.
void rows_fin(int *out, float *val, const float *x, const int *count, const int *cand, int n, int cap, cudaStream_t st, Screen &s,
              Clock::time_point t0) {
    int *hcnt = g.hc, *hcand = g.hc + n;
    if (cand == count + n) {
        HK(cudaMemcpyAsync(hcnt, count, (size_t)n * (1 + cap) * sizeof(int), cudaMemcpyDeviceToHost, st));
    } else {
        HK(cudaMemcpyAsync(hcnt, count, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost, st));
        HK(cudaMemcpyAsync(hcand, cand, (size_t)n * cap * sizeof(int), cudaMemcpyDeviceToHost, st));
    }
    HK(cudaStreamSynchronize(st));
    const auto t1 = Clock::now();
    double rd = 0;
    auto valid = [&](int j) { return hcnt[j] >= 1 && hcnt[j] <= cap; };
    auto collect = [&](int j0, int j1) {
        g.u.clear();
        for (int j = j0; j < j1; j++)
            if (valid(j)) g.u.insert(g.u.end(), hcand + (size_t)j * cap, hcand + (size_t)j * cap + hcnt[j]);
        std::sort(g.u.begin(), g.u.end());
        g.u.erase(std::unique(g.u.begin(), g.u.end()), g.u.end());
        for (int r : g.u)
            if (r < 0 || r >= g.rows) throw std::runtime_error("STBL_HEAD_ROWS: a candidate row out of range");
    };
    auto load = [&](int j0, int j1) {
        const auto tr = Clock::now();
        read_rows(g.u.data(), (int)g.u.size(), s);
        rd += us_since(tr);
        s.rows += (int)g.u.size();
        for (int j = j0; j < j1; j++)
            if (valid(j))
                for (int i = 0; i < hcnt[j]; i++) g.cw[(size_t)j * cap + i] = slot_of(hcand[(size_t)j * cap + i]);
    };
    collect(0, n);
    if ((int)g.u.size() <= g.cap) {
        load(0, n);
        stbl_head_screen_fin(out, val, g.buf_dev, x, g.k, g.cw_dev, cand, count, n, cap, st);
    } else {  // more rows than buf holds: position by position (each has at most cap)
        s.split = 1;
        for (int j = 0; j < n; j++) {
            if (j) HK(cudaStreamSynchronize(st));  // position j - 1's kernels read buf and cw
            collect(j, j + 1);
            load(j, j + 1);
            stbl_head_screen_fin(out + 4 * j, val + (size_t)j * cap, g.buf_dev, x + (size_t)j * g.k, g.k, g.cw_dev + (size_t)j * cap,
                                 cand + (size_t)j * cap, count + j, 1, cap, st);
        }
    }
    s.read_us = (float)rd, s.post_us = (float)us_since(t1), s.all_us = (float)us_since(t0);
}

// Bytes [at, at + need) of the head's file into buf: the 4 KiB-aligned span around them (so O_DIRECT can read it) in kReadParts
// concurrent reads; returns where they start in buf. Without O_DIRECT, or when it fails, the same span through the buffered
// descriptor (and its pages leave the page cache again). An odd `at` (the tensor at an odd offset in its file): the buffered
// descriptor from `at` itself, so the BF16 values start at buf (2-byte aligned) for the kernels.
size_t read_span(uint64_t at, size_t need) {
    const uint64_t al = at % 2 ? 1 : kAlign;
    const uint64_t a0 = at / al * al, len = (at - a0 + need + al - 1) / al * al, part = (len / kReadParts + al - 1) / al * al;
    for (int pass = 0; pass < 2; pass++) {
        const int fd = g.dfd >= 0 && al == kAlign ? g.dfd : g.fd;
        std::vector<size_t> got(kReadParts, 0);
        std::vector<std::thread> th;
        for (int i = 0; i < kReadParts; i++)
            th.emplace_back([&, i] {
                for (uint64_t o = i * part, e = std::min(len, (i + 1) * part); o < e;) {  // a short read at the end of the file is fine
                    const ssize_t r = pread(fd, g.buf + o, e - o, (off_t)(a0 + o));
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) break;
                    o += (uint64_t)r, got[i] += (size_t)r;
                }
            });
        for (auto &t : th) t.join();
        size_t have = 0;  // contiguous bytes from a0
        for (int i = 0; i < kReadParts && have == std::min<uint64_t>(len, i * part); i++) have += got[i];
        if (have >= at - a0 + need) {
#ifdef POSIX_FADV_DONTNEED
            if (fd == g.fd) posix_fadvise(g.fd, (off_t)a0, (off_t)len, POSIX_FADV_DONTNEED);
#endif
            return (size_t)(at - a0);
        }
        if (fd == g.fd) break;
        close(g.dfd), g.dfd = -1;  // O_DIRECT refused: buffered from here on
        fprintf(stderr, "stbl: STBL_HEAD_ROWS: an O_DIRECT read of the head came back short: full heads through the page cache\n");
    }
    throw std::runtime_error("STBL_HEAD_ROWS: a head chunk read failed");
}

// Whether a chunk's rows starting d bytes into buf are not all 16-byte aligned (the tensor's offset in its file, or the row
// bytes): stbl_gemv_bf16_n's kernels for 2+ positions read 16 bytes at a time; the lane-strided kernel reads one value at a time.
bool chunk_unaligned(size_t d) { return (((uintptr_t)g.buf_dev + d) | g.rb) & 15; }

// y [n][rows] = the head times x [n][k] (stride xs), as stbl_gemv_bf16_n computes it: chunks of cap rows (the last one ends at
// the last row, so it may repeat rows of the one before) from the drive through buf (read_span: O_DIRECT, concurrent parts), each
// through stbl_gemv_bf16_n into tmp and copied to its place. 2+ positions on rows not 16-byte aligned: stbl_pf_strided (each
// column as stbl_gemv_bf16 computes it, the same products and additions as stbl_gemv_bf16_n's), reading the same bytes once.
void stream_full(float *y, const float *x, size_t xs, int round_out, int n, cudaStream_t st, FullHead &f) {
    const int C = std::min(g.cap, g.rows);
    HK(cudaStreamSynchronize(st));  // buf is free
    for (int r0 = 0;;) {
        const int a = std::min(r0, g.rows - C);
        const size_t d = read_span(g.off + (uint64_t)a * g.rb, (size_t)C * g.rb);
        f.bytes += (double)C * g.rb;
        if (n > 1 && chunk_unaligned(d)) stbl_pf_strided(g.tmp, (const uint8_t *)g.buf_dev + d, 1, nullptr, x, (int)xs, C, C, g.k, n, round_out, 0, st);
        else stbl_gemv_bf16_n(g.tmp, (const uint8_t *)g.buf_dev + d, x, xs, C, g.k, round_out, 0, n, st);
        HK(cudaMemcpy2DAsync(y + a, (size_t)g.rows * sizeof(float), g.tmp, (size_t)C * sizeof(float), (size_t)C * sizeof(float), n,
                             cudaMemcpyDeviceToDevice, st));
        HK(cudaStreamSynchronize(st));  // before buf is read into again
        if (a + C >= g.rows) break;
        r0 = a + C;
    }
}

template <class T>
unsigned long long differ(const std::vector<T> &a, const std::vector<T> &b) {
    unsigned long long d = 0;
    for (size_t i = 0; i < a.size(); i++) d += memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return d;
}

template <class T>
std::vector<T> host(const T *p, size_t n, cudaStream_t st) {
    std::vector<T> v(n);
    if (n) HK(cudaMemcpyAsync(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, st));
    HK(cudaStreamSynchronize(st));
    return v;
}

// The candidates' values of positions [0, n) (count, cand on the host), in position order.
std::vector<float> vals(const float *val, const int *hcnt, int n, int cap, cudaStream_t st) {
    std::vector<float> all = host(val, (size_t)n * cap, st), v;
    for (int j = 0; j < n; j++)
        if (hcnt[j] >= 1 && hcnt[j] <= cap) v.insert(v.end(), all.begin() + (size_t)j * cap, all.begin() + (size_t)j * cap + hcnt[j]);
    return v;
}

// Mode 2 at open: screens with candidates set here (one row; the first and last rows; runs of neighbours; rows shared by
// positions; more rows than buf holds; a position with none and one past the cap) and full heads of 1, 2 and npos positions, each
// from the device copy and from the drive, compared bit for bit.
void self_test(cudaStream_t st) {
    const auto t0 = Clock::now();
    const int P = g.npos, cap = g.cap, V = g.rows;
    float *x, *val;
    int *count, *oa, *ob;  // count [P], then the candidates [n][cap] at count + n
    HK(cudaMalloc(&x, (size_t)P * g.k * sizeof(float)));
    HK(cudaMalloc(&val, (size_t)P * cap * sizeof(float)));
    HK(cudaMalloc(&count, (size_t)P * (1 + cap) * sizeof(int)));
    HK(cudaMalloc(&oa, (size_t)P * 4 * sizeof(int)));
    HK(cudaMalloc(&ob, (size_t)P * 4 * sizeof(int)));
    std::mt19937 rng(20261130);
    std::vector<float> hx((size_t)P * g.k);
    for (float &v : hx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    HK(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    auto pick = [&](int m) {  // m distinct rows in a random order
        std::vector<int> r;
        while ((int)r.size() < m) {
            const int v = (int)(rng() % (unsigned)V);
            if (std::find(r.begin(), r.end(), v) == r.end()) r.push_back(v);
        }
        return r;
    };
    std::vector<std::vector<std::vector<int>>> cases;
    cases.push_back({{0}});
    cases.push_back({{V - 1, 0, V / 2}});
    {
        std::vector<std::vector<int>> c;
        for (int j = 0; j < P; j++) c.push_back(pick(j + 1));
        c[P - 1].insert(c[P - 1].end(), c[0].begin(), c[0].end());  // a row of position 0 again
        std::vector<int> run;
        for (int r = std::max(0, V / 3); r < std::min(V, V / 3 + 9); r++) run.push_back(r);  // neighbours: one read
        c[1].insert(c[1].end(), run.begin(), run.end());
        for (auto &v : c) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            std::shuffle(v.begin(), v.end(), rng);
        }
        cases.push_back(c);
    }
    {
        std::vector<std::vector<int>> c;
        for (int j = 0; j < P; j++) c.push_back(pick(std::min(cap, V)));  // more rows than buf: position by position
        cases.push_back(c);
    }
    {
        const std::vector<int> same = pick(std::min(300, V));
        cases.push_back(std::vector<std::vector<int>>(P, same));
    }
    cases.push_back({{}, {-1}, pick(std::min(7, V))});  // none; past the cap ({-1}: count cap + 5); seven
    unsigned long long tv = 0, tb = 0;
    int tp = 0;
    for (const auto &c : cases) {
        const int n = (int)c.size();
        std::vector<int> h((size_t)n * (1 + cap), 0);
        for (int j = 0; j < n; j++) {
            const bool over = c[j].size() == 1 && c[j][0] < 0;
            const int m = over ? 0 : std::min((int)c[j].size(), cap);  // a position has at most cap
            h[j] = over ? cap + 5 : m;
            std::copy(c[j].begin(), c[j].begin() + m, h.begin() + n + (size_t)j * cap);
        }
        HK(cudaMemcpy(count, h.data(), (size_t)n * sizeof(int), cudaMemcpyHostToDevice));
        HK(cudaMemcpy(count + n, h.data() + n, (size_t)n * cap * sizeof(int), cudaMemcpyHostToDevice));
        stbl_head_screen_fin(oa, val, g.real, x, g.k, count + n, count + n, count, n, cap, st);
        const std::vector<int> a = host(oa, (size_t)n * 4, st);
        const std::vector<float> va = vals(val, h.data(), n, cap, st);
        Screen s;
        rows_fin(ob, val, x, count, count + n, n, cap, st, s, Clock::now());
        const std::vector<int> b = host(ob, (size_t)n * 4, st);
        const std::vector<float> vb = vals(val, h.data(), n, cap, st);
        tb += differ(a, b) + differ(va, vb), tv += a.size() + va.size(), tp += n;
    }
    unsigned long long fl = 0, fb = 0;
    float *ya;
    HK(cudaMalloc(&ya, (size_t)P * V * sizeof(float)));
    for (int n : {1, 2, P}) {
        g.busy = true;
        stbl_gemv_bf16_n(ya, g.real, x, (size_t)g.k, V, g.k, 0, 0, n, st);
        g.busy = false;
        const std::vector<float> a = host(ya, (size_t)n * V, st);
        FullHead f;
        stream_full(g.y2, x, (size_t)g.k, 0, n, st, f);
        const std::vector<float> b = host(g.y2, (size_t)n * V, st);
        fb += differ(a, b), fl += a.size();
    }
    HK(cudaFree(ya));
    HK(cudaFree(x));
    HK(cudaFree(val));
    HK(cudaFree(count));
    HK(cudaFree(oa));
    HK(cudaFree(ob));
    fprintf(stderr, "stbl: STBL_HEAD_ROWS check: self-test %zu screens (%d positions, %llu values compared) %llu differ; 3 full heads "
            "(%llu logits compared) %llu differ; %.0f ms\n", cases.size(), tp, tv, tb, fl, fb, us_since(t0) / 1e3);
}

template <class T>
T pct(std::vector<T> v, double f) {
    if (v.empty()) return T();
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, (size_t)(f * v.size()))];
}

}  // namespace

extern "C" {

int stbl_hr_owns(const void *w) { return g.mode && w && w == g.head; }

void stbl_hr_close(void) {
    if (!g.mode) return;
    std::vector<int> rows;
    std::vector<float> rd, post, all;
    unsigned long long pos = 0, tot = 0, ranges = 0, misses = 0, split = 0;
    double rd_sum = 0, post_sum = 0;
    for (const Screen &s : g.sc) {
        rows.push_back(s.rows), rd.push_back(s.read_us), post.push_back(s.post_us), all.push_back(s.all_us);
        pos += s.n, tot += s.rows, ranges += s.ranges, misses += s.misses, split += s.split, rd_sum += s.read_us, post_sum += s.post_us;
    }
    double fms = 0, fmax = 0, fbytes = 0;
    for (const FullHead &f : g.fu) fms += f.ms, fmax = std::max(fmax, (double)f.ms), fbytes += f.bytes;
    fprintf(stderr, "stbl: STBL_HEAD_ROWS: %zu screens (%llu positions): rows read per screen median %d p90 %d p99 %d max %d (%llu in all, "
            "%llu screens position by position); runs not in the page cache %llu of %llu; read us median %.0f p90 %.0f p99 %.0f max %.0f "
            "(%.1f ms in all); after the candidates us median %.0f p90 %.0f p99 %.0f max %.0f (%.1f ms in all); whole call us median %.0f "
            "p99 %.0f; full head %zu times, %.1f ms each on average (max %.1f), %.2f GB read\n",
            g.sc.size(), pos, pct(rows, 0.5), pct(rows, 0.9), pct(rows, 0.99), rows.empty() ? 0 : *std::max_element(rows.begin(), rows.end()),
            tot, split, misses, ranges, pct(rd, 0.5), pct(rd, 0.9), pct(rd, 0.99), rd.empty() ? 0.f : *std::max_element(rd.begin(), rd.end()),
            rd_sum / 1e3, pct(post, 0.5), pct(post, 0.9), pct(post, 0.99), post.empty() ? 0.f : *std::max_element(post.begin(), post.end()),
            post_sum / 1e3, pct(all, 0.5), pct(all, 0.99), g.fu.size(), g.fu.empty() ? 0.0 : fms / g.fu.size(), fmax, fbytes / 1e9);
    size_t fb = 0;
    for (const FullHead &f : g.fu) fb += f.fallback;
    fprintf(stderr, "stbl: STBL_HEAD_ROWS: full heads %zu asked for, %zu after a screen with a position past the cap; read %s, %.2f GB/s\n",
            g.fu.size() - fb, fb, g.dfd >= 0 ? "O_DIRECT" : "through the page cache", fms > 0 ? fbytes / 1e9 / (fms / 1e3) : 0.0);
    if (g.mode == 2)
        fprintf(stderr, "stbl: STBL_HEAD_ROWS check: %llu screens, %llu positions, %llu values compared, %llu differ; full head %llu times, "
                "%llu logits compared, %llu differ\n", g.c_scr, g.c_pos, g.c_vals, g.c_bad, g.c_full, g.c_logits, g.c_full_bad);
    if (!g.sf.empty()) {
        std::vector<int> fr;
        std::vector<float> frd;
        unsigned long long fp = 0, ft = 0;
        double fsum = 0;
        for (const Screen &s : g.sf) fr.push_back(s.rows), frd.push_back(s.read_us), fp += s.n, ft += s.rows, fsum += s.read_us;
        fprintf(stderr, "stbl: STBL_HEAD_ROWS: sampling's candidates %zu calls (%llu positions): rows read per call median %d p99 %d max %d "
                "(%llu in all); read us median %.0f p99 %.0f (%.1f ms in all)\n", g.sf.size(), fp, pct(fr, 0.5), pct(fr, 0.99),
                *std::max_element(fr.begin(), fr.end()), ft, pct(frd, 0.5), pct(frd, 0.99), fsum / 1e3);
        if (g.mode == 2)
            fprintf(stderr, "stbl: STBL_HEAD_ROWS check: sampling's candidates %llu values compared, %llu differ\n", g.c_fin_vals, g.c_fin_bad);
    }
    if (g.fd >= 0) close(g.fd);
    if (g.dfd >= 0) close(g.dfd);
    if (g.vr) munmap(g.vr, g.vr_bytes);
    cudaFreeHost(g.buf), cudaFreeHost(g.hc), cudaFreeHost(g.cw), cudaFree(g.tmp);
    if (g.ref) cudaFree(g.ref), cudaFree(g.out2), cudaFree(g.out3), cudaFree(g.y2);
    g = HeadRows();
}

void *stbl_hr_open(int mode, const void *head, const char *path, uint64_t offset, int rows, int k, int cap, int npos,
                   cudaStream_t st, size_t *buf_bytes) {
    stbl_hr_close();
    if ((mode != 1 && mode != 2) || !head || rows < 1 || k < 1 || cap < 1 || npos < 1)
        throw std::runtime_error("STBL_HEAD_ROWS: bad arguments");
    g.fd = open(path, O_RDONLY | O_CLOEXEC);
    if (g.fd < 0) throw std::runtime_error(std::string("STBL_HEAD_ROWS: cannot open ") + path);
#ifdef POSIX_FADV_RANDOM
    posix_fadvise(g.fd, 0, 0, POSIX_FADV_RANDOM);  // a row read reads that row (no read-ahead)
#endif
#ifdef O_DIRECT
    g.dfd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);  // full heads: no page cache (-1: buffered)
#endif
    g.off = offset, g.rows = rows, g.k = k, g.cap = cap, g.npos = npos, g.rb = (size_t)k * 2;
    void *p;
    const size_t bufb = (size_t)cap * g.rb + 2 * kAlign;  // a chunk's span: up to 4 KiB before and after its rows
    HK(cudaMallocHost(&p, bufb));
    g.buf = (uint8_t *)p;
    HK(cudaHostGetDevicePointer(&p, g.buf, 0));
    g.buf_dev = p;
    HK(cudaMallocHost(&p, (size_t)npos * (1 + cap) * sizeof(int)));
    g.hc = (int *)p;
    HK(cudaMallocHost(&p, (size_t)npos * cap * sizeof(int)));
    g.cw = (int *)p;
    HK(cudaHostGetDevicePointer(&p, g.cw, 0));
    g.cw_dev = (const int *)p;
    HK(cudaMalloc(&g.tmp, (size_t)npos * cap * sizeof(float)));
    *buf_bytes = bufb + (size_t)npos * (1 + cap) * sizeof(int) + 2 * (size_t)npos * cap * sizeof(int);
    {  // where the full heads' chunks land in buf (read_span) and which kernel takes 2+ positions on them (stream_full)
        std::vector<size_t> ds;
        const int C = std::min(cap, rows);
        for (int r0 = 0;;) {
            const int a = std::min(r0, rows - C);
            const uint64_t at = offset + (uint64_t)a * g.rb, al = at % 2 ? 1 : kAlign;
            ds.push_back((size_t)(at - at / al * al));
            if (a + C >= rows) break;
            r0 = a + C;
        }
        std::sort(ds.begin(), ds.end());
        ds.erase(std::unique(ds.begin(), ds.end()), ds.end());
        std::string so, sm;
        bool un = false;
        for (size_t d : ds) {
            so += (so.empty() ? "" : " ") + std::to_string(d);
            sm += (sm.empty() ? "" : " ") + std::to_string(((uintptr_t)g.buf_dev + d) % 16);
            un |= chunk_unaligned(d);
        }
        fprintf(stderr, "stbl: STBL_HEAD_ROWS alignment: file offset %llu (mod 16 = %llu, mod 4096 = %llu), %zu bytes a row; full-head "
                "chunks read %s; their rows at buffer offsets {%s}, address mod 16 {%s}; 2+ positions through %s\n",
                (unsigned long long)offset, (unsigned long long)(offset % 16), (unsigned long long)(offset % kAlign), g.rb,
                offset % 2 ? "buffered from the row itself (odd offset)" : g.dfd >= 0 ? "O_DIRECT from the 4 KiB boundary below" : "buffered from the 4 KiB boundary below",
                so.c_str(), sm.c_str(), un ? "stbl_pf_strided (2-byte loads)" : "stbl_gemv_bf16_n (16-byte loads)");
    }
    g.mode = mode;
    if (mode == 1) {
        g.vr_bytes = (size_t)rows * g.rb;
        g.vr = mmap(nullptr, g.vr_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (g.vr == MAP_FAILED) {
            g.vr = nullptr;
            stbl_hr_close();
            throw std::runtime_error("STBL_HEAD_ROWS: cannot reserve the head's address range");
        }
        g.head = g.vr;
    } else {
        g.head = g.real = head;
        HK(cudaMalloc(&g.ref, (size_t)npos * 4 * sizeof(int)));
        HK(cudaMalloc(&g.out2, (size_t)npos * 4 * sizeof(int)));
        HK(cudaMalloc(&g.out3, (size_t)npos * 4 * sizeof(int)));
        HK(cudaMalloc(&g.y2, (size_t)npos * rows * sizeof(float)));
        self_test(st);
    }
    return (void *)g.head;
}

int stbl_hr_screen(int *out, const float *z, const float *cb, const void *w, const float *x, int rows, int k, int n, int cap,
                   void *scratch, cudaStream_t st) {
    if (!g.mode || w != g.head || g.busy) return 0;
    if (rows != g.rows || k != g.k || cap > g.cap || n < 1 || n > g.npos) throw std::runtime_error("STBL_HEAD_ROWS: a screen of another shape");
    const auto t0 = Clock::now();
    Screen s;
    s.n = n;
    int *count, *cand;
    float *val;
    if (g.mode == 1) {
        stbl_head_screen_sel(z, cb, x, rows, k, n, cap, scratch, st, &count, &cand, &val);
        rows_fin(out, val, x, count, cand, n, cap, st, s, t0);
    } else {  // the screen as it is (into out, what the forward reads), then from the drive (out2) and again from the device copy (out3)
        g.busy = true;
        stbl_head_screen(out, z, cb, g.real, x, rows, k, n, cap, scratch, st);
        g.busy = false;
        const std::vector<int> a = host(out, (size_t)n * 4, st);
        stbl_head_screen_sel(z, cb, x, rows, k, n, cap, scratch, st, &count, &cand, &val);
        rows_fin(g.out2, val, x, count, cand, n, cap, st, s, t0);
        const std::vector<int> b = host(g.out2, (size_t)n * 4, st), hcnt = host(count, (size_t)n, st);
        const std::vector<float> vb = vals(val, hcnt.data(), n, cap, st);
        stbl_head_screen_fin(g.out3, val, g.real, x, k, cand, cand, count, n, cap, st);
        const std::vector<int> c = host(g.out3, (size_t)n * 4, st);
        const std::vector<float> vc = vals(val, hcnt.data(), n, cap, st);
        g.c_scr++, g.c_pos += n, g.c_vals += a.size() + c.size() + vc.size(), g.c_bad += differ(a, b) + differ(c, b) + differ(vc, vb);
    }
    g.last_x = x, g.last_n = n, g.last_over = false;
    for (int j = 0; j < n; j++) g.last_over |= g.hc[j] < 1 || g.hc[j] > cap;
    g.sc.push_back(s);
    return 1;
}

int stbl_hr_gemv(float *y, const void *w, const float *x, size_t xs, int rows, int k, int round_out, int group_rows, int n,
                 cudaStream_t st) {
    if (!g.mode || w != g.head || g.busy) return 0;
    if (rows != g.rows || k != g.k || group_rows || n < 1 || n > g.npos) throw std::runtime_error("STBL_HEAD_ROWS: a head GEMV of another shape");
    const auto t0 = Clock::now();
    FullHead f;
    f.n = n;
    f.fallback = g.last_over && x == g.last_x && n == g.last_n;
    g.last_x = nullptr;
    if (g.mode == 1) {
        stream_full(y, x, xs, round_out, n, st, f);
    } else {  // as it is into y, from the drive into y2
        g.busy = true;
        stbl_gemv_bf16_n(y, g.real, x, xs, rows, k, round_out, group_rows, n, st);
        g.busy = false;
        const std::vector<float> a = host(y, (size_t)n * rows, st);
        stream_full(g.y2, x, xs, round_out, n, st, f);
        const std::vector<float> b = host(g.y2, (size_t)n * rows, st);
        g.c_full++, g.c_logits += a.size(), g.c_full_bad += differ(a, b);
    }
    f.ms = (float)(us_since(t0) / 1e3);
    g.fu.push_back(f);
    return 1;
}

int stbl_hr_fin(int *out, float *val, const void *w, const float *x, const int *count, const int *cand, int n, int cap, cudaStream_t st) {
    if (!g.mode || w != g.head || g.busy) return 0;
    if (cap > g.cap || n < 1 || n > g.npos) throw std::runtime_error("STBL_HEAD_ROWS: sampling's candidates of another shape");
    const auto t0 = Clock::now();
    Screen s;
    s.n = n;
    rows_fin(out, val, x, count, cand, n, cap, st, s, t0);
    if (g.mode == 2) {  // the drive's (above), then the device copy's into out and val, compared
        const std::vector<int> hcnt = host(count, (size_t)n, st), b = host(out, (size_t)n * 4, st);
        const std::vector<float> vb = vals(val, hcnt.data(), n, cap, st);
        stbl_head_screen_fin(out, val, g.real, x, g.k, cand, cand, count, n, cap, st);
        const std::vector<int> a = host(out, (size_t)n * 4, st);
        const std::vector<float> va = vals(val, hcnt.data(), n, cap, st);
        g.c_fin_vals += a.size() + va.size(), g.c_fin_bad += differ(a, b) + differ(va, vb);
    }
    g.sf.push_back(s);
    return 1;
}

}  // extern "C"
