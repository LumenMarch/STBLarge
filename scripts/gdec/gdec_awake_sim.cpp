// STBL_GDEC_AWAKE on the host, no engine: stbl/gdec_cpu.cpp's stbl_gdec_awake_role / stbl_gdec_awake_wait / stbl_gdec_awake_us (linked
// as is) driven the way core/gdec_store.cu drives them — gdec_spin's count and role, gdec_wait's loop (awake threads wait with the lock
// released, the others on the condition variable), the worker's queue pop and nq, gdec_pump's busy sampling that sets aw.want, and
// gdec_close's stop. Work arrives in bursts with gaps; while it runs a second thread moves `want` up and down at random. Checks: every
// work item done exactly once, the threads all leave at stop within 1 s, the count of waiting threads back to 0 once they left, awake waits got
// work (hit > 0), and the awake reaction measured for wfe and yield. Exits 1 on any failure.
//   build: sed -n '/^void stbl_gdec_route(/,/^\/\/ Queues the decode/p' stbl/gdec.cu | sed '$d' > OUT/route_part.inc   (stbl_gdec_q)
//          c++ -O2 -std=c++17 -pthread -Istbl -IOUT scripts/gdec/gdec_awake_sim.cpp stbl/gdec_cpu.cpp -o OUT/gdec_awake_sim
//   gdec_awake_sim [WFE (1)] [THREADS (9)] [ITEMS (200000)]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include <algorithm>

#include "core/gdec_api.h"

extern "C" {
#include "route_part.inc"
}

namespace {

struct Store {  // GdecStore's parts the decode threads use
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> q;
    bool stop = false;
    std::atomic<int> nq{0};
    GdecAwake aw{};
    int nth = 0;
};

long long now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void worker(Store *g, std::vector<std::atomic<int>> *done) {
    for (;;) {
        g->aw.nwait.fetch_add(1, std::memory_order_relaxed);  // gdec_spin (fourth version): waiting from here; awake ones do not spin
        if (!stbl_gdec_awake_role(&g->aw)) std::this_thread::yield();  // (stands for the third version's spin)
        int w;
        {
            std::unique_lock<std::mutex> lk(g->mu);
            const auto ready = [&] { return g->stop || !g->q.empty(); };  // gdec_wait
            while (!ready()) {
                if (stbl_gdec_awake_role(&g->aw)) {
                    lk.unlock();
                    stbl_gdec_awake_wait(&g->aw);
                    lk.lock();
                } else {
                    g->cv.wait(lk);
                }
            }
            g->aw.nwait.fetch_sub(1, std::memory_order_relaxed);
            if (g->q.empty()) return;  // stop
            w = g->q.front();
            g->q.pop_front();
        }
        g->nq.fetch_sub(1, std::memory_order_relaxed);
        const long long t0 = now_ns();  // the decode: ~20 us of work
        while (now_ns() - t0 < 20000) {
        }
        (*done)[w].fetch_add(1, std::memory_order_relaxed);
    }
}

}  // namespace

int main(int argc, char **argv) {
    const int wfe = argc > 1 ? atoi(argv[1]) : 1, nth = argc > 2 ? atoi(argv[2]) : 9, items = argc > 3 ? atoi(argv[3]) : 200000;
    int bad = 0;
    const double r1 = stbl_gdec_awake_us(-1, 1, 50), r0 = stbl_gdec_awake_us(-1, 0, 50);
    printf("REACT awake waiter write -> running median: wfe %.2f us, yield %.2f us\n", r1, r0);
    bad += !(r1 > 0) || !(r0 > 0);
    Store g;
    g.nth = nth, g.aw.nq = &g.nq, g.aw.wfe = wfe;
    g.aw.want.store(nth);
    std::vector<std::atomic<int>> done(items);
    std::vector<std::thread> th;
    for (int t = 0; t < nth; t++) th.emplace_back(worker, &g, &done);
    std::atomic<bool> fin{false};
    std::thread mover([&] {  // gdec_pump's part: want from the busy p90 (as the reader does), and random moves on top
        std::mt19937 r(3);
        GdecQ busy{};
        long long last = now_ns();
        while (!fin.load()) {
            stbl_gdec_q(&busy, g.nth - g.aw.nwait.load(std::memory_order_relaxed));
            if (now_ns() - last > 10000000) {
                int w = std::max(1, std::min(g.nth, (int)ceil(busy.q90) + 1));
                if (r() % 4 == 0) w = (int)(r() % (g.nth + 1));
                g.aw.want.store(w, std::memory_order_relaxed);
                last = now_ns();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    std::mt19937 r(5);
    const long long t0 = now_ns();
    for (int i = 0; i < items;) {  // bursts of 1..40 items (the decode threads' work items of a few pieces), gaps of 0..400 us
        const int n = 1 + (int)(r() % 40);
        {
            std::lock_guard<std::mutex> lk(g.mu);
            for (int k = 0; k < n && i < items; k++, i++) g.q.push_back(i);
            g.nq.fetch_add(n, std::memory_order_release);
        }
        g.cv.notify_all();
        const long long gap = (long long)(r() % 400) * 1000, s = now_ns();
        while (now_ns() - s < gap) std::this_thread::yield();
    }
    for (;;) {  // all done
        std::lock_guard<std::mutex> lk(g.mu);
        if (g.q.empty()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    fin.store(true);
    mover.join();
    const long long t1 = now_ns();
    {
        std::lock_guard<std::mutex> lk(g.mu);
        g.stop = true;
    }
    g.aw.stop.store(1), g.nq.fetch_add(0);  // gdec_close
    g.cv.notify_all();
    for (auto &x : th) x.join();
    const double stop_ms = (now_ns() - t1) / 1e6;
    int miss = 0, dup = 0;
    for (auto &d : done) miss += d.load() == 0, dup += d.load() > 1;
    printf("RUN %d items, %d threads, wfe %d: %.1f ms; missing %d, done twice %d; stop took %.2f ms; waiting after they left %d (of %d threads); awake %.3f s, "
           "hits %llu, left as not wanted %llu, slots %d\n", items, nth, wfe, (t1 - t0) / 1e6, miss, dup, stop_ms, g.aw.nwait.load(), nth,
           g.aw.ns.load() / 1e9, (unsigned long long)g.aw.hit.load(), (unsigned long long)g.aw.back.load(), g.aw.slots.load());
    bad += miss || dup || stop_ms > 1000 || g.aw.hit.load() == 0 || g.aw.slots.load() != nth || g.aw.nwait.load() != 0;
    printf("%s\n", bad ? "FAILED" : "PASS");
    return bad ? 1 : 0;
}
