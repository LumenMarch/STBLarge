// STBL_GDEC third version on the host, no GPU: stbl/gdec.cu's stbl_gdec_route and stbl_gdec_est (their text, cut out of gdec.cu
// into route_part.inc by the build line below) on cases with a known side, and the estimators' convergence. Prints a line per case,
// exits 1 on any failure.
//   build: sed -n '/^void stbl_gdec_route(/,/^\/\/ Queues the decode/p' stbl/gdec.cu | sed '$d' > OUT/route_part.inc
//          c++ -O2 -std=c++17 -Istbl -IOUT scripts/gdec/gdec_route_test.cpp -o OUT/gdec_route_test
#include <math.h>  // (the fourth version's part, stbl_gdec_q, takes log / exp: g++ on Linux does not get them through <algorithm>)
#include <stdint.h>
#include <stdio.h>

#include <algorithm>

#include "core/gdec_api.h"

extern "C" {
#include "route_part.inc"
}

static int bad = 0;
static void want(const char *name, int got, int exp, const GdecPick &p) {
    printf("%s %s: side %d (want %d) need %.3f lc %.3f lg %.3f pen %.4f\n", got == exp ? "ok  " : "FAIL", name, got, exp, p.need, p.lc, p.lg, p.pen);
    bad += got != exp;
}

int main() {
    GdecRoute r{};
    r.tg1 = 0.16, r.tgp = 0.02, r.to1 = 0.40, r.top = 0.05, r.dov = 0.5, r.bias = 1, r.t_item = 0.125, r.nth = 10;
    r.ri = GdecEst{1, 0.25, 0}, r.ro = GdecEst{1, 0.25, 0}, r.wc = GdecEst{0.25, 0.1, 0}, r.slack = GdecEst{0, 0, 0};
    GdecPick p{};
    GdecAsk a{};
    // a demand piece, main stream idle, CPU queue long: the GPU (idle)
    a = GdecAsk{0, 1, 1, 80, 0};
    stbl_gdec_route(&r, &a, &p), want("demand idle, CPU 80 items ahead", p.dest, 1, p);
    // the same but the GPU may not take it: the CPU
    a.gpu_ok = 0;
    stbl_gdec_route(&r, &a, &p), want("demand idle, GPU not allowed", p.dest, 0, p);
    // a demand piece, main stream busy, CPU empty: CPU 0.35 against GPU 0.5 + cost: the CPU
    a = GdecAsk{0, 0, 1, 0, 0};
    stbl_gdec_route(&r, &a, &p), want("demand busy, CPU empty", p.dest, 0, p);
    // a demand piece, main stream busy, CPU 40 items ahead (0.5 + 0.35): the GPU beside the compute
    a = GdecAsk{0, 0, 1, 40, 0};
    stbl_gdec_route(&r, &a, &p), want("demand busy, CPU 40 ahead", p.dest, 2, p);
    // another prefetch piece while the slack is unknown: the CPU
    a = GdecAsk{2, 0, 1, 40, 0};
    stbl_gdec_route(&r, &a, &p), want("prefetch, slack unknown", p.dest, 0, p);
    // slack learned large (5 ms): the CPU lands in time: the CPU
    for (int i = 0; i < 20; i++) stbl_gdec_est(&r.slack, 5.0);
    stbl_gdec_route(&r, &a, &p), want("prefetch, slack 5 ms", p.dest, 0, p);
    // slack learned small (0.3 ms), CPU 40 ahead: the GPU beside the compute
    r.slack = GdecEst{0, 0, 0};
    for (int i = 0; i < 20; i++) stbl_gdec_est(&r.slack, 0.3);
    stbl_gdec_route(&r, &a, &p), want("prefetch, slack 0.3 ms, CPU 40 ahead", p.dest, 2, p);
    // the overlap's cost large (d = 50): the CPU
    r.dov = 50;
    stbl_gdec_route(&r, &a, &p), want("prefetch, overlap cost large", p.dest, 0, p);
    r.dov = 0.5;
    // a routed prefetch piece counts the CPU's demand and routed items only (the caller's ahead) and needs it now
    a = GdecAsk{1, 1, 1, 20, 0};
    stbl_gdec_route(&r, &a, &p), want("routed prefetch, idle, 20 ahead", p.dest, 1, p);
    // bias <= 0: whenever it may
    r.bias = 0;
    a = GdecAsk{2, 0, 1, 0, 0};
    stbl_gdec_route(&r, &a, &p), want("bias 0, prefetch, CPU empty", p.dest, 2, p);
    a.gpu_ok = 0;
    stbl_gdec_route(&r, &a, &p), want("bias 0, GPU not allowed", p.dest, 0, p);
    r.bias = 1;
    // the GPU's ratio learned 4x slower: a demand piece with 20 ahead goes to the CPU
    for (int i = 0; i < 40; i++) stbl_gdec_est(&r.ri, 4.0);
    a = GdecAsk{0, 1, 1, 20, 0};
    stbl_gdec_route(&r, &a, &p), want("demand idle, GPU ratio 4", p.dest, 0, p);
    // the estimator: mean to the sample, deviation to its spread
    GdecEst e{0, 0, 0};
    for (int i = 0; i < 200; i++) stbl_gdec_est(&e, i % 2 ? 1.2 : 0.8);
    const bool conv = e.m > 0.9 && e.m < 1.1 && e.d > 0.1 && e.d < 0.3 && e.n == 200;
    printf("%s estimator: mean %.3f dev %.3f n %llu (want about 1.0 / 0.2 / 200)\n", conv ? "ok  " : "FAIL", e.m, e.d, (unsigned long long)e.n);
    bad += !conv;
    printf(bad ? "FAIL %d\n" : "PASS\n", bad);
    return bad ? 1 : 0;
}
