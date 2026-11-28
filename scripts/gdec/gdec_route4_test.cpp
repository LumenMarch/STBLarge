// STBL_GDEC fourth version on the host, no GPU: stbl/gdec.cu's stbl_gdec_route4 and stbl_gdec_q (their text, cut out of gdec.cu into
// route_part.inc by the build line below, as gdec_route_test.cpp does) on cases with a known side, and the quantiles' convergence and
// tracking on heavy-tailed samples. Prints a line per case, exits 1 on any failure.
//   build: sed -n '/^void stbl_gdec_route(/,/^\/\/ Queues the decode/p' stbl/gdec.cu | sed '$d' > OUT/route_part.inc
//          c++ -O2 -std=c++17 -Istbl -IOUT scripts/gdec/gdec_route4_test.cpp -o OUT/gdec_route4_test
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <random>
#include <vector>

#include "core/gdec_api.h"

extern "C" {
#include "route_part.inc"
}

static int bad = 0;
static void want(const char *name, int got, int exp, const GdecPick &p) {
    printf("%s %s: side %d (want %d) need %.3f lc %.3f lg %.3f pen %.4f\n", got == exp ? "ok  " : "FAIL", name, got, exp, p.need, p.lc, p.lg, p.pen);
    bad += got != exp;
}

static GdecRoute4 base() {
    GdecRoute4 r{};
    r.tg1 = 0.16, r.tgp = 0.02, r.to1 = 0.40, r.top = 0.05, r.dov = 0.5, r.bias = 1, r.t_item = 0.125, r.nth = 10, r.ov = 0, r.cpu_min = 0, r.share = 1;
    r.wc = GdecQ{0.3, 0.5, 2.0, 0.3, 100};  // a heavy-tailed CPU: p50 0.5 ms, p90 2 ms
    r.ri = GdecQ{0.9, 1.0, 1.2, 0.1, 100}, r.ro = GdecQ{0.9, 1.0, 1.5, 0.2, 100};
    r.slack = GdecQ{0.3, 0.4, 0.8, 0.1, 100};
    return r;
}

static int route(GdecRoute4 r, GdecAsk a, GdecPick &p) {
    stbl_gdec_route4(&r, &a, &p);
    return p.dest;
}

// The estimator's p10 / p50 / p90 against the true ones (truth: quantiles of a large sample from the same source): over the snapshots
// after `warm` samples, the mean (bias) and the root mean square of log(estimate / truth); then the samples it takes to follow a
// step to twice the scale (p50 and p90 within 15%).
template <class F>
static void conv(const char *name, F draw, double tol_bias, double tol_rms50, double tol_rms90, int tol_track) {
    std::vector<double> big;
    for (int i = 0; i < 200000; i++) big.push_back(draw(1.0));
    std::sort(big.begin(), big.end());
    const double t[3] = {big[20000], big[100000], big[180000]};
    GdecQ q{};
    double sum[3] = {}, sq[3] = {};
    int n = 0;
    for (int i = 0; i < 40000; i++) {
        stbl_gdec_q(&q, draw(1.0));
        if (i < 10000) continue;
        const double v[3] = {q.q10, q.q50, q.q90};
        for (int k = 0; k < 3; k++) sum[k] += log(v[k] / t[k]), sq[k] += pow(log(v[k] / t[k]), 2);
        n++;
    }
    double bias[3], rms[3];
    for (int k = 0; k < 3; k++) bias[k] = sum[k] / n, rms[k] = sqrt(sq[k] / n);
    int track = 0;
    for (; track < 100000; track++) {
        stbl_gdec_q(&q, draw(2.0));
        if (fabs(log(q.q50 / (2 * t[1]))) < 0.14 && fabs(log(q.q90 / (2 * t[2]))) < 0.14) break;
    }
    const bool ok = fabs(bias[0]) < tol_bias && fabs(bias[1]) < tol_bias && fabs(bias[2]) < tol_bias && rms[0] < tol_rms50 && rms[1] < tol_rms50 &&
                    rms[2] < tol_rms90 && track < tol_track;
    printf("%s %s: log(est / true) bias %.3f %.3f %.3f, rms %.3f %.3f %.3f (p10 p50 p90); a step x2 followed in %d samples\n", ok ? "ok  " : "FAIL", name,
           bias[0], bias[1], bias[2], rms[0], rms[1], rms[2], track);
    bad += !ok;
}

int main() {
    GdecPick p{};
    GdecRoute4 r = base();
    // demand, main stream idle, the GPU's p50 and p90 earlier than the CPU's: the GPU (idle)
    want("demand idle, GPU earlier at p50 and p90", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 1, p);
    // demand, main stream busy, overlap off (the default): the CPU even though the GPU would land earlier
    want("demand busy, overlap off", route(r, GdecAsk{0, 0, 1, 40, 0}, p), 0, p);
    want("demand not asked, overlap off", route(r, GdecAsk{0, -1, 1, 40, 0}, p), 0, p);
    // the same with STBL_GDEC_OV=1 and a long CPU queue: the GPU beside the compute
    r.ov = 1;
    want("demand busy, overlap on, CPU queue long", route(r, GdecAsk{0, 0, 1, 40, 0}, p), 2, p);
    r = base();
    // the GPU earlier at p50 but later at p90 (a heavy-tailed GPU): the CPU
    r.ri = GdecQ{0.9, 1.0, 20.0, 0.5, 100};
    want("demand idle, GPU later at p90", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 0, p);
    r = base();
    // the GPU later at p50: the CPU (its own p90 heavy tail does not push the piece away: the mean + deviation's fault)
    r.wc = GdecQ{0.05, 0.1, 2.0, 0.3, 100};
    want("demand idle, CPU p50 earlier, CPU heavy tail", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 0, p);
    r = base();
    // prefetch piece, fewer than 8 slack samples: the CPU
    r.slack.n = 3;
    want("prefetch, slack unknown", route(r, GdecAsk{2, 1, 1, 0, 0}, p), 0, p);
    r = base();
    // prefetch piece, both on time (need = slack p10 3 ms): the CPU
    r.slack = GdecQ{3.0, 4.0, 6.0, 0.5, 100};
    want("prefetch idle, both on time", route(r, GdecAsk{2, 1, 1, 0, 0}, p), 0, p);
    // prefetch piece, the CPU late (a long queue), the GPU on time: the GPU (idle)
    want("prefetch idle, CPU late, GPU on time", route(r, GdecAsk{2, 1, 1, 400, 0}, p), 1, p);
    // the same while the main stream is busy, overlap off: the CPU
    want("prefetch busy, CPU late, overlap off", route(r, GdecAsk{2, 0, 1, 400, 0}, p), 0, p);
    r = base();
    // the GPU may not take it
    want("demand idle, gpu_ok 0", route(r, GdecAsk{0, 1, 0, 400, 0}, p), 0, p);
    // STBL_GDEC_CPU_MIN: the CPU's share below it: the CPU
    r.cpu_min = 0.2, r.share = 0.1;
    want("demand idle, CPU share below the minimum", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 0, p);
    r.share = 0.3;
    want("demand idle, CPU share above the minimum", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 1, p);
    r = base();
    // bias <= 0: whenever the side may take it (idle); busy with overlap off still the CPU
    r.bias = 0, r.wc = GdecQ{0.01, 0.02, 0.03, 0.01, 100};
    want("bias 0, idle", route(r, GdecAsk{0, 1, 1, 0, 0}, p), 1, p);
    want("bias 0, busy, overlap off", route(r, GdecAsk{0, 0, 1, 0, 0}, p), 0, p);
    // the share follows the decisions
    {
        GdecRoute4 s = base();
        s.share = 1;
        GdecAsk a{0, 1, 1, 0, 0};
        for (int i = 0; i < 200; i++) stbl_gdec_route4(&s, &a, &p);
        const bool ok = s.share < 0.1;
        printf("%s share after 200 GPU picks %.4f (< 0.1)\n", ok ? "ok  " : "FAIL", s.share);
        bad += !ok;
    }
    // the quantiles: lognormal (sigma 0.8) and a mixture with a heavy tail (90% ~0.4 ms, 10% ~3 ms, the CPU's landings in c2)
    std::mt19937_64 g(7);
    std::lognormal_distribution<double> ln(log(0.5), 0.8);
    std::exponential_distribution<double> e1(1 / 0.4), e2(1 / 3.0);
    std::uniform_real_distribution<double> u(0, 1);
    conv("lognormal", [&](double sc) { return sc * ln(g); }, 0.1, 0.2, 0.25, 2000);
    conv("mixture with a heavy tail", [&](double sc) { return sc * (u(g) < 0.9 ? 0.05 + e1(g) : 1.0 + e2(g)); }, 0.1, 0.2, 0.25, 2000);
    printf("%s\n", bad ? "FAILED" : "all ok");
    return bad ? 1 : 0;
}
