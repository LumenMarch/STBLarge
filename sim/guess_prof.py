"""Where the stall-time guess's GPU time goes (STBL_SPEC_PF), from a kprof_inject.cpp timeline (KPROF_OUT).

usage: guess_prof.py TIMELINE [--gap-us 300]   (CPU)
The guess runs on its own stream: of the streams with k_sqrt_softplus kernels, the one with the fewest events. Its events
are cut into guesses at gaps over --gap-us. Per guess: span (first start to last end), busy (sum of its events), and
the time by kernel; also how much of the span the compute stream (the stream with the most kernels) was busy too.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kprof_eval import short  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("--gap-us", type=float, default=300)
    a = ap.parse_args()
    ev = defaultdict(list)
    for line in open(a.timeline):
        p = line.split(maxsplit=4)
        if len(p) < 5 or p[0] not in "KCS":
            continue
        ev[int(p[3])].append((int(p[1]), int(p[2]), short(p[0], p[4])))
    kcount = Counter({s: sum(1 for e in v if e[2].startswith("k_")) for s, v in ev.items()})
    main_st = kcount.most_common(1)[0][0]
    cands = [s for s, v in ev.items() if s != main_st and any(e[2] == "k_sqrt_softplus" for e in v)]
    if not cands:
        sys.exit("no guess stream")
    gs = min(cands, key=lambda s: len(ev[s]))
    g_ev = sorted(ev[gs])
    guesses, cur = [], []
    for e in g_ev:
        if cur and (e[0] - cur[-1][1]) / 1e3 > a.gap_us:
            guesses.append(cur)
            cur = []
        cur.append(e)
    if cur:
        guesses.append(cur)
    guesses = [g for g in guesses if any(e[2] == "k_sqrt_softplus" for e in g)]
    m_ev = sorted(ev[main_st])
    starts = [e[0] for e in m_ev]
    import bisect

    def busy_in(t0, t1):
        i = max(bisect.bisect_left(starts, t0) - 1, 0)
        b = 0
        while i < len(m_ev) and m_ev[i][0] < t1:
            b += max(0, min(t1, m_ev[i][1]) - max(t0, m_ev[i][0]))
            i += 1
        return b

    n = len(guesses)
    span = sum(g[-1][1] - g[0][0] for g in guesses) / n / 1e6
    busy = sum(sum(e[1] - e[0] for e in g) for g in guesses) / n / 1e6
    over = sum(busy_in(g[0][0], g[-1][1]) for g in guesses) / n / 1e6
    by = defaultdict(lambda: [0, 0])
    for g in guesses:
        for e in g:
            by[e[2]][0] += e[1] - e[0]
            by[e[2]][1] += 1
    print(f"guess stream {gs} (compute stream {main_st}): {n} guesses; per guess span {span:.3f} ms, busy {busy:.3f} ms, "
          f"{sum(len(g) for g in guesses) / n:.1f} events; compute stream busy {over:.3f} ms of the span")
    spans = sorted((g[-1][1] - g[0][0]) / 1e6 for g in guesses)
    print("span quantiles ms: " + " ".join(f"p{int(q * 100)} {spans[min(len(spans) - 1, int(q * len(spans)))]:.3f}"
                                           for q in (0.1, 0.5, 0.9)))
    print("time by kernel (ms per guess, count per guess):")
    for k, (t, c) in sorted(by.items(), key=lambda x: -x[1][0]):
        print(f"  {k:30s} {t / n / 1e6:7.3f} ms {c / n:6.1f}x {t / c / 1e3:8.1f} us each")


if __name__ == "__main__":
    main()
