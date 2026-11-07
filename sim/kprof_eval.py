"""Where a verify forward's GPU time goes, from a kprof_inject.cpp timeline (KPROF_OUT).

usage: kprof_eval.py TIMELINE [--skip 64]   (CPU)
Forwards start at a run of k_embed kernels (one per position, so the run length is the position count).
For the verify forwards (2+ positions) after the first --skip forwards: wall time (first start to last end),
GPU busy time (union of kernels, copies and sets), idle split into gaps under 50 us (launch / short host
work) and longer ones (reads, host routing); kernel count and time in kernels under 5 us; time by kernel.
"""
import argparse
import re
from collections import defaultdict


def short(name):
    m = re.search(r"(k_[A-Za-z0-9_]+)", name)
    return m.group(1) if m else name[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("--skip", type=int, default=64)
    a = ap.parse_args()
    ev = []
    for l in open(a.timeline):
        k, s, e, _, rest = l.rstrip("\n").split(" ", 4)
        ev.append((int(s), int(e), k, short(rest) if k == "K" else ("memcpy" if k == "C" else "memset")))
    ev.sort()
    fwd, cur, prev_embed = [], None, False
    for s, e, k, name in ev:
        embed = name == "k_embed"
        if embed and not prev_embed:
            cur = {"n": 0, "ev": []}
            fwd.append(cur)
        if embed:
            cur["n"] += 1
        prev_embed = embed
        if cur is not None:
            cur["ev"].append((s, e, name))
    ver = [f for f in fwd[a.skip:] if f["n"] > 1]
    tot = defaultdict(float)
    by = defaultdict(lambda: [0, 0.0])
    for f in ver:
        evs = f["ev"]
        # stop at the logits copy back (the last memcpy of the forward); later events belong to the draft
        wall0, end, busy, last = evs[0][0], 0, 0.0, evs[0][0]
        small = large = 0.0
        nk = nshort = 0
        tshort = 0.0
        for s, e, name in evs:
            if s > last:
                g = (s - last) / 1e6
                if g < 0.05:
                    small += g
                else:
                    large += g
            busy += max(0, e - max(s, last)) / 1e6
            last = max(last, e)
            if name.startswith("k_") or name not in ("memcpy", "memset"):
                nk += 1
                d = (e - s) / 1e6
                if d < 0.005:
                    nshort += 1
                    tshort += d
            by[name][0] += 1
            by[name][1] += (e - s) / 1e6
        wall = (last - wall0) / 1e6
        for k2, v in (("wall", wall), ("busy", busy), ("gap<50us", small), ("gap>=50us", large), ("kernels", nk),
                      ("short kernels", nshort), ("short kernel ms", tshort), ("positions", f["n"])):
            tot[k2] += v
    n = max(len(ver), 1)
    print(f"{len(ver)} verify forwards (after {a.skip}); per forward:")
    print("  " + ", ".join(f"{k} {v / n:.1f}" for k, v in tot.items()))
    print("  note: wall runs to the last GPU event before the next forward (includes the draft head)")
    print("time by kernel (ms per forward, count per forward):")
    for name, (cnt, t) in sorted(by.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"  {name:40s} {t / n:7.2f} ms  {cnt / n:7.1f}x  {t / max(cnt, 1) * 1000:7.1f} us each")


if __name__ == "__main__":
    main()
