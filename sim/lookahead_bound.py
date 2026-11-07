"""Read stall against prefetch lookahead, replayed from an STBL_TRACE (CPU only).

usage: lookahead_bound.py TRACE [TRACE ...] [--ms 1.53] [--depth 0 1 2 4 8 16 40 80] [--cover 1.0 ...]
Each generation forward's layers keep their measured GPU time (W of the layer minus X of the one before;
the first layer from F, the time after the last layer up to the next F as measured). The experts a layer
read (A I T M at its routing: everything not cached) go through one SSD server at --ms per expert, in need
order (earliest deadline first), each released when the GPU starts the layer `depth` layers before its own
(counting across forwards; depth 0 = at its own routing, a demand read). A layer waits until its last read
is in. --cover p: the predictor knows each read with probability p (fixed seed; released as above), the rest are
demand reads released at the layer's routing (p = 1: perfect knowledge, as with STBL_ORACLE). The cache is
taken as it was in the trace.
"""
import argparse
import random
import re
from collections import defaultdict


def parse(path):
    """Generation forwards: [(F time, [(W, X, reads) per layer], end time)], tokens per pass from the .log."""
    fwd, cur, gen = [], None, False
    reads = defaultdict(int)
    for line in open(path):
        t, k, lay, _ = line.split()
        t, lay = float(t), int(lay)
        if k == "d":
            gen = True
        elif k == "F":
            if cur:
                fwd.append(cur)
            cur = {"F": t, "W": {}, "X": {}, "reads": defaultdict(int), "gen": gen} if gen else None
        elif cur is None:
            continue
        elif k in "AITM":
            cur["reads"][lay] += 1
        elif k == "W":
            cur["W"][lay] = t
        elif k == "X":
            cur["X"][lay] = t
    if cur:
        fwd.append(cur)
    out = []
    for i, f in enumerate(fwd):
        if len(f["W"]) != 40 or len(f["X"]) != 40:
            continue
        end = fwd[i + 1]["F"] if i + 1 < len(fwd) else None
        if end is None:
            continue
        layers, prev = [], f["F"]
        for l in range(40):
            layers.append((f["W"][l] - prev, f["X"][l] - f["W"][l], f["reads"][l]))
            prev = f["X"][l]
        out.append((layers, end - prev))
    m = re.search(r"([\d.]+) tokens per pass", open(path.rsplit(".", 1)[0] + ".log").read())
    return out, float(m.group(1))


def simulate(fwds, depth, ms, cover=1.0):
    """Total stall (ms) and GPU-start time of each global layer."""
    comp, nread, tail = [], [], []
    for layers, gap in fwds:
        for i, (c, _, r) in enumerate(layers):
            comp.append(c)
            nread.append(r)
            tail.append(gap if i == 39 else 0.0)
    start, t, free, stall = [], 0.0, 0.0, 0.0
    rng = random.Random(0)
    for g in range(len(comp)):
        t += comp[g]  # the GPU reaches layer g's experts
        start.append(t - comp[g])
        known = sum(rng.random() < cover for _ in range(nread[g]))
        rel = start[max(0, g - depth)] if depth > 0 else t
        for _ in range(known):
            free = max(free, rel) + ms
        for _ in range(nread[g] - known):
            free = max(free, t) + ms
        if nread[g] and free > t:
            stall += free - t
            t = free
        t += tail[g]
    return stall, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--ms", type=float, default=1.53)
    ap.add_argument("--depth", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16, 40, 80])
    ap.add_argument("--cover", type=float, nargs="+", default=[1.0])
    a = ap.parse_args()
    for path in a.traces:
        fwds, tpp = parse(path)
        n = len(fwds)
        wall = sum(sum(c + w for c, w, _ in ly) + gap for ly, gap in fwds)
        wait = sum(w for ly, _ in fwds for _, w, _ in ly)
        reads = sum(r for ly, _ in fwds for _, _, r in ly)
        name = path.rsplit("/", 2)[-2] + "/" + path.rsplit("/", 1)[-1]
        print(f"{name}: {n} passes, {tpp} tokens/pass, measured {wall / n:.1f} ms/pass "
              f"({tpp * n / wall * 1000:.2f} tok/s), wait {wait / n:.1f} ms/pass, reads {reads / n:.1f}/pass "
              f"= {reads / n * a.ms:.1f} ms SSD", flush=True)
        base = wall - wait
        for p in a.cover:
            for d in a.depth:
                stall, _ = simulate(fwds, d, a.ms, p)
                print(f"  cover {p:.2f} depth {d:3d} layers: stall {stall / n:6.1f} ms/pass -> "
                      f"{tpp * n / (base + stall) * 1000:.2f} tok/s", flush=True)
        print(f"  no stall: {tpp * n / base * 1000:.2f} tok/s", flush=True)


if __name__ == "__main__":
    main()
