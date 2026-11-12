"""The GEMVs that STBL_GEMV_MERGE puts in one launch, per verify forward, from a kprof timeline + grid (CPU).

usage: gm_eval.py TIMELINE GRID [--skip 20]
A verify forward is a run of k_embed starting more than 1000 events (as kprof_eval.py). Each pair's kernels are told
apart by kernel and grid: routers (BF16 384 x 5120), shared w1 / w3 (FP8 2304 x 5120), wq_a (FP8 1280 x 5120) / wkv
(FP8 512 x 5120), compressor wkv / wgate (BF16 512 x 5120); separate launches or one merged (k_gemv_*_m). Prints per
pair: launches, ms and GB/s per forward.
"""
import argparse
import re
from collections import Counter, defaultdict

R, SH, QA, KV, CP = 384 * 5120 * 2, 2304 * 5120 + 72 * 160, 1280 * 5120 + 40 * 160, 512 * 5120 + 16 * 160, 512 * 5120 * 2
# (kernel, grid x) -> (pair, bytes)
SHAPES = {("k_gemv_bf16", 48): ("router", R), ("k_gemv_wv", 48): ("router", R),
          ("k_gemv_bf16_m", 96): ("router", 2 * R), ("k_gemv_wv_m", 96): ("router", 2 * R),
          ("k_gemv_bf16_m", 144): ("router", 3 * R), ("k_gemv_wv_m", 144): ("router", 3 * R),
          ("k_gemv_fp8", 288): ("shared w1+w3", SH), ("k_gemv_fp8_cv", 144): ("shared w1+w3", SH),
          ("k_gemv_fp8_m", 576): ("shared w1+w3", 2 * SH), ("k_gemv_fp8_cv_m", 288): ("shared w1+w3", 2 * SH),
          ("k_gemv_fp8", 160): ("wq_a+wkv", QA), ("k_gemv_fp8_cv", 80): ("wq_a+wkv", QA),
          ("k_gemv_fp8", 64): ("wq_a+wkv", KV), ("k_gemv_fp8_cv", 32): ("wq_a+wkv", KV),
          ("k_gemv_fp8_m", 224): ("wq_a+wkv", QA + KV), ("k_gemv_fp8_cv_m", 112): ("wq_a+wkv", QA + KV),
          ("k_gemv_bf16", 64): ("comp wkv+wgate", CP), ("k_gemv_wv", 64): ("comp wkv+wgate", CP),
          ("k_gemv_bf16_m", 128): ("comp wkv+wgate", 2 * CP), ("k_gemv_wv_m", 128): ("comp wkv+wgate", 2 * CP)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("grid")
    ap.add_argument("--skip", type=int, default=20)
    a = ap.parse_args()
    grid = {}
    for l in open(a.grid):
        s, e, st, gx, gy, gz = map(int, l.split())
        grid[(s, e, st)] = gx
    ev = []
    for l in open(a.timeline):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k != "K":
            continue
        m = re.search(r"(\d+)(k_\w+)", rest)
        name = m.group(2)[: int(m.group(1))] if m else rest[:40]
        ev.append((int(s), int(e), int(st), name))
    ev.sort()
    main_st = Counter(x[2] for x in ev).most_common(1)[0][0]
    ev = [x for x in ev if x[2] == main_st]
    starts, i = [], 0
    while i < len(ev):
        if ev[i][3] == "k_embed":
            j = i
            while j < len(ev) and ev[j][3] == "k_embed":
                j += 1
            starts.append(i)
            i = j
        else:
            i += 1
    segs = [(starts[q], starts[q + 1] if q + 1 < len(starts) else len(ev)) for q in range(len(starts))]
    vs = [s for s in segs if s[1] - s[0] > 1000][a.skip:]
    agg = defaultdict(lambda: [0, 0, 0])  # pair -> launches, ns, bytes
    kinds = defaultdict(int)
    wall = 0
    for i0, i1 in vs:
        wall += ev[i1 - 1][1] - ev[i0][0]
        for s, e, st, name in ev[i0:i1]:
            hit = SHAPES.get((name, grid.get((s, e, st), 0)))
            if hit:
                g = agg[hit[0]]
                g[0] += 1
                g[1] += e - s
                g[2] += hit[1]
                kinds[(hit[0], name)] += 1
    nf = max(len(vs), 1)
    print(f"{len(vs)} verify forwards (after {a.skip}); wall {wall / nf / 1e6:.2f} ms per forward")
    tot = [0, 0, 0]
    for pair in ("router", "shared w1+w3", "wq_a+wkv", "comp wkv+wgate"):
        c, t, b = agg.get(pair, [0, 0, 0])
        tot = [tot[0] + c, tot[1] + t, tot[2] + b]
        ks = ", ".join(f"{n} {v / nf:.1f}" for (p, n), v in sorted(kinds.items()) if p == pair)
        print(f"  {pair:15s} {c / nf:6.1f} launches  {t / nf / 1e6:6.3f} ms  {b / max(t, 1):6.1f} GB/s  {b / nf / 1e9:6.3f} GB  [{ks}]")
    print(f"  {'all four':15s} {tot[0] / nf:6.1f} launches  {tot[1] / nf / 1e6:6.3f} ms  {tot[2] / max(tot[1], 1):6.1f} GB/s")


if __name__ == "__main__":
    main()
