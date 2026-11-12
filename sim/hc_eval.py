"""The hc chain (k_hc_* kernels) per verify forward, from a kprof timeline + grid (CPU).

usage: hc_eval.py TIMELINE GRID [--skip 20]
A verify forward is a run of k_embed starting more than 1000 events (as kprof_eval.py), on the compute stream. Per kernel
(with its template count): launches, blocks per launch, ms as measured (start to end; under PDL a kernel starts early and
waits, so these overlap) and ms on the critical path (end minus the later of its start and the previous kernel's end),
and for the kernels that read hc_fn (k_hc_dot_pos, k_hc_fused) GB/s of fn + x over the critical-path time.
"""
import argparse
import re
from collections import Counter, defaultdict

FN, XN = 24 * 20480 * 4, 20480 * 4


def short(rest):
    m = re.search(r"(\d+)(k_\w+)", rest)
    if not m:
        return rest[:40], 0
    name = m.group(2)[: int(m.group(1))]
    t = re.search(r"ILi(\d+)E", m.group(2))
    return (f"{name}<{t.group(1)}>" if t else name), (int(t.group(1)) if t else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("grid")
    ap.add_argument("--skip", type=int, default=20)
    a = ap.parse_args()
    grid = {}
    for l in open(a.grid):
        s, e, st, gx, gy, gz = map(int, l.split())
        grid[(s, e, st)] = gx * gy * gz
    ev = []
    for l in open(a.timeline):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k != "K":
            continue
        name, np_ = short(rest)
        ev.append((int(s), int(e), int(st), name, np_))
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
    agg = defaultdict(lambda: [0, 0, 0, 0, 0])  # launches, blocks, ns raw, ns critical, bytes
    wall = 0
    for i0, i1 in vs:
        wall += ev[i1 - 1][1] - ev[i0][0]
        prev_end = ev[i0][0]
        for s, e, st, name, np_ in ev[i0:i1]:
            crit = max(0, e - max(s, prev_end))
            prev_end = max(prev_end, e)
            if not name.startswith("k_hc_"):
                continue
            g = agg[name]
            g[0] += 1
            g[1] += grid.get((s, e, st), 0)
            g[2] += e - s
            g[3] += crit
            if name.startswith(("k_hc_dot_pos", "k_hc_fused")):
                g[4] += FN + np_ * XN
    nf = max(len(vs), 1)
    print(f"{len(vs)} verify forwards (after {a.skip}); wall {wall / nf / 1e6:.2f} ms per forward")
    tot = [0, 0, 0, 0]
    for name in sorted(agg, key=lambda k: -agg[k][3]):
        c, b, raw, crit, by = agg[name]
        tot = [tot[0] + c, tot[1] + raw, tot[2] + crit, tot[3] + by]
        bw = f"{by / max(crit, 1):6.1f} GB/s" if by else ""
        print(f"  {name:18s} {c / nf:6.1f} launches  {b / max(c, 1):5.1f} blocks  raw {raw / nf / 1e6:6.3f} ms  "
              f"critical {crit / nf / 1e6:6.3f} ms ({crit / max(c, 1) / 1e3:5.1f} us each)  {bw}")
    print(f"  {'hc chain':18s} {tot[0] / nf:6.1f} launches               raw {tot[1] / nf / 1e6:6.3f} ms  critical {tot[2] / nf / 1e6:6.3f} ms"
          f"  fn+x {tot[3] / nf / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
