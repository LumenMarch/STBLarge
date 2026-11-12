"""Compute-stream kernels against concurrent landing copies, from a kprof timeline and its KPROF_GRID file (CPU).

usage: land_overlap.py TIMELINE GRID [--skip 20]
Landing copies: copies of at least 64 KiB on streams other than the compute stream (the one with the most kernels), and
their union in time. Verify forwards as kprof_eval.py (segments from a run of k_embed, more than 1000 events; the first
--skip dropped). Every compute-stream kernel in them gets its overlap fraction f with that union. Kernels are grouped
by mangled name and grid (the same work); a group's quiet time is the mean of its kernels with f < 5% (at least 5 of
them, else the group is left out and its time counted as unattributed). A kernel's excess is its time less its group's
quiet time; the excess of the kernels with f >= 5% is the time the copies (and the drive's DMA that comes with them)
cost. Per forward: landing bytes, the copies' busy time and its split over compute-stream kernels / idle, kernel
time under copies, the excess by family (MXFP4 experts / others) and overlap bin, and the expert kernels' GB/s quiet and
under copies (bytes = gridY x one 2304 x 5120 matrix's codes + scales, for the gate / up / down shapes only).
"""
import argparse
import bisect
import re
from collections import Counter, defaultdict

MAT = 2304 * 5120 // 2 + 2304 * 5120 // 32


def short(k, rest):
    if k == "C":
        return f"memcpy{rest.split()[-1] if rest.split()[-1] in ('16',) else ''}"
    if k == "S":
        return "memset"
    m = re.search(r"(\d+)(k_\w+)", rest)
    if not m:
        return rest[:40]
    name = m.group(2)[: int(m.group(1))]
    t = re.search(r"ILi(\d+)E", m.group(2))
    return f"{name}<{t.group(1)}>" if t else name


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def overlap(u, starts, s, e):
    i = max(bisect.bisect_right(starts, s) - 1, 0)
    t = 0
    while i < len(u) and u[i][0] < e:
        t += max(0, min(e, u[i][1]) - max(s, u[i][0]))
        i += 1
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("grid")
    ap.add_argument("--skip", type=int, default=20)
    a = ap.parse_args()
    grid = {}
    for l in open(a.grid):
        s, e, st, gx, gy, gz = map(int, l.split())
        grid[(s, e, st)] = (gx, gy, gz)
    ev = []  # (start, end, stream, kind, short name, raw, bytes)
    for l in open(a.timeline):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k in "KCS":
            ev.append((int(s), int(e), int(st), k, short(k, rest), rest, int(rest) if k != "K" else 0))
    ev.sort()
    main_st = Counter(x[2] for x in ev if x[4].startswith("k_")).most_common(1)[0][0]
    land = [(x[0], x[1]) for x in ev if x[3] == "C" and x[2] != main_st and x[6] >= 65536]
    lbytes = [(x[0], x[6]) for x in ev if x[3] == "C" and x[2] != main_st and x[6] >= 65536]
    u = union(land)
    us = [x[0] for x in u]
    starts, i = [], 0
    while i < len(ev):
        if ev[i][4] == "k_embed":
            j, n = i, 0
            while j < len(ev) and ev[j][4] in ("k_embed", "memcpy16"):
                n += ev[j][4] == "k_embed"
                j += 1
            starts.append(i)
            i = j
        else:
            i += 1
    segs = [(starts[q], starts[q + 1] if q + 1 < len(starts) else len(ev)) for q in range(len(starts))]
    segs = [s for s in segs if s[1] - s[0] > 1000][a.skip:]
    ks = []  # (group, dur, f, family, bytes)
    wall = cbytes = cbusy = cover_k = 0.0
    for i0, i1 in segs:
        t0, t1 = ev[i0][0], ev[i1][0] if i1 < len(ev) else ev[i1 - 1][1]
        wall += t1 - t0
        kint = []
        for s, e, st, k, name, raw, b in ev[i0:i1]:
            if st != main_st or k != "K":
                continue
            kint.append((s, e))
            g = grid.get((s, e, st), (0, 0, 0))
            fam = "expert" if "mxfp4" in name else "other"
            nb = 0
            if fam == "expert":
                t = re.search(r"ILi(\d+)ELi(\d+)E", raw)
                gr = int(t.group(1)) * int(t.group(2)) * 8 if t else 0
                if gr and any(r <= g[0] * gr < r + gr for r in (2304, 5120)):
                    nb = g[1] * MAT
            ks.append(((raw, g), (e - s) / 1e6, overlap(u, us, s, e) / max(e - s, 1), fam, nb))
        # copies in this forward's window, and how much of their busy time lies over compute-stream kernels
        ku = union(kint)
        kus = [x[0] for x in ku]
        for s, e in u:
            s2, e2 = max(s, t0), min(e, t1)
            if e2 > s2:
                cbusy += e2 - s2
                cover_k += overlap(ku, kus, s2, e2)
        lo, hi = bisect.bisect_left(lbytes, (t0, -1)), bisect.bisect_left(lbytes, (t1, -1))
        cbytes += sum(b for _, b in lbytes[lo:hi])
    n = max(len(segs), 1)
    q = defaultdict(list)
    for g, d, f, fam, nb in ks:
        if f < 0.05:
            q[g].append(d)
    base = {g: sum(v) / len(v) for g, v in q.items() if len(v) >= 5}
    bins = ((0.05, 0.5), (0.5, 0.95), (0.95, 1.01))
    ex = defaultdict(float)
    tm = defaultdict(float)
    cnt = defaultdict(int)
    under = unattr = ktot = 0.0
    gb = defaultdict(lambda: [0.0, 0.0])
    for g, d, f, fam, nb in ks:
        ktot += d
        under += d * f
        if nb:
            key = "quiet" if f < 0.05 else "under" if f > 0.95 else "part"
            gb[key][0] += nb
            gb[key][1] += d
        if f < 0.05:
            continue
        if g not in base:
            unattr += d
            continue
        for lo_, hi_ in bins:
            if lo_ <= f < hi_:
                ex[(fam, lo_)] += d - base[g]
                tm[(fam, lo_)] += base[g]
                cnt[(fam, lo_)] += 1
    tot = sum(ex.values())
    print(f"{a.timeline}: {len(segs)} verify forwards (after {a.skip}), compute stream {main_st}; per forward:")
    print(f"  wall {wall / 1e6 / n:.1f} ms, compute-stream kernels {ktot / n:.1f} ms; landing copies {cbytes / 1e6 / n:.0f} MB, "
          f"busy {cbusy / 1e6 / n:.2f} ms ({cover_k / max(cbusy, 1):.0%} of it over compute-stream kernels)")
    print(f"  kernel time under copies {under / n:.2f} ms ({under / max(ktot, 1e-9):.1%} of kernel time); "
          f"unattributed (no quiet baseline) {unattr / n:.2f} ms")
    print(f"  excess under copies {tot / n:.2f} ms per forward = {tot / (wall / 1e6):.2%} of wall")
    for fam in ("expert", "other"):
        for lo_, hi_ in bins:
            k = (fam, lo_)
            if cnt[k]:
                print(f"    {fam:6s} f {lo_:.0%}-{min(hi_, 1):.0%}: {cnt[k] / n:6.1f} kernels, quiet {tm[k] / n:6.2f} ms, "
                      f"excess {ex[k] / n:+6.2f} ms ({ex[k] / tm[k]:+.1%})")
    for key in ("quiet", "part", "under"):
        b, d = gb[key]
        if d:
            print(f"  expert kernels {key:5s}: {b / d / 1e6:6.1f} GB/s over {d / n:6.2f} ms per forward")


if __name__ == "__main__":
    main()
