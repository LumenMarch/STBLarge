"""How much the copies on other streams (expert landing) slow the large kernels of the verify forwards, from a kprof timeline.

usage: kprof_overlap.py TIMELINE [--skip 20] [--min-us 30]   (CPU)
Verify forwards as in kprof_eval.py. A call site of a large kernel (>= --min-us on average) is (positions, name, ordinal of
the name within the forward); its samples across forwards give duration against the fraction of the kernel's time that
some copy on another stream was running. Per name: total time per forward, the time at no overlap (each call site's
duration fitted at overlap 0: a + b ov by least squares over the site's samples), and the slope as a share (b / a).
Also the overlap of all large-kernel time and the copies' bytes per forward.
"""
import argparse
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("--skip", type=int, default=20)
    ap.add_argument("--min-us", type=float, default=30)
    a = ap.parse_args()
    import re
    ev = []
    for l in open(a.timeline):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k not in "KCS":
            continue
        if k == "K":
            m = re.search(r"(\d+)(k_\w+)", rest)
            name = m.group(2)[: int(m.group(1))] if m else rest[:40]
            t = re.search(r"ILi(\d+)E", m.group(2)) if m else None
            name = f"{name}<{t.group(1)}>" if t else name
        else:
            name = "memcpy16" if k == "C" and rest.split()[-1] == "16" else ("memcpy" if k == "C" else "memset")
        ev.append((int(s), int(e), int(st), name, int(rest) if k != "K" else 0))
    ev.sort()
    main_st = Counter(st for _, _, st, n, _ in ev if n.startswith("k_")).most_common(1)[0][0]
    starts, i = [], 0
    while i < len(ev):
        if ev[i][3] == "k_embed":
            j, n = i, 0
            while j < len(ev) and ev[j][3] in ("k_embed", "memcpy16"):
                n += ev[j][3] == "k_embed"
                j += 1
            starts.append((i, n))
            i = j
        else:
            i += 1
    segs = [(starts[q][0], starts[q + 1][0] if q + 1 < len(starts) else len(ev), starts[q][1]) for q in range(len(starts))]
    ver = [s for s in segs if s[1] - s[0] > 1000][a.skip:]
    sites = defaultdict(list)  # (npos, name, ordinal) -> [(dur_us, ov)]
    copy_bytes = copy_ms = 0.0
    for i0, i1, npos in ver:
        seg = ev[i0:i1]
        cps = sorted((s, e) for s, e, st, n, b in seg if st != main_st and n.startswith("memcpy"))
        copy_bytes += sum(b for s, e, st, n, b in seg if st != main_st and n.startswith("memcpy"))
        merged = []
        for s, e in cps:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        copy_ms += sum(e - s for s, e in merged) / 1e6
        ordn = Counter()
        ci = 0
        for s, e, st, name, _ in seg:
            if st != main_st or not name.startswith("k_"):
                continue
            o = ordn[name]
            ordn[name] += 1
            while ci < len(merged) and merged[ci][1] <= s:
                ci += 1
            ov, cj = 0, ci
            while cj < len(merged) and merged[cj][0] < e:
                ov += min(e, merged[cj][1]) - max(s, merged[cj][0])
                cj += 1
            sites[(npos, name, o)].append(((e - s) / 1e3, ov / max(e - s, 1)))
    nf = max(len(ver), 1)
    by = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])  # name -> [total us, fitted at 0 us, overlap-weighted us, slope num, count]
    allt = allov = 0.0
    for (npos, name, o), v in sites.items():
        mean = sum(d for d, _ in v) / len(v)
        if mean < a.min_us:
            continue
        n = len(v)
        mx = sum(x for _, x in v) / n
        my = mean
        sxx = sum((x - mx) ** 2 for _, x in v)
        b = sum((x - mx) * (d - my) for d, x in v) / sxx if sxx > 1e-9 and n >= 5 else 0.0
        a0 = my - b * mx
        r = by[name]
        r[0] += sum(d for d, _ in v)
        r[1] += a0 * n
        r[2] += sum(d * x for d, x in v)
        r[3] += (b / a0 if a0 > 0 else 0) * n
        r[4] += n
        allt += sum(d for d, _ in v)
        allov += sum(d * x for d, x in v)
    print(f"{len(ver)} verify forwards; per forward: other-stream copies {copy_bytes / nf / 1e6:.0f} MB, busy {copy_ms / nf:.1f} ms")
    print(f"large kernels (>= {a.min_us:.0f} us): {allt / nf / 1e3:.2f} ms per forward, {100 * allov / max(allt, 1):.0f}% of it beside copies")
    print("name                          ms/fwd   at no overlap   beside copies   slope (share of duration at full overlap)")
    for name, (t, t0, tov, sl, n) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:26s} {t / nf / 1e3:7.2f}   {t0 / nf / 1e3:7.2f}        {100 * tov / max(t, 1):5.0f}%          {100 * sl / max(n, 1):+6.1f}%")
    tot0 = sum(r[1] for r in by.values())
    print(f"all large kernels: {allt / nf / 1e3:.2f} ms per forward, fitted at no overlap {tot0 / nf / 1e3:.2f} ms")


if __name__ == "__main__":
    main()
