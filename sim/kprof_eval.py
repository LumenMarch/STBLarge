"""Where a verify forward's GPU time goes, from a kprof_inject.cpp timeline (KPROF_OUT).

usage: kprof_eval.py TIMELINE [--skip 20] [--draft]   (CPU; --draft: the short segments instead, by embed count)
Forwards start at a run of k_embed kernels (one per position, each followed by its 16-byte pre_mix upload).
A verify forward is one with more than 1000 events (the draft head's block of 5 and its markov step are
short); the first --skip verify forwards are dropped. On the compute stream (the one with the most kernels):
wall time (first start to the next forward's start), busy time, idle split into gaps under 50 us (launch /
short host work) and longer ones (reads, host routing), kernel count, kernels under 5 us and their time;
copies on the other streams (expert reads) separately; time by kernel.
With a KPROF_API=1 timeline, each small gap is split by when the host call that queued the next event returned:
"host-late" is the part of the gap after the previous event's end that the host was still queuing (the GPU
waited for the launch), "queued" the rest (the launch was in before; the gap is on the GPU side); also the host
time inside the queuing calls, and the gap pairs (previous -> next) with the most small-gap time.
"""
import argparse
import re
from collections import Counter, defaultdict


def short(k, rest):
    if k == "C":
        return f"memcpy{rest.split()[-1] if rest.split()[-1] in ('16',) else ''}"
    if k == "S":
        return "memset"
    m = re.search(r"(\d+)(k_\w+)", rest)  # Itanium mangling: the length prefix bounds the name
    if not m:
        return rest[:40]
    name = m.group(2)[: int(m.group(1))]
    t = re.search(r"ILi(\d+)E", m.group(2))
    return f"{name}<{t.group(1)}>" if t else name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("timeline")
    ap.add_argument("--skip", type=int, default=20)
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    ev, api, corr = [], {}, {}
    for l in open(a.timeline):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k == "R":  # thread correlation cbid: the host call
            api[int(rest.split()[0])] = (int(s), int(e))
        elif k == "Q":  # the GPU event's correlation
            corr[(int(s), int(e), int(st))] = int(rest)
        else:
            ev.append((int(s), int(e), int(st), short(k, rest)))
    ev.sort()
    main_st = Counter(st for _, _, st, n in ev if n.startswith("k_")).most_common(1)[0][0]
    starts = []
    i = 0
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
    ver = [s for s in segs if (s[1] - s[0] > 1000) != a.draft][a.skip:]
    tot = defaultdict(float)
    by = defaultdict(lambda: [0, 0.0])
    pairs = defaultdict(lambda: [0, 0.0])
    have_api = bool(api)
    for i0, i1, npos in ver:
        seg = ev[i0:i1]
        nxt = ev[i1][0] if i1 < len(ev) else seg[-1][1]
        wall = (nxt - seg[0][0]) / 1e6
        last, busy, small, large, nk, nshort, tshort, other = seg[0][0], 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0
        late, call, prev, seen = 0.0, 0.0, None, set()
        for s, e, st, name in seg:
            if st != main_st:
                other += (e - s) / 1e6
                continue
            q = corr.get((s, e, st), -1)
            c = api.get(q)
            if c and q not in seen:  # a graph's kernels share their launch's correlation
                seen.add(q)
                call += (c[1] - c[0]) / 1e6
            if s > last:
                g = (s - last) / 1e6
                small += g if g < 0.05 else 0
                large += g if g >= 0.05 else 0
                if g < 0.05:
                    if c:
                        late += min(max(c[1] - last, 0), s - last) / 1e6
                    pairs[(prev, name)][0] += 1
                    pairs[(prev, name)][1] += g
            prev = name
            busy += max(0, e - max(s, last)) / 1e6
            last = max(last, e)
            nk += 1
            if e - s < 5000:
                nshort += 1
                tshort += (e - s) / 1e6
            by[name][0] += 1
            by[name][1] += (e - s) / 1e6
        for k2, v in (("wall ms", wall), ("busy ms", busy), ("gaps<50us ms", small), ("gaps>=50us ms", large),
                      ("tail ms", (nxt - last) / 1e6), ("events", nk), ("events<5us", nshort), ("their ms", tshort),
                      ("other-stream copy ms", other), ("positions", npos)) + (
                     (("small gaps host-late ms", late), ("small gaps queued ms", small - late), ("host queuing calls ms", call))
                     if have_api else ()):
            tot[k2] += v
    n = max(len(ver), 1)
    kind, unit = ("draft segments", "segment") if a.draft else ("verify forwards", "forward")
    print(f"{len(ver)} {kind} (after {a.skip}), compute stream {main_st}; per {unit}:")
    print("  " + ", ".join(f"{k} {v / n:.1f}" for k, v in tot.items()))
    print("time by kernel on the compute stream (ms per forward, count per forward):")
    for name, (cnt, t) in sorted(by.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"  {name:28s} {t / n:7.2f} ms  {cnt / n:7.1f}x  {t / max(cnt, 1) * 1000:7.1f} us each")
    print("small gaps by pair (previous -> next; ms per forward, count per forward):")
    for (p0, p1), (cnt, t) in sorted(pairs.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"  {str(p0):24s} -> {p1:24s} {t / n:6.2f} ms  {cnt / n:6.1f}x  {t / max(cnt, 1) * 1000:5.1f} us each")


if __name__ == "__main__":
    main()
