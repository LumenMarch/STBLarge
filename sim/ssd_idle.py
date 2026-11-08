"""SSD busy / idle timeline of the verify cycles in an STBL_TRACE (with the piece events D / Q / G, Y / Z / z).

usage: ssd_idle.py TRACE [TRACE ...]   (each next to its run.py log NAME.log, for the prompt length)
A verify cycle runs from a verify forward's F to the next F: head (F -> layer 0 routing), the layers, tail (last
layer's reads in -> draft start d), draft (d -> e), gap (e -> next F). A layer runs from its routing R to the next
layer's; it stalls when its GPU wait (W -> X) is over 0.05 ms, and is then split into issue (R -> W), wait (W -> X)
and after (X -> next R). The SSD is busy while any piece is between submission and its reads done; idle time is
attributed to these phases. Capacity: for each layer with demand misses (M, T), the idle SSD time in the one-layer
window before its routing (previous R -> R) and in the two-layer one, in whole expert reads (EXP_MS each), against
its misses. Prefetch pieces are split by whether their expert was routed at its layer (used) or not (wasted).
"""
import bisect
import os
import re
import sys
from collections import defaultdict

EXP_MS = 18.8e6 / 12.3e9 * 1e3  # one expert at the device ceiling


def prompt_len(trace):
    for line in open(os.path.splitext(trace)[0] + ".log", errors="replace"):
        m = re.search(r"prompt (\d+) tokens", line)
        if m:
            return int(m.group(1))
    return 0


def busy_intervals(ev, starts, ends):
    """Intervals where pieces of the classes `starts` (closed by `ends`) are in flight."""
    out, n, t0 = [], 0, None
    for t, k, _, _ in ev:
        if k in starts:
            if n == 0:
                t0 = t
            n += 1
        elif k in ends and n > 0:
            n -= 1
            if n == 0:
                out.append((t0, t))
    return out


def overlap(iv, ends_sorted, a, b):
    """Busy time of the sorted disjoint intervals iv inside [a, b)."""
    if b <= a:
        return 0.0
    i = max(bisect.bisect_right(ends_sorted, a), 0)
    s = 0.0
    while i < len(iv) and iv[i][0] < b:
        s += max(0.0, min(iv[i][1], b) - max(iv[i][0], a))
        i += 1
    return s


def main():
    for path in sys.argv[1:]:
        P = prompt_len(path)
        ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(path)))
        busy = busy_intervals(ev, "DQG", "YZz")
        dem = busy_intervals(ev, "D", "Y")
        bends, dends = [b for _, b in busy], [b for _, b in dem]
        idle = lambda a, b: (b - a) - overlap(busy, bends, a, b)
        # cycles
        fwd = [i for i, x in enumerate(ev) if x[1] == "F"]
        cycles = []
        for j, i in enumerate(fwd[:-1]):
            if ev[i][3] < P:
                continue
            cycles.append((i, fwd[j + 1]))
        phase = defaultdict(float)  # idle ms per phase
        ptime = defaultdict(float)  # wall ms per phase
        cap = defaultdict(float)
        nlayers, stall_layers = 0, 0
        wins = []  # idle window lengths inside cycles
        pf_used = pf_waste = pf_late_waste = 0
        stall_own = []
        dem_pf_inflight = []  # prefetch pieces in flight when a stall layer starts waiting
        for i0, i1 in cycles:
            seg = ev[i0:i1]
            tF, tN = ev[i0][0], ev[i1][0]
            R, W, X = {}, {}, {}
            d = e = None
            miss = defaultdict(int)
            routed = defaultdict(set)
            for t, k, lay, x in seg:
                if k == "R":
                    R.setdefault(lay, t)
                elif k == "W":
                    W.setdefault(lay, t)
                elif k == "X":
                    X.setdefault(lay, t)
                elif k == "d" and d is None:
                    d = t
                elif k == "e":
                    e = t
                elif k in "MT" and lay in R:
                    miss[lay] += 1
                if k in "AITMH":
                    routed[lay].add(x)
            layers = sorted(R)
            if not layers:
                continue
            nlayers = max(nlayers, len(layers))
            d = d if d is not None else tN
            e = e if e is not None else d
            last = layers[-1]
            tail0 = X.get(last, R[last])
            spans = [("head", tF, R[layers[0]]), ("tail", tail0, d), ("draft", d, e), ("gap", e, tN)]
            for j, L in enumerate(layers):
                nxt = R[layers[j + 1]] if j + 1 < len(layers) else tail0
                w, x = W.get(L), X.get(L)
                if w is not None and x is not None and x - w > 0.05:
                    stall_layers += 1
                    spans += [("stall issue", R[L], w), ("stall wait", w, x), ("stall after", x, nxt)]
                else:
                    spans.append(("no-stall layer", R[L], nxt))
            for name, a, b in spans:
                ptime[name] += max(0.0, b - a)
                phase[name] += idle(a, b)
            # idle windows inside the cycle
            t = tF
            k0 = bisect.bisect_right(bends, tF)
            for a, b in busy[k0:]:
                if a >= tN:
                    break
                if a > t:
                    wins.append(a - t)
                t = max(t, b)
            if tN > t:
                wins.append(tN - t)
            # capacity before each layer with misses
            for j, L in enumerate(layers):
                if not miss[L]:
                    continue
                cap["misses"] += miss[L]
                for lead in (1, 2):
                    a = R[layers[j - lead]] if j - lead >= 0 else tF
                    fit = int(idle(a, R[L]) / EXP_MS)
                    cap[f"fit{lead}"] += min(fit, miss[L])
                    cap[f"slots{lead}"] += fit
            # prefetch pieces: routed at their layer? started after their layer had routed?
            for t, k, lay, x in seg:
                if k == "Q":
                    if x in routed.get(lay, ()):
                        pf_used += 1
                    else:
                        pf_waste += 1
                        if lay in R and t > R[lay]:
                            pf_late_waste += 1
            # stall waits: the layer's own demand pieces at the device rate against the wait
            for L, w in W.items():
                x = X.get(L)
                if x is None or x - w <= 0.05:
                    continue
                own = sum(1 for t, k, lay, _ in seg if k == "D" and lay == L and w - 0.01 <= t <= x)
                stall_own.append((x - w, own * EXP_MS / 9))
            # prefetch pieces in flight when a stall wait starts
            for L, w in W.items():
                x = X.get(L)
                if x is None or x - w <= 0.05:
                    continue
                n = 0
                for t, k, lay, _ in seg:
                    if t > w:
                        break
                    n += 1 if k in "QG" else -1 if k in "Zz" else 0
                dem_pf_inflight.append(n)
        C = max(len(cycles), 1)
        wall = sum(ptime.values()) / C
        tot_idle = sum(phase.values()) / C
        print(f"{os.path.basename(path)}: {len(cycles)} verify cycles, {wall:.1f} ms each; SSD idle {tot_idle:.1f} ms "
              f"({tot_idle / wall:.0%}), busy {wall - tot_idle:.1f}; {nlayers} layers, stall layers {stall_layers / C:.1f}")
        order = ["head", "no-stall layer", "stall issue", "stall wait", "stall after", "tail", "draft", "gap"]
        print("  per cycle, phase: wall / SSD idle ms: " + "; ".join(
            f"{p} {ptime[p] / C:.1f} / {phase[p] / C:.1f}" for p in order))
        n_dem = sum(1 for x in ev if x[1] == "D")
        n_pf = sum(1 for x in ev if x[1] == "Q")
        n_bg = sum(1 for x in ev if x[1] == "G")
        dbusy = sum(b - a for a, b in dem)
        bbusy = sum(b - a for a, b in busy)
        print(f"  pieces per cycle: demand {n_dem / C:.0f}, prefetch {n_pf / C:.0f} (routed at their layer {pf_used / C:.0f}, "
              f"not {pf_waste / C:.0f}), background {n_bg / C:.0f}; SSD rate while busy "
              f"{(n_dem + n_pf + n_bg) * 18.8e6 / 9 / max(bbusy, 1e-9) / 1e6:.1f} GB/s; whole run per cycle: busy {bbusy / C:.1f} ms, "
              f"demand in flight {dbusy / C:.1f}")
        wins.sort()
        tw = sum(wins) / C
        bins = [(0, .2), (.2, 1), (1, 3), (3, 1e9)]
        print("  idle windows (ms) <0.2 / 0.2-1 / 1-3 / >3: total ms per cycle " + " / ".join(
            f"{sum(w for w in wins if a <= w < b) / C:.1f}" for a, b in bins) + f" (of {tw:.1f})")
        m = max(cap["misses"], 1)
        print(f"  demand misses per cycle {cap['misses'] / C:.1f}; whole expert reads fitting in idle SSD time before "
              f"the layer's routing: 1-layer window {cap['fit1'] / C:.1f} ({cap['fit1'] / m:.0%}, slots {cap['slots1'] / C:.1f}), "
              f"2-layer window {cap['fit2'] / C:.1f} ({cap['fit2'] / m:.0%}, slots {cap['slots2'] / C:.1f})")
        if stall_own:
            ws, os_ = sum(a for a, _ in stall_own), sum(b for _, b in stall_own)
            print(f"  stall waits {ws / C:.1f} ms per cycle; their own demand pieces at {12.3:.1f} GB/s {os_ / C:.1f} ms "
                  f"(the rest {(ws - os_) / C:.1f}: late prefetches, pieces ahead of them, latency); unrouted prefetch "
                  f"pieces started after their layer routed {pf_late_waste / C:.1f} per cycle")
        if dem_pf_inflight:
            v = sorted(dem_pf_inflight)
            print(f"  prefetch pieces in flight when a stall wait starts: mean {sum(v) / len(v):.1f}, p50 {v[len(v) // 2]}, "
                  f"p90 {v[int(.9 * len(v))]}")


if __name__ == "__main__":
    main()
