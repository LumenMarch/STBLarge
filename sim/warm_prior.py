"""Popularity prior for first-use misses: could the draft window's idle SSD time read experts this generation has not
touched yet but other prompts use a lot? Leave-one-prompt-out: per (layer, expert) counts of routed uses in the other
traces' verify forwards; in the target trace, after each verify cycle, the B most popular experts not touched so far
(cached, prefetched or routed) are "read"; a read counts as a hit if a later verify cycle within H cycles routes it.

usage: warm_prior.py TRACE [TRACE ...]   (STBL_TRACE files next to their run.py logs; CPU only)
"""
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ssd_idle import prompt_len  # noqa: E402

BS, HS = (4, 8, 13), (4, 16)


def cycles(path):
    P = prompt_len(path)
    touched0, cyc, cur, verify = set(), [], None, False
    for line in open(path):
        t, k, a, b = line.split()
        a, b = int(a), int(b)
        if k == "F":
            if cur is not None:
                cyc.append(cur)
            verify = b >= P
            cur = set() if verify else None
        elif k in "HAITMP" and a < 40:
            if cur is None:
                touched0.add((a, b))
            elif k != "P":
                cur.add((a, b))
    if cur is not None:
        cyc.append(cur)
    return touched0, cyc


def main():
    data = {p: cycles(p) for p in sys.argv[1:]}
    for p, (t0, cyc) in data.items():
        pop = Counter()
        for q, (_, c2) in data.items():
            if q != p:
                for c in c2:
                    pop.update(c)
        ranked = [k for k, _ in pop.most_common()]
        res = defaultdict(lambda: [0, 0])
        first_use = 0
        for B in BS:
            for H in HS:
                seen = set(t0)
                for i, c in enumerate(cyc):
                    if B == BS[0] and H == HS[0]:
                        first_use += len(c - seen)
                    seen |= c
                    pick = []
                    for k in ranked:
                        if k not in seen:
                            pick.append(k)
                            if len(pick) == B:
                                break
                    future = set().union(*cyc[i + 1:i + 1 + H]) if i + 1 < len(cyc) else set()
                    res[(B, H)][0] += sum(k in future for k in pick)
                    res[(B, H)][1] += len(pick)
        C = max(len(cyc), 1)
        print(f"{os.path.basename(p)}: {C} verify cycles, first uses {first_use / C:.1f} per cycle; " + "; ".join(
            f"B={B} H={H}: precision {h / max(n, 1):.0%} ({h / C:.2f} hits / cycle)" for (B, H), (h, n) in sorted(res.items())))


if __name__ == "__main__":
    main()
