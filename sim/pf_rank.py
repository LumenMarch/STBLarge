"""Hit rate of the prefetches by their issue order within a layer, by the forward's position count (STBL_TRACE).
usage: pf_rank.py TRACE PROMPT_TOKENS"""
import sys
from collections import defaultdict
path, P = sys.argv[1], int(sys.argv[2])
ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(path)))
verify = False; cyc = 0
issued = defaultdict(list)  # layer -> [e in issue order] for current forward
routed = defaultdict(set)
hit = defaultdict(lambda: [0, 0]); n_forward_pos = defaultdict(int)
nlast = 1
def flush():
    for L, es in issued.items():
        for r, e in enumerate(es):
            key = (min(r, 5), nlast)
            hit[key][1] += 1; hit[key][0] += e in routed[L]
for t, k, a, b in ev:
    if k == "F":
        if verify: flush()
        verify = b >= P; cyc += verify; issued = defaultdict(list); routed = defaultdict(set); nlast = min(a, 4)
    elif k == "P" and verify: issued[a].append(b)
    elif k in "AITMH": routed[a].add(b)
if verify: flush()
for n in sorted({k[1] for k in hit}):
    print(f"positions {n}{'+' if n == 4 else ''}: " + "  ".join(f"rank {r}{'+' if r == 5 else ''}: {hit[(r, n)][0] / max(hit[(r, n)][1], 1):.0%} of {hit[(r, n)][1] / max(cyc,1):.1f}/cyc" for r in range(6) if hit[(r, n)][1]))
