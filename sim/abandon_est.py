"""Unrouted prefetches still being read when their layer routes (old STBL_TRACE without piece events): what STBL_PF_ABANDON stops.
usage: abandon_est.py TRACE PROMPT_TOKENS"""
import sys
from collections import defaultdict
path, P = sys.argv[1], int(sys.argv[2])
ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(path)))
verify = False; cyc = 0
issued = {}; R = {}; routed = defaultdict(set)
landed_after = 0; landed_before = 0; tail_ms = []; never = 0
pend = {}
for t, k, a, b in ev:
    if k == "F":
        verify = b >= P; cyc += verify; R = {}; routed = defaultdict(set)
    elif k == "P" and verify: pend[(a, b)] = [t, None]
    elif k == "R": R.setdefault(a, t)
    elif k in "AITMH": routed[a].add(b)
    elif k == "L" and (a, b) in pend:
        ti, _ = pend.pop((a, b))
        if a in R and b not in routed[a]:
            if t > R[a]: landed_after += 1; tail_ms.append(t - R[a])
            else: landed_before += 1
C = max(cyc, 1)
tail_ms.sort()
print(f"unrouted prefetches per cycle: landed before routing {landed_before / C:.1f}, still reading at routing {landed_after / C:.1f} "
      f"(landed p50 {tail_ms[len(tail_ms)//2]:.2f} ms after routing, p90 {tail_ms[int(.9*len(tail_ms))]:.2f})")
