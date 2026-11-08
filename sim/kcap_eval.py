"""Stale-router prefetch reads and hits per verify forward for top-k per position and entry caps (STBL_SPEC_LOG files)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_eval import E, prompt_len, records
def eset(s, cold, k, cap1, capn):
    n = s.shape[0]
    tops = [list(np.argsort(-s[j], kind="stable")[:k]) for j in range(n)]
    out = []
    for r in range(k):
        for j in range(n):
            if tops[j][r] not in out: out.append(tops[j][r])
    out = out[:cap1 if n == 1 else capn]
    return [e for e in out if cold[e]]
for path in sys.argv[1:]:
    P = prompt_len(path)
    cfg = [(8, 8, 12), (6, 6, 12), (5, 5, 12), (4, 4, 12), (8, 8, 8), (5, 5, 8)]
    acc = {c: [0, 0] for c in cfg}; fw = set(); want = 0
    for r in records(path):
        if r["pos"] < P or r["t"] == 0: continue
        fw.add(r["pos"]); cold = r["cold"]
        routed = set(int(e) for e in r["routes"].ravel())
        want += sum(1 for e in routed if cold[e])
        for c in cfg:
            g = eset(r["stale"], cold, *c)
            acc[c][0] += len(g); acc[c][1] += sum(e in routed for e in g)
    F = len(fw)
    print(os.path.basename(path), f"uncached routed {want / F:.1f}/fwd; " + "; ".join(f"top{c[0]} cap{c[1]}/{c[2]}: reads {a[0] / F:.1f} hits {a[1] / F:.1f} ({a[1] / max(a[0],1):.0%})" for c, a in acc.items()))
