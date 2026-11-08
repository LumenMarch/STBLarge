"""Hit rate of an uncached stale-router guess by its best full router rank over the positions (STBL_SPEC_LOG files)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_eval import E, prompt_len, records
from collections import defaultdict
for path in sys.argv[1:]:
    P = prompt_len(path)
    st = defaultdict(lambda: [0, 0]); fw = set()
    for r in records(path):
        if r["pos"] < P or r["t"] == 0: continue
        fw.add(r["pos"])
        s, cold = r["stale"], r["cold"]; n = s.shape[0]
        routed = set(int(e) for e in r["routes"].ravel())
        best = {}
        for j in range(n):
            for rk, e in enumerate(np.argsort(-s[j], kind="stable")[:12]):
                e = int(e)
                if cold[e]: best[e] = min(best.get(e, 99), rk)
        for e, rk in best.items():
            key = (min(n, 3), rk)
            st[key][0] += 1; st[key][1] += e in routed
    F = len(fw)
    print(os.path.basename(path))
    for n in (1, 2, 3):
        print(f"  n={n}{'+' if n == 3 else ''}: " + " ".join(f"r{rk}:{st[(n, rk)][1] / max(st[(n, rk)][0], 1):.0%}/{st[(n, rk)][0] / F:.1f}" for rk in range(12) if st[(n, rk)][0]))
