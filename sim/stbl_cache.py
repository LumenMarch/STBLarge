"""Expert cache policies replayed on engine routes (STBL_DUMP_ROUTES of a run.py --spec run).

usage: stbl_cache.py RUN.pt ROUTES.i32 [--slots 4929 ...]   (CPU only, no model)
The forwards are rebuilt from RUN.pt: prefill chunks of 8 over prompt_ids, then one forward of n_d + 1
positions per spec pass ("passes"). Each (forward, layer) needs the union of its positions' experts
resident at once. Misses are counted for the generation forwards only and split into compulsory (first
use in the run) and the rest; policies: LRU, LFU with decay (+1 per use, x0.9 every 256 forwards,
ties by recency), Belady (evict the expert used again furthest in the future).
"""
import argparse
import heapq
from collections import OrderedDict

import numpy as np
import torch

L, K = 40, 6


def forwards(run):
    n = len(run["prompt_ids"])
    sizes = [min(8, n - p) for p in range(0, n, 8)]
    return sizes, [nd + 1 for _, nd, _ in run["passes"]]


def accesses(run, routes):
    pre, gen = forwards(run)
    r = np.fromfile(routes, dtype=np.int32)
    assert r.size == (sum(pre) + sum(gen)) * L * K, (r.size, sum(pre) + sum(gen))
    seq, at = [], 0
    for i, n in enumerate(pre + gen):
        for il in range(L):
            ids = r[at:at + n * K]
            at += n * K
            seq.append((i >= len(pre), sorted({il << 16 | int(e) for e in ids})))
    return seq


def simulate(seq, slots, policy):
    nxt = [None] * len(seq)  # Belady: for each access, the next time each of its keys is used
    if policy == "belady":
        last = {}
        for t in range(len(seq) - 1, -1, -1):
            nxt[t] = {k: last.get(k, 1 << 60) for k in seq[t][1]}
            for k in seq[t][1]:
                last[k] = t
    res, seen = OrderedDict(), set()
    score, heap = {}, []
    miss = comp = 0
    for t, (gen, keys) in enumerate(seq):
        if policy == "lfu" and t % (256 * L) == 0 and t:
            for k in score:
                score[k] *= 0.9
        need = [k for k in keys if k not in res]
        if gen:
            miss += len(need)
            comp += sum(k not in seen for k in need)
        seen.update(keys)
        for k in keys:
            if k in res:
                res.move_to_end(k)
        cur = set(keys)
        for k in need:
            if len(res) >= slots:
                if policy == "lru":
                    v = next(x for x in res if x not in cur)
                elif policy == "lfu":
                    v = min((x for x in res if x not in cur), key=lambda x: score[x])
                else:
                    while True:
                        d, v = heapq.heappop(heap)
                        if v in res and v not in cur and -d == res[v]:
                            break
                del res[v]
            res[k] = None
        for k in keys:
            if policy == "lfu":
                score[k] = score.get(k, 0) + 1
            if policy == "belady":
                res[k] = nxt[t][k]
                heapq.heappush(heap, (-nxt[t][k], k))
    return miss, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("routes")
    ap.add_argument("--slots", type=int, nargs="+", default=[4929])
    ap.add_argument("--policies", nargs="+", default=["lru", "lfu", "belady"])
    a = ap.parse_args()
    run = torch.load(a.run)
    seq = accesses(run, a.routes)
    toks = max(len(run["ids"]) - 1, 1)
    for s in a.slots:
        for p in a.policies:
            miss, comp = simulate(seq, s, p)
            print(f"slots {s} {p}: {miss / toks:.1f} misses/token ({comp / toks:.1f} compulsory)", flush=True)


if __name__ == "__main__":
    main()
