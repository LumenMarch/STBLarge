"""Draft-window reads: are the next pass's uncached experts the last token's near misses?

usage: near_eval.py DATADIR [--slots 4929]   (CPU; collect_moe.py output)
The draft head runs between two verify forwards, about 21 ms with the SSD idle (about 14 experts at 12.3
GB/s). Candidates for verify forward f+1, per layer L: the experts that layer L's own router ranked just
below the six it picked for the last accepted position of forward f ("near": ranks 7, 8, ...; scores from
x[L] of that position, sqrt-softplus + bias as routing ranks them), against "stale": the stale-router
guesses of layer L from x[L-1] of that position. Targets: layer L's uncached experts routed by forward f+1
(LRU replayed per prompt, prefetches not simulated). For a per-pass budget of R reads spread over the
layers (the R best candidates by score over all layers, scores comparable as softmax probabilities):
precision / coverage, all layers and layers 0-9 (the ones a verify pass reaches before any in-pass
prefetch has had time to land).
"""
import argparse
from collections import OrderedDict

import torch
import torch.nn.functional as F

from moe_data import E, L, gates, load

BUDGETS = (8, 14, 28)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--slots", type=int, default=4929)
    a = ap.parse_args()
    g = gates()
    res = {k: {B: [0, 0, 0, 0] for B in BUDGETS} for k in ("near", "stale")}  # hits, hits in 0-9, reads, (unused)
    want_all, want_early = 0, 0
    for p in load(a.data):
        cache = OrderedDict()
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        passes = p["meta"]["passes"]
        prev = None  # (forward, last accepted position) of the previous verify forward
        for fi, fwd in enumerate(p["fwd"]):
            if fi >= npre and prev is not None:
                pf, j = prev
                cands = {"near": [], "stale": []}
                for il in range(L):
                    x = pf[il][1][j].float()
                    s = torch.sqrt(F.softplus(x @ g[il][0].T)) + g[il][1]
                    pn = torch.softmax(s * 4, 0)
                    pn[pf[il][0][j]] = 0  # its own six: cached already
                    for e in pn.topk(8).indices.tolist():
                        cands["near"].append((pn[e].item(), il, e))
                    if il > 0:
                        x1 = pf[il - 1][1][j].float()
                        s1 = torch.sqrt(F.softplus(x1 @ g[il][0].T)) + g[il][1]
                        ps = torch.softmax(s1 * 4, 0)
                        for e in ps.topk(14).indices.tolist():
                            cands["stale"].append((ps[e].item(), il, e))
                want = set()
                for il in range(L):
                    for e in set(fwd[il][0].flatten().tolist()):
                        if (il, e) not in cache:
                            want.add((il, e))
                want_all += len(want)
                want_early += sum(1 for il, _ in want if il < 10)
                for k, cs in cands.items():
                    cs = sorted((c for c in cs if (c[1], c[2]) not in cache), reverse=True)
                    for B in BUDGETS:
                        pick = {(il, e) for _, il, e in cs[:B]}
                        hit = pick & want
                        r = res[k][B]
                        r[0] += len(hit)
                        r[1] += sum(1 for il, _ in hit if il < 10)
                        r[2] += len(pick)
            for il in range(L):
                for e in fwd[il][0].flatten().tolist():
                    key = (il, e)
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        if len(cache) >= a.slots:
                            cache.popitem(last=False)
                        cache[key] = None
            if fi >= npre:
                prev = (fwd, passes[fi - npre][2])
            elif fi == npre - 1:
                prev = (fwd, fwd[0][0].shape[0] - 1)
    print(f"uncached routed per verify forward: all layers {want_all}, layers 0-9 {want_early}")
    for k, rb in res.items():
        cells = [f"R={B}: precision {r[0] / max(r[2], 1):.0%}, coverage {r[0] / max(want_all, 1):.1%} "
                 f"(layers 0-9 {r[1] / max(want_early, 1):.1%})" for B, r in rb.items()]
        print(f"{k:6s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
