"""Prefetch guesses that would actually read the SSD: experts not in the cache, ranked by probability.

usage: miss_eval.py DATADIR P1.bin P2.bin [--slots 4929]   (CPU; collect_moe.py output, pred_train.py --save)
Each prompt starts with an empty LRU cache of SLOTS experts that takes every routed expert (prefetches
are not simulated). At each verify forward, layer L guesses layer t = L + a (a = 1, 2): every position's
probability p_j(e) = 6 * softmax(z_j)(e) (capped at 1), z = alpha * (stale score + bias) + U V x/rms(x)
("learned") or with U = 0 ("stale"); the forward's p(e) = 1 - prod_j (1 - p_j(e)). Only uncached
experts count. For thresholds T: reads = uncached experts with p >= T, useful = those routed at t,
coverage = useful / uncached experts routed at t. Per verify forward and layer, averaged.
"""
import argparse
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from moe_data import DIM, E, L, gates, load

THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)


def read_pred(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"STBP"
    ver, layers, ahead, rank, dim, experts = np.frombuffer(raw[4:28], dtype=np.int32)
    at, out = 28, {}
    for t in range(ahead, layers):
        a = np.frombuffer(raw[at:at + 8], dtype=np.float32)
        at += 8
        V = torch.from_numpy(np.frombuffer(raw[at:at + rank * dim * 4], dtype=np.float32).reshape(rank, dim).copy())
        at += rank * dim * 4
        U = torch.from_numpy(np.frombuffer(raw[at:at + experts * rank * 4], dtype=np.float32).reshape(experts, rank).copy())
        at += experts * rank * 4
        out[t] = (float(a[0]), V, U)
    return int(ahead), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("p1")
    ap.add_argument("p2")
    ap.add_argument("--slots", type=int, default=4929)
    a = ap.parse_args()
    data, g = load(a.data), gates()
    preds = dict(read_pred(p) for p in (a.p1, a.p2))
    acc = {(ah, kind): np.zeros((len(THRESHOLDS), 3)) for ah in (1, 2) for kind in ("stale", "learned")}
    routed_cold = {1: 0, 2: 0}
    for p in data:
        cache = OrderedDict()
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        for fi, fwd in enumerate(p["fwd"]):
            for il in range(L):
                if fi >= npre:
                    x = fwd[il][1].float()
                    xs = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
                    for ah in (1, 2):
                        t = il + ah
                        if t >= L:
                            continue
                        routed = set(fwd[t][0].flatten().tolist())
                        cold_routed = {e for e in routed if (t, e) not in cache}
                        routed_cold[ah] += len(cold_routed)
                        alpha, V, U = preds[ah][t]
                        base = torch.sqrt(F.softplus(x @ g[t][0].T)) + g[t][1]
                        for kind in ("stale", "learned"):
                            z = alpha * base + (((xs @ V.T) @ U.T) if kind == "learned" else 0)
                            pj = (6 * torch.softmax(z, 1)).clamp(max=1)
                            pe = 1 - torch.prod(1 - pj, 0)
                            for i, T in enumerate(THRESHOLDS):
                                guess = {e for e in (pe >= T).nonzero().flatten().tolist() if (t, e) not in cache}
                                acc[(ah, kind)][i] += (len(guess), len(guess & cold_routed), 0)
                for e in fwd[il][0].flatten().tolist():  # this layer's routed experts enter the cache
                    k = (il, e)
                    if k in cache:
                        cache.move_to_end(k)
                    else:
                        if len(cache) >= a.slots:
                            cache.popitem(last=False)
                        cache[k] = None
    for (ah, kind), v in acc.items():
        cells = [f"T={T}: reads {r / max(routed_cold[ah], 1):.2f}x, precision {u / max(r, 1):.0%}, coverage {u / max(routed_cold[ah], 1):.0%}"
                 for T, (r, u, _) in zip(THRESHOLDS, v)]
        print(f"ahead {ah} {kind:8s} " + " | ".join(cells), flush=True)
    print(f"uncached routed experts: ahead 1 {routed_cold[1]}, ahead 2 {routed_cold[2]}")


if __name__ == "__main__":
    main()
