"""Guessing the next layer's experts of a verify forward from this layer's router input (offline).

usage: pred_eval.py DATADIR   (CPU; collect_moe.py output)
Stale-router scores s = sqrtsoftplus(W[L+1] x[L]) (+ bias for ranking, as the engine selects) per position;
the forward's guesses are ranked by: "interleave" (each position's rank 0, then rank 1, ...: the engine
today), "count" (positions whose top 8 hold it, then summed score), "sum" (summed biased score). For
budgets B, precision = routed among the first B / B and coverage = routed among them / experts routed by
the forward at L+1. Verify forwards only (after the prefill chunks).
"""
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

from moe_data import L, gates, load

BUDGETS = (6, 8, 12, 16, 24)


def rank(s, how):
    """s: [n, E] biased scores of the forward's positions -> expert ids, best guess first."""
    n, E = s.shape
    if how == "interleave":
        top = s.topk(8, dim=1).indices
        seen, out = set(), []
        for r in list(range(8)) + [None]:
            if r is None:
                rest = s.max(0).values.argsort(descending=True).tolist()
                out += [e for e in rest if e not in seen]
                break
            for j in range(n):
                e = int(top[j, r])
                if e not in seen:
                    seen.add(e), out.append(e)
        return out
    if how == "count":
        cnt = torch.zeros(E).index_add_(0, s.topk(8, dim=1).indices.flatten(), torch.ones(n * 8))
        key = cnt * 1e4 + s.sum(0)
        return key.argsort(descending=True).tolist()
    return s.sum(0).argsort(descending=True).tolist()


def main():
    data = load(sys.argv[1])
    g = gates()
    hit = defaultdict(lambda: torch.zeros(len(BUDGETS)))
    tot_routed, n_fwd = 0, 0
    for p in data:
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        for fwd in p["fwd"][npre:]:
            n_fwd += 1
            for il in range(L - 1):
                _, x = fwd[il]
                routes, _ = fwd[il + 1]
                w, b = g[il + 1]
                s = torch.sqrt(F.softplus(x.float() @ w.T)) + b
                routed = set(routes.flatten().tolist())
                tot_routed += len(routed)
                for how in ("interleave", "count", "sum"):
                    order = rank(s, how)
                    for i, B in enumerate(BUDGETS):
                        hit[how][i] += len(routed & set(order[:B]))
    print(f"{len(data)} prompts, {n_fwd} verify forwards, {tot_routed / max(n_fwd * (L - 1), 1):.1f} experts routed per layer")
    for how, h in hit.items():
        cells = []
        for i, B in enumerate(BUDGETS):
            cells.append(f"B={B}: precision {h[i] / (B * n_fwd * (L - 1)):.0%} coverage {h[i] / tot_routed:.0%}")
        print(f"{how:10s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
