"""Guessing a verify forward's uncached experts from its tokens alone (known one pass early, at draft time).

usage: token_eval.py TRAIN_DIR TEST_DIR P1.bin [--slots 4929]   (CPU; collect_moe.py output; P1 for the
stale router's temperature)
Table: for every layer t and token id, how often each expert served that token (train set: prefill
positions and accepted verify positions, whose tokens are the sequence's). Test: an LRU cache of SLOTS
experts replayed per prompt from empty; for each verify forward and layer t, the candidates are t's uncached
experts and the targets the uncached ones routed by the forward's accepted positions (the rejected drafts'
tokens were not kept). Per position p_j(e): "token" = the table's frequency (cap 1; unseen token: the
layer's overall frequency), "stale" = min(1, 6 softmax(alpha (stale score + bias)))(e) from layer t-1's
router input, "both" = 1 - (1 - token)(1 - stale); the forward's p(e) = 1 - prod_j (1 - p_j(e)). Reported
for B uncached reads per layer (precision / coverage), all layers and by groups of 10 layers.
"""
import argparse
from collections import OrderedDict, defaultdict

import torch
import torch.nn.functional as F

from miss_eval import read_pred
from moe_data import E, L, gates, load

BUDGETS = (2, 4, 8)


def known(p):
    """Per forward: (first position, positions whose token is known); seq = prompt + generated tokens."""
    npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
    out = []
    for fi, fwd in enumerate(p["fwd"]):
        n = fwd[0][0].shape[0]
        k = n if fi < npre else p["meta"]["passes"][fi - npre][2] + 1
        out.append((p["pos"][fi], k))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("p1")
    ap.add_argument("--slots", type=int, default=4929)
    a = ap.parse_args()
    table = [defaultdict(lambda: torch.zeros(E)) for _ in range(L)]
    overall = torch.zeros(L, E)
    for p in load(a.train):
        seq = list(p["meta"]["prompt_ids"]) + list(p["meta"]["ids"])
        for (pos0, k), fwd in zip(known(p), p["fwd"]):
            for j in range(k):
                if pos0 + j >= len(seq):
                    continue
                tok = seq[pos0 + j]
                for t in range(L):
                    r = fwd[t][0][j]
                    table[t][tok][r] += 1
                    overall[t][r] += 1
    tables = [{tok: c / c.sum() * 6 for tok, c in tab.items()} for tab in table]
    overall = overall / overall.sum(1, keepdim=True) * 6
    g = gates()
    _, pr = read_pred(a.p1)
    res = {k: torch.zeros(L, len(BUDGETS), 2) for k in ("stale", "token", "both")}
    want_tot = torch.zeros(L)
    for p in load(a.test):
        seq = list(p["meta"]["prompt_ids"]) + list(p["meta"]["ids"])
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        cache = OrderedDict()
        for fi, ((pos0, k), fwd) in enumerate(zip(known(p), p["fwd"])):
            for il in range(L):
                t = il + 1
                if fi >= npre and t < L and all(pos0 + j < len(seq) for j in range(k)):
                    cold = torch.tensor([(t, e) not in cache for e in range(E)])
                    want = set(e for e in fwd[t][0][:k].flatten().tolist() if cold[e])
                    if want:
                        want_tot[t] += len(want)
                        x = fwd[il][1][:k].float()
                        z = pr[t][0] * (torch.sqrt(F.softplus(x @ g[t][0].T)) + g[t][1])
                        ps = (6 * torch.softmax(z.masked_fill(~cold, float("-inf")), 1)).clamp(max=1)
                        pt = torch.stack([tables[t].get(seq[pos0 + j], overall[t]) for j in range(k)]).clamp(max=1)
                        for name, pj in (("stale", ps), ("token", pt), ("both", 1 - (1 - ps) * (1 - pt))):
                            pe = (1 - torch.prod(1 - pj, 0)).masked_fill(~cold, -1)
                            order = pe.argsort(descending=True).tolist()
                            for i, B in enumerate(BUDGETS):
                                res[name][t, i] += torch.tensor([len(want & set(order[:B])), B])
                for e in fwd[il][0].flatten().tolist():
                    key = (il, e)
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        if len(cache) >= a.slots:
                            cache.popitem(last=False)
                        cache[key] = None
    groups = [("all", range(1, L))] + [(f"{g0}-{g0 + 9}", range(max(g0, 1), g0 + 10)) for g0 in range(0, L, 10)]
    for gname, ls in groups:
        ls = list(ls)
        for name, r in res.items():
            hb = r[ls].sum(0)
            w = want_tot[ls].sum()
            cells = "  ".join(f"B={B}: {hb[i][0] / max(hb[i][1], 1):.0%} / {hb[i][0] / max(w, 1):.0%}" for i, B in enumerate(BUDGETS))
            print(f"layers {gname:6s} {name:6s} precision / coverage  {cells}", flush=True)


if __name__ == "__main__":
    main()
