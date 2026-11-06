"""History-aware guesses for uncached experts: stale router plus each expert's recency and use count.

usage: hist_eval.py TRAIN_DIR TEST_DIR P1.bin [--slots 4929]   (CPU; collect_moe.py output; P1 for the
stale router's temperature alpha)
Each prompt replays an LRU cache of SLOTS experts from empty while tracking, per (layer, expert), the
forward it was last routed in and how often. For each verify forward and target layer t (= router input
layer + 1), over t's uncached experts: stale(e) = max over positions of log softmax(alpha (stale score +
bias)), age(e) = forwards since its last use (never: infinite), count(e). Score = stale + w1 exp(-age / tau)
+ w2 log(1 + count); the top B are read. w1, w2, tau are grid-searched on TRAIN for B = 4 coverage, then
reported on TEST next to stale alone and history alone: precision / coverage of the uncached routed
experts, also split into first-use and evicted ones.
"""
import argparse
import itertools
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F

from miss_eval import read_pred
from moe_data import E, L, gates, load

BUDGETS = (2, 4, 8)


def groups(data, g, pr, slots):
    """Stacked per (verify forward, target layer): stale [G, E] (-inf where cached), age, count, want, evicted."""
    st, age, cnt, want, ev = [], [], [], [], []
    for p in data:
        cache, last, uses = OrderedDict(), torch.full((L, E), -1, dtype=torch.long), torch.zeros(L, E)
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        for fi, fwd in enumerate(p["fwd"]):
            for il in range(L):
                t = il + 1
                if fi >= npre and t < L:
                    cold = torch.tensor([(t, e) not in cache for e in range(E)])
                    w = torch.zeros(E, dtype=torch.bool)
                    w[fwd[t][0].flatten()] = True
                    w &= cold
                    if w.any():
                        x = fwd[il][1].float()
                        z = pr[t][0] * (torch.sqrt(F.softplus(x @ g[t][0].T)) + g[t][1])
                        z = z.masked_fill(~cold, float("-inf"))
                        st.append(torch.log_softmax(z, 1).max(0).values.half())
                        a = torch.where(last[t] >= 0, fi - last[t], torch.full((E,), 1 << 20))
                        age.append(a.int()), cnt.append(uses[t].half()), want.append(w), ev.append(w & (last[t] >= 0))
                r = fwd[il][0].flatten()
                for e in set(r.tolist()):
                    k = (il, e)
                    if k in cache:
                        cache.move_to_end(k)
                    else:
                        if len(cache) >= slots:
                            cache.popitem(last=False)
                        cache[k] = None
                last[il][r] = fi
                uses[il].index_add_(0, r, torch.ones(r.numel()))
    return torch.stack(st).float(), torch.stack(age).float(), torch.stack(cnt).float(), torch.stack(want), torch.stack(ev)


def score(d, w1, w2, tau):
    st, age, cnt = d[0], d[1], d[2]
    return st + w1 * torch.exp(-age / tau) + w2 * torch.log1p(cnt)


def cover(d, s, B):
    top = s.topk(B, dim=1).indices
    hit = d[3].gather(1, top)
    return hit.sum().item(), d[4].gather(1, top).sum().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("p1")
    ap.add_argument("--slots", type=int, default=4929)
    a = ap.parse_args()
    g = gates()
    _, pr = read_pred(a.p1)
    tr = groups(load(a.train), g, pr, a.slots)
    te = groups(load(a.test), g, pr, a.slots)
    print(f"groups: train {tr[0].shape[0]}, test {te[0].shape[0]}; uncached routed test {te[3].sum().item()} "
          f"(evicted {te[4].sum().item()})", flush=True)
    best = (0, 0, 0, 16)
    for w1, w2, tau in itertools.product((0, 0.5, 1, 2, 4, 8), (0, 0.25, 0.5, 1, 2), (8, 32, 128, 512)):
        c = cover(tr, score(tr, w1, w2, tau), 4)[0]
        if c > best[0]:
            best = (c, w1, w2, tau)
    _, w1, w2, tau = best
    print(f"best on train for B=4: w1 {w1}, w2 {w2}, tau {tau}", flush=True)
    W, EV = te[3].sum().item(), te[4].sum().item()
    hist = w1 * torch.exp(-te[1] / tau) + w2 * torch.log1p(te[2])
    rows = {"stale": te[0], "history": hist + 1e-3 * te[0].clamp(min=-1e3), "both": score(te, w1, w2, tau)}
    for name, s in rows.items():
        s = s.masked_fill(te[0] == float("-inf"), float("-inf"))
        cells = []
        for B in BUDGETS:
            h, hev = cover(te, s, B)
            cells.append(f"B={B}: {h / (B * te[0].shape[0]):.0%} / {h / W:.0%} (first {(h - hev) / max(W - EV, 1):.0%}, evicted {hev / max(EV, 1):.0%})")
        print(f"{name:8s} precision / coverage  " + "  ".join(cells), flush=True)


if __name__ == "__main__":
    main()
