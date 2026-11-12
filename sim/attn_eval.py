"""A second, later estimate of layer t's experts: layer t's own router on its attention input (before the
attention, i.e. as soon as layer t - 1 is done), against the stale router (layer t's router on layer t - 1's
FFN input, known one sublayer earlier). For the uncached experts that the reads are about.

usage: attn_eval.py DATADIR [--slots 4929]   (GPU, alone on the machine; collect_moe.py output with attn-<k>.bin)
The attention input a_t (hc_pre before attn_norm) goes through layer t's ffn_norm (rms * weight) in place of
the FFN input it misses (the attention's own output). Every prompt replays an LRU cache from empty (as
pred_cold.py); per verify forward and target layer, the uncached experts are ranked by the probability that
some position routes them (pred_cold.py), and B uncached reads per layer give precision and coverage of the
uncached routed experts. "both" reads the stale estimate's top B/2 first and fills the rest from the fresh one.
"""
import argparse
import json
import os
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from moe_data import CKPT, DIM, E, L, gates, load

dev = "cuda"
BUDGETS = (2, 4, 8)


def read_attn(path):
    """Segments of an attn-<k>.bin: per prompt, per forward, per layer the [n, dim] attention input."""
    raw = np.fromfile(path, dtype=np.uint8)
    segs, at = [], 0
    while at + 12 <= raw.size:
        il, n, pos0 = (int(v) for v in np.frombuffer(raw[at:at + 12], dtype=np.int32))
        if at + 12 + n * DIM * 2 > raw.size:
            break
        at += 12
        a = torch.from_numpy(np.frombuffer(raw[at:at + n * DIM * 2], dtype=np.int16).reshape(n, DIM).copy()).view(torch.bfloat16)
        at += n * DIM * 2
        if il == 0:
            if pos0 == 0:
                segs.append([])
            segs[-1].append([])
        segs[-1][-1].append(a)
    return segs


def ffn_norms():
    from safetensors import safe_open
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for il in range(L):
        k = f"layers.{il}.ffn_norm.weight"
        with safe_open(os.path.join(CKPT, wm[k]), "pt") as f:
            out[il] = f.get_tensor(k).float()
    return out


def prob(s, b, cold):
    """P(some position routes e) over the uncached experts, from router scores s [n, E] (+ bias b)."""
    z = 4 * (s + b) - 8  # pred_cold.py's starting temperature
    pj = (6 * torch.softmax(z.masked_fill(cold == 0, float("-inf")), 1)).clamp(max=1)
    return 1 - torch.prod(1 - pj, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--slots", type=int, default=4929)
    a = ap.parse_args()
    g = {t: (w.to(dev), b.to(dev)) for t, (w, b) in gates().items()}
    nw = {t: w.to(dev) for t, w in ffn_norms().items()}
    data = load(a.data)
    attn = {}
    for p in data:
        part = p["meta"]["part"].replace("moe-", "attn-")
        if part not in attn:
            attn[part] = read_attn(os.path.join(a.data, part))
    kinds = ("stale", "fresh", "both")
    res = {k: [[0, 0] for _ in BUDGETS] for k in kinds}
    routed_tot = 0
    for p in data:
        aseg = attn[p["meta"]["part"].replace("moe-", "attn-")][p["meta"]["order"]]
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        cache = OrderedDict()
        for fi, fwd in enumerate(p["fwd"]):
            for t in range(L):
                if fi >= npre and t >= 1:
                    cold = torch.tensor([0.0 if (t, e) in cache else 1.0 for e in range(E)], device=dev)
                    routes = fwd[t][0]
                    want = {e for e in routes.flatten().tolist() if (t, e) not in cache}
                    if want:
                        w, b = g[t]
                        xs = fwd[t - 1][1].to(dev).float()
                        s_stale = torch.sqrt(F.softplus(xs @ w.T))
                        at = aseg[fi][t].to(dev).float()
                        xf = at * torch.rsqrt(at.pow(2).mean(-1, keepdim=True) + 1e-6) * nw[t]
                        s_fresh = torch.sqrt(F.softplus(xf @ w.T))
                        c = cold.expand(routes.shape[0], E)
                        p_stale, p_fresh = prob(s_stale, b, c), prob(s_fresh, b, c)
                        o_stale = p_stale.argsort(descending=True).tolist()
                        o_fresh = p_fresh.argsort(descending=True).tolist()
                        routed_tot += len(want)
                        for i, B in enumerate(BUDGETS):
                            both = o_stale[: B // 2]
                            both += [e for e in o_fresh if e not in both][: B - len(both)]
                            for k, sel in (("stale", o_stale[:B]), ("fresh", o_fresh[:B]), ("both", both)):
                                res[k][i][0] += len(want & set(sel))
                                res[k][i][1] += B
                for e in fwd[t][0].flatten().tolist():
                    key = (t, e)
                    if key in cache:
                        cache.move_to_end(key)
                    else:
                        if len(cache) >= a.slots:
                            cache.popitem(last=False)
                        cache[key] = None
        print(f"done {p['name']}", flush=True)
    for k in kinds:
        print(f"{k:6s} uncached reads per layer " + "  ".join(
            f"B={B}: precision {h / max(n, 1):.0%} coverage {h / max(routed_tot, 1):.0%}" for B, (h, n) in zip(BUDGETS, res[k])), flush=True)


if __name__ == "__main__":
    main()
