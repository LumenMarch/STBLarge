"""Stale-router guesses with the target layer's FFN norm (Speculating Experts, arXiv 2603.19289) vs this layer's.

usage: renorm_eval.py DATADIR   (CPU; collect_moe.py output)
The router input x[L] = rmsnorm(u) * w[L] (w: layer L's ffn_norm); "renorm" ranks layer t = L + a by the
stale router on x[L] / w[L] * w[t], i.e. the same normalized stream under the target layer's norm. Per
position top-6 recall of the routed six, verify forwards only, for a = 1, 2, 3.
"""
import json
import os
import sys

import torch
import torch.nn.functional as F
from safetensors import safe_open

from moe_data import CKPT, L, gates, load


def norms():
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    out = {}
    for il in range(L):
        k = f"layers.{il}.ffn_norm.weight"
        with safe_open(os.path.join(CKPT, wm[k]), "pt") as f:
            out[il] = f.get_tensor(k).float()
    return out


def main():
    data, g, w = load(sys.argv[1]), gates(), norms()
    for a in (1, 2, 3):
        hit = {"stale": 0, "renorm": 0}
        tot = 0
        for p in data:
            npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
            for fwd in p["fwd"][npre:]:
                for il in range(L - a):
                    t = il + a
                    x = fwd[il][1].float()
                    y = fwd[t][0]
                    tot += y.numel()
                    for name, xin in (("stale", x), ("renorm", x / w[il] * w[t])):
                        s = torch.sqrt(F.softplus(xin @ g[t][0].T)) + g[t][1]
                        top = s.topk(6, dim=1).indices
                        hit[name] += sum(len(set(top[j].tolist()) & set(y[j].tolist())) for j in range(y.shape[0]))
        print(f"ahead {a}: " + "  ".join(f"{k} top6 {v / tot:.1%}" for k, v in hit.items()), flush=True)


if __name__ == "__main__":
    main()
