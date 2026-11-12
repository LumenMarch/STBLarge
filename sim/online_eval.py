"""Online (test-time) adaptation of the expert predictor: does learning from the routes the current
generation has just produced predict the uncached experts better than the stale router?

usage: online_eval.py TESTDIR [--ahead 1] [--rank 16] [--lr 1e-2] [--slots 4929]   (GPU, alone on the machine)
Per prompt (from an empty LRU cache, as pred_cold.py), per target layer t = L + ahead, the forwards are
taken in generation order: rank layer t's uncached experts from layer L's FFN input, score the ranking
(B uncached reads per layer: precision and coverage of the uncached routed experts), then take one
optimizer step on that forward's routes (--target cold: softmax cross-entropy over the uncached candidates, as
pred_cold.py "cold"; --target all: over all experts, the routing itself; the routed experts are cached by the
next forward, so learning them as cold targets teaches the model what is about to stop being cold). Models: "stale" (alpha * (sqrtsoftplus(W[t] x) + b) + beta, no learning), "bias" (+ a per-expert
offset learned online), "lowrank" (+ offset + U V x/rms(x)), each reset at every prompt; "lowrank-keep"
keeps learning across the prompts (a long-running server). Reported over all forwards and over the forwards
after the first 128 generated tokens.
"""
import argparse

import torch
import torch.nn.functional as F

from moe_data import DIM, E, L, gates, load
from pred_cold import BUDGETS, samples

dev = "cuda"


class Online(torch.nn.Module):
    def __init__(self, w, b, kind, rank):
        super().__init__()
        self.w, self.b, self.kind = w, b, kind
        self.alpha, self.beta = 4.0, -8.0
        self.off = torch.nn.Parameter(torch.zeros(E, device=dev))
        self.V = torch.nn.Parameter(torch.randn(rank, DIM, device=dev) / DIM ** 0.5)
        self.U = torch.nn.Parameter(torch.zeros(E, rank, device=dev))

    def forward(self, x):
        z = self.alpha * (torch.sqrt(F.softplus(x @ self.w.T)) + self.b) + self.beta
        if self.kind == "stale":
            return z
        z = z + self.off
        if self.kind.startswith("lowrank"):
            r = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            z = z + (r @ self.V.T) @ self.U.T
        return z


def score(z, y, cold, res):
    pj = (6 * torch.softmax(z.masked_fill(cold == 0, float("-inf")), 1)).clamp(max=1)
    pe = 1 - torch.prod(1 - pj, 0)
    want = set(((y * cold).sum(0) > 0).nonzero().flatten().tolist())
    order = pe.argsort(descending=True).tolist()
    res["routed"] += len(want)
    for i, B in enumerate(BUDGETS):
        res["hit"][i] += len(want & set(order[:B]))
        res["read"][i] += B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("--ahead", type=int, default=1)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--slots", type=int, default=4929)
    ap.add_argument("--target", default="cold", choices=("cold", "all"))
    a = ap.parse_args()
    g = {t: (w.to(dev), b.to(dev)) for t, (w, b) in gates().items()}
    data = load(a.test)
    kinds = ("stale", "bias", "lowrank", "lowrank-keep")
    new = lambda: {"hit": [0] * len(BUDGETS), "read": [0] * len(BUDGETS), "routed": 0}
    res = {k: {"all": new(), "late": new()} for k in kinds}
    keep = {}
    for p in data:
        d = samples([p], a.ahead, a.slots)
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        gen_at = {}  # forward index within the prompt -> generated tokens before it
        tok = 0
        for fi in range(npre, len(p["fwd"])):
            gen_at[fi] = tok
            tok += p["meta"]["passes"][fi - npre][2] + 1
        for t, dt in d.items():
            w, b = g[t]
            x, y, cold, f = dt["x"].to(dev).float(), dt["y"].to(dev), dt["cold"].to(dev), dt["f"]
            models = {k: Online(w, b, k, a.rank) for k in kinds[:3]}
            if t not in keep:
                keep[t] = Online(w, b, "lowrank-keep", a.rank)
            models["lowrank-keep"] = keep[t]
            opts = {k: torch.optim.Adam(m.parameters(), lr=a.lr) for k, m in models.items() if k != "stale"}
            for fid in f.unique(sorted=True).tolist():  # samples() numbers a prompt's forwards from 0
                idx = (f == fid).nonzero().flatten().to(dev)
                late = gen_at.get(fid, 0) >= 128
                for k, m in models.items():
                    with torch.no_grad():
                        z = m(x[idx])
                    score(z, y[idx], cold[idx], res[k]["all"])
                    if late:
                        score(z, y[idx], cold[idx], res[k]["late"])
                    if k in opts:
                        if a.target == "all":  # learn the routing itself; the ranking still looks at the uncached
                            loss = -(F.log_softmax(m(x[idx]), 1) * y[idx]).sum(1).div(6).mean()
                            opts[k].zero_grad(), loss.backward(), opts[k].step()
                            continue
                        zz = m(x[idx]).masked_fill(cold[idx] == 0, float("-inf"))
                        tgt = y[idx] * cold[idx]
                        rows = tgt.sum(1) > 0
                        if rows.any():
                            loss = -(F.log_softmax(zz[rows], 1).masked_fill(cold[idx][rows] == 0, 0) * tgt[rows]).sum(1).div(tgt[rows].sum(1)).mean()
                            opts[k].zero_grad(), loss.backward(), opts[k].step()
        print(f"done {p['name']}", flush=True)
    for k in kinds:
        for part in ("all", "late"):
            r = res[k][part]
            s = "  ".join(f"B={B}: precision {h / max(n, 1):.0%} coverage {h / max(r['routed'], 1):.0%}"
                          for B, h, n in zip(BUDGETS, r["hit"], r["read"]))
            print(f"{k:13s} {part:4s} uncached reads per layer {s}", flush=True)


if __name__ == "__main__":
    main()
