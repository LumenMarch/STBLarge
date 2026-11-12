"""Miss-aware predictor: train and rank only over experts not in the cache (offline, GPU, alone on the machine).

usage: pred_cold.py TRAIN_DIR TEST_DIR [--ahead 1] [--rank 64] [--epochs 30] [--lr 3e-4] [--slots 4929] [--save FILE]
Each prompt replays an LRU cache of SLOTS experts from empty (every routed expert enters; prefetches are not
simulated). For target layer t = L + ahead of a verify forward, the candidates are layer t's uncached experts
and the targets the uncached ones it routes (forwards with none are skipped). Variants (sim/pred_train.py
Pred, lowrank path): "stale" (U = 0), "lowrank" (softmax CE over all 384 experts, as pred_train.py), "cold"
(softmax CE over the candidates only), "mlp" (cold loss, alpha * base + beta + W2 gelu(W1 x/rms(x)), hidden
--hidden), "two" (cold loss, low-rank paths on x[L] and on the previous layer's x[L-1]). Ranking: p(e) = 1 - prod_j (1 - min(1, k_j * softmax_j(e))) over the
candidates, k_j the position's uncached routed count estimate 6. Reported on the test verify forwards for
B uncached reads per layer: precision and coverage of the uncached routed experts. --save writes "cold"
in the STBP format (pred_train.py --save), for STBL_PREDICTOR.
"""
import argparse
import copy
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

from moe_data import DIM, E, L, gates, load
from pred_train import Pred

dev = "cuda"
BUDGETS = (2, 4, 8)


def samples(data, ahead, slots):
    """Per target layer t: x [N, dim], x1 (the layer before, or x again at layer 0), y [N, E] routed,
    cold [N, E] uncached at t, f [N] forward id."""
    out = {t: {"x": [], "x1": [], "y": [], "cold": [], "f": []} for t in range(ahead, L)}
    fid = 0
    for p in data:
        cache = OrderedDict()
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        for fi, fwd in enumerate(p["fwd"]):
            for il in range(L):
                t = il + ahead
                if fi >= npre and t < L:
                    cold = torch.ones(E)
                    for e in range(E):
                        if (t, e) in cache:
                            cold[e] = 0
                    y = torch.zeros(fwd[t][0].shape[0], E).scatter_(1, fwd[t][0], 1.0)
                    if (y * cold).sum() > 0:
                        d = out[t]
                        n = y.shape[0]
                        d["x"].append(fwd[il][1]), d["x1"].append(fwd[max(il - 1, 0)][1])
                        d["y"].append(y), d["cold"].append(cold.expand(n, E))
                        d["f"].append(torch.full((n,), fid))
                for e in fwd[il][0].flatten().tolist():
                    k = (il, e)
                    if k in cache:
                        cache.move_to_end(k)
                    else:
                        if len(cache) >= slots:
                            cache.popitem(last=False)
                        cache[k] = None
            fid += 1
    return {t: {k: torch.cat(v) for k, v in d.items()} for t, d in out.items() if d["x"]}


class Extra(torch.nn.Module):
    """alpha * base + beta + correction: "mlp" W2 gelu(W1 x/rms(x)), or "two" U1 V1 x + U2 V2 x1 (both /rms)."""

    def __init__(self, w, b, kind, rank, hidden):
        super().__init__()
        self.w, self.b, self.kind = w, b, kind
        self.alpha, self.beta = torch.nn.Parameter(torch.tensor(4.0)), torch.nn.Parameter(torch.tensor(-8.0))
        if kind == "mlp":
            self.A, self.B = torch.nn.Linear(DIM, hidden), torch.nn.Linear(hidden, E, bias=False)
            torch.nn.init.zeros_(self.B.weight)
        else:
            self.V1, self.U1 = torch.nn.Linear(DIM, rank, bias=False), torch.nn.Linear(rank, E, bias=False)
            self.V2, self.U2 = torch.nn.Linear(DIM, rank, bias=False), torch.nn.Linear(rank, E, bias=False)
            torch.nn.init.zeros_(self.U1.weight), torch.nn.init.zeros_(self.U2.weight)

    def decay(self):
        return [p for n, p in self.named_parameters() if n not in ("alpha", "beta")]

    def forward(self, x, x1):
        z = self.alpha * (torch.sqrt(F.softplus(x @ self.w.T)) + self.b) + self.beta
        r = lambda v: v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)
        if self.kind == "mlp":
            return z + self.B(F.gelu(self.A(r(x))))
        return z + self.U1(self.V1(r(x))) + self.U2(self.V2(r(x1)))


def masked(z, cold):
    return z.masked_fill(cold == 0, float("-inf"))


def scores(m, x, x1):
    return m(x, x1) if isinstance(m, Extra) else m(x, torch.zeros(x.shape[0], E, device=x.device))


def evaluate(m, d):
    with torch.no_grad():
        z = masked(scores(m, d["x"], d["x1"]), d["cold"])
        pj = (6 * torch.softmax(z, 1)).clamp(max=1)
    res = torch.zeros(len(BUDGETS), 2)
    routed_tot = 0
    for f in d["f"].unique().tolist():
        idx = (d["f"] == f).nonzero().flatten()
        pe = 1 - torch.prod(1 - pj[idx], 0)
        want = set(((d["y"][idx] * d["cold"][idx]).sum(0) > 0).nonzero().flatten().tolist())
        routed_tot += len(want)
        order = pe.argsort(descending=True).tolist()
        for i, B in enumerate(BUDGETS):
            h = len(want & set(order[:B]))
            res[i] += torch.tensor([h, B])
    return [(h / b, h / routed_tot) for h, b in res.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("--ahead", type=int, default=1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--slots", type=int, default=4929)
    ap.add_argument("--save")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--variants", default="stale,lowrank,cold,mlp,two")
    a = ap.parse_args()
    g = gates()
    full = load(a.train)
    tr = samples([p for i, p in enumerate(full) if i % 10], a.ahead, a.slots)
    va = samples([p for i, p in enumerate(full) if i % 10 == 0], a.ahead, a.slots)
    te = samples(load(a.test), a.ahead, a.slots)
    print(f"ahead {a.ahead}: {sum(v['x'].shape[0] for v in tr.values())} train positions over layers", flush=True)
    out = None
    if a.save:
        out = open(a.save, "wb")
        out.write(b"STBP" + np.array([1, L, a.ahead, a.rank, DIM, E], dtype=np.int32).tobytes())
    names = a.variants.split(",")
    tot = {k: torch.zeros(len(BUDGETS), 2) for k in names}
    nl = 0
    for t in range(a.ahead, L):
        gpu = lambda d: {k: (v.to(dev).float() if k != "f" else v.to(dev)) for k, v in d.items()}
        if t not in tr or t not in te:
            if out:  # no uncached targets: U = 0 keeps the stale ranking
                out.write(np.array([1.0, 0.0], dtype=np.float32).tobytes())
                out.write(np.zeros(a.rank * DIM + E * a.rank, dtype=np.float32).tobytes())
            continue
        dtr, dva, dte = gpu(tr[t]), gpu(va.get(t, tr[t])), gpu(te[t])
        w, b = g[t][0].to(dev), g[t][1].to(dev)
        for name in names:
            if name in ("mlp", "two"):
                m = Extra(w, b, name, a.rank, a.hidden).to(dev)
                decay = m.decay()
            else:
                m = Pred(w, b, a.rank, name != "stale", False).to(dev)
                decay = [m.U.weight, m.V.weight]
            if name != "stale":
                opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-2},
                                         {"params": [m.alpha, m.beta], "weight_decay": 0.0}], lr=a.lr)
                score = lambda: sum(c for _, c in evaluate(m, dva))
                best, best_state, bad = score(), copy.deepcopy(m.state_dict()), 0
                N = dtr["x"].shape[0]
                zero = torch.zeros(512, E, device=dev)
                for _ in range(a.epochs):
                    perm = torch.randperm(N, device=dev)
                    for s0 in range(0, N, 512):
                        idx = perm[s0:s0 + 512]
                        z = m(dtr["x"][idx], dtr["x1"][idx]) if isinstance(m, Extra) else m(dtr["x"][idx], zero[:len(idx)])
                        y = dtr["y"][idx]
                        if name != "lowrank":
                            z, y = masked(z, dtr["cold"][idx]), y * dtr["cold"][idx]
                            keep = y.sum(1) > 0
                            z, y = z[keep], y[keep]
                        loss = -(y / y.sum(1, keepdim=True) * F.log_softmax(z, 1).clamp(min=-1e4)).sum(1).mean()
                        opt.zero_grad(), loss.backward(), opt.step()
                    r = score()
                    if r > best:
                        best, best_state, bad = r, copy.deepcopy(m.state_dict()), 0
                    else:
                        bad += 1
                        if bad >= 3:
                            break
                m.load_state_dict(best_state)
            tot[name] += torch.tensor(evaluate(m, dte))
            if out and name == "cold":
                with torch.no_grad():
                    out.write(np.array([m.alpha.item(), m.beta.item()], dtype=np.float32).tobytes())
                    out.write(m.V.weight.float().cpu().numpy().astype(np.float32).tobytes())
                    out.write(m.U.weight.float().cpu().numpy().astype(np.float32).tobytes())
        nl += 1
        if t % 10 == 0:
            print(f"layer {t}: " + "  ".join(f"{k} B=4 cov {v[1][1] / nl:.0%}" for k, v in tot.items()), flush=True)
    if out:
        out.close()
    for k, v in tot.items():
        v = v / nl
        print(f"{k:8s} uncached reads per layer " + "  ".join(f"B={B}: precision {v[i][0]:.0%} coverage {v[i][1]:.0%}"
                                                          for i, B in enumerate(BUDGETS)), flush=True)


if __name__ == "__main__":
    main()
