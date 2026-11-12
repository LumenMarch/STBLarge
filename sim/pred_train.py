"""Learned next-layer expert predictor vs the stale router (train on one collect_moe.py set, test on another).

usage: pred_train.py TRAIN_DIR TEST_DIR [--ahead 1] [--rank 64] [--epochs 30] [--loss ce|bce] [--lr 3e-4]
(GPU, alone on the machine)
For layer L+a (a = --ahead), from layer L of the same forward: base = sqrtsoftplus(W[L+a] x[L]) + b[L+a]
(the stale-router score the engine ranks by). Models, each per target layer, trained with BCE on the
positions' routed experts (bce: per expert; ce: softmax over the 384 against the routed set, 1/6 each);
every 10th training prompt is held out, and each model keeps the epoch with the best held-out top-6 recall
(stopping after 3 epochs without gain); the low-rank path sees x scaled to unit RMS:
  stale     base alone
  lowrank   alpha * base + beta + U V x[L]             (V: dim -> rank, U: rank -> 384, U starts at 0)
  prev      alpha * base + beta + P prev               (prev: multi-hot of the last committed position's
                                                        experts at L+a, from the previous forward)
  both      lowrank + prev
--save FILE trains only stale and lowrank and writes the lowrank models for the engine (STBL_PREDICTOR):
int32 'STBP', version 1, layers, ahead, rank, dim, experts; then per target layer ahead..layers-1: float32
alpha, beta, V [rank][dim], U [experts][rank].
Reported on the test verify forwards: per-position recall of the 6 routed in the top 6 / top 8, and the
forward's union ranked like the engine (each position's rank 0, then rank 1, ...) at budgets 8 / 12 / 16:
precision and coverage.
"""
import argparse
import copy
import sys

import numpy as np
import torch
import torch.nn.functional as F

from moe_data import DIM, E, L, gates, load

dev = "cuda"


def samples(data, ahead):
    """Per target layer t: x [N, dim] (layer t - ahead), prev [N, E], y [N, E], fwd id [N] (verify forwards)."""
    out = {t: {"x": [], "prev": [], "y": [], "f": []} for t in range(ahead, L)}
    fid = 0
    for p in data:
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        passes = p["meta"]["passes"]
        for i, fwd in enumerate(p["fwd"][npre:]):
            if i >= len(passes):
                break
            prev_fwd = p["fwd"][npre + i - 1]
            last = passes[i - 1][2] if i > 0 else prev_fwd[0][0].shape[0] - 1  # last committed position
            for t in range(ahead, L):
                x = fwd[t - ahead][1]
                n = x.shape[0]
                y = torch.zeros(n, E)
                y.scatter_(1, fwd[t][0], 1.0)
                pv = torch.zeros(E)
                pv[prev_fwd[t][0][last]] = 1.0
                d = out[t]
                d["x"].append(x), d["y"].append(y), d["prev"].append(pv.expand(n, E)), d["f"].append(torch.full((n,), fid))
            fid += 1
    return {t: {k: torch.cat(v) for k, v in d.items()} for t, d in out.items()}


class Pred(torch.nn.Module):
    def __init__(self, w, b, rank, use_low, use_prev):
        super().__init__()
        self.w, self.b = w, b
        self.alpha, self.beta = torch.nn.Parameter(torch.tensor(4.0)), torch.nn.Parameter(torch.tensor(-8.0))
        self.use_low, self.use_prev = use_low, use_prev
        self.V = torch.nn.Linear(DIM, rank, bias=False)
        self.U = torch.nn.Linear(rank, E, bias=False)
        torch.nn.init.zeros_(self.U.weight)
        self.P = torch.nn.Linear(E, E, bias=False)
        torch.nn.init.zeros_(self.P.weight)

    def base(self, x):
        return torch.sqrt(F.softplus(x @ self.w.T)) + self.b

    def forward(self, x, prev):
        z = self.alpha * self.base(x) + self.beta
        if self.use_low:
            z = z + self.U(self.V(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)))
        if self.use_prev:
            z = z + self.P(prev)
        return z


def union_rank(s, budget):
    n = s.shape[0]
    top = s.topk(8, dim=1).indices.tolist()
    seen, out = set(), []
    for r in range(8):
        for j in range(n):
            if top[j][r] not in seen:
                seen.add(top[j][r]), out.append(top[j][r])
    return out[:budget]


def recall6(model, d):
    with torch.no_grad():
        s = model(d["x"], d["prev"])
    return d["y"].gather(1, s.topk(6, dim=1).indices).sum().item() / d["y"].sum().item()


def evaluate(model, d):
    with torch.no_grad():
        s = model(d["x"], d["prev"]) if model is not None else None
    res = torch.zeros(2 + 3 * 2)
    y = d["y"]
    r8 = s.topk(8, dim=1).indices
    res[0] += y.gather(1, r8[:, :6]).sum().item()
    res[1] += y.gather(1, r8).sum().item()
    for f in d["f"].unique().tolist():
        idx = (d["f"] == f).nonzero().flatten()
        routed = set(y[idx].nonzero()[:, 1].tolist())
        for i, B in enumerate((8, 12, 16)):
            g = union_rank(s[idx], B)
            h = len(routed & set(g))
            res[2 + 2 * i] += h / B
            res[3 + 2 * i] += h / len(routed)
    nf = len(d["f"].unique())
    return res[0] / y.sum().item(), res[1] / y.sum().item(), [(res[2 + 2 * i] / nf, res[3 + 2 * i] / nf) for i in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("test")
    ap.add_argument("--ahead", type=int, default=1)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--loss", choices=("ce", "bce"), default="ce")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save")
    a = ap.parse_args()
    g = gates()
    full = load(a.train)
    tr = samples([p for i, p in enumerate(full) if i % 10], a.ahead)
    va = samples([p for i, p in enumerate(full) if i % 10 == 0], a.ahead)
    te = samples(load(a.test), a.ahead)
    print(f"ahead {a.ahead}: {tr[a.ahead]['x'].shape[0]} train / {va[a.ahead]['x'].shape[0]} held out / "
          f"{te[a.ahead]['x'].shape[0]} test positions per layer; loss {a.loss}, lr {a.lr}, rank {a.rank}", flush=True)
    variants = {"stale": (False, False), "lowrank": (True, False), "prev": (False, True), "both": (True, True)}
    if a.save:
        variants = {k: variants[k] for k in ("stale", "lowrank")}
        out = open(a.save, "wb")
        out.write(b"STBP" + np.array([1, L, a.ahead, a.rank, DIM, E], dtype=np.int32).tobytes())
    tot = {k: torch.zeros(8) for k in variants}
    for t in range(a.ahead, L):
        dtr = {k: v.to(dev).float() if k != "f" else v.to(dev) for k, v in tr[t].items()}
        dte = {k: v.to(dev).float() if k != "f" else v.to(dev) for k, v in te[t].items()}
        dva = {k: v.to(dev).float() if k != "f" else v.to(dev) for k, v in va[t].items()}
        w, b = g[t][0].to(dev), g[t][1].to(dev)
        for name, (lo, pr) in variants.items():
            m = Pred(w, b, a.rank, lo, pr).to(dev)
            if name != "stale":
                decay = [m.U.weight, m.V.weight, m.P.weight]
                opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-2},
                                         {"params": [m.alpha, m.beta], "weight_decay": 0.0}], lr=a.lr)
                N = dtr["x"].shape[0]
                best, best_state, stale_epochs = recall6(m, dva), copy.deepcopy(m.state_dict()), 0
                for _ in range(a.epochs):
                    perm = torch.randperm(N, device=dev)
                    for s0 in range(0, N, 512):
                        idx = perm[s0:s0 + 512]
                        z, y = m(dtr["x"][idx], dtr["prev"][idx]), dtr["y"][idx]
                        if a.loss == "bce":
                            loss = F.binary_cross_entropy_with_logits(z, y)
                        else:
                            loss = -(y / y.sum(1, keepdim=True) * F.log_softmax(z, 1)).sum(1).mean()
                        opt.zero_grad(), loss.backward(), opt.step()
                    r = recall6(m, dva)
                    if r > best:
                        best, best_state, stale_epochs = r, copy.deepcopy(m.state_dict()), 0
                    else:
                        stale_epochs += 1
                        if stale_epochs >= 3:
                            break
                m.load_state_dict(best_state)
            if a.save and name == "lowrank":
                with torch.no_grad():
                    out.write(np.array([m.alpha.item(), m.beta.item()], dtype=np.float32).tobytes())
                    out.write(m.V.weight.float().cpu().numpy().astype(np.float32).tobytes())
                    out.write(m.U.weight.float().cpu().numpy().astype(np.float32).tobytes())
            r6, r8, un = evaluate(m, dte)
            tot[name] += torch.tensor([r6, r8] + [v for pc in un for v in pc])
        line = "  ".join(f"{k} r6 {v[0] / (t - a.ahead + 1):.0%}" for k, v in tot.items())
        print(f"layer {t}: {line}", flush=True)
    if a.save:
        out.close()
    nl = L - a.ahead
    for k, v in tot.items():
        v = v / nl
        print(f"{k:8s} per position: top6 {v[0]:.1%} top8 {v[1]:.1%}; union B=8 {v[2]:.0%}/{v[3]:.0%}, "
              f"B=12 {v[4]:.0%}/{v[5]:.0%}, B=16 {v[6]:.0%}/{v[7]:.0%} (precision/coverage)", flush=True)


if __name__ == "__main__":
    main()
