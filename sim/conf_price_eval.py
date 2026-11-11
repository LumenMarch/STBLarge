"""--conf auto pricing offline (CPU, reads rerank1's STBL_DRAFT_TOPK runs): per-n draft pricing, the rate objective and
the draft margin (top 1 - top 2 of logits + markov bias) under the lazy draft's order (draft k's margin exists only
after its argmax, which needs the output head for k = 0). Seconds per token over each run's passes; all five drafts
are judged against the run's own greedy output, so a different draft count is exact.

usage: conf_price_eval.py DIR [B H M a s]  (ms; defaults 6.5 2.9 0.3 and the verify fits below)"""
import math
import sys

import torch

import rerank_eval as R

PROSE = ["en-story", "zh-essay", "chat", "en-essay", "zh-story", "en-chat"]
CODE = ["c-hashtable", "py-lru"]


def sig(x):
    return 1 / (1 + math.exp(-x))


def fit(runs):
    """Logistic p(draft right | drafts before right) over [conf, 1, margin]."""
    X, Y = [], []
    for run in runs:
        for P in run["passes"]:
            for q in range(min(R.NP, len(P["truth"]))):
                v = P["pos"][q][1]
                X.append([P["conf"][q], 1.0, v[0] - v[1]])
                Y.append(float(P["dr"][q] == P["truth"][q]))
                if not Y[-1]:
                    break
    X, Y = torch.tensor(X), torch.tensor(Y)
    w = torch.zeros(3, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, Y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().tolist()


class Table:
    """Online calibration: conf bucket x margin bucket, Beta prior at the base curve's p (strength k0), updated by the
    verified drafts' outcomes."""
    CB = [0.0, 1.0, 2.0, 3.0]
    MB = [0.5, 1.0, 2.0, 4.0]

    def __init__(self, k0=8.0, prior=None):
        self.k0, self.n, self.y = k0, {}, {}
        self.prior = prior

    def key(self, c, mg):
        return sum(c >= b for b in self.CB), sum(mg >= b for b in self.MB)

    def p(self, c, mg):
        k = self.key(c, mg)
        p0 = self.prior(c, mg)
        return (p0 * self.k0 + self.y.get(k, 0.0)) / (self.k0 + self.n.get(k, 0.0))

    def add(self, c, mg, y):
        k = self.key(c, mg)
        self.n[k] = self.n.get(k, 0.0) + 1
        self.y[k] = self.y.get(k, 0.0) + y


def simulate(run, cost, mode, pfun, margin_from, table=None, ema=0.1, lam0=1 / 0.08, gate=None, sgd=None):
    """mode: mixed (one draft_s average, ratio), pern (ratio, per-n draft), rate (expected tokens - lambda x seconds).
    margin_from: None (conf only) or the first draft position whose decision uses the margin (computing its argmax
    first: H + M at 0, M later, paid even when it is not verified)."""
    B, H, M, a, s = (x / 1000 for x in cost)
    tt = tok = nsum = 0.0
    dmix = 0.011
    lam_t, lam_c = 1.6, 1.6 / lam0
    for P in run["passes"]:
        if len(P["truth"]) < R.NP:
            continue
        lam = lam_t / lam_c
        acc, toks, n, spent = 1.0, 1.0, 0, B
        best = None
        for k in range(R.NP):
            mg = P["pos"][k][1][0] - P["pos"][k][1][1]
            use_m = margin_from is not None and k >= margin_from
            if use_m and gate is not None and k == 0:  # skip the head when even a margin of `gate` would not verify
                acc_g = acc * pfun(P["conf"][k], gate)
                vg = (f0 := (lambda nn, tk: -(tk - lam * ((H + nn * M if nn else 0) + a + s * (nn + 1))) if mode == "rate"
                       else (B + (H + nn * M if nn else 0) + a + s * (nn + 1)) / tk))(1, 1 + acc_g)
                if not vg < f0(0, 1.0):
                    break
            if use_m:  # compute draft k's argmax first
                spent += H + M if k == 0 else M
            p = pfun(P["conf"][k], mg if use_m else None)
            if sgd is not None and use_m:
                p = sig(sgd[0] * P["conf"][k] + sgd[1] + sgd[2] * mg)
            if table is not None and use_m:
                p = table.p(P["conf"][k], mg)
            if mode == "mixed":
                f = lambda nn, tk: (dmix + a + s * (nn + 1)) / tk
            elif mode == "pern":
                f = lambda nn, tk: (B + (H + nn * M if nn else 0) + a + s * (nn + 1)) / tk
            else:
                f = lambda nn, tk: -(tk - lam * ((H + nn * M if nn else 0) + a + s * (nn + 1)))
            if best is None:
                best = f(0, 1.0)
            acc2 = acc * p
            v = f(k + 1, toks + acc2)
            if not v < best:
                break
            best, acc, toks, n = v, acc2, toks + acc2, k + 1
            if not use_m:
                spent += H + M if k == 0 else M
        ok = 0
        while ok < n and P["dr"][ok] == P["truth"][ok]:
            ok += 1
        if table is not None:
            for q in range(min(n, ok + 1)):
                if margin_from is not None and q >= margin_from:
                    table.add(P["conf"][q], P["pos"][q][1][0] - P["pos"][q][1][1], float(q < ok))
        if sgd is not None:
            for q in range(min(n, ok + 1)):
                if q >= margin_from:
                    x = [P["conf"][q], 1.0, P["pos"][q][1][0] - P["pos"][q][1][1]]
                    g = sig(sum(u * v for u, v in zip(sgd, x))) - float(q < ok)
                    for i in range(3):
                        sgd[i] -= 0.01 * g * x[i]
        c = spent + a + s * (n + 1)
        dmix = (1 - ema) * dmix + ema * spent
        tt += c
        tok += 1 + ok
        nsum += n
        lam_t, lam_c = 0.97 * lam_t + (1 + ok), 0.97 * lam_c + c
    return tok / tt, nsum / len(run["passes"])


def main():
    d = sys.argv[1]
    runs = {n: R.load_run(d, n) for n in PROSE + CODE}
    extra = [float(x) for x in sys.argv[2:]]
    B, H, M = extra[:3] if extra else (6.5, 2.9, 0.3)
    base = lambda c, mg: sig(1.15 * c - 0.1)
    for a_, s_ in ([extra[3:5]] if len(extra) >= 5 else [(45, 30), (60, 25), (35, 35)]):
        cost = (B, H, M, a_, s_)
        print(f"\ncost: block {B} head {H} markov {M} verify {a_} + {s_} ms x positions")
        cols = {}
        for name, run in runs.items():
            w = fit([runs[n] for n in PROSE if n != name])
            lr = lambda c, mg, w=w: sig(w[0] * c + w[1] + w[2] * mg) if mg is not None else sig(1.15 * c - 0.1)
            # the Beta table's prior: the LOO logistic at the bucket's value
            res = {}
            W = [0.736, -0.837, 0.387]  # fitted on en-essay, zh-story, en-chat only (not in the suite)
            lh = lambda c, mg: sig(W[0] * c + W[1] + W[2] * mg) if mg is not None else sig(1.15 * c - 0.1)
            res["mixed"] = simulate(run, cost, "mixed", base, None)
            res["pern"] = simulate(run, cost, "pern", base, None)
            res["rate"] = simulate(run, cost, "rate", base, None)
            for mode in ("pern", "rate"):
                for mf in (0, 1):
                    res[f"{mode}+h{mf}"] = simulate(run, cost, mode, lh, mf)
                res[f"{mode}+h0g4"] = simulate(run, cost, mode, lh, 0, gate=4.0)
                res[f"{mode}+h0g8"] = simulate(run, cost, mode, lh, 0, gate=8.0)
                res[f"{mode}+s1"] = simulate(run, cost, mode, lh, 1, sgd=list(W))
            r0 = res["mixed"][0]
            print(f"  {name:12s} mixed {r0:.2f} tok/s {res['mixed'][1]:.2f} d/p | " +
                  " | ".join(f"{k} {v[0] / r0 - 1:+.1%} ({v[1]:.2f})" for k, v in res.items() if k != "mixed"))
            if name in PROSE:
                for k, v in res.items():
                    cols.setdefault(k, []).append(v[0] / r0 - 1)
        print("  prose mean: " + ", ".join(f"{k} {100 * sum(v) / len(v):+.2f}%" for k, v in cols.items() if k != "mixed"))
    print("LR on all prose [conf, 1, margin]:", [round(x, 3) for x in fit([runs[n] for n in PROSE])])


if __name__ == "__main__":
    main()
