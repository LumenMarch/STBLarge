"""Cross-layer expert affinity for guessing a layer's uncached experts two layers ahead (L+2) or one (L+1): alone and
fused with the stale router and the stall-window guess (offline, CPU only).

usage: affin_eval.py SPEC [SPEC ...] --train DIR [DIR ...] [--exclude a,b] [--ahead 2] [--beta 30] [--pool 16]
                     [--cache DIR] [--threads 4] [--val DIR --betas 3,30,300]
SPEC: STBL_SPEC_LOG files with two-ahead records (mode 3, sim/spec_eval.py), NAME.log beside each (prompt length).
Affinity tables come from the routes of collect_moe.py dirs (--train; prompts named in --exclude are skipped; routes
read with small preads, x never loaded; --cache keeps them as .npz): per position, Bernoulli naive Bayes for "expert
f routed at layer t" given the 6 experts routed at a source layer s (P(a | f) and P(a | not f) over all 384 a, add-beta
smoothing toward P(a)); evidence(s, t) = log-odds change, prior = logit of f's rate at t.
Per verify forward and target layer t: candidates = t's uncached set at guess time (the log's), wanted = the uncached
experts some position routes (targets with none are skipped, as spec_eval.py). Sources known at guess time: L+2
(made while t - 2 waits): t - 2 and t - 3 routed, and t - 1's top 6 by the stall-window guess for t - 1 (the mode-1
record of the same stall, "t-1 guessed"); L+1: t - 1 and t - 2 routed. Layer 0 is not in the log: sources there drop.
Rankings (uncached experts by P(some position routes e) = 1 - prod_j (1 - p_j), j over the forward's positions):
  stale, spec   spec_eval.py's (p_j = min(1, 6 softmax(4 s - 8)) over the uncached set); stale-m, spec-m: by the
                largest margin over positions of the score to that position's 6th score (no fitting); stale-r,
                spec-r: model.cu interleave_topk's order (best rank among all 384 over positions, uncached kept)
  aff2          naive Bayes from t - ahead routed only, per position (unions in log space: no float saturation); aff2-fwd: one naive Bayes over the forward's
                union of t - ahead experts (the same score for every position, counted once)
  aff           naive Bayes from all routed sources (sum of evidences); aff+: plus t - 1 guessed (L+2 only)
  fit-<signals> logistic regression per (position, candidate), trained leave-one-prompt-out over the SPEC files
                (pool: each forward's union of the top --pool of stale, spec, aff, aff+, stale-m, spec-m); features: stale / spec
                log p_j and score margin to the position's 6th score, prior, per source evidence, log n;
                mlp-all: the same features, one hidden layer of 16
Reports for B = 1, 2, 4, 8 uncached reads per layer: precision / coverage of the uncached routed experts (pooled
over targets, as spec_eval.py) for all targets, those whose guess was made during a stall (t - ahead had missing
experts), the others, and per prompt; reliability of p for the experts read at B = 4; CPU time of the fused scoring.
--val DIR: also the routes-only check of the affinity per beta on DIR's prompts (not in --exclude): recall of all
routed experts at t + ahead from t (no cache), per position union, against the forward-union variant.
"""
import argparse
import glob
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from spec_eval import prompt_len, records

L, K, E, DIM = 40, 6, 384, 5120
BUDGETS = (1, 2, 4, 8)
FEATS = ("st_lp", "st_m", "sp_lp", "sp_m", "prior", "ev_a", "ev_b", "ev_g", "logn")
POOL = ("stale", "spec", "aff", "aff+", "stale-m", "spec-m")
FITS = {"fit-stale": ("st_lp", "st_m", "prior", "logn"),
        "fit-stale+aff": ("st_lp", "st_m", "prior", "ev_a", "ev_b", "ev_g", "logn"),
        "fit-spec": ("sp_lp", "sp_m", "prior", "logn"),
        "fit-stale+spec": ("st_lp", "st_m", "sp_lp", "sp_m", "prior", "logn"),
        "fit-all": FEATS, "mlp-all": FEATS}


# ---- training routes ------------------------------------------------------------------------------------------------
def part_routes(path):
    """Segments of a collect_moe.py part file, routes only: per prompt, per forward int16 [n, L, K] (None: short)."""
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
    size, segs, at = os.fstat(fd).st_size, [], 0
    while at + 12 <= size:
        il, n, pos0 = np.frombuffer(os.pread(fd, 12, at), dtype=np.int32).tolist()
        if at + 12 + n * K * 4 + n * DIM * 2 > size:
            break
        r = np.frombuffer(os.pread(fd, n * K * 4, at + 12), dtype=np.int32).reshape(n, K)
        at += 12 + n * K * 4 + n * DIM * 2
        if il == 0:
            if pos0 == 0:
                segs.append([])
            segs[-1].append([])
        segs[-1][-1].append(r)
    os.close(fd)
    return [[np.stack(f, 1).astype(np.int16) if len(f) == L else None for f in seg] for seg in segs]


def moe_routes(d, cache=None):
    """{prompt: (list of forwards int16 [n, L, K], prefill forwards)} of a collect_moe.py dir (complete prompts)."""
    cf = cache and os.path.join(cache, "routes-" + d.strip("/").replace("/", "_")[-60:] + ".npz")
    if cf and os.path.exists(cf):
        z = np.load(cf)
        out = {}
        for k in z.files:
            if k.endswith("::R"):
                name = k[:-3]
                out[name] = (np.split(z[k], np.cumsum(z[name + "::n"])[:-1]), int(z[name + "::pre"]))
        return out
    metas = {os.path.basename(f)[:-3]: torch.load(f) for f in glob.glob(os.path.join(d, "*.pt"))}
    parts, out = {}, {}
    for name, meta in metas.items():
        if meta["part"] not in parts:
            parts[meta["part"]] = part_routes(os.path.join(d, meta["part"]))
        segs = parts[meta["part"]]
        fwd = segs[meta["order"]] if meta["order"] < len(segs) else []
        npre = (len(meta["prompt_ids"]) + 7) // 8
        if len(fwd) != npre + len(meta["passes"]) or any(f is None for f in fwd):
            print(f"affin_eval: {name} incomplete, skipped", flush=True)
            continue
        out[name] = (fwd, npre)
    if cf:
        np.savez(cf, **{f"{k}::R": np.concatenate(v) for k, (v, _) in out.items()},
                 **{f"{k}::n": np.array([f.shape[0] for f in v]) for k, (v, _) in out.items()},
                 **{f"{k}::pre": np.array(p) for k, (_, p) in out.items()})
    return out


class Affinity:
    """Per-position Bernoulli naive Bayes tables from training routes R int [P, L, K]."""

    def __init__(self, R, beta):
        self.R, self.T, self.beta = R.astype(np.int64), R.shape[0], beta
        self.N = np.stack([np.bincount(self.R[:, l].ravel(), minlength=E) for l in range(L)]).astype(np.float64)
        n = np.clip(self.N, 0.5, self.T - 0.5)
        self.prior = np.log(n / (self.T - n)).astype(np.float32)  # [L, E]
        self.W = {}

    def w(self, s, t):
        if (s, t) not in self.W:
            R, T, beta = self.R, self.T, self.beta
            C = np.bincount((R[:, s, :, None] * E + R[:, t, None, :]).ravel(), minlength=E * E).reshape(E, E)  # [a, f]
            Na, Nf = self.N[s][:, None], self.N[t][None, :]
            pa = (Na + 0.5) / (T + 1)  # never 0: experts unseen at s
            p1 = (C + beta * pa) / (Nf + beta)  # P(a | f)
            p0 = (Na - C + beta * pa) / (T - Nf + beta)  # P(a | not f)
            absent = np.log((1 - p1) / (1 - p0))
            self.W[(s, t)] = ((np.log(p1 / p0) - absent).astype(np.float32), absent.sum(0).astype(np.float32))
        return self.W[(s, t)]

    def ev(self, s, t, S):
        """Evidence [n, E] for layer t from the experts S int [n, K] routed (or guessed) at layer s."""
        Wp, b = self.w(s, t)
        return Wp[S].sum(1) + b


# ---- scoring helpers ------------------------------------------------------------------------------------------------
def lp_margin(s, cold):
    """spec_eval.py's per-position log p_j over the uncached set, and the score margin to the position's 6th score."""
    s = s.astype(np.float64)
    z = 4 * s[:, cold] - 8
    z -= z.max(1, keepdims=True)
    lsm = z - np.log(np.exp(z).sum(1, keepdims=True))
    lp = np.full(s.shape, -30.0)
    lp[:, cold] = np.maximum(np.minimum(0.0, np.log(K) + lsm), -30.0)
    return lp, s - np.partition(s, -K, axis=1)[:, -K][:, None]


def rank_key(s, m):
    """model.cu interleave_topk order: best rank of e over positions (ranks among all experts), then the margin."""
    rk = np.empty(s.shape, np.int64)
    np.put_along_axis(rk, np.argsort(-s, 1, kind="stable"), np.arange(E)[None, :].repeat(s.shape[0], 0), 1)
    return -rk.min(0) + 0.5 * np.tanh(m.max(0))


def log_sig(z):
    return -np.logaddexp(0, -z)


def union(lp):
    return 1 - np.prod(1 - np.exp(lp), 0)


def union_key(z):
    """-log prod_j (1 - sigmoid(z_j)) from per-position logits z [n, E]: ranks as the union p, never saturates."""
    return np.logaddexp(0, z.astype(np.float64)).sum(0)


def order(p, cold):
    ids = np.nonzero(cold)[0]
    return ids[np.argsort(-p[ids], kind="stable")]


def forwards(path):
    """Verify forwards of a spec log: {(t, 1 or 3): record} each (positions before the prompt's end skipped)."""
    P, cur, last = prompt_len(path), None, None
    for r in records(path):
        if r["pos"] < P:
            continue
        if r["pos"] != last:
            if cur:
                yield cur
            cur, last = {}, r["pos"]
        cur[(r["t"], 3 if r["mode"] == 3 else 1)] = r
    if cur:
        yield cur


def samples(path, aff, ahead, pool):
    """Per target with uncached routed experts: raw rankings, pooled per-(position, candidate) features and labels."""
    name = os.path.basename(path)[:-5]
    out, ns = [], defaultdict(int)
    for fw in forwards(path):
        for t in range(ahead, L):
            r = fw.get((t, 3 if ahead == 2 else 1))
            if r is None:
                continue
            cold, routes, n = r["cold"], r["routes"], r["n"]
            ns[n] += 1
            want = np.unique(routes[cold[routes]])
            if want.size == 0:
                continue
            st_lp, st_m = lp_margin(r["stale"], cold)
            sp_lp, sp_m = lp_margin(r["spec"], cold)
            srcs = [t - ahead, t - ahead - 1]  # routed sources: evidence a, b
            ev = []
            for s in srcs:
                rs = fw.get((s, 1))
                ev.append(aff.ev(s, t, rs["routes"]) if s >= 1 and rs is not None else np.zeros((n, E), np.float32))
            g = fw.get((t - 1, 1)) if ahead == 2 else None  # t - 1 guessed in the same stall
            if g is not None:
                ev.append(aff.ev(t - 1, t, np.argsort(-g["spec"], 1, kind="stable")[:, :K]))
            else:
                ev.append(np.zeros((n, E), np.float32))
            prior = np.broadcast_to(aff.prior[t], (n, E))
            a_rs = fw.get((t - ahead, 1))
            p = {"stale": union(st_lp), "spec": union(sp_lp),
                 "aff2": union_key(prior + ev[0]), "aff": union_key(prior + ev[0] + ev[1]),
                 "aff+": union_key(prior + ev[0] + ev[1] + ev[2]), "stale-m": st_m.max(0), "spec-m": sp_m.max(0),
                 "stale-r": rank_key(r["stale"], st_m), "spec-r": rank_key(r["spec"], sp_m)}
            if a_rs is not None and t - ahead >= 1:
                bag = np.unique(a_rs["routes"])
                Wp, b = aff.w(t - ahead, t)
                p["aff2-fwd"] = Wp[bag].sum(0) + b + aff.prior[t]
            else:
                p["aff2-fwd"] = aff.prior[t].copy()
            raw = {k: order(v, cold)[:max(BUDGETS)] for k, v in p.items()}
            praw = {k: p[k][raw[k]] for k in ("stale", "spec")}
            praw.update({k: -np.expm1(-p[k][raw[k]]) for k in ("aff", "aff+")})
            ids = np.unique(np.concatenate([order(p[k], cold)[:pool] for k in POOL]))
            X = np.stack([st_lp[:, ids], st_m[:, ids], sp_lp[:, ids], sp_m[:, ids], prior[:, ids], ev[0][:, ids],
                          ev[1][:, ids], ev[2][:, ids], np.full((n, ids.size), np.log(n))], -1).reshape(-1, len(FEATS))
            y = (routes[:, :, None] == ids[None, None, :]).any(1).reshape(-1)
            out.append(dict(name=name, t=t, n=n, stall=r["nmiss"] > 0, want=want, raw=raw, praw=praw, ids=ids,
                            X=X.astype(np.float32), y=y.astype(np.float32)))
    return out, ns


# ---- fitting --------------------------------------------------------------------------------------------------------
def fit(X, y, hidden=0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt, yt = torch.from_numpy((X - mu) / sd), torch.from_numpy(y)
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)) \
        if hidden else torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.LBFGS(m.parameters(), lr=1, max_iter=300, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(m(Xt).squeeze(1), yt)
        loss.backward()
        return loss

    opt.step(closure)
    m.eval()

    def predict(Z):
        """Logits."""
        with torch.no_grad():
            return m(torch.from_numpy((Z - mu) / sd)).squeeze(1).double().numpy()

    predict.coef = None if hidden else (m.weight.detach().numpy()[0] / sd, float(m.bias.detach()) - (m.weight.detach().numpy()[0] * mu / sd).sum())
    return predict


def report(title, res, want_n, groups):
    print(f"== {title}", flush=True)
    for g in groups:
        if not want_n.get(g):
            continue
        print(f"  [{g}] uncached routed {want_n[g]}")
        for k, v in res.items():
            if g in v:
                print(f"    {k:15s} " + "  ".join(f"B={B}: prec {h / max(n, 1):3.0%} cov {h / want_n[g]:3.0%}"
                                                   for B, (h, n) in zip(BUDGETS, v[g])), flush=True)


def reliability(title, cal):
    print(f"== {title}: reliability of p for the experts read at B=4 (bins of p: mean p / hit rate / count; ECE)")
    edges = np.linspace(0, 1, 11)
    for k, v in cal.items():
        p, h = np.array([a for a, _ in v]), np.array([b for _, b in v], dtype=float)
        b = np.clip(np.digitize(p, edges) - 1, 0, 9)
        cells, ece = [], 0.0
        for i in range(10):
            m = b == i
            if m.sum() >= 20:
                cells.append(f"{p[m].mean():.2f}/{h[m].mean():.2f}/{m.sum()}")
            if m.any():
                ece += m.sum() / len(p) * abs(p[m].mean() - h[m].mean())
        print(f"    {k:15s} ECE {ece:.3f}  " + "  ".join(cells), flush=True)


def val_check(aff_by_beta, val, ahead):
    """Routes-only recall of all routed experts at t from t - ahead (and t - ahead - 1), per beta."""
    print(f"== routes-only check (no cache): recall of the experts routed at t from layer t - {ahead} (+ t - {ahead + 1})")
    for beta, aff in aff_by_beta.items():
        hits = {k: np.zeros(len(BUDGETS)) for k in ("pos", "pos+b", "fwd", "prior")}
        tot = 0
        for name, (fwds, npre) in val.items():
            for f in fwds[npre:]:
                for t in range(ahead + 1, L):
                    S, S2 = f[:, t - ahead].astype(np.int64), f[:, t - ahead - 1].astype(np.int64)
                    want = np.unique(f[:, t])
                    tot += want.size
                    pr = np.broadcast_to(aff.prior[t], (f.shape[0], E))
                    Wp, b = aff.w(t - ahead, t)
                    sc = {"pos": union(log_sig(pr + aff.ev(t - ahead, t, S))),
                          "pos+b": union(log_sig(pr + aff.ev(t - ahead, t, S) + aff.ev(t - ahead - 1, t, S2))),
                          "fwd": Wp[np.unique(S)].sum(0) + b, "prior": aff.prior[t]}
                    for k, v in sc.items():
                        o = np.argsort(-v, kind="stable")
                        hits[k] += [np.isin(want, o[:B]).sum() for B in BUDGETS]
        print(f"  beta {beta}: " + "  ".join(f"{k} " + "/".join(f"{h / tot:.0%}" for h in v) for k, v in hits.items())
              + f"  (B = {'/'.join(map(str, BUDGETS))}, routed {tot})", flush=True)


def cpu_cost(aff, ahead, coef, reps=2000):
    """Time of the affinity + linear fusion per layer-forward (numpy, one thread), n = 1..4 positions."""
    rng = np.random.default_rng(0)
    t = 20
    for s in (t - ahead, t - ahead - 1, t - 1):
        aff.w(s, t)
    w, b0 = coef
    for n in (1, 2, 4):
        Ss = [rng.integers(0, E, (n, K)) for _ in range(3)]
        st, sp = rng.normal(size=(n, E)), rng.normal(size=(n, E))
        cold = rng.random(E) < 0.9
        t0 = time.perf_counter()
        for _ in range(reps):
            st_lp, st_m = lp_margin(st, cold)
            sp_lp, sp_m = lp_margin(sp, cold)
            ev = [aff.ev(s, t, S) for s, S in zip((t - ahead, t - ahead - 1, t - 1), Ss)]
            z = (w[0] * st_lp + w[1] * st_m + w[2] * sp_lp + w[3] * sp_m + w[4] * aff.prior[t] + w[5] * ev[0]
                 + w[6] * ev[1] + w[7] * ev[2] + w[8] * np.log(n) + b0)
            p = union_key(z)
            p[~cold] = -1
            np.argpartition(-p, 8)[:8]
        dt = (time.perf_counter() - t0) / reps * 1e6
        flops = n * (3 * K * E + 12 * E) + 3 * E
        print(f"  n={n}: {dt:.0f} us per layer-forward in numpy (one thread); ~{flops / 1e3:.0f} k float ops", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", nargs="+")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--ahead", type=int, default=2)
    ap.add_argument("--beta", type=float, default=30)
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--cache")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--val")
    ap.add_argument("--betas", default="3,30,300")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    excl = set(a.exclude.split(",")) - {""}
    tr = {}
    for d in a.train:
        for k, v in moe_routes(d, a.cache).items():
            if k not in excl:
                tr[f"{d}:{k}"] = v
    R = np.concatenate([f for v, _ in tr.values() for f in v])
    print(f"tables: {len(tr)} prompts, {R.shape[0]} positions (excluded {sorted(excl)})", flush=True)
    if a.val:
        val = {k: v for k, v in moe_routes(a.val, a.cache).items() if k not in excl}
        val_check({b: Affinity(R, float(b)) for b in a.betas.split(",")}, val, a.ahead)
    aff = Affinity(R, a.beta)
    data, ns = [], defaultdict(int)
    for path in a.spec:
        s, n = samples(path, aff, a.ahead, a.pool)
        data += s
        for k, v in n.items():
            ns[k] += v
        print(f"{os.path.basename(path)}: {len(s)} targets with uncached routed experts", flush=True)
    tag = f"L+{a.ahead}"
    print(f"{tag}: positions per verify forward (layer-forwards): " + "  ".join(f"{k}:{v}" for k, v in sorted(ns.items())))
    names = sorted({d["name"] for d in data})
    groups = ["all", "stall", "nostall"] + names
    res = defaultdict(lambda: defaultdict(lambda: [[0, 0] for _ in BUDGETS]))
    want_n, cal = defaultdict(int), defaultdict(lambda: defaultdict(list))
    pool_hit = 0

    def score(k, d, top, p_top):
        hit = np.isin(top, d["want"])
        gs = ("all", "stall" if d["stall"] else "nostall", d["name"])
        for i, B in enumerate(BUDGETS):
            for g in gs:
                res[k][g][i][0] += int(hit[:B].sum())
                res[k][g][i][1] += B
        for g in ("all", "stall" if d["stall"] else "nostall"):
            cal[g][k] += list(zip(p_top[:4].tolist(), hit[:4].tolist()))

    for d in data:
        for g in ("all", "stall" if d["stall"] else "nostall", d["name"]):
            want_n[g] += d["want"].size
        pool_hit += np.isin(d["want"], d["ids"]).sum()
        for k, top in d["raw"].items():
            score(k, d, top, d["praw"].get(k, np.full(top.size, np.nan)))
    coefs = {}
    for k, cols in FITS.items():
        ci = [FEATS.index(c) for c in cols]
        for held in names:
            trn = [d for d in data if d["name"] != held]
            pr = fit(np.concatenate([d["X"][:, ci] for d in trn]), np.concatenate([d["y"] for d in trn]),
                     hidden=16 if k.startswith("mlp") else 0)
            if pr.coef is not None and k == "fit-all":
                coefs[held] = pr.coef
            for d in data:
                if d["name"] != held:
                    continue
                key = union_key(pr(d["X"][:, ci]).reshape(d["n"], -1))
                o = np.argsort(-key, kind="stable")[:max(BUDGETS)]
                score(k, d, d["ids"][o], -np.expm1(-key[o]))
        print(f"fitted {k}", flush=True)
    print(f"pool (union of top {a.pool} of {' / '.join(POOL)}) holds {pool_hit / want_n['all']:.0%} of the "
          f"uncached routed experts")
    for held, (w, b) in coefs.items():
        print(f"fit-all weights (held out {held}, raw feature units): " + "  ".join(
            f"{f} {x:+.3f}" for f, x in zip(FEATS, w)) + f"  bias {b:+.3f}")
    report(f"{tag} uncached reads per layer (budget B): precision / coverage", res, want_n, groups)
    for g in ("all", "stall"):
        reliability(f"{tag} [{g}]", {k: v for k, v in cal[g].items() if not np.isnan(v[0][0])})
    print(f"== CPU cost of aff + linear fusion ({tag})")
    cpu_cost(aff, a.ahead, next(iter(coefs.values())))


if __name__ == "__main__":
    main()
