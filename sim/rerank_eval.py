"""Draft re-ranking offline: would a CPU rule that changes which candidate the DSpark draft proposes confirm more tokens
per pass at the same verify count? And would draft features price --conf auto better? (CPU, reads an STBL_DRAFT_TOPK run.)

usage: rerank_eval.py DIR [--names a,b,...] [--prose a,b,...]
DIR holds NAME.pt or NAME.small.pt (run.py --spec with STBL_DRAFT_TOPK: passes = (conf, n_d, k, drafts, greedy)),
NAME.topk (per draft: int32 pos, token, then per position the top 16 of logits + markov bias and the top 64 of the
logits alone), NAME.log and markov.pt (the checkpoint's markov_head embed / head). The truth after a pass's token is
the run's own greedy output.

Only the first draft position is re-ranked: its markov bias comes from the confirmed token, so its 16 stored
candidates are exact; changing it would change the later positions' bias, and on the CPU those are not recoverable
(the markov bias moves the top 1 out of the logits' top 64 in about half of the later positions, see "markov check").
Per rule: P(first draft right) over all passes, fixed / broken passes, and tokens per pass as run (passes with n_d >= 1
whose first draft changes count 1 + 1 if the new one is right, a lower bound; the old drafts' tail is lost).
Rules (bonus on the candidate's logit + bias): rec (in the last 64 context tokens), cnt (log count in the context),
big (bigram (previous, candidate) seen), ngram (continuation of the longest earlier 4..2-gram match of the end),
mix B (logits + B * bias: re-weights the markov head), lr (conditional logit over features, fitted on the other
prose prompts; "+online" also takes one SGD step per pass), and oracle (the truth whenever it is among the 16).
--conf auto: run.py's choice (p = sigmoid(1.15 conf - 0.1), verify a + s * positions as the run's log fitted it, the
run's draft ms) against p from a logistic over [conf, margin top1 - top2, bias share, rec / ngram of the draft,
position] fitted on the other prose prompts; seconds per token over the run's passes (drafts beyond the verified ones
are judged against the run's output; their markov chain is the run's own, so this is exact).
"""
import argparse
import math
import os
from collections import Counter

import torch

K16, K64, NP = 16, 64, 5
REC = 64


def load_run(d, name):
    pt = torch.load(f"{d}/{name}.small.pt" if os.path.exists(f"{d}/{name}.small.pt") else f"{d}/{name}.pt",
                    weights_only=False)
    raw = open(f"{d}/{name}.topk", "rb").read()
    rec = 2 + NP * (2 * K16 + 2 * K64)
    t = torch.frombuffer(bytearray(raw), dtype=torch.int32).view(-1, rec)
    f = t.view(torch.float32)
    passes, j, ids = [], 0, list(pt["ids"])
    for i, (conf, n_d, k, dr, g) in enumerate(pt["passes"]):
        row, pos = t[i], []
        for q in range(NP):
            o = 2 + q * (2 * K16 + 2 * K64)
            pos.append((row[o:o + K16].tolist(), f[i, o + K16:o + 2 * K16].tolist(),
                        row[o + 2 * K16:o + 2 * K16 + K64].tolist(), f[i, o + 2 * K16 + K64:o + 2 * K16 + 2 * K64].tolist()))
        assert row[1].item() == ids[j] and [p[0][0] for p in pos] == dr, (name, i)
        passes.append(dict(conf=conf, n_d=n_d, k=k, dr=dr, j=j, truth=ids[j + 1:j + 1 + NP], pos=pos))
        j += k + 1
    ca = cs = dms = None
    for l in open(f"{d}/{name}.log").read().splitlines():
        if "conf auto: verify ~" in l:
            ca, cs = float(l.split("~ ")[1].split(" +")[0]), float(l.split("+ ")[1].split(" ms")[0])
        if "per pass draft" in l:
            dms = float(l.split("draft ")[1].split(" ms")[0])
    return dict(name=name, prompt=list(pt["prompt_ids"]), ids=ids, passes=passes, cost=(ca, cs, dms))


class Ctx:
    """The context's token statistics, updated token by token (what a CPU thread would keep)."""

    def __init__(self, toks):
        self.toks, self.cnt, self.big, self.ng = [], Counter(), Counter(), {}
        for x in toks:
            self.add(x)

    def add(self, x):
        t = self.toks
        if t:
            self.big[(t[-1], x)] += 1
        for n in (2, 3, 4):  # n-gram -> the token that followed it last
            if len(t) >= n:
                self.ng[(n, tuple(t[-n:]))] = x
        t.append(x)
        self.cnt[x] += 1

    def ngram(self):
        for n in (4, 3, 2):
            key = (n, tuple(self.toks[-n:]))
            if len(self.toks) >= n and key in self.ng:
                return self.ng[key], n
        return None, 0


def walk(run, fn):
    """fn(P, ctx) per pass in order; the context then takes the pass's confirmed tokens."""
    ctx = Ctx(run["prompt"] + run["ids"][:1])
    for P in run["passes"]:
        fn(P, ctx)
        for x in run["ids"][P["j"] + 1:P["j"] + P["k"] + 2]:
            ctx.add(x)


NF = 11


def raw_of(P, q):
    """Raw logit of each stored top-16 candidate (the 64th raw value when it is not among the top 64: an upper bound)."""
    ids16, v16, ids64, v64 = P["pos"][q]
    r = dict(zip(ids64, v64))
    return [r.get(c, v64[-1]) for c in ids16]


def feats(ctx, P):
    """Per candidate of position 0: [val - top, rank 0, 1, 2, rec, log count, log bigram, ngram length, bias share,
    rec * rank 0, ngram * rank 0]."""
    cands, vals = P["pos"][0][0], P["pos"][0][1]
    raw = raw_of(P, 0)
    rec = set(ctx.toks[-REC:])
    prev = ctx.toks[-1]
    nt, nl = ctx.ngram()
    F = []
    for r, (c, v) in enumerate(zip(cands, vals)):
        ng = nl if c == nt else 0
        F.append([v - vals[0], r == 0, r == 1, r == 2, c in rec, math.log1p(ctx.cnt[c]), math.log1p(ctx.big[(prev, c)]),
                  ng, (v - raw[r]) / 10, (c in rec) * (r == 0), ng * (r == 0)])
    return torch.tensor(F, dtype=torch.float32)


def pick(rule, ctx, P, w):
    cands, vals = P["pos"][0][0], P["pos"][0][1]
    kind = rule[0]
    if kind == "base":
        return cands[0]
    if kind == "oracle":
        return P["truth"][0] if P["truth"] and P["truth"][0] in cands else cands[0]
    F = feats(ctx, P)
    if kind == "lr":
        s = F @ w
    elif kind == "mix":
        raw = torch.tensor(raw_of(P, 0))
        s = raw + rule[1] * (torch.tensor(vals) - raw)
    else:
        col = {"rec": 4, "cnt": 5, "big": 6, "ngram": 7}[kind]
        s = F[:, 0] + rule[1] * F[:, col]
    return cands[int(s.argmax())]


def sgd(w, F, y, lr=0.05, l2=1e-3):
    p = torch.softmax(F @ w, 0)
    return w - lr * (F.T @ p - F[y] + l2 * w)


def eval_rule(run, rule, w=None, online=False):
    t = dict(passes=0, base=0, rule=0, ok0=0, ok0r=0, fix=0, brk=0)

    def fn(P, ctx):
        nonlocal w
        if not P["truth"]:
            return
        c = pick(rule, ctx, P, w)
        y = P["truth"][0]
        t["passes"] += 1
        t["ok0"] += P["dr"][0] == y
        t["ok0r"] += c == y
        t["fix"] += c == y != P["dr"][0]
        t["brk"] += c != y == P["dr"][0]
        t["base"] += 1 + P["k"]
        if P["n_d"] == 0 or c == P["dr"][0]:
            t["rule"] += 1 + P["k"]
        else:
            t["rule"] += 1 + (c == y)
        if online and y in P["pos"][0][0]:
            w = sgd(w, feats(ctx, P), P["pos"][0][0].index(y))

    walk(run, fn)
    return t


def fit_lr(runs):
    """Conditional-logit weights over feats() on the passes whose truth is among the 16 candidates."""
    Fs, ys = [], []
    for run in runs:
        def fn(P, ctx):
            if P["truth"] and P["truth"][0] in P["pos"][0][0]:
                Fs.append(feats(ctx, P))
                ys.append(P["pos"][0][0].index(P["truth"][0]))
        walk(run, fn)
    w = torch.zeros(NF)
    w[0] = 1.0
    w.requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=300)
    X = torch.stack(Fs)
    y = torch.tensor(ys)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(X @ w, y) + 1e-3 * (w[1:] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach()


def conf_x(ctx, P, q):
    """Features of draft q for its acceptance (given the drafts before it were right)."""
    ids16, v16, _, _ = P["pos"][q]
    raw = raw_of(P, q)
    nt, nl = ctx.ngram() if q == 0 else (None, 0)
    return [P["conf"][q], 1.0, v16[0] - v16[1], (v16[0] - raw[0]) / 10, ids16[0] in set(ctx.toks[-REC:]),
            nl if ids16[0] == nt else 0, q == 0, q]


def fit_conf(runs, cols=None):
    X, Y = [], []
    for run in runs:
        def fn(P, ctx):
            ok = True
            for q in range(min(NP, len(P["truth"]))):
                X.append(conf_x(ctx, P, q))
                Y.append(float(P["dr"][q] == P["truth"][q]))
                if not Y[-1]:
                    break
        walk(run, fn)
    X, Y = torch.tensor(X), torch.tensor(Y)
    if cols is not None:
        X = X[:, cols]
    w = torch.zeros(X.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w, Y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach()


def conf_eval(run, w=None, cols=None):
    """Seconds per token of --conf auto's choice with p from conf (w None) or the fitted logistic; returns (tok/s,
    drafts verified per pass, log loss of p on the drafts judged)."""
    a, s, d = (x / 1000 for x in run["cost"])
    tt = tok = nsum = 0.0
    ll, nll = 0.0, 0

    def fn(P, ctx):
        nonlocal tt, tok, nsum, ll, nll
        if len(P["truth"]) < NP:
            return
        if w is None:
            p = torch.sigmoid(1.15 * torch.tensor(P["conf"]) - 0.1)
        else:
            X = torch.tensor([conf_x(ctx, P, q) for q in range(NP)])
            p = torch.sigmoid((X if cols is None else X[:, cols]) @ w)
        best, acc, toks = (float("inf"), 0), 1.0, 1.0
        for n in range(NP + 1):
            if n:
                acc *= float(p[n - 1])
                toks += acc
            if (d + a + s * (n + 1)) / toks < best[0]:
                best = ((d + a + s * (n + 1)) / toks, n)
        n, ok = best[1], 0
        while ok < n and P["dr"][ok] == P["truth"][ok]:
            ok += 1
        tt += d + a + s * (n + 1)
        tok += 1 + ok
        nsum += n
        for q in range(NP):
            y = P["dr"][q] == P["truth"][q]
            ll -= math.log(max(float(p[q]) if y else 1 - float(p[q]), 1e-6))
            nll += 1
            if not y:
                break

    walk(run, fn)
    return tok / tt, nsum / len(run["passes"]), ll / max(nll, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--names", default="c-hashtable,py-lru,en-story,zh-essay,chat,en-essay,zh-story,en-chat")
    ap.add_argument("--prose", default="en-story,zh-essay,chat,en-essay,zh-story,en-chat")
    a = ap.parse_args()
    runs = {n: load_run(a.dir, n) for n in a.names.split(",") if os.path.exists(f"{a.dir}/{n}.topk")}
    prose = [n for n in a.prose.split(",") if n in runs]

    m = torch.load(f"{a.dir}/markov.pt", weights_only=False)
    emb, head = m["embed"].float(), m["head"].float()
    hit = tot = 0
    for run in runs.values():  # can the CPU rebuild a later position's top 1 from the logits' top 64 + bias?
        for P in run["passes"][:80]:
            for q in range(1, NP):
                ids64, v64 = P["pos"][q][2], P["pos"][q][3]
                s = torch.tensor(v64) + head[ids64] @ emb[P["dr"][q - 1]]
                hit += ids64[int(s.argmax())] == P["dr"][q]
                tot += 1
    print(f"markov check: later positions whose draft is among the logits' top 64 (+ bias, CPU): {hit}/{tot}")

    rules = [("oracle",), ("rec", 0.5), ("rec", 1.0), ("rec", 2.0), ("cnt", 0.3), ("cnt", 0.6), ("big", 0.5),
             ("big", 1.0), ("big", 2.0), ("ngram", 0.25), ("ngram", 0.5), ("ngram", 1.0), ("mix", 0.8), ("mix", 0.9),
             ("mix", 1.1), ("mix", 1.25)]
    agg = {}
    for name, run in runs.items():
        P = run["passes"]
        wrong = [p for p in P if p["truth"] and p["dr"][0] != p["truth"][0]]
        ranks = Counter(p["pos"][0][0].index(p["truth"][0]) if p["truth"][0] in p["pos"][0][0] else 99 for p in wrong)
        print(f"\n{name}: {len(P)} passes, {(len(run['ids']) - 1) / len(P):.2f} tokens/pass, drafts verified "
              f"{sum(p['n_d'] for p in P) / len(P):.2f}/pass; first draft wrong {len(wrong)}, truth there at rank "
              + ", ".join(f"{r + 1 if r < 99 else '>16'}: {c}" for r, c in sorted(ranks.items())))
        w0 = fit_lr([runs[n] for n in prose if n != name]) if name in prose or prose else None
        todo = [(r, None, False) for r in rules] + [(("lr",), w0, False), (("lr+online",), w0, True)]
        for rule, w, on in todo:
            t = eval_rule(run, ("lr",) if rule[0] == "lr+online" else rule, w, on)
            n = t["passes"]
            tag = " ".join(map(str, rule))
            print(f"  {tag:10s} first draft right {t['ok0'] / n:.3f} -> {t['ok0r'] / n:.3f} (fixed {t['fix']}, broke "
                  f"{t['brk']}); tokens/pass {t['base'] / n:.3f} -> {t['rule'] / n:.3f} ({(t['rule'] - t['base']) / n:+.3f})")
            if name in prose:
                g = agg.setdefault(tag, [0, 0, 0])
                g[0] += n
                g[1] += t["rule"] - t["base"]
                g[2] += t["ok0r"] - t["ok0"]
        if all(run["cost"]):
            r0 = conf_eval(run)
            r1 = conf_eval(run, fit_conf([runs[n] for n in prose if n != name]))
            print(f"  conf auto: conf {r0[0]:.2f} tok/s, {r0[1]:.2f} drafts/pass, log loss {r0[2]:.3f}; logistic "
                  f"{r1[0]:.2f} tok/s, {r1[1]:.2f} drafts/pass, log loss {r1[2]:.3f} ({r1[0] / r0[0] - 1:+.1%})")
            if name in prose:
                g = agg.setdefault("conf", [0, 0.0])
                g[0] += 1
                g[1] += r1[0] / r0[0] - 1
    print("\nprose total (" + ", ".join(prose) + "):")
    for tag, g in agg.items():
        if tag == "conf":
            print(f"  conf auto logistic: {g[1] / g[0]:+.2%} tok/s mean")
        else:
            print(f"  {tag:10s} {g[1] / g[0]:+.3f} tokens/pass, first draft right {g[2] / g[0]:+.3f}")
    print("lr weights fitted on all prose:", [round(x, 3) for x in fit_lr([runs[n] for n in prose]).tolist()])
    print("conf weights fitted on all prose:", [round(x, 3) for x in fit_conf([runs[n] for n in prose]).tolist()])


if __name__ == "__main__":
    main()
