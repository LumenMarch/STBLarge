"""Expert cache eviction heat with rank soft counts, replayed on collect_moe.py output (CPU).

usage: heat_soft_eval.py extract DUMPDIR OUTDIR        each record's top 12 by sqrtsoftplus(W x) + bias -> OUTDIR/ranks-*.npz, meta.json
       heat_soft_eval.py replay OUTDIR --groups NAME=p1,p2 ... [--shapes hard r0.5k12max ...] [--slots 5941] [--tail 1024] [--half 128]
The engine's form (STBL_EVICT_TAIL / STBL_EVICT_HALF): each (forward, layer) needs the union of its positions' experts; a miss
evicts the lowest heat among the tail least recently used; after routing, heat += exp(pos / H) for every routed expert (once per
forward). A soft shape rRHOkKcomb also adds, for each unrouted expert at rank r (1-based) 7..K of a position's ranking,
RHO^(r - 6) x exp(pos / H), combined over the forward's positions by max or sum. Misses per generated token by window
(generated tokens per forward = accepted drafts + 1); demand reads only (no prefetch). Each prompt from an empty cache.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

L, K, DIM, E, TOP = 40, 6, 5120, 384, 12
W = (128, 256, 512, 1024, 1 << 30)


def extract(dump, out):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from moe_data import gates
    torch.set_num_threads(4)
    g = {il: (w, b) for il, (w, b) in gates().items()}
    os.makedirs(out, exist_ok=True)
    meta = {}
    for f in glob.glob(os.path.join(dump, "*.pt")):
        mt = torch.load(f)
        meta[os.path.basename(f)[:-3]] = {"part": mt["part"], "order": mt["order"], "nprompt": len(mt["prompt_ids"]),
                                          "acc": [p[2] for p in mt["passes"]], "gen": len(mt["ids"])}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    agree = [0, 0]
    for part in sorted({m["part"] for m in meta.values()}):
        mm = np.memmap(os.path.join(dump, part), dtype=np.uint8, mode="r")
        hdr, routes, tops, at = [], [], [], 0
        while at + 12 <= mm.size:
            il, n, pos0 = (int(v) for v in np.frombuffer(mm[at:at + 12], dtype=np.int32))
            if at + 12 + n * K * 4 + n * DIM * 2 > mm.size:
                break
            at += 12
            r = np.frombuffer(mm[at:at + n * K * 4], dtype=np.int32).reshape(n, K)
            at += n * K * 4
            x = torch.from_numpy(np.frombuffer(mm[at:at + n * DIM * 2], dtype=np.int16).reshape(n, DIM).copy()).view(torch.bfloat16)
            at += n * DIM * 2
            w, b = g[il]
            s = torch.sqrt(F.softplus(x.float() @ w.T)) + b
            t = s.topk(TOP, dim=1).indices.numpy()
            agree[0] += sum(set(t[j, :K]) == set(r[j]) for j in range(n))
            agree[1] += n
            hdr.append((il, n, pos0)), routes.append(r.astype(np.int16)), tops.append(t.astype(np.int16))
        np.savez(os.path.join(out, f"ranks-{part}.npz"), hdr=np.array(hdr, dtype=np.int32), routes=np.concatenate(routes),
                 top=np.concatenate(tops))
        print(f"extract: {part} {len(hdr)} records, {sum(h[1] for h in hdr)} position-layers", flush=True)
    print(f"extract: recomputed top 6 = dumped routes at {agree[0]} of {agree[1]} position-layers ({100 * agree[0] / agree[1]:.3f}%)")


def prompts(d):
    """{name: [(pos0, [(routes [n,6], top [n,12]) per layer])...]} with the prompt's forwards, as moe_data.load splits them."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    segs = {}
    for part in {m["part"] for m in meta.values()}:
        z = np.load(os.path.join(d, f"ranks-{part}.npz"))
        hdr, routes, top = z["hdr"], z["routes"], z["top"]
        off = np.concatenate([[0], np.cumsum(hdr[:, 1])])
        ss = []
        for i, (il, n, pos0) in enumerate(hdr):
            if il == 0:
                if pos0 == 0:
                    ss.append([])
                ss[-1].append((int(pos0), []))
            ss[-1][-1][1].append((routes[off[i]:off[i + 1]], top[off[i]:off[i + 1]]))
        segs[part] = ss
    out = {}
    for name, m in meta.items():
        ss = segs[m["part"]]
        fwd = ss[m["order"]] if m["order"] < len(ss) else []
        if len(fwd) != (m["nprompt"] + 7) // 8 + len(m["acc"]) or any(len(f[1]) != L for f in fwd):
            print(f"replay: {name} incomplete, skipped", flush=True)
            continue
        out[name] = (m, fwd)
    return out


def shape(s):
    if s == "hard":
        return None
    rho, k, comb = re.fullmatch(r"r([\d.]+)k(\d+)(max|sum)", s).groups()
    return float(rho), int(k), comb


def build(m, fwd, shapes):
    npre = (m["nprompt"] + 7) // 8
    seq, gen = [], 0
    for fi, (pos0, layers) in enumerate(fwd):
        w, ntok = -1, 0
        if fi >= npre:
            ntok = m["acc"][fi - npre] + 1
            w = next((i for i in range(len(W) - 1) if W[i] <= gen < W[i + 1]), -1)
            gen += ntok
        for il, (r, t) in enumerate(layers):
            keys = sorted({il * E + int(e) for e in r.flatten()})
            routed = set(int(e) for e in r.flatten())
            soft = {}
            for name in shapes:
                sp = shape(name)
                if sp is None:
                    continue
                rho, k, comb = sp
                acc = {}
                for j in range(t.shape[0]):
                    for i in range(K, k):
                        e = int(t[j, i])
                        if e in routed:
                            continue
                        v = rho ** (i - K + 1)
                        acc[e] = max(acc.get(e, 0.0), v) if comb == "max" else acc.get(e, 0.0) + v
                soft[name] = (np.array([il * E + e for e in acc], dtype=np.int64), np.array(list(acc.values())))
            seq.append((w, ntok if il == 0 else 0, pos0, keys, soft))
    return seq


def replay(seq, slots, name, tail, half, tot):
    val = np.zeros(L * E)
    res = np.zeros(L * E, bool)
    last = np.full(L * E, -1.0)
    used = 0
    for t, (w, ntok, pos, keys, soft) in enumerate(seq):
        if w >= 0:
            tot[0][w] += ntok
        need = [k for k in keys if not res[k]]
        if need and used + len(need) > slots:
            over = used + len(need) - slots
            cand = np.where(res, val, np.inf)
            cand[keys] = np.inf
            rec = np.where(np.isfinite(cand), last, np.inf)
            old = np.argpartition(rec, tail + over - 1)[:tail + over]
            vic = old[np.argsort(cand[old], kind="stable")[:over]]
            res[vic] = False
            used -= over
        for k in need:
            if w >= 0:
                tot[1][w] += 1
            res[k] = True
            used += 1
        x = np.exp(pos / half)
        val[keys] += x
        last[keys] = t
        if name in soft:
            idx, v = soft[name]
            val[idx] += v * x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "replay"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--groups", nargs="+", default=[])
    ap.add_argument("--shapes", nargs="+", default=["hard", "r0.5k12max", "r0.35k12max", "r0.7k12max", "r0.5k12sum"])
    ap.add_argument("--slots", type=int, default=5941)
    ap.add_argument("--tail", type=int, default=1024)
    ap.add_argument("--half", type=float, default=128)
    a = ap.parse_args()
    if a.cmd == "extract":
        return extract(*a.dirs)
    ps = prompts(a.dirs[0])
    groups = [(g.split("=")[0], g.split("=")[1].split(",")) for g in a.groups]
    print(f"slots {a.slots}, tail {a.tail}, half {a.half}; misses per generated token, generated tokens "
          + " / ".join(f"{W[i]}-{W[i + 1] if W[i + 1] < 1 << 20 else 'end'}" for i in range(len(W) - 1)) + " / all >= 128", flush=True)
    seqs = {n: build(*ps[n], a.shapes) for _, names in groups for n in names if n in ps}
    base = {}
    for gname, names in groups:
        for s in a.shapes:
            tot = [[0] * (len(W) - 1), [0] * (len(W) - 1)]
            for n in names:
                if n in seqs:
                    replay(seqs[n], a.slots, s, a.tail, a.half, tot)
            v = [tot[1][i] / tot[0][i] if tot[0][i] else float("nan") for i in range(len(W) - 1)] + [sum(tot[1]) / max(sum(tot[0]), 1)]
            if s == "hard":
                base[gname] = v
            d = " | ".join(f"{100 * (x / y - 1):+.1f}%" for x, y in zip(v, base[gname])) if s != "hard" else ""
            print(f"{gname} {s}: " + " / ".join(f"{x:.2f}" for x in v) + (f"   ({d})" if d else ""), flush=True)


if __name__ == "__main__":
    main()
