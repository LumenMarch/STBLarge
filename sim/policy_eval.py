"""Expert cache replacement policies on long outputs, against Belady (evict the expert used again furthest
in the future), by windows of the generation.

usage: policy_eval.py DATADIR [--slots 4929 ...] [--half 64 256 ...]   (CPU; collect_moe.py output)
Each prompt replays from an empty cache; every (forward, layer) needs the union of its positions' experts
resident at once. Misses per generated token by window (generated tokens per verify forward = accepted
drafts + 1), split into first use and used before. Policies (evict the lowest value among the resident
experts the forward does not need):
  lru       last use
  lru2      the use before the last (never used twice: last use - 1e9)
  lfu-H     uses, each weighted exp(position / H) (frequency decaying with half-life H ln 2 positions)
  tail-N    among the N least recently used, the lowest lfu-H (H from --half)
  admit-N   tail-N, and a needed expert whose lfu-H (this use counted) is below the victim it would evict is
            read for this forward only, not cached (admission control)
  score-H   the router scores sqrtsoftplus(W x) of every expert of the layer, summed over the forward's
            positions, weighted exp(position / H): soft use, also from the experts not picked
"""
import argparse
import heapq

import numpy as np
import torch
import torch.nn.functional as F

from moe_data import E, L, gates, load

WINDOWS = (0, 128, 256, 512, 1024, 1 << 30)


def accesses(p, g):
    """[(window or -1 for the prefill, generated tokens, position, layer, keys, scores [E] or None)] per (forward, layer)."""
    npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
    sc = None
    if g is not None:  # router scores, one matmul per layer over all of the prompt's positions
        sc = []
        for il in range(L):
            w, _ = g[il]
            s = torch.sqrt(F.softplus(torch.cat([f[il][1] for f in p["fwd"]]).float() @ w.T))
            sizes = [f[il][1].shape[0] for f in p["fwd"]]
            sc.append(torch.stack([c.sum(0) for c in s.split(sizes)]).double().numpy())
    seq, gen = [], 0
    for fi, fwd in enumerate(p["fwd"]):
        w, ntok = -1, 0
        if fi >= npre:
            w = next(i for i in range(len(WINDOWS) - 1) if WINDOWS[i] <= gen < WINDOWS[i + 1])
            ntok = p["meta"]["passes"][fi - npre][2] + 1
            gen += ntok
        for il in range(L):
            keys = sorted({il * E + e for e in fwd[il][0].flatten().tolist()})
            seq.append((w, ntok if il == 0 else 0, p["pos"][fi], il, keys, sc[il][fi] if sc is not None else None))
    return seq


def replay(seq, slots, policy, tot):
    kind, half = (policy.split("-") + ["0"])[:2]
    half = float(half)
    tail = 0
    if kind in ("tail", "admit"):
        tail, half = int(half), float(policy.split("-")[2])
        last = np.full(L * E, -1.0)
    nxt = []
    if kind == "belady":
        last = {}
        for t in range(len(seq) - 1, -1, -1):
            nxt.append({k: last.get(k, 1 << 60) for k in seq[t][4]})
            for k in seq[t][4]:
                last[k] = t
        nxt.reverse()
    val = np.zeros(L * E)
    last1 = np.full(L * E, -1e18)
    res = np.zeros(L * E, dtype=bool)
    seen = np.zeros(L * E, dtype=bool)
    heap, bval, used = [], {}, 0
    for t, (w, ntok, pos, il, keys, s) in enumerate(seq):
        if w >= 0:
            tot["tokens"][w] += ntok
        if kind == "score":
            val[il * E:(il + 1) * E] += s * np.exp(pos / half)
        need = [k for k in keys if not res[k]]
        bypass = set()
        if need and used + len(need) > slots:
            cand = np.where(res, val if kind != "belady" else 0.0, np.inf)
            cand[keys] = np.inf
            if kind == "belady":
                victims = []
                while len(victims) < used + len(need) - slots:
                    d, v = heapq.heappop(heap)
                    if res[v] and v not in keys and -d == bval[v] and v not in victims:
                        victims.append(v)
            elif kind in ("tail", "admit"):
                over = used + len(need) - slots
                rec = np.where(np.isfinite(cand), last, np.inf)
                old = np.argpartition(rec, tail + over - 1)[:tail + over]
                victims = old[np.argsort(cand[old], kind="stable")[:over]]
                if kind == "admit":  # a needed expert rarer than the victim it would evict is read but not cached
                    now = np.exp(pos / half)
                    for k2, v in zip(sorted(need, key=lambda q: val[q]), victims[::-1]):
                        if val[k2] + now < cand[v]:
                            bypass.add(k2)
                    victims = victims[:over - len(bypass)]
            else:
                victims = np.argpartition(cand, used + len(need) - slots - 1)[:used + len(need) - slots]
            res[victims] = False
            used -= len(victims)
        for k in need:
            if w >= 0:
                tot["evicted" if seen[k] else "first"][w] += 1
            seen[k] = True
            if k not in bypass:
                res[k] = True
                used += 1
        for k in keys:
            if kind == "lru":
                val[k] = t
            elif kind == "lru2":
                val[k] = last1[k] if last1[k] > -1e17 else t - 1e9
                last1[k] = t
            elif kind in ("lfu", "tail", "admit"):
                val[k] += np.exp(pos / half)
                if kind in ("tail", "admit"):
                    last[k] = t
            elif kind == "belady":
                bval[k] = nxt[t][k]
                heapq.heappush(heap, (-nxt[t][k], k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--slots", type=int, nargs="+", default=[4929])
    ap.add_argument("--half", type=float, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--policies", nargs="+", default=["lru", "lru2", "lfu", "score", "belady"])
    a = ap.parse_args()
    g = gates() if "score" in a.policies else None
    data = load(a.data, with_x=g is not None)
    seqs = [accesses(p, g) for p in data]
    del data
    nw = len(WINDOWS) - 1
    print(f"{len(seqs)} prompts, each from an empty cache", flush=True)
    for s in a.slots:
        for policy in a.policies:
            for h in a.half if policy in ("lfu", "score") or policy.startswith(("tail", "admit")) else [None]:
                name = f"{policy}-{h:g}" if h else policy
                tot = {"first": [0] * nw, "evicted": [0] * nw, "tokens": [0] * nw}
                for seq in seqs:
                    replay(seq, s, name, tot)
                parts = [f"{WINDOWS[i]}-{min(WINDOWS[i + 1], 99999)}: first {tot['first'][i] / t:.1f} used before "
                         f"{tot['evicted'][i] / t:.1f}" for i in range(nw) if (t := tot["tokens"][i])]
                print(f"slots {s} {name}: misses/token by generated tokens | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
