"""Two numbers from an engine run's STBL_DUMP_MOE file (any model; core/moe_sched.cu and core/prefill.cu write it): records
{layer, n, pos} int32, routes [n][topk] int32, the routers' input [n][dim] BF16, one per (forward, MoE layer), the layer-wise
prefill's included.

1. Belady's lower bound on the expert reads: the routed experts replayed through a cache of --slots slots from empty, each
   (forward, layer) needing the union of its positions' experts resident at once; MIN (evict the resident expert used again
   furthest in the future, never one the step needs) against LRU. Misses counted in the decode forwards only (pos >=
   --prompt), as all / first use / used before, per generated token (--tokens) and per forward.
2. The next-layer prefetch guess by rank (core: the next layer's router on this layer's FFN input): for every decode position
   and MoE layer l < the last, the experts ranked 1..--ranks by layer l+1's router (with its selection bias) on layer l's
   router input, and how often the rank-r guess is among layer l+1's routed experts at that position. Needs the checkpoint's
   router weights (--router / --bias name patterns, {} = the layer) and the score function (--score sigmoid | sqrtsoftplus;
   selection on score + bias).

usage: route_bound.py DUMP --topk K --dim D --slots C --prompt P --tokens T [--ckpt DIR --router PAT --bias PAT --score F]
"""
import argparse
import collections
import glob
import heapq
import json
import os
import struct

import numpy as np


def records(path, K, D):
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                return
            il, n, pos = struct.unpack("<3i", h)
            r = np.frombuffer(f.read(4 * n * K), dtype=np.int32).reshape(n, K)
            x = np.frombuffer(f.read(2 * n * D), dtype=np.uint16).reshape(n, D)
            yield il, n, pos, r, x


def bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


class Ckpt:
    def __init__(self, d):
        self.where = {}
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            for k, v in h.items():
                if k != "__metadata__":
                    self.where[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])

    def get(self, name):
        p, off, nb, dt, shape = self.where[name]
        raw = np.fromfile(p, dtype=np.uint8, count=nb, offset=off)
        if dt == "BF16":
            return bf16(raw.view(np.uint16)).reshape(shape)
        if dt == "F32":
            return raw.view(np.float32).reshape(shape)
        raise SystemExit(f"{name}: dtype {dt} not handled")


def belady(steps, C, decode_from):
    """steps: [(decode?, keys)]; returns (misses, first-use misses) in decode steps for MIN and for LRU."""
    nxt = [None] * len(steps)
    last = {}
    for t in range(len(steps) - 1, -1, -1):
        nxt[t] = {k: last.get(k, 1 << 60) for k in steps[t][1]}
        for k in steps[t][1]:
            last[k] = t
    out = {}
    for policy in ("min", "lru"):
        res, heap, seen, stamp = {}, [], set(), {}
        miss = first = 0
        for t, (dec, keys) in enumerate(steps):
            for k in keys:
                if k not in res:
                    if dec:
                        miss += 1
                        first += k not in seen
                    seen.add(k)
                res[k] = nxt[t][k] if policy == "min" else -t  # value: next use (MIN evicts the largest) / -last use (LRU)
                heapq.heappush(heap, (-res[k], k))
            while len(res) > C:
                v, k = heapq.heappop(heap)
                if k in res and res[k] == -v and k not in keys:
                    del res[k]
                elif k in keys and k in res and res[k] == -v:
                    stamp.setdefault(t, []).append((v, k))
            for item in stamp.pop(t, []):
                heapq.heappush(heap, item)
        out[policy] = (miss, first)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--topk", type=int, required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--slots", type=int, required=True)
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--router", default="model.layers.{}.mlp.gate.weight")
    ap.add_argument("--bias", default="model.layers.{}.mlp.gate.e_score_correction_bias")
    ap.add_argument("--score", default="sigmoid", choices=["sigmoid", "sqrtsoftplus"])
    ap.add_argument("--ranks", type=int, default=32)
    ap.add_argument("--steps-out", default="", help="write the (forward, layer) key sets for sim/cache_replay")
    a = ap.parse_args()
    K, D = a.topk, a.dim
    steps, fwd = [], 0
    pred_in = collections.defaultdict(list)  # layer -> [(pos, x [D] uint16)] decode rows
    routed = {}  # (layer, pos) -> set
    prev = None
    for il, n, pos, r, x in records(a.dump, K, D):
        dec = pos >= a.prompt and n <= 8  # the decode forwards (a layer-wise prefill pass has more positions: later turns' too)
        steps.append((dec, {(il, int(e)) for e in np.unique(r)}))
        if dec:
            if prev is None or il <= prev:
                fwd += 1
            prev = il
            for j in range(n):
                routed[(fwd, il, pos + j)] = set(r[j].tolist())  # within the forward (a draft position may be verified again)
                pred_in[il].append(((fwd, pos + j), x[j]))
    if a.steps_out:  # the (forward, layer) steps for sim/cache_replay: "D|P n_keys key ..." per line, key = layer * 65536 + expert
        with open(a.steps_out, "w") as f:
            for dec, keys in steps:
                f.write(("D " if dec else "P ") + str(len(keys)) + " " + " ".join(str(l * 65536 + e) for l, e in sorted(keys)) + "\n")
    out = belady(steps, a.slots, a.prompt)
    for p, (m, f) in out.items():
        print(f"{p.upper()} {a.slots} slots: decode misses {m} ({m / a.tokens:.1f} per generated token, {m / max(fwd, 1):.1f} per forward), "
              f"first use {f} ({f / a.tokens:.1f} per token), used before {m - f} ({(m - f) / a.tokens:.1f} per token)")
    print(f"decode forwards {fwd}, generated tokens {a.tokens}")
    if not a.ckpt:
        return
    ck = Ckpt(a.ckpt)
    layers = sorted(pred_in)
    hit, tot = np.zeros(a.ranks), 0
    for il in layers:
        if il + 1 not in pred_in:
            continue
        W, b = ck.get(a.router.format(il + 1)), ck.get(a.bias.format(il + 1))
        rows = pred_in[il]
        X = bf16(np.stack([x for _, x in rows]))
        z = X @ W.T
        s = 1 / (1 + np.exp(-z)) if a.score == "sigmoid" else np.sqrt(np.logaddexp(0, z))
        top = np.argsort(-(s + b), axis=1)[:, :a.ranks]
        for (pos, _), t in zip(rows, top):
            got = routed.get((pos[0], il + 1, pos[1]))
            if got is None:
                continue
            tot += 1
            hit += np.array([e in got for e in t])
    print(f"next-layer guess by rank ({tot} positions x layers; layer l+1's router on layer l's FFN input):")
    print("  " + "  ".join(f"{r + 1}: {hit[r] / max(tot, 1):.0%}" for r in range(a.ranks)))
    print(f"  top {K} cover {hit[:K].sum() / max(tot * K, 1):.1%} of the routed experts")


if __name__ == "__main__":
    main()
