"""Expert cache replacement policies on long outputs: LRU against Belady (evict the expert used again
furthest in the future), by windows of the generation.

usage: policy_eval.py DATADIR [--slots 4929 ...]   (CPU; collect_moe.py output)
Each prompt replays from an empty cache; every (forward, layer) needs the union of its positions' experts
resident at once. Misses per generated token by window (generated tokens per verify forward = accepted
drafts + 1), split into first use and used before.
"""
import argparse
import heapq
from collections import OrderedDict

from moe_data import L, load

WINDOWS = (0, 128, 256, 512, 1024, 1 << 30)


def accesses(p):
    """[(window or -1 for the prefill, generated tokens, keys)] per (forward, layer)."""
    npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
    seq, gen = [], 0
    for fi, fwd in enumerate(p["fwd"]):
        w, ntok = -1, 0
        if fi >= npre:
            w = next(i for i in range(len(WINDOWS) - 1) if WINDOWS[i] <= gen < WINDOWS[i + 1])
            ntok = p["meta"]["passes"][fi - npre][2] + 1
            gen += ntok
        for il in range(L):
            seq.append((w, ntok if il == 0 else 0, {il << 16 | e for e in fwd[il][0].flatten().tolist()}))
    return seq


def replay(seq, slots, policy, tot):
    nxt = []
    if policy == "belady":
        last = {}
        for t in range(len(seq) - 1, -1, -1):
            nxt.append({k: last.get(k, 1 << 60) for k in seq[t][2]})
            for k in seq[t][2]:
                last[k] = t
        nxt.reverse()
    res, seen, heap = OrderedDict(), set(), []
    for t, (w, ntok, keys) in enumerate(seq):
        if w >= 0:
            tot["tokens"][w] += ntok
        for k in keys:
            if k in res:
                res.move_to_end(k)
                continue
            if w >= 0:
                tot["evicted" if k in seen else "first"][w] += 1
            if len(res) >= slots:
                if policy == "lru":
                    v = next(x for x in res if x not in keys)
                else:
                    while True:
                        d, v = heapq.heappop(heap)
                        if v in res and v not in keys and -d == res[v]:
                            break
                del res[v]
            res[k] = None
            seen.add(k)
        if policy == "belady":
            for k in keys:
                res[k] = nxt[t][k]
                heapq.heappush(heap, (-nxt[t][k], k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--slots", type=int, nargs="+", default=[4929])
    a = ap.parse_args()
    data = load(a.data, with_x=False)
    seqs = [accesses(p) for p in data]
    nw = len(WINDOWS) - 1
    print(f"{len(data)} prompts, each from an empty cache", flush=True)
    for s in a.slots:
        for policy in ("lru", "belady"):
            tot = {"first": [0] * nw, "evicted": [0] * nw, "tokens": [0] * nw}
            for seq in seqs:
                replay(seq, s, policy, tot)
            parts = [f"{WINDOWS[i]}-{min(WINDOWS[i + 1], 99999)}: first {tot['first'][i] / t:.1f} used before "
                     f"{tot['evicted'][i] / t:.1f}" for i in range(nw) if (t := tot["tokens"][i])]
            print(f"slots {s} {policy}: misses/token by generated tokens | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
