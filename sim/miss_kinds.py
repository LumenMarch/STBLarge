"""What the expert misses of long outputs are: first use, or used before and evicted (LRU replay).

usage: miss_kinds.py DATADIR [--slots 4929] [--server]   (CPU; collect_moe.py output)
Every (forward, layer) needs the union of its positions' experts resident; a missing one is "first" when
this cache has never held it and "evicted" otherwise. Prompts replay from an empty cache each, or with
--server back to back in name order with the cache kept. Misses per generated token by windows of the
generation (generated tokens per verify forward = accepted drafts + 1); the prefill's misses are reported
separately.
"""
import argparse
from collections import OrderedDict

from moe_data import L, load

WINDOWS = (0, 128, 256, 512, 1024, 1 << 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--slots", type=int, default=4929)
    ap.add_argument("--server", action="store_true")
    a = ap.parse_args()
    data = sorted(load(a.data), key=lambda p: p["name"])
    nw = len(WINDOWS) - 1
    tot = {"first": [0] * nw, "evicted": [0] * nw, "tokens": [0] * nw}
    pre = {"first": 0, "evicted": 0, "tokens": 0}
    cache, seen = OrderedDict(), set()
    for p in data:
        if not a.server:
            cache, seen = OrderedDict(), set()
        npre = (len(p["meta"]["prompt_ids"]) + 7) // 8
        passes = p["meta"]["passes"]
        gen = 0
        pre["tokens"] += len(p["meta"]["prompt_ids"])
        for fi, fwd in enumerate(p["fwd"]):
            if fi >= npre:
                w = next(i for i in range(nw) if WINDOWS[i] <= gen < WINDOWS[i + 1])
                ntok = passes[fi - npre][2] + 1
                gen += ntok
                tot["tokens"][w] += ntok
            for il in range(L):
                for e in set(fwd[il][0].flatten().tolist()):
                    k = (il, e)
                    if k in cache:
                        cache.move_to_end(k)
                        continue
                    kind = "evicted" if k in seen else "first"
                    if fi >= npre:
                        tot[kind][w] += 1
                    else:
                        pre[kind] += 1
                    if len(cache) >= a.slots:
                        cache.popitem(last=False)
                    cache[k] = None
                    seen.add(k)
    mode = "server (cache kept across prompts)" if a.server else "each prompt from an empty cache"
    print(f"{len(data)} prompts, {a.slots} slots, {mode}")
    print(f"prefill: {pre['tokens']} tokens, misses first {pre['first']}, evicted {pre['evicted']}")
    for i in range(nw):
        t = tot["tokens"][i]
        if t:
            print(f"generated tokens {WINDOWS[i]}-{min(WINDOWS[i + 1], 99999)}: {t} tokens, misses/token first "
                  f"{tot['first'][i] / t:.1f}, evicted {tot['evicted'][i] / t:.1f}", flush=True)


if __name__ == "__main__":
    main()
