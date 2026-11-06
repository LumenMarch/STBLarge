"""Warm-start and long-running-server estimates on routes1 (sim/stbl_cache.py replays, LRU, 4929 slots).

usage: warm_est.py   (CPU only; reads ~/research/stblarge/routes1-2026-11-05)
1) leave-one-prompt-out: cache preloaded with the other prompts' most used experts, vs empty;
2) the six runs served back to back by one process, cache kept between requests.
"""
import collections, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from collections import OrderedDict
from stbl_cache import accesses
D = os.path.expanduser("~/research/stblarge/routes1-2026-11-05")
tags = ["c-hashtable-64", "zh-essay-64", "chat-64", "math-64", "zh-essay-256", "chat-256"]
runs = {t: torch.load(f"{D}/{t}.pt") for t in tags}
seqs = {t: accesses(runs[t], f"{D}/{t}.i32") for t in tags}
def counts(ts):
    c = collections.Counter()
    for t in ts:
        for _, keys in seqs[t]:
            c.update(keys)
    return c
def lru(seq, slots, warm):
    res = OrderedDict((k, None) for k in reversed(warm[:slots]))  # hottest at the recent end
    miss = 0
    for gen, keys in seq:
        cur = set(keys)
        for k in keys:
            if k in res: res.move_to_end(k)
            else:
                if gen: miss += 1
                if len(res) >= slots:
                    v = next(x for x in res if x not in cur); del res[v]
                res[k] = None
    return miss
for t in tags:
    name = t.rsplit("-", 1)[0]
    prof = counts([u for u in tags if u.rsplit("-", 1)[0] != name])
    warm = [k for k, _ in prof.most_common()]
    toks = len(runs[t]["ids"]) - 1
    cold = lru(seqs[t], 4929, [])
    w = lru(seqs[t], 4929, warm)
    print(f"{t}: cold {cold / toks:.1f} -> warm {w / toks:.1f} misses/token (profile from {len(set(prof))} experts seen)", flush=True)
print("-- server: requests back to back, cache kept")
def lru_keep(order, slots):
    res = OrderedDict()
    for t in order:
        miss = 0
        for gen, keys in seqs[t]:
            cur = set(keys)
            for k in keys:
                if k in res: res.move_to_end(k)
                else:
                    if gen: miss += 1
                    if len(res) >= slots:
                        v = next(x for x in res if x not in cur); del res[v]
                    res[k] = None
        print(f"  {t}: {miss / (len(runs[t]['ids']) - 1):.1f} misses/token", flush=True)
lru_keep(["zh-essay-256", "chat-256", "c-hashtable-64", "zh-essay-64", "chat-64", "math-64"], 4929)
