"""The stall-time guess's variants (STBL_SPEC_LOG with STBL_SPEC_LITE_LOG=1) against the full guess and the stale router,
ranked as the engine ranks them (spec_rank: each position's top 16 by score + bias, interleaved by rank, the uncached
ones kept): coverage and precision of layer t's uncached routed experts with the first B reads, in the layers where t - 1
had missing experts (the only ones the engine guesses in). Prefill forwards are skipped.

usage: lite_eval.py LOG [LOG ...]   (each NAME.spec next to its run.py log NAME.log; CPU only)
modes: 1 full guess, 11 no attention (STBL_SPEC_LITE=1), 12 the last kept position's attention output (=2); stale: the
stale-router scores of the mode-1 records.
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec_eval import K, E, prompt_len, records  # noqa: E402

BUDGETS = (2, 4, 8)
KINDS = {"stale": "stale (old router)", 1: "full guess", 11: "lite 1: no attention", 12: "lite 2: last kept attention"}


def rank(s, cold, k=16):
    top = np.argsort(-s, axis=1, kind="stable")[:, :k]
    out = []
    for r in range(k):
        for j in range(s.shape[0]):
            e = int(top[j, r])
            if cold[e] and e not in out:
                out.append(e)
    return out


def main():
    res = defaultdict(lambda: defaultdict(lambda: [[0, 0] for _ in BUDGETS]))  # group -> kind -> budget -> [hits, reads]
    want_n, recs = defaultdict(int), defaultdict(int)
    top1 = defaultdict(lambda: defaultdict(int))  # group -> kind -> positions whose top 1 equals the router's
    pos_n = defaultdict(int)
    for path in sys.argv[1:]:
        name = os.path.basename(path)[:-5]
        P = prompt_len(path)
        for r in records(path):
            if r["pos"] < P or r["nmiss"] == 0 or r["mode"] not in (1, 11, 12):
                continue
            kinds = [r["mode"]] + (["stale"] if r["mode"] == 1 else [])
            want = {e for e in r["routes"].flatten().tolist() if r["cold"][e]}
            for g in ("all", name):
                if r["mode"] == 1:
                    recs[g] += 1
                    want_n[g] += len(want)
                    pos_n[g] += r["n"]
                for kd in kinds:
                    s = r["stale"] if kd == "stale" else r["spec"]
                    top1[g][kd] += int(sum(int(np.argmax(s[j])) == int(r["routes"][j][0]) for j in range(r["n"])))
                    if not want:
                        continue
                    o = rank(s, r["cold"])
                    for i, B in enumerate(BUDGETS):
                        res[g][kd][i][0] += len(want & set(o[:B]))
                        res[g][kd][i][1] += B
    groups = ["all"] + sorted(g for g in recs if g != "all")
    for g in groups:
        print(f"== {g}: {recs[g]} stall layer-forwards, {pos_n[g]} positions, uncached routed {want_n[g]}")
        for kd, label in KINDS.items():
            if kd not in res[g]:
                continue
            cov = "  ".join(f"B={B}: cov {h / max(want_n[g], 1):.1%} prec {h / max(n, 1):.0%}" for B, (h, n) in zip(BUDGETS, res[g][kd]))
            print(f"  {label:30s} {cov}  top1 {top1[g][kd] / max(pos_n[g], 1):.1%}", flush=True)


if __name__ == "__main__":
    main()
