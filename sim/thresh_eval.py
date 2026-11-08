"""Stale-router prefetch by probability against the engine's rank cap (STBL_SPEC_LOG records: per forward and layer the
stale scores of every position, the uncached set at guess time and the routes). The engine reads the uncached ones of
each position's top 8 (+ bias) merged by rank, capped at 8 entries (one position) or 12 (several); the probability
rule reads every uncached expert whose p = 1 - prod_j (1 - min(1, 6 softmax_j(4 (score + bias)))) over the uncached
experts reaches T, most likely first. Per verify forward: reads, hits (routed by some position) and precision, also
by the marginal reads (those the rule adds beyond a stricter T).

usage: thresh_eval.py SPEC [SPEC ...]   (STBL_SPEC_LOG files next to their run.py logs; CPU only)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from spec_eval import E, prompt_len, records  # noqa: E402

TS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)


def probs(s, cold):
    z = 4 * s[:, cold].astype(np.float64)
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    pj = np.minimum(1, 6 * q / q.sum(1, keepdims=True))
    p = np.zeros(E)
    p[cold] = 1 - np.prod(1 - pj, 0)
    return p


def engine_set(s, cold):
    n = s.shape[0]
    tops = [list(np.argsort(-s[j], kind="stable")[:8]) for j in range(n)]
    out = []
    for r in range(8):
        for j in range(n):
            if tops[j][r] not in out:
                out.append(tops[j][r])
    out = out[:8 if n == 1 else 12]
    return [e for e in out if cold[e]]


def main():
    for path in sys.argv[1:]:
        P = prompt_len(path)
        fw = set()
        eng = [0, 0]
        th = {T: [0, 0] for T in TS}
        for r in records(path):
            if r["pos"] < P or r["t"] == 0:
                continue
            fw.add(r["pos"])
            routed = set(int(e) for e in r["routes"].ravel())
            cold = r["cold"]
            g = engine_set(r["stale"], cold)
            eng[0] += len(g)
            eng[1] += sum(e in routed for e in g)
            p = probs(r["stale"], cold)
            for T in TS:
                sel = np.nonzero(p >= T)[0]
                th[T][0] += len(sel)
                th[T][1] += sum(int(e) in routed for e in sel)
        F = max(len(fw), 1)
        want = None
        print(f"{os.path.basename(path)}: {F} verify forwards; engine rank cap: reads {eng[0] / F:.1f}, hits {eng[1] / F:.1f} "
              f"({eng[1] / max(eng[0], 1):.0%})")
        prev = None
        for T in sorted(TS, reverse=True):
            n, h = th[T]
            marg = "" if prev is None else f", marginal {h - prev[1]} / {n - prev[0]} = {(h - prev[1]) / max(n - prev[0], 1):.0%}"
            print(f"  p >= {T:.2f}: reads {n / F:.1f}, hits {h / F:.1f} ({h / max(n, 1):.0%}){marg}")
            prev = (n, h)


if __name__ == "__main__":
    main()
