"""GPU time that expert reads landing during computation cost, from STBL_TRACE runs (with the piece events D / Q / G and
Y / Z / z): in each verify cycle, every layer that did not wait for reads (no W -> X wait over 0.05 ms) runs from its
routing R to the next layer's; its duration is fitted, with a constant per layer index, against the pieces whose reads
completed inside it (each then lands: copied or repacked into its slot) and the experts it routed (its own compute).
The slope per piece times the pieces per expert is the GPU time per landed expert. With STBL_PF_DEFER, a staged piece is
read (Z) and copied later (C): the copies are a third regressor, so that the read's and the copy's shares come apart.

usage: land_cost.py TRACE [TRACE ...]   (each next to its run.py log NAME.log, for the prompt length; one fit per file)
"""
import os
import re
import sys
from collections import defaultdict

import numpy as np

PIECES_PER_EXPERT = 9  # 2 MiB code pieces: gate, up and down 3 each


def prompt_len(trace):
    for line in open(os.path.splitext(trace)[0] + ".log", errors="replace"):
        m = re.search(r"prompt (\d+) tokens", line)
        if m:
            return int(m.group(1))
    return 0


def samples(path):
    P = prompt_len(path)
    ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(path)))
    fwd = [i for i, x in enumerate(ev) if x[1] == "F"]
    out = []  # (layer, ms, landed pieces, routed experts, staged copies)
    for j, i0 in enumerate(fwd[:-1]):
        if ev[i0][3] < P:
            continue
        seg = ev[i0:fwd[j + 1]]
        R, W, X = {}, {}, {}
        routed = defaultdict(int)
        done, cop = [], []
        for t, k, lay, x in seg:
            if k == "R":
                R.setdefault(lay, t)
            elif k == "W":
                W.setdefault(lay, t)
            elif k == "X":
                X.setdefault(lay, t)
            elif k in "AITMH":
                routed[lay] += 1
            elif k in "YZzb":
                done.append(t)
            elif k == "C":
                cop.append(t)
        layers = sorted(R)
        for a, L in enumerate(layers[:-1]):
            w, x = W.get(L), X.get(L)
            if w is not None and x is not None and x - w > 0.05:
                continue
            t0, t1 = R[L], R[layers[a + 1]]
            out.append((L, t1 - t0, sum(1 for t in done if t0 <= t < t1), routed[L], sum(1 for t in cop if t0 <= t < t1)))
    return out


def fit(rows, name):
    if len(rows) < 50:
        print(f"{name}: too few layers ({len(rows)})")
        return
    L = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    staged = any(r[4] for r in rows)
    X = np.array([[r[2], r[3]] + ([r[4]] if staged else []) for r in rows], dtype=float)
    for l in np.unique(L):  # a constant per layer index: demean within it
        s = L == l
        y[s] -= y[s].mean()
        X[s] -= X[s].mean(0)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ b
    cov = np.linalg.inv(X.T @ X) * (res @ res) / max(len(y) - X.shape[1] - len(np.unique(L)), 1)
    se = np.sqrt(np.diag(cov))
    lp = np.array([r[2] for r in rows])
    print(f"{name}: {len(rows)} layers without a read wait, {np.mean([r[1] for r in rows]):.2f} ms each, "
          f"{lp.mean():.2f} pieces landed in each; per landed piece {b[0] * 1e3:.1f} +- {se[0] * 1e3:.1f} us "
          f"-> per expert ({PIECES_PER_EXPERT} pieces) {b[0] * PIECES_PER_EXPERT:.3f} +- {se[0] * PIECES_PER_EXPERT:.3f} ms; "
          f"per routed expert {b[1] * 1e3:.1f} us" +
          (f"; per staged copy {b[2] * 1e3:.1f} +- {se[2] * 1e3:.1f} us ({np.mean([r[4] for r in rows]):.2f} per layer)" if staged else ""))


def main():
    for path in sys.argv[1:]:
        fit(samples(path), path)


if __name__ == "__main__":
    main()
