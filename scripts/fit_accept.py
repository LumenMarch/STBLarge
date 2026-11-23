"""Fits a draft head's acceptance curve for conf auto (core/drafter.h DraftCalib::mg_w) from STBL_CONF_LOG files of runs that
verified every draft (STBL_CONF_FORCE=i:<block> for every round i, so that which drafts were verified does not depend on the
curve being fitted). Any drafter: the log's k lines carry each draft's confidence (0 when the head has none) and margin (top 1 -
top 2 of the draft head's logits); the following K line the tokens kept of the round. Draft k of a round is a sample when the
drafts before it were all accepted (k <= kept - 1), labelled accepted when k < kept - 1:
    P(draft k accepted | the drafts before it accepted) = sigmoid(w0 conf + w1 + w2 margin)
(w0 fitted only when the confidences vary). Prints the per-draft acceptance, the fit, its log loss against the given current
values and a calibration table, and writes the fit as JSON.

usage: fit_accept.py OUT.json LOG [LOG ...] [--current w0,w1,w2]
"""
import argparse
import json
import math

import numpy as np


def samples(paths):
    C, M, Y, K = [], [], [], []
    for p in paths:
        drafts = []
        for line in open(p):
            t = line.split()
            if not t:
                continue
            if t[0] == "R":
                drafts = []
            elif t[0] == "k":  # k <k> <conf> <margin> <p> <tokens> <score>
                drafts.append((int(t[1]), float(t[2]), float(t[3])))
            elif t[0] == "K" and drafts:
                kept = int(t[1])
                for k, c, mg in drafts:
                    if k <= kept - 1:
                        C.append(c), M.append(mg), Y.append(1.0 if k < kept - 1 else 0.0), K.append(k)
                drafts = []
    return np.array(C), np.array(M), np.array(Y), np.array(K)


def fit(A, Y):  # Newton's method on the logistic log likelihood
    w = np.zeros(A.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-A @ w))
        H = (A * (p * (1 - p))[:, None]).T @ A + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, A.T @ (Y - p))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    return w


def loss(z, Y):
    p = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
    return float(-np.mean(Y * np.log(p) + (1 - Y) * np.log(1 - p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--current", default="", help="w0,w1,w2 of the drafter's DraftCalib now, for comparison")
    a = ap.parse_args()
    C, M, Y, K = samples(a.logs)
    if not len(Y):
        raise SystemExit("no verified drafts in the logs (were they run with STBL_CONF_FORCE and STBL_CONF_LOG?)")
    print(f"{len(Y)} drafts (each with the drafts before it accepted) from {len(a.logs)} logs")
    for k in range(int(K.max()) + 1):
        s = K == k
        if s.any():
            print(f"  draft {k + 1}: {s.sum()}, accepted {Y[s].mean():.3f}, margin median {np.median(M[s]):.2f}")
    use_conf = np.ptp(C) > 0
    A = np.stack([C, np.ones_like(M), M], 1) if use_conf else np.stack([np.ones_like(M), M], 1)
    w = fit(A, Y)
    w3 = [float(w[0]), float(w[1]), float(w[2])] if use_conf else [0.0, float(w[0]), float(w[1])]
    z = w3[0] * C + w3[1] + w3[2] * M
    print(f"fit: P = sigmoid({w3[0]:.4f} conf + {w3[1]:.4f} + {w3[2]:.4f} margin), log loss {loss(z, Y):.4f}")
    base = math.log(Y.mean() / (1 - Y.mean()))
    print(f"  a constant alone: log loss {loss(np.full_like(Y, base), Y):.4f}")
    if a.current:
        c = [float(x) for x in a.current.split(",")]
        print(f"  current {c}: log loss {loss(c[0] * C + c[1] + c[2] * M, Y):.4f}")
    for lo, hi in ((-1e9, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)):
        s = (M >= lo) & (M < hi)
        if s.any():
            print(f"  margin [{max(lo, 0):g}, {hi:g}): {s.sum()}, accepted {Y[s].mean():.3f}, fitted {np.mean(1 / (1 + np.exp(-z[s]))):.3f}")
    json.dump({"mg_w": w3, "drafts": int(len(Y)), "logs": a.logs}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
