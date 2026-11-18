"""Compare two generation results saved by ref/run_ref.py (.pt) or stbl/run.py (.npz) (greedy, same prompt).

usage: compare.py REF OTHER
Prints the prompt check, the first differing token, and per-step logit agreement over the shared
prefix: max |dlogit|, KL(ref || other) of the softmax, and the reference top-1 margin.
.npz files need numpy only; a .pt file needs torch (pip install -e ".[dev]").
"""
import sys

import numpy as np


def load(path):
    """A saved run: prompt_ids and ids (lists of ints), logits [token][vocab] (a float array)."""
    if path.endswith(".pt"):
        import torch
        d = torch.load(path)
        return {"prompt_ids": [int(x) for x in d["prompt_ids"]], "ids": [int(x) for x in d["ids"]],
                "logits": d["logits"].float().numpy()}
    d = np.load(path)
    return {"prompt_ids": d["prompt_ids"].tolist(), "ids": d["ids"].tolist(), "logits": d["logits"]}


def log_softmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def top2(x):
    return np.sort(np.partition(x, -2)[-2:])[::-1]


def main():
    ref, oth = load(sys.argv[1]), load(sys.argv[2])
    if ref["prompt_ids"] != oth["prompt_ids"]:
        sys.exit("prompts differ")
    a, b = ref["ids"], oth["ids"]
    n = min(len(a), len(b))
    div = next((i for i in range(n) if a[i] != b[i]), None)
    upto = n if div is None else div + 1
    worst_kl, worst_d = 0.0, 0.0
    for i in range(upto):
        la, lb = ref["logits"][i].astype(np.float64), oth["logits"][i].astype(np.float64)
        pa = log_softmax(la)
        kl = float((np.exp(pa) * (pa - log_softmax(lb))).sum())
        d = float(np.abs(la - lb).max())
        worst_kl, worst_d = max(worst_kl, kl), max(worst_d, d)
        if i < 3 or i == upto - 1:
            top = top2(la)
            print(f"  step {i}: max|dlogit| {d:.4f}  KL {kl:.2e}  ref margin {float(top[0] - top[1]):.3f}")
    if div is None:
        print(f"same {n} tokens; worst max|dlogit| {worst_d:.4f}, worst KL {worst_kl:.2e}")
    else:
        top = top2(ref["logits"][div])
        print(f"first difference at token {div} (ref margin {float(top[0] - top[1]):.3f}); "
              f"before it worst max|dlogit| {worst_d:.4f}, worst KL {worst_kl:.2e}")


if __name__ == "__main__":
    main()
