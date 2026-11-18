"""KL statistics of several runs against one reference run, over the shared greedy prefix.

usage: kl_stats.py REF_DIR RUN_DIR [RUN_DIR ...]   (each holds <prompt>.pt from run_ref.py or <prompt>.npz from stbl/run.py)
Per run: first differing token per prompt (with the reference top-1 margin there) and the median /
90th percentile / max KL(ref || run) over all steps before the first difference.
"""
import glob
import os
import sys

import numpy as np

from compare import load, log_softmax, top2


def saved(d, n):
    return next((p for p in (os.path.join(d, n + ".npz"), os.path.join(d, n + ".pt")) if os.path.exists(p)), None)


def main():
    ref_dir, runs = sys.argv[1], sys.argv[2:]
    names = sorted({os.path.splitext(os.path.basename(p))[0] for e in ("*.pt", "*.npz") for p in glob.glob(os.path.join(ref_dir, e))})
    for run in runs:
        kls, notes = [], []
        for n in names:
            p = saved(run, n)
            if p is None:
                continue
            a, b = load(saved(ref_dir, n)), load(p)
            m = min(len(a["ids"]), len(b["ids"]))
            div = next((i for i in range(m) if a["ids"][i] != b["ids"][i]), None)
            for i in range(m if div is None else div + 1):
                pa = log_softmax(a["logits"][i].astype(np.float64))
                kls.append(float((np.exp(pa) * (pa - log_softmax(b["logits"][i].astype(np.float64)))).sum()))
            if div is None:
                notes.append(f"{n}:同{m}")
            else:
                top = top2(a["logits"][div])
                notes.append(f"{n}:第{div}个分岔(领先{float(top[0] - top[1]):.2f})")
        k = np.array(kls)
        print(f"{run}\n  KL 中位 {np.median(k):.2e}  P90 {np.quantile(k, 0.9):.2e}  最大 {k.max():.2e}  共 {len(kls)} 步")
        print("  " + "  ".join(notes))


if __name__ == "__main__":
    main()
