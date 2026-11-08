"""--conf auto pricing ablation on an STBL_DRAFT_TOPK run (CPU): run.py's p = sigmoid(1.15 conf - 0.1) against logistics
over feature subsets of rerank_eval.conf_x, fitted leave-one-prompt-out on the prose prompts, at fixed verify costs.

usage: conf_ablate.py DIR"""
import sys

import torch

import rerank_eval as R

COLS = {"conf+1": [0, 1], "conf+1+margin": [0, 1, 2], "conf+1+margin+bias": [0, 1, 2, 3],
        "conf+1+q": [0, 1, 6, 7], "all": list(range(8))}
COSTS = [(13, 55, 28), (13, 80, 20), (13, 40, 35)]  # draft ms, verify a ms, s ms per position


def main():
    d = sys.argv[1]
    prose = ["en-story", "zh-essay", "chat", "en-essay", "zh-story", "en-chat"]
    runs = {n: R.load_run(d, n) for n in prose + ["c-hashtable", "py-lru"]}
    for cost in COSTS:
        print(f"\nverify cost: draft {cost[0]} ms, verify {cost[1]} + {cost[2]} ms x positions")
        for n, run in runs.items():
            run["cost"] = cost
        tot = {}
        for name, run in runs.items():
            r0 = R.conf_eval(run)
            row = [f"{name:12s} conf {r0[0]:.2f} tok/s {r0[1]:.2f} d/p ll {r0[2]:.3f}"]
            for tag, cols in COLS.items():
                others = [runs[n] for n in prose if n != name]
                w = R.fit_conf(others, cols)
                r1 = R.conf_eval(run, w, cols)
                row.append(f"{tag} {r1[0] / r0[0] - 1:+.1%} ({r1[1]:.2f} d/p, ll {r1[2]:.3f})")
                if name in prose:
                    tot[tag] = tot.get(tag, 0) + (r1[0] / r0[0] - 1) / len(prose)
            print("  " + " | ".join(row))
        print("  prose mean: " + ", ".join(f"{k} {v:+.2%}" for k, v in tot.items()))


if __name__ == "__main__":
    main()
