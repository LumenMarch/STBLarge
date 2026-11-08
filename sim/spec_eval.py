"""The stall-time guess (STBL_SPEC_LOG) against the stale router: per forward and target layer t, the uncached experts
of t ranked by the probability that some position routes them (as attn_eval.py: softmax of 4 (score + bias) - 8 over
the uncached experts, p_j = min(1, 6 softmax), p = 1 - prod_j (1 - p_j)), B uncached reads per layer give precision
and coverage of the uncached routed experts. The uncached set is the engine's at guess time (before t's prefetches).

usage: spec_eval.py LOG [LOG ...]   (each LOG next to its run.py log: NAME.spec and NAME.log; CPU only)
stale: layer t's router on layer t - 1's FFN input; spec: layer t's router after its own front half on the stream
t - 1 gives without its missing experts; both: stale's top B/2, then spec's; hybrid: spec where t - 1 had missing
experts (only there is it computed while the GPU waits), else stale. Prefill forwards (positions before the prompt's
end) are skipped. Mode 3 records (groups "L+2 ...") are the guess two layers ahead: layer t's router on the guessed
FFN input of t - 1 (made while t - 2 waits) against t's router on t - 2's FFN input, both with t's uncached set then.
"""
import os
import re
import sys
from collections import defaultdict

import numpy as np

K, E = 6, 384
BUDGETS = (2, 4, 8)
KINDS = ("stale", "spec", "both", "hybrid")


def records(path):
    raw = np.fromfile(path, dtype=np.uint8)
    at = 0
    while at + 32 <= raw.size:
        t, n, pos, nmiss, _, mode = (int(v) for v in np.frombuffer(raw[at:at + 24], dtype=np.int32))
        wfrac, err = (float(v) for v in np.frombuffer(raw[at + 24:at + 32], dtype=np.float32))
        size = 32 + n * K * 4 + E + 2 * n * E * 4
        if at + size > raw.size:
            break
        o = at + 32
        routes = np.frombuffer(raw[o:o + n * K * 4], dtype=np.int32).reshape(n, K)
        o += n * K * 4
        cold = raw[o:o + E].astype(bool)
        o += E
        stale = np.frombuffer(raw[o:o + n * E * 4], dtype=np.float32).reshape(n, E)
        o += n * E * 4
        spec = np.frombuffer(raw[o:o + n * E * 4], dtype=np.float32).reshape(n, E)
        at += size
        yield dict(t=t, n=n, pos=pos, nmiss=nmiss, mode=mode, wfrac=wfrac, err=err, routes=routes, cold=cold,
                   stale=stale, spec=spec)


def rank(s, cold):
    """Uncached experts by the probability that some position routes them, most likely first."""
    z = 4 * s[:, cold].astype(np.float64) - 8
    z -= z.max(1, keepdims=True)
    q = np.exp(z)
    pj = np.minimum(1, 6 * q / q.sum(1, keepdims=True))
    p = 1 - np.prod(1 - pj, 0)
    ids = np.nonzero(cold)[0]
    return ids[np.argsort(-p, kind="stable")].tolist()


def prompt_len(spec_path):
    log = spec_path[:-5] + ".log"
    for line in open(log, errors="replace"):
        m = re.search(r"prompt (\d+) tokens", line)
        if m:
            return int(m.group(1))
    raise SystemExit(f"no prompt length in {log}")


def bucket(nmiss):
    return "0" if nmiss == 0 else "1" if nmiss == 1 else "2" if nmiss == 2 else "3-4" if nmiss <= 4 else "5+"


def main():
    paths = sys.argv[1:]
    # res[group][kind][budget] = [hits, reads]; want[group] = uncached routed
    res = defaultdict(lambda: {k: [[0, 0] for _ in BUDGETS] for k in KINDS})
    want_n = defaultdict(int)
    recs = defaultdict(int)
    wf, er = defaultdict(list), defaultdict(list)
    exact = [0, 0]
    for path in paths:
        name = os.path.basename(path)[:-5]
        P = prompt_len(path)
        for r in records(path):
            if r["pos"] < P:
                continue
            routes, cold = r["routes"], r["cold"]
            stall = r["nmiss"] > 0
            groups = ("all", name, "stall" if stall else "nostall", f"stall {bucket(r['nmiss'])}")
            if r["mode"] == 3:
                groups = tuple("L+2 " + g for g in groups)
            if stall and r["mode"] != 3:
                wf[name].append(r["wfrac"]), er[name].append(r["err"])
                wf["all"].append(r["wfrac"]), er["all"].append(r["err"])
            elif r["mode"] == 1 and not stall:  # the exact stream: the guess is the router's own top k
                exact[0] += 1
                exact[1] += all(set(np.argsort(-r["spec"][j], kind="stable")[:K].tolist()) == set(routes[j].tolist())
                                for j in range(r["n"]))
            for g in groups:
                recs[g] += 1
            want = {e for e in routes.flatten().tolist() if cold[e]}
            if not want:
                continue
            o_stale, o_spec = rank(r["stale"], cold), rank(r["spec"], cold)
            for g in groups:
                want_n[g] += len(want)
            for i, B in enumerate(BUDGETS):
                both = o_stale[: B // 2]
                both += [e for e in o_spec if e not in both][: B - len(both)]
                sel = {"stale": o_stale[:B], "spec": o_spec[:B], "both": both, "hybrid": o_spec[:B] if stall else o_stale[:B]}
                for k in KINDS:
                    h = len(want & set(sel[k]))
                    for g in groups:
                        res[g][k][i][0] += h
                        res[g][k][i][1] += B
    order = ["all", "stall", "nostall"] + [f"stall {b}" for b in ("1", "2", "3-4", "5+")] + \
            [os.path.basename(p)[:-5] for p in paths]
    order += ["L+2 " + g for g in order]
    print(f"spec on the exact stream (layers before without misses): top-{K} sets equal the routes in {exact[1]} / {exact[0]}")
    for g in order:
        if g not in recs:
            continue
        extra = ""
        if wf.get(g):
            extra = f", stall layers: cached weight share {np.mean(wf[g]):.0%}, approx sum rel. error {np.mean(er[g]):.2f}"
        print(f"== {g}: {recs[g]} layer-forwards, uncached routed {want_n[g]}{extra}")
        for k in KINDS:
            print(f"  {k:6s} uncached reads per layer " + "  ".join(
                f"B={B}: precision {h / max(n, 1):.0%} coverage {h / max(want_n[g], 1):.0%}"
                for B, (h, n) in zip(BUDGETS, res[g][k])), flush=True)


if __name__ == "__main__":
    main()
