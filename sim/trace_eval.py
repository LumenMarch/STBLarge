"""Timeline of expert reads from STBL_TRACE: what each routed expert was when the GPU needed it, and when.

usage: trace_eval.py TRACE [--tokens N]   (N generated tokens, for per-token figures)
Per need of an uncached-or-prefetched expert (events H A I T M at routing time): A landed in time (slack =
need - landed), I still reading (late by = landed - need; lead = need - issued), T issued but not started,
M never issued. GPU waits: X - W per layer, split by whether the layer had M / T, only I, or nothing
missing. Prefetches issued (P) that were never needed by their layer are counted as unused.
"""
import argparse
import statistics
from collections import defaultdict


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--tokens", type=int, default=0)
    a = ap.parse_args()
    ev = [l.split() for l in open(a.trace)]
    ev = [(float(t), k, int(lay), int(e)) for t, k, lay, e in ev]
    issued, landed = {}, {}
    count = defaultdict(int)
    slack, late, lead_late, lead_ok = [], [], [], []
    waits = defaultdict(float)
    layer_kind = {}
    w_start = None
    needed = set()
    for t, k, lay, e in ev:
        key = (lay, e)
        if k == "P":
            issued[key] = t
        elif k == "L":
            landed[key] = t
        elif k in "HAITM":
            count[k] += 1
            needed.add(key)
            if k == "A":
                slack.append(t - landed.get(key, t))
            elif k == "I":
                lead_late.append(t - issued.get(key, t))
                late.append(key)
            if k in "TM":
                layer_kind[lay] = "miss"
            elif k == "I" and layer_kind.get(lay) != "miss":
                layer_kind[lay] = "late"
            if k == "A" and key in issued:
                lead_ok.append(t - issued[key])
            issued.pop(key, None) if k in "AIT" else None
        elif k == "W":
            w_start = t
        elif k == "X" and w_start is not None:
            waits[layer_kind.get(lay, "none")] += t - w_start
            layer_kind.pop(lay, None)
            w_start = None
    late_by = []
    need_t = {}
    for t, k, lay, e in ev:
        if k == "I":
            need_t[(lay, e)] = t
        if k == "L" and (lay, e) in need_t:
            late_by.append(t - need_t.pop((lay, e)))
    unused = sum(1 for _ in issued)
    n = max(a.tokens, 1)
    per = lambda x: x / n if a.tokens else x
    print(f"needs per {'token' if a.tokens else 'run'}: cached {per(count['H']):.1f}, prefetched in time {per(count['A']):.1f}, "
          f"prefetch still reading {per(count['I']):.1f}, prefetch not started {per(count['T']):.1f}, missed {per(count['M']):.1f}; "
          f"prefetches never needed {per(unused):.1f}")
    print(f"in time: slack median {pct(slack, .5):.1f} ms, p10 {pct(slack, .1):.1f}; issued {pct(lead_ok, .5):.1f} ms before the need (median)")
    print(f"still reading: late by median {pct(late_by, .5):.2f} ms, p90 {pct(late_by, .9):.2f}; issued {pct(lead_late, .5):.1f} ms before the need (median)")
    tot = sum(waits.values())
    print(f"GPU waiting for reads: {per(tot):.1f} ms ({'per token' if a.tokens else 'total'}): layers with misses {per(waits['miss']):.1f}, "
          f"only late prefetches {per(waits['late']):.1f}, nothing missing {per(waits['none']):.1f}")


if __name__ == "__main__":
    main()
