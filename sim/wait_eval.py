"""Read wait per layer from STBL_TRACE: how long X - W takes for the number of demand-read experts (M / T
at that layer's routing), and how many prefetches were still reading when the wait began.

usage: wait_eval.py TRACE [TRACE ...]
A layer's wait W..X covers its demand reads and its late prefetches (I). In-flight prefetches at W: issued
(P) before W and landed (L) after it (cancelled ones, never landing, are not counted). The ideal is one
expert per 18.8 MB / 12.3 GB/s = 1.53 ms of SSD time.
"""
import argparse
import bisect
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    a = ap.parse_args()
    groups = defaultdict(list)
    for path in a.traces:
        ev = [(float(t), k, int(lay), int(e)) for t, k, lay, e in (l.split() for l in open(path))]
        issued, spans = {}, []
        for t, k, lay, e in ev:
            if k == "P":
                issued[(lay, e)] = t
            elif k == "L" and (lay, e) in issued:
                spans.append((issued.pop((lay, e)), t))
        starts = sorted(spans)
        dem = late = 0
        w0 = None
        for t, k, lay, e in ev:
            if k in "MT":
                dem += 1
            elif k == "I":
                late += 1
            elif k == "W":
                w0 = t
            elif k == "X" and w0 is not None:
                i = bisect.bisect_left(starts, (w0, -1.0))
                infl = sum(1 for s, l in starts[max(0, i - 400):i] if l > w0)
                if dem or late:
                    groups[(min(dem, 4), 0 if infl == 0 else 1 if infl <= 4 else 2 if infl <= 12 else 3, late > 0)].append(t - w0)
                dem = late = 0
                w0 = None
    names = ["none", "1-4", "5-12", ">12"]
    print("demand experts | prefetches reading at W | late prefetch too | layers | wait median / mean ms | per demand expert")
    for key in sorted(groups):
        d, f, lt = key
        v = groups[key]
        if len(v) < 20:
            continue
        print(f"{d if d < 4 else '4+':>3} | {names[f]:>5} | {'yes' if lt else 'no ':>3} | {len(v):6d} | {statistics.median(v):5.2f} / "
              f"{statistics.fmean(v):5.2f} | {statistics.fmean(v) / d if d else float('nan'):.2f}")


if __name__ == "__main__":
    main()
