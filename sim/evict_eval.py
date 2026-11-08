"""How recently were the missed experts evicted (STBL_TRACE with V events): the bound on what protecting guessed experts
from eviction can save. For every demand miss (M, T) in a verify cycle, the last eviction (V) of that expert before it:
within the two layers before its layer's routing (what an L+1 / L+2 guess could have protected), earlier in the same
cycle, in the last 1 / 4 / 16 cycles, older, or never evicted (first use in the run).

usage: evict_eval.py TRACE [TRACE ...]   (each next to its run.py log NAME.log, for the prompt length)
"""
import bisect
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from ssd_idle import prompt_len  # noqa: E402


def main():
    for path in sys.argv[1:]:
        P = prompt_len(path)
        ev = sorted((float(t), k, int(a), int(b)) for t, k, a, b in (l.split() for l in open(path)))
        fstarts = [t for t, k, _, b in ev if k == "F"]
        last_v = {}
        R = {}
        verify, cyc = False, 0
        out = defaultdict(int)
        for t, k, a, b in ev:
            if k == "F":
                verify, R = b >= P, {}
                cyc += verify
            elif k == "R":
                R.setdefault(a, t)
            elif k == "V":
                last_v[(a, b)] = t
            elif k in "MT" and verify:
                v = last_v.get((a, b))
                if v is None:
                    out["never evicted"] += 1
                    continue
                f_now = bisect.bisect_right(fstarts, t) - 1
                f_v = bisect.bisect_right(fstarts, v) - 1
                lo = R.get(a - 2, R.get(a - 1, R.get(a, t)))
                if v >= lo:
                    out["in the 2 layers before"] += 1
                elif f_v == f_now:
                    out["earlier in the same forward"] += 1
                elif f_now - f_v <= 1:
                    out["1 cycle back"] += 1
                elif f_now - f_v <= 4:
                    out["<=4 cycles back"] += 1
                elif f_now - f_v <= 16:
                    out["<=16 cycles back"] += 1
                else:
                    out["older"] += 1
        tot = max(sum(out.values()), 1)
        C = max(cyc, 1)
        print(f"{os.path.basename(path)}: {tot / C:.1f} demand misses per verify cycle; last evicted: " + ", ".join(
            f"{k} {v / C:.2f} ({v / tot:.0%})" for k, v in out.items()))


if __name__ == "__main__":
    main()
