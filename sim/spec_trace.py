"""Verify-forward timing from an STBL_TRACE timeline (for the STBL_SPEC_PF A/B): per forward, the wall time (F to the
next draft start d), the host's waits for expert reads (sum of X - W over layers), and in the layers that waited
(X - W > 0.2 ms) the gap from the reads being in (X) to the next layer's routing (R): the missing experts, the sum and
the next layer's front half, which the stall-time guess may delay. With STBL_SPEC_PF: the host's time to queue the
guess (S) and when its prefetches went out (G) against the reads being in (X).

usage: spec_trace.py TRACE [TRACE ...]   (each next to its run.py log NAME.log, for the prompt length)
"""
import os
import re
import statistics
import sys


def prompt_len(trace):
    log = os.path.splitext(trace)[0] + ".log"
    for line in open(log, errors="replace"):
        m = re.search(r"prompt (\d+) tokens", line)
        if m:
            return int(m.group(1))
    return 0


def main():
    for path in sys.argv[1:]:
        P = prompt_len(path)
        ev = [l.split() for l in open(path)]
        ev = [(float(t), k, int(a), int(b)) for t, k, a, b in ev]
        fwds, cur = [], None
        for t, k, a, b in ev:
            if k == "F":
                cur = {"t0": t, "end": None, "w": {}, "x": {}, "r": {}, "s": {}, "g": {}} if b >= P else None
                if cur:
                    fwds.append(cur)
            elif cur is None:
                continue
            elif k == "d" and cur["end"] is None:
                cur["end"] = t
            elif k == "W":
                cur["w"][a] = t
            elif k == "X":
                cur["x"][a] = t
            elif k == "R":
                cur["r"].setdefault(a, t)
            elif k == "S":
                cur["s"][a] = b / 1000
            elif k == "G":
                cur["g"][a] = t
        wall, wait, gap, nstall, gaps = [], [], [], [], []
        for f in fwds:
            if f["end"] is None:
                continue
            wall.append(f["end"] - f["t0"])
            wait.append(sum(f["x"][l] - f["w"][l] for l in f["x"] if l in f["w"]))
            g = [f["r"][l + 1] - f["x"][l] for l in f["x"]
                 if l in f["w"] and f["x"][l] - f["w"][l] > 0.2 and l + 1 in f["r"]]
            gap.append(sum(g))
            nstall.append(len(g))
            gaps += g
        if not wall:
            print(f"{path}: no verify forwards")
            continue
        sq = [v for f in fwds for v in f["s"].values()]
        gx = sorted(f["g"][l] - f["x"][l] for f in fwds for l in f["g"] if l in f["x"])
        line = (f"{os.path.basename(path)}: {len(wall)} verify forwards; per forward wall {statistics.mean(wall):.1f} ms, "
                f"read wait {statistics.mean(wait):.1f} ms, stall layers {statistics.mean(nstall):.1f}, "
                f"X->next R there {statistics.mean(gaps) if gaps else 0:.2f} ms each ({statistics.mean(gap):.1f} ms per forward)")
        if sq and gx:
            line += (f"; guesses {len(sq) / len(wall):.1f} per forward, queued in {statistics.mean(sq):.2f} ms, issued at X "
                     f"{statistics.median(gx):+.2f} ms (median; p10 {gx[len(gx) // 10]:+.2f}, p90 {gx[len(gx) * 9 // 10]:+.2f})")
        print(line)


if __name__ == "__main__":
    main()
