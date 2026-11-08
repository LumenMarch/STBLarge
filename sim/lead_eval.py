"""Lead time of the expert prefetches in an STBL_TRACE timeline, and what one more layer of lead would buy.

usage: lead_eval.py TRACE [TRACE ...]   (each next to its run.py log NAME.log: prompt length, generated tokens)
Per routed expert that had been prefetched (A landed in time, I still reading, T queued but not started when its layer
routed): issue -> need (P to the need event at routing) and land -> need (L; negative = landed after the need). For I
and T, one layer earlier = the time between the previous layer's routing and this one's in the same forward: an I
whose landing came later than the need by less than that would have been in time had it been issued (and read) that
much earlier; a T is counted as in time when its would-be lead (issue -> need + one layer) reaches its own read time
(the median issue -> land of the prefetches that did start). Verify forwards only (positions after the prompt).
"""
import os
import re
import statistics
import sys


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def run_info(trace):
    log = os.path.splitext(trace)[0] + ".log"
    P, toks = 0, 0
    for line in open(log, errors="replace"):
        m = re.search(r"prompt (\d+) tokens", line)
        if m:
            P = int(m.group(1))
        if line.startswith("stbl: step "):
            toks += 1
    return P, max(toks - 1, 1)


def main():
    for path in sys.argv[1:]:
        P, toks = run_info(path)
        ev = [l.split() for l in open(path)]
        ev = [(float(t), k, int(a), int(b)) for t, k, a, b in ev]
        issued, landed = {}, {}
        verify, rt = False, {}
        needs = []  # (kind, need, issue, layer gap, key)
        for t, k, lay, e in ev:
            key = (lay, e)
            if k == "F":
                verify, rt = e >= P, {}
            elif k == "R":
                rt.setdefault(lay, t)
            elif k == "P":
                issued[key] = t
                landed.pop(key, None)
            elif k == "L":
                landed[key] = t
            elif k in "AIT" and verify:
                gap = rt[lay] - rt[lay - 1] if lay - 1 in rt and lay in rt else None
                needs.append([k, t, issued.get(key), gap, key, landed.get(key)])
        # landings after the need (I)
        pending = {}
        for i, nd in enumerate(needs):
            if nd[0] == "I":
                pending.setdefault(nd[4], []).append(i)
        for t, k, lay, e in ev:
            if k == "L" and (lay, e) in pending:
                for i in pending[(lay, e)]:
                    if needs[i][5] is None and t >= needs[i][1]:
                        needs[i][5] = t
        read_t = [nd[5] - nd[2] for nd in needs if nd[0] in "AI" and nd[2] is not None and nd[5] is not None]
        rmed = statistics.median(read_t) if read_t else float("nan")
        cnt = {k: sum(nd[0] == k for nd in needs) for k in "AIT"}
        lead = {k: [nd[1] - nd[2] for nd in needs if nd[0] == k and nd[2] is not None] for k in "AIT"}
        land = [nd[1] - nd[5] for nd in needs if nd[0] in "AI" and nd[5] is not None]
        gaps = [nd[3] for nd in needs if nd[3] is not None]
        more_i = sum(1 for nd in needs if nd[0] == "I" and nd[5] is not None and nd[3] is not None and nd[5] - nd[1] <= nd[3])
        more_t = sum(1 for nd in needs if nd[0] == "T" and nd[2] is not None and nd[3] is not None and nd[1] - nd[2] + nd[3] >= rmed)
        print(f"{os.path.basename(path)} ({toks} tokens): routed prefetches per token: landed in time {cnt['A'] / toks:.2f}, "
              f"still reading {cnt['I'] / toks:.2f}, not started {cnt['T'] / toks:.2f}")
        print(f"  issue -> need (ms) p10 / p50 / p90: in time {pct(lead['A'], .1):.2f} / {pct(lead['A'], .5):.2f} / {pct(lead['A'], .9):.2f}; "
              f"still reading {pct(lead['I'], .1):.2f} / {pct(lead['I'], .5):.2f} / {pct(lead['I'], .9):.2f}; "
              f"not started {pct(lead['T'], .1):.2f} / {pct(lead['T'], .5):.2f} / {pct(lead['T'], .9):.2f}")
        print(f"  land -> need (ms, negative = after the need) p10 / p50 / p90: {pct(land, .1):+.2f} / {pct(land, .5):+.2f} / "
              f"{pct(land, .9):+.2f}; issue -> land median {rmed:.2f}; one layer (routing to routing) median {pct(gaps, .5):.2f}")
        print(f"  one more layer of lead: still-reading in time {more_i / toks:.2f} / token ({more_i / max(cnt['I'], 1):.0%} of them), "
              f"not-started in time {more_t / toks:.2f} / token ({more_t / max(cnt['T'], 1):.0%})")


if __name__ == "__main__":
    main()
