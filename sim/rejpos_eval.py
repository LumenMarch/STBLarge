"""Same-position guess for the next verify forward: when a verify forward rejects a draft, the next forward's first
position p was already computed (with the rejected draft token). Per layer t of the next forward, the uncached experts
ranked by that earlier computation's layer-t scores (stale router: t's router on t-1's FFN input, as logged) are read
during the draft window; B reads per layer over the first T layers give precision and coverage of the next forward's
uncached routed experts (all positions, and position 0 alone), next to the adjacent position (the last accepted one,
p - 1, computed in the earlier forward) and the stale router of the next forward itself (the existing L+1 prefetch).

usage: rejpos_eval.py SPEC [SPEC ...]   (STBL_SPEC_LOG files next to their run.py logs; CPU only)
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from spec_eval import E, prompt_len, rank, records  # noqa: E402

BUDGETS = (2, 4, 8)
SPANS = (4, 10, 40)


def main():
    tot = defaultdict(lambda: [0, 0, 0])  # (kind, span, B) -> hits all, hits pos0, reads
    want = defaultdict(lambda: [0, 0])   # span -> uncached routed all, pos0
    fwds = defaultdict(int)
    for path in sys.argv[1:]:
        P = prompt_len(path)
        cur, prev = {}, None  # forward records by layer
        cur_pos = None
        recs = list(records(path))
        # group by forward: a new forward starts when (pos) changes or layer decreases
        groups, g = [], []
        for r in recs:
            if g and (r["pos"] != g[-1]["pos"] or r["t"] <= g[-1]["t"]):
                groups.append(g)
                g = []
            g.append(r)
        if g:
            groups.append(g)
        for gi in range(1, len(groups)):
            f, fp = {r["t"]: r for r in groups[gi]}, {r["t"]: r for r in groups[gi - 1]}
            any_r = groups[gi][0]
            p, pp, npv = any_r["pos"], groups[gi - 1][0]["pos"], groups[gi - 1][0]["n"]
            if p < P:
                continue
            rej = pp <= p < pp + npv
            adj = pp <= p - 1 < pp + npv
            fwds["all"] += 1
            fwds["rejected"] += rej
            for t, r in f.items():
                cold = r["cold"]
                routed_all = set(int(e) for e in r["routes"].ravel())
                routed0 = set(int(e) for e in r["routes"][0])
                ua = {e for e in routed_all if cold[e]}
                u0 = {e for e in routed0 if cold[e]}
                kinds = {"stale (L+1, this forward)": rank(r["stale"], cold)}
                if t in fp:
                    rp = fp[t]
                    bias0 = 0  # stale scores are logged with the bias already? see spec_record: sp_stale
                    if rej:
                        kinds["same position (rejected draft)"] = rank(rp["stale"][p - pp:p - pp + 1], cold)
                    if adj:
                        kinds["adjacent (last accepted)"] = rank(rp["stale"][p - 1 - pp:p - pp], cold)
                for span in SPANS:
                    if t >= span:
                        continue
                    want[(span, "all")][0] += len(ua)
                    want[(span, "all")][1] += len(u0)
                    if rej:
                        want[(span, "rej")][0] += len(ua)
                        want[(span, "rej")][1] += len(u0)
                    for kind, order in kinds.items():
                        grp = "rej" if rej else "all"
                        for B in BUDGETS:
                            g = order[:B]
                            for gg in ({grp, "all"} if kind.startswith("stale") else {grp}):
                                if kind.startswith("adjacent") and gg != "all":
                                    continue
                                key = (kind, span, B, gg)
                                tot[key][0] += len(ua & set(g))
                                tot[key][1] += len(u0 & set(g))
                                tot[key][2] += len(g)
    print(f"forwards {fwds['all']}, with a rejected draft at the next first position {fwds['rejected']} "
          f"({fwds['rejected'] / max(fwds['all'], 1):.0%})")
    for span in SPANS:
        for gg in ("rej", "all"):
            wa, w0 = want[(span, gg)]
            print(f"== first {span} layers, {'forwards after a rejection' if gg == 'rej' else 'all forwards'}: "
                  f"uncached routed {wa} (position 0: {w0})")
            for kind in ("stale (L+1, this forward)", "same position (rejected draft)", "adjacent (last accepted)"):
                row = []
                for B in BUDGETS:
                    h, h0, n = tot[(kind, span, B, gg)]
                    if n:
                        row.append(f"B={B}: precision {h / n:.0%} coverage {h / max(wa, 1):.0%} (pos 0 {h0 / max(w0, 1):.0%})")
                if row:
                    print(f"  {kind:32s} " + "  ".join(row))


if __name__ == "__main__":
    main()
