"""Where a layer-wise prefill's time goes, from a kprof_inject.cpp timeline (KPROF_OUT) of one stbl_prefill.

usage: pf_prof.py TIMELINE   (CPU)
The prefill starts at its first k_pf_embed. On the compute stream (the one with the most kernels): kernel time by class
(dense GEMM: tree GEMM FP8 and lane-strided GEMMs; expert GEMM: MXFP4 tree GEMM; attention / indexer; other kernels;
copies) and idle time by where it falls: between a layer's last dense-part event and its first expert GEMM (host
routing, reads queued; "routing gap"), inside the expert part up to the layer's MoE sum (waits for expert reads and the
per-group host syncs; "expert wait"), elsewhere ("dense gaps": launch seams, host syncs of the dense part).
"""
import re
import sys
from collections import defaultdict

ATTN = ("k_attn_scores", "k_pf_attn_out", "k_pf_index_score", "k_pf_index_topk", "k_pf_block_max", "k_pf_cand_set",
        "k_pf_cand_mask", "k_pf_compress_pool")


def short(k, rest):
    if k == "C":
        return "memcpy"
    if k == "S":
        return "memset"
    m = re.search(r"(\d+)(k_\w+)", rest)
    if not m:
        return rest[:40]
    name = m.group(2)[: int(m.group(1))]
    t = re.search(r"ILi(\d+)E", m.group(2))
    return f"{name}<{t.group(1)}>" if t else name


def cls(n):
    if n in ("k_pf_tree<1>", "k_pf_tree<2>"):
        return "expert GEMM"
    if n == "k_pf_tree<0>" or n.startswith("k_pf_strided"):
        return "dense GEMM"
    if n.startswith(ATTN):
        return "attention/indexer"
    if n in ("memcpy", "memset"):
        return "copies"
    return "other kernels"


def main():
    ev = []
    for l in open(sys.argv[1]):
        k, s, e, st, rest = l.rstrip("\n").split(" ", 4)
        if k in "KCS":
            ev.append((int(s), int(e), int(st), short(k, rest)))
    ev.sort()
    i0 = next(i for i, x in enumerate(ev) if x[3] == "k_pf_embed")
    ev = ev[i0:]
    cnt = defaultdict(int)
    for x in ev:
        if x[3].startswith("k_"):
            cnt[x[2]] += 1
    main_st = max(cnt, key=cnt.get)
    ms = [x for x in ev if x[2] == main_st]
    other = sum(x[1] - x[0] for x in ev if x[2] != main_st) / 1e9
    wall = (max(x[1] for x in ev) - ev[0][0]) / 1e9
    by_cls, by_k = defaultdict(float), defaultdict(lambda: [0, 0.0])
    gaps = []  # (index of the event after the gap, seconds)
    last = ms[0][0]
    for i, (s, e, st, n) in enumerate(ms):
        if s > last:
            gaps.append((i, (s - last) / 1e9))
        d = max(0, e - max(s, last)) / 1e9
        by_cls[cls(n)] += d
        by_k[n][0] += 1
        by_k[n][1] += (e - s) / 1e9
        last = max(last, e)
    # expert parts: from a layer's first expert GEMM to its MoE sum; the routing gap: from its last dense-part event before
    expert_ev = ("k_pf_tree<1>", "k_pf_tree<2>", "k_pf_swiglu", "k_act_quant_fp8", "memcpy")
    region = [0] * (len(ms) + 1)  # 0 dense, 1 routing, 2 expert
    i = 0
    nlayers = 0
    while i < len(ms):
        if ms[i][3] in ("k_pf_tree<1>", "k_pf_tree<2>"):
            nlayers += 1
            j = i
            while j > 0 and ms[j - 1][3] in ("memcpy",):
                j -= 1
            for q in range(j, i + 1):
                region[q] = 1
            k = i + 1
            while k < len(ms) and ms[k][3] != "k_pf_moe_sum":
                region[k] = 2
                k += 1
            i = k
        else:
            i += 1
    idle = defaultdict(float)
    for i, g in gaps:
        idle[("dense gaps", "routing gap", "expert wait")[region[i]]] += g
    busy = sum(by_cls.values())
    print(f"prefill wall {wall:.2f} s (first k_pf_embed to the last event); compute stream {main_st} busy {busy:.2f} s, "
          f"idle {sum(idle.values()):.2f} s; {nlayers} expert parts; other streams' events {other:.2f} s")
    for k in ("dense GEMM", "expert GEMM", "attention/indexer", "other kernels", "copies"):
        print(f"  {k:20s} {by_cls[k]:8.2f} s  {by_cls[k] / wall:6.1%}")
    for k in ("expert wait", "routing gap", "dense gaps"):
        print(f"  idle: {k:14s} {idle[k]:8.2f} s  {idle[k] / wall:6.1%}")
    print("time by kernel on the compute stream:")
    for n, (c, t) in sorted(by_k.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"  {n:28s} {t:8.3f} s  {c:8d}x  {t / max(c, 1) * 1e6:9.1f} us each")


if __name__ == "__main__":
    main()
