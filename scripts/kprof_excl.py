"""GPU time of a kprof trace (CUPTI injection, scripts/kprof_inject.cpp: lines "K|C|S start end stream name") by exclusive
time: an event counts from the later of its start and the end of every event before it to its end, so programmatic
dependent launches (a kernel started early, waiting in pdl_wait) and overlapping streams are not counted twice. Only the
decode: the last decode_s seconds of the timeline (decode_s and gen_tokens from bench_suite.py's sample json).

Prints per kernel: launches, per token, exclusive ms per token, share; and the busy time (union) of all streams and of the
busiest stream per token.

usage: kprof_excl.py TRACE.txt SAMPLE.json [--top N]
"""
import collections
import json
import re
import sys

top = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 40
run = json.load(open(sys.argv[2]))
dec_s, toks = run["decode_s"], run["gen_tokens"]
ev = []
for line in open(sys.argv[1], errors="replace"):
    f = line.split(" ", 4)
    if len(f) < 5 or f[0] not in ("K", "C", "S"):
        continue
    a, b = int(f[1]), int(f[2])
    if f[0] == "K":  # the mangled name's length-prefixed k_... identifier (and its first template argument, if a number)
        s = f[4].strip()
        m = re.search(r"(\d+)k_", s)
        name = s[:60]
        if m:
            at, d = m.end() - 2, m.group(1)
            for w in range(min(3, len(d)), 0, -1):  # the length is the last 1 - 3 digits (a hash may precede it)
                ln = int(d[-w:])
                if re.fullmatch(r"k_\w+", s[at:at + ln]) and s[at + ln:at + ln + 1] in ("E", "I"):
                    name = s[at:at + ln]
                    ta = re.match(r"ILi(\d+)E", s[at + ln:])
                    if ta:
                        name += f"<{ta.group(1)}>"
                    break
    else:
        name = {"C": "[memcpy]", "S": "[memset]"}[f[0]]
    ev.append((a, b, f[3], name))
end_all = max(b for _, b, _, _ in ev)
t0 = end_all - int(dec_s * 1e9)
ev = sorted(e for e in ev if e[0] >= t0)
excl, cnt = collections.Counter(), collections.Counter()
reach = 0
for a, b, s, name in ev:
    excl[name] += max(0, b - max(a, reach))
    cnt[name] += 1
    reach = max(reach, b)


def union(es):
    busy, e = 0, 0
    for a, b, *_ in sorted(es):
        if b > e:
            busy += b - max(a, e)
            e = b
    return busy


per_stream = collections.defaultdict(list)
for x in ev:
    per_stream[x[2]].append(x)
tot = sum(excl.values())
main = max(per_stream, key=lambda s: union(per_stream[s]))
print(f"decode {dec_s:.2f} s, {toks} tokens; events {len(ev)} ({len(ev) / toks:.0f} per token)")
print(f"exclusive GPU time {tot / 1e6:.1f} ms = {tot / 1e6 / toks:.2f} ms/token ({100 * tot / (dec_s * 1e9):.1f}% of the decode)")
for s in sorted(per_stream, key=lambda s: -union(per_stream[s])):
    u = union(per_stream[s])
    print(f"stream {s}{' (main)' if s == main else ''}: busy {u / 1e6:.1f} ms = {u / 1e6 / toks:.2f} ms/token ({100 * u / (dec_s * 1e9):.1f}%), "
          f"{len(per_stream[s]) / toks:.0f} events per token")
print("| kernel | launches | per token | exclusive us each | exclusive ms/token | share |")
print("|---|---|---|---|---|---|")
for k, v in excl.most_common(top):
    print(f"| {k} | {cnt[k]} | {cnt[k] / toks:.1f} | {v / 1e3 / cnt[k]:.1f} | {v / 1e6 / toks:.3f} | {100 * v / tot:.1f}% |")
