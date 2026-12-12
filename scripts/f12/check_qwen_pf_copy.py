"""STBL_PF_FAST on the Qwen recipe: the copies in stbl/models/qwen4_exp/prefill_fast.cu (the prefill's) must be their originals in
layer.cu (the forward's, which the decode path runs) line for line but for the names (RULES): qw_lin by qw_pf_lin, qw_lin_group by
qw_pf_lin_group, and the copied functions' own names with qw_pf_. Prints the first difference and exits 1; exits 0 when every copy is in
step.
  check_qwen_pf_copy.py [REPO]"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
D = "stbl/models/qwen4_exp"
RULES = [(r"\bqw_lin\(", "qw_pf_lin("), (r"\bqw_lin_group\(", "qw_pf_lin_group("), (r"\bqw_gr_up_mix\(", "qw_pf_gr_up_mix("),
         (r"\bqw_gr_mix\(", "qw_pf_gr_mix("), (r"\bqw_attn_pre\(", "qw_pf_attn_pre("), (r"\bqw_attn_post\(", "qw_pf_attn_post(")]
NAMES = ["qw_gr_up_mix", "qw_gr_mix", "qw_attn_pre", "qw_attn_post"]


def body(path, head):
    lines = open(f"{root}/{D}/{path}").read().splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.startswith(head)), None)
    if i is None:
        sys.exit(f"{path}: no line starting with {head!r}")
    j = next(k for k in range(i, len(lines)) if lines[k] == "}")
    return lines[i:j + 1]


bad = 0
for n in NAMES:
    want = body("layer.cu", f"void {n}(")
    for a, b in RULES:
        want = [re.sub(a, b, ln) for ln in want]
    got = body("prefill_fast.cu", f"void qw_pf_{n[3:]}(")
    if got == want:
        print(f"qw_pf_{n[3:]} = {n} but for the names ({len(got)} lines)")
        continue
    k = next((i for i, (x, y) in enumerate(zip(want, got)) if x != y), min(len(want), len(got)))
    print(f"qw_pf_{n[3:]} differs from {n} at line {k + 1}:\n  expected: {want[k] if k < len(want) else '(end)'}\n  copy:     {got[k] if k < len(got) else '(end)'}")
    bad += 1
sys.exit(1 if bad else 0)
