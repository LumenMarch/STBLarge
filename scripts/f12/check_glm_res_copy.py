"""STBL_F12_RES on GLM-5.3-Flash: the copies in stbl/models/glm5_next/res_copy.cu and res_copy_pf.cu (GlmResRecipe, the recipe the
factory makes with the switch on) must be their originals line for line but for two kinds of change: the names of the copied
functions (NAMES), and the products with the KDA layers' q_proj, k_proj, v_proj and o_proj, glm_gemv(m, W.<q|k|v|o>, ...), made by
glm_res_gemv (the decode's copies) or pf_gemv (the prefill's copy) with the same arguments. With the switch off the originals run,
their text untouched. Prints the first difference and exits 1; exits 0 when every copy is in step.
  check_glm_res_copy.py [REPO]"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
D = "stbl/models/glm5_next"
NAMES = [("glm_attn_pre(", "glm_res_attn_pre("), ("glm_attn_post(", "glm_res_attn_post("), ("glm_hc_in(", "glm_res_hc_in("),
         ("GlmRecipe::", "GlmResRecipe::")]
GEMV = re.compile(r"\bglm_gemv\(m, (W\.(?:q|k|v|o)), ")
# (original file, its first line, copy file, the copy's first line, what the products become, how many)
PAIRS = [("attn.cu", "void glm_attn_pre(", "res_copy.cu", "void glm_res_attn_pre(", "glm_res_gemv", 3),
         ("attn.cu", "void glm_attn_post(", "res_copy.cu", "void glm_res_attn_post(", "glm_res_gemv", 1),
         ("recipe.cu", "void glm_hc_in(", "res_copy.cu", "void glm_res_hc_in(", "glm_res_gemv", 0),
         ("recipe.cu", "void GlmRecipe::front(", "res_copy.cu", "void GlmResRecipe::front(", "glm_res_gemv", 0),
         ("recipe.cu", "void GlmRecipe::guess_front(", "res_copy.cu", "void GlmResRecipe::guess_front(", "glm_res_gemv", 0),
         ("prefill.cu", "void GlmRecipe::pf_front(", "res_copy_pf.cu", "void GlmResRecipe::pf_front(", "pf_gemv", 4)]


def body(path, head):
    s = open(f"{root}/{D}/{path}").read().split("\n")
    hits = [k for k, l in enumerate(s) if l.startswith(head)]
    if len(hits) != 1:
        sys.exit(f"{path}: {len(hits)} lines start with {head!r} (want 1)")
    i = hits[0]
    j = next(k for k in range(i, len(s)) if s[k] == "}")
    return s[i:j + 1]


def expected(lines, to):
    out, n = [], 0
    for l in lines:
        for a, b in NAMES:
            l = l.replace(a, b)
        l, k = GEMV.subn(rf"{to}(m, \1, ", l)
        out.append(l)
        n += k
    return out, n


bad = 0
for of, oh, cf, ch, to, ng in PAIRS:
    want, n = expected(body(of, oh), to)
    got = body(cf, ch)
    if n != ng:
        print(f"{oh}: {n} products with q_proj / k_proj / v_proj / o_proj (want {ng})")
        bad = 1
    for k, (a, b) in enumerate(zip(want, got)):
        if a != b:
            print(f"{ch} differs from {oh} at line {k + 1} of the function:\n  expected: {a}\n  copy:     {b}")
            bad = 1
            break
    else:
        if len(want) != len(got):
            print(f"{ch} has {len(got)} lines, {oh} {len(want)}")
            bad = 1
        else:
            print(f"{ch.split('(')[0][5:]} = {oh.split('(')[0][5:]} but for the names and {ng} {to} ({len(want)} lines)")
sys.exit(bad)
