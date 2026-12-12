"""STBL_F12_RES on GLM-5.3-Flash: the copies in stbl/models/glm5_next/res_copy.cu and res_copy_pf.cu (GlmResRecipe, the recipe the
factory makes with the switch on) must be their originals line for line but for two kinds of change: the names of the copied
functions (NAMES), and the products with the KDA layers' q_proj, k_proj, v_proj and o_proj, glm_gemv(m, W.<q|k|v|o>, ...) (in the prefill glm_pf_gemv), made by
glm_res_gemv (the decode's copies) or pf_gemv (the prefill's copy) with the same arguments; besides, GlmResRecipe::pf_front's first
line is HOOK (STBL_PF_FP8GEMM, stbl/pf_fp8gemm.cu: with it off the line returns nothing and the copy runs as it is). The copies of
STBL_PF_FP8GEMM in res_copy_pf.cu (PF8) must be their originals but for the names (glm_gemv -> glm_pf8_gemv, glm_mlp -> glm_pf8_mlp,
the functions' own) and glm_gemv's last line, the FP8 product, given to stbl_pf_fp8gemm first (PF8_LAST). With the switch off the
originals run, their text untouched. Prints the first difference and exits 1; exits 0 when every copy is in step.
  check_glm_res_copy.py [REPO]"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
D = "stbl/models/glm5_next"
NAMES = [("glm_attn_pre(", "glm_res_attn_pre("), ("glm_attn_post(", "glm_res_attn_post("), ("glm_hc_in(", "glm_res_hc_in("),
         ("GlmRecipe::", "GlmResRecipe::")]
HOOK = "    if (stbl_pf_fp8gemm_mode() && glm_res_pf_front_f8(m, p, il, j0, sn)) return;  // STBL_PF_FP8GEMM (stbl/pf_fp8gemm.cu)"
GEMV = re.compile(r"\bglm_(?:pf_)?gemv\(m, (W\.(?:q|k|v|o)), ")
# (original file, its first line, copy file, the copy's first line, what the products become, how many)
PAIRS = [("attn.cu", "void glm_attn_pre(", "res_copy.cu", "void glm_res_attn_pre(", "glm_res_gemv", 3),
         ("attn.cu", "void glm_attn_post(", "res_copy.cu", "void glm_res_attn_post(", "glm_res_gemv", 1),
         ("recipe.cu", "void glm_hc_in(", "res_copy.cu", "void glm_res_hc_in(", "glm_res_gemv", 0),
         ("recipe.cu", "void GlmRecipe::front(", "res_copy.cu", "void GlmResRecipe::front(", "glm_res_gemv", 0),
         ("recipe.cu", "void GlmRecipe::guess_front(", "res_copy.cu", "void GlmResRecipe::guess_front(", "glm_res_gemv", 0),
         ("prefill.cu", "void GlmRecipe::pf_front(", "res_copy_pf.cu", "void GlmResRecipe::pf_front(", "pf_gemv", 4)]


# STBL_PF_FP8GEMM's copies: (original file, its first line, copy file, the copy's first line)
PF8 = [("recipe.cu", "void glm_gemv(", "res_copy_pf.cu", "void glm_pf8_gemv("),
       ("recipe.cu", "void glm_mlp(", "res_copy_pf.cu", "void glm_pf8_mlp("),
       ("prefill.cu", "void GlmRecipe::pf_shared(", "res_copy_pf.cu", "void glm_pf8_shared("),
       ("prefill.cu", "void GlmRecipe::pf_dense(", "res_copy_pf.cu", "void glm_pf8_dense(")]
PF8_NAMES = [("glm_gemv(", "glm_pf8_gemv("), ("glm_mlp(", "glm_pf8_mlp("), ("GlmRecipe::pf_shared(", "glm_pf8_shared("),
             ("GlmRecipe::pf_dense(", "glm_pf8_dense(")]
PF8_LAST = ("    stbl_gemv_fp8b_n(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, kGlmFp8Dot, m->st);",
            ["    if (kGlmFp8Dot != 1 || !stbl_pf_fp8gemm(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, m->st))",
             "        stbl_gemv_fp8b_n(y, l.rows, l.w, l.ws, quantized, qs, l.rows, l.k, 1, n, kGlmFp8Dot, m->st);"])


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
    if ch == "void GlmResRecipe::pf_front(":
        if got[1:2] != [HOOK]:
            print(f"{ch}: its first line is not the STBL_PF_FP8GEMM hook")
            bad = 1
        got = got[:1] + got[2:]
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
for of, oh, cf, ch in PF8:
    want, last = [], 0
    for l in body(of, oh):
        for a, b in PF8_NAMES:
            l = l.replace(a, b)
        if l == PF8_LAST[0]:
            want += PF8_LAST[1]
            last += 1
        else:
            want.append(l)
    got = body(cf, ch)
    if last != (1 if oh == "void glm_gemv(" else 0):
        print(f"{oh}: {last} FP8 product lines (want {1 if oh == 'void glm_gemv(' else 0})")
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
            print(f"{ch.split('(')[0][5:]} = {oh.split('(')[0][5:]} but for the names and {last} FP8 product ({len(want)} lines)")
sys.exit(bad)
