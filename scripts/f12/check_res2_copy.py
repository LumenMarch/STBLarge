"""STBL_F12_RES, the first batch of the rest: the copies in stbl/models/hy_v4_flash/res2_copy.cu and res2_copy_pf.cu (HyRes2Recipe,
the recipe the load swaps in when the manifest names any of the batch's matrices) must be their originals line for line but for
these changes (RULES): the names of the copied functions and classes; the draft head's hy_attn_pre / hy_attn_post by HyResRecipe's
hy_res_attn_pre / hy_res_attn_post; gemv_n(m, A, y, x, n, true) made by hy_gemv(m, A, y, x, n) and gemv_n(..., false) by
hy_res2_gemv(..., false) (either takes the wv12 form); hy_gemv_pair by hy_res2_pair; stbl_pf_strided and hy_pf_bf16 by hy_res2_pf; hy_linear by
hy_res2_linear on the directory read again (the draft head's load; q_a_proj, kv_a_proj_with_mqa and kv_b_proj stay hy_linear); CK
by HY_RES_CK. The main model's attention is HyResRecipe's own (q_a / kv_a stay BF16). Besides, three lines (EDITS): hy_res2_engram_on's first line hands an all-BF16 layer to the original and the copy has no
merged launches (hy_engram_merged); HyRes2Recipe::drafter opens the directory after making its drafter and checks the draft
head's part before it returns. Prints the first difference and exits 1; exits 0 when every copy is in step.
  check_res2_copy.py [REPO]"""
import re
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
D = "stbl/models/hy_v4_flash"
RULES = [(r"\bhy_res_guess_check\b", "hy_res2_guess_check"), (r"\bhy_res_guess_front\b", "hy_res2_guess_front"),
         (r"\bHyResRecipe::", "HyRes2Recipe::"), (r"\bHyRecipe::", "HyRes2Recipe::"), (r"\bHyDrafter\b", "HyRes2Drafter"),
         (r"\bhy_engram_on\(", "hy_res2_engram_on("), (r"\bhy_engram\(", "hy_res2_engram("), (r"\bhy_attn_pre\(", "hy_res_attn_pre("),
         (r"\bhy_attn_post\(", "hy_res_attn_post("), (r"\bhy_gemv_pair\(", "hy_res2_pair("), (r"\bCK\(", "HY_RES_CK("),
         (r"\bgemv_n\(m, ([^,()]+), ([^,()]+), ([^,()]+), ([^,()]+), true\)", r"hy_gemv(m, \1, \2, \3, \4)"),
         (r"\bgemv_n\(m, ([^,()]+), ([^,()]+), ([^,()]+), ([^,()]+), false\)", r"hy_res2_gemv(m, \1, \2, \3, \4, false)"),
         (r"\bstbl_pf_strided\(([^,]+), ([^,]+)\.w, 1, nullptr, ([^,]+), ([^,]+), ([^,]+), [^,]+, [^,]+, sn, 1, 0, m->st\)",
          r"hy_res2_pf(m, \2, \1, \3, \4, \5, sn)"),
         (r"\bhy_pf_bf16\(m, ([^,]+), ([^,]+), ([^,]+), ([^,]+), ([^,]+), [^,]+, [^,]+, sn\)", r"hy_res2_pf(m, \1, \2, \3, \4, \5, sn)"),
         (r"\bhy_linear\(f, (?!a \+ \"(?:kv_b_proj|q_a_proj|kv_a_proj_with_mqa)\")", "hy_res2_linear(rd.get(), f, "),
         (r"models/hy_v4_flash/prefill\.cu", "models/hy_v4_flash/res2_copy_pf.cu")]
ENG_IN = "    if (!hy_res2_eng_packed(hy_of(m)->layer[il])) return hy_engram_on(m, il, n, S, stage, mask_);  // all BF16: the original (its merged launches)"
DR_OPEN = "    const std::unique_ptr<HyResIo, void (*)(HyResIo *)> rd(hy_res_open(m), hy_res_io_free);  // the draft head's matrices (hy_res2_close left them)"
DR_CLOSE = "    hy_res2_close_draft(m, rd.get());"
# (original file, its first line, copy file, the copy's first line, the last line ("}" or "};"), the edit)
PAIRS = [("engram.cu", "void hy_engram_on(", "res2_copy.cu", "void hy_res2_engram_on(", "}", "engram"),
         ("engram.cu", "void hy_engram(", "res2_copy.cu", "void hy_res2_engram(", "}", None),
         ("res_copy.cu", "void hy_res_guess_check(", "res2_copy.cu", "void hy_res2_guess_check(", "}", None),
         ("res_copy.cu", "void hy_res_guess_front(", "res2_copy.cu", "void hy_res2_guess_front(", "}", None),
         ("res_copy.cu", "void HyResRecipe::guess_front(", "res2_copy.cu", "void HyRes2Recipe::guess_front(", "}", None),
         ("recipe.cu", "void HyRecipe::dense_ffn(", "res2_copy.cu", "void HyRes2Recipe::dense_ffn(", "}", None),
         ("recipe.cu", "void HyRecipe::shared_ffn(", "res2_copy.cu", "void HyRes2Recipe::shared_ffn(", "}", None),
         ("recipe.cu", "const float *HyRecipe::expert_input(", "res2_copy.cu", "const float *HyRes2Recipe::expert_input(", "}", None),
         ("recipe.cu", "void HyRecipe::expert_combine(", "res2_copy.cu", "void HyRes2Recipe::expert_combine(", "}", None),
         ("dfly.cu", "class HyDrafter final", "res2_copy.cu", "class HyRes2Drafter final", "};", None),
         ("dfly.cu", "void HyDrafter::blocks(", "res2_copy.cu", "void HyRes2Drafter::blocks(", "}", None),
         ("dfly.cu", "void HyDrafter::head_input(", "res2_copy.cu", "void HyRes2Drafter::head_input(", "}", None),
         ("dfly.cu", "std::unique_ptr<Drafter> HyRecipe::drafter(", "res2_copy.cu", "std::unique_ptr<Drafter> HyRes2Recipe::drafter(", "}", "drafter"),
         ("prefill.cu", "void HyRecipe::pf_input(", "res2_copy_pf.cu", "void HyRes2Recipe::pf_input(", "}", None),
         ("prefill.cu", "void HyRecipe::pf_shared(", "res2_copy_pf.cu", "void HyRes2Recipe::pf_shared(", "}", None),
         ("prefill.cu", "void HyRecipe::pf_dense(", "res2_copy_pf.cu", "void HyRes2Recipe::pf_dense(", "}", None),
         ("prefill.cu", "void HyRecipe::pf_combine(", "res2_copy_pf.cu", "void HyRes2Recipe::pf_combine(", "}", None),
         ("prefill.cu", "void HyDrafter::pf_end(", "res2_copy_pf.cu", "void HyRes2Drafter::pf_end(", "}", None)]
# the layer_input of HyRes2Recipe's class: HyRecipe's (recipe.cu, inline in its class) but for the name
INLINE = ("recipe.cu", "    void layer_input(stbl_model *m, int il, int n) override {", "res2_copy.cu",
          "    void layer_input(stbl_model *m, int il, int n) override {  // copy of HyRecipe::layer_input (recipe.cu): hy_res2_engram", 3)


def body(path, head, end):
    s = open(f"{root}/{D}/{path}").read().split("\n")
    hits = [k for k, l in enumerate(s) if l.startswith(head)]
    if len(hits) != 1:
        sys.exit(f"{path}: {len(hits)} lines start with {head!r} (want 1)")
    i = hits[0]
    if s[i].rstrip().endswith("}"):
        return s[i:i + 1]
    j = next(k for k in range(i, len(s)) if s[k] == end)
    return s[i:j + 1]


def expected(lines, edit):
    out = []
    for l in lines:
        for a, b in RULES:
            l = re.sub(a, b, l)
        out.append(l)
    if edit == "engram":
        hit = [i for i, l in enumerate(out) if "hy_engram_merged(" in l]
        if len(hit) != 1:
            sys.exit(f"hy_engram_on: {len(hit)} lines with hy_engram_merged (want 1)")
        del out[hit[0]]
        out.insert(1, ENG_IN)
    if edit == "drafter":
        a = [i for i, l in enumerate(out) if l.startswith("    auto d = std::make_unique<HyRes2Drafter>();")]
        r = [i for i, l in enumerate(out) if l == "    return d;"]
        if len(a) != 1 or len(r) != 1:
            sys.exit("HyRecipe::drafter: not one make_unique line and one return")
        out.insert(r[0], DR_CLOSE)
        out.insert(a[0] + 1, DR_OPEN)
    return out


bad = 0
for of, oh, cf, ch, end, edit in PAIRS:
    want, got = expected(body(of, oh, end), edit), body(cf, ch, end)
    for k, (a, b) in enumerate(zip(want, got)):
        if a != b:
            print(f"{ch} differs from {oh} at line {k + 1}:\n  expected: {a}\n  copy:     {b}")
            bad = 1
            break
    else:
        if len(want) != len(got):
            print(f"{ch} has {len(got)} lines, {oh} {len(want)} after the rules")
            bad = 1
        else:
            print(f"{ch.strip()[:60]} = {oh.strip()[:60]} but for the rules{' and its edit' if edit else ''} ({len(want)} lines)")
of, oh, cf, ch, n = INLINE
o = open(f"{root}/{D}/{of}").read().split("\n")
c = open(f"{root}/{D}/{cf}").read().split("\n")
i, j = o.index(oh), c.index(ch)
want = [re.sub(r"\bhy_engram\(", "hy_res2_engram(", l) for l in o[i + 1:i + n]]
if want != c[j + 1:j + n]:
    print(f"HyRes2Recipe's layer_input differs from HyRecipe's: {c[j + 1:j + n]} against {want}")
    bad = 1
else:
    print("HyRes2Recipe's layer_input = HyRecipe's but for the name")
sys.exit(bad)
