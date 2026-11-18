#!/usr/bin/env python3
"""S1 of the generic-engine migration: split the engine sources into core/, ops/ and models/deepseek_v41/ without
changing a byte of code.

Every top-level item (function, struct, constant, declaration; its leading comment goes with it) of the sources in
SOURCES moves verbatim into the file the TABLE names for it. The source file stays where it is as an index: its
preprocessor lines, namespace / extern "C" braces and #include lines for the moved runs, in the original order. So the
compile units are the same (stbl/kernels.cu, stbl/model.cu, stbl/safetensors.cpp) and the preprocessed text is the
original apart from line markers. A run is a stretch of consecutive items with the same target; a target that comes
back after other code gets a numbered file (core/x.2.cu), since the order cannot change.

TABLE syntax, per source: (target, "name name ..."); a name may end in
  *  mixed core / DeepSeek code (design 1.1): kept in the core file, marked // generic: mixed
  ^  DeepSeek-only code kept in a core / ops file by the include order: marked // generic: deepseek
  @k the k-th item of that name only (overloads, a declaration before its definition)
or glob:PATTERN (glob:stbl_*: every name it matches that is not named on its own). A function declaration that the table does not name with @k stays with the item before it.
An item the table does not name goes to the source's default file, marked // generic: unsorted, and is reported.

Usage (from the repository root, or with --root):
  scripts/split_engine.py              split (on an already split tree: put back together first, then split again)
  scripts/split_engine.py --check      only report what a split would do (items, runs, lines), write nothing
  scripts/split_engine.py --join       put the sources back together (the inverse; the fragments are removed)
  scripts/split_engine.py --line-directives   split with #line markers, so that __LINE__ / __FILE__ and every
                                       diagnostic are those of the original (for the V0 build comparison only)
Every split checks that joining it again gives back the original bytes. Python standard library only.
"""
import argparse
import fnmatch
import os
import re
import sys

SOURCES = ["model.cu", "kernels.cu", "prefill.cuh", "prefill_kernels.cuh", "prefill_host.cuh", "session.cuh"]

# who includes each source, and the containers open where it is included (for the fragment headers)
INCLUDED = {
    "model.cu": ("compile unit", []),
    "kernels.cu": ("compile unit", []),
    "prefill.cuh": ("model.cu", ["namespace"]),
    "prefill_kernels.cuh": ("kernels.cu", ["namespace"]),
    "prefill_host.cuh": ("kernels.cu", ['extern "C"']),
    "session.cuh": ("model.cu", []),
}

DS = "models/deepseek_v41"
TABLE = {
    "model.cu": ("core/unsorted.cu", [
        ("core/engine_types.h", "Cfg* Linear Layer* kMaxPos kTurboBaseGiB kScreenCap TimeCat"),
        ("core/io_uring.h", "Piece PfJob UrReq Uring"),
        ("core/expert_store.h", "ExpertCache NurSlot"),
        ("core/moe_sched.h", "Predictor"),
        ("core/engine.h", "PfState stbl_model* ev_clock ev_long_set"),
        ("core/engine_upload.cu", "need upload host_f32 upload_f32"),
        (f"{DS}/weights.cu", "gate_bf16 router_gemv load_linear load_wo_a"),
        ("core/engine_util.cu", "dalloc rope_table^ moe_xq_early* gemv mark to_host"),
        ("core/io_uring.cu", "trace_ev dslot_alloc kPiece read_range land_copy read_direct cache_check land_piece UrWait "
                             "uring_submit uring_wait read_pieces prefetch_worker uring_next uring_done uring_loop ring_setup "
                             "uring_open pf_promote pf_demand"),
        ("core/expert_store.cu", "take_slot expert_pieces* resident nur_unmap job_unmap nur_fits nur_assign nur_oldest "
                                 "nur_take nur_copy nur_commit nur_service nur_flush expert_gemv* "
                                 "pa_note pa_value pa_fit pa_admit "  # branch pfadapt (STBL_PF_ADAPT), once merged
                                 "expert"),
        ("core/engine_multipos.cu", "undo_save gemv_n"),
        ("core/moe_sched.cu", "top_k learned_queue learned_scores likely interleave_topk kRankMax best_ranks hit_rate "
                              "prob_guess oracle_set lens_input^ ride_flush^ ride_set^ moe_front* wave_unpin wave_launch* moe*"),
        (f"{DS}/attn_dsa.cu", "owner_of pick_ratio candidate_mask index_pick index_batch wo_a_gemv rope_pos attention"),
        ("core/row_table.cu", "embed_rows"),
        (f"{DS}/engram.cu", "engram_rows eng_reap read_engram engram"),
        (f"{DS}/guess_front.cu", "spec_keep spec_front"),
        ("core/moe_guess.cu", "spec_guess* spec_launch* spec_rank spec_after spec_record"),
        (f"{DS}/dspark.cu", "kDsBlock kDsExt kDsExtBias kDsTargets ds_flush ds_attention ds_moe ds_block"),
        ("core/spec.cu", "DraftRule kMgW ds_draft*"),
        ("core/moe_predictor.cu", "load_predictor"),
        (f"{DS}/experts.cu", "expert_srcs"),
        ("core/head.cu", "head6_make"),
        (f"{DS}/dspark_load.cu", "load_dspark"),
        ("core/engine_graph.cu", "graph_part gkey"),
        (f"{DS}/recipe.cu", "block_front block_back"),
        ("core/engine_forward.cu", "forward*"),
        ("core/head_screen.cu", "head_screen_init*"),
        ("core/engine_rollback.cu", "rollback"),
        ("core/engine_load.cu", "load*"),
        ("core/engine_api.cu", "stbl_draft* stbl_block_test^ stbl_close* glob:stbl_*"),
    ]),
    "prefill.cuh": ("core/unsorted_prefill.cu", [
        ("core/prefill.h", "PfState"),
        ("core/prefill.cu", "pf_alloc pf_settle pf_borrow pf_return PfMatH pf_mats pf_par pf_sync pf_linear pf_mark PfReader "
                            "pf_reader_loop"),
        (f"{DS}/prefill_index.cu", "pf_index"),
        ("core/prefill_pass.cu", "pf_dump_bf16 pf_pass* prefill"),
    ]),
    "session.cuh": ("core/unsorted_state.cu", [
        ("core/state.cu", "kStateMagic kStateHdr StateBlk state_blocks* state_header* state_size state_save state_load "
                          "cache_keys cache_warm"),
        ("core/state_api.cu", "glob:stbl_*"),
    ]),
    "kernels.cu": ("ops/unsorted.cu", [
        ("ops/common.cuh", "pdl_wait pdl_prefetch bf16r warp_sum warp_max pow2_ceil e8m0 to_f32 e4m3_value e4m3_round kFp4 "
                           "fp4_round"),
        ("ops/act_quant.cu", "k_act_quant_fp8 k_act_quant_fp4 k_round_bf16"),
        ("ops/gemv_fp8_block.cu", "gemv_fp8 k_gemv_fp8 GemvM GemvSel gm_pick k_gemv_fp8_m"),
        ("ops/gemv_mxfp4.cu", "MxBatch k_gemv_mxfp4"),
        ("ops/expert_cols.cu", "kCols MxCols k_gemv_mxfp4_c mx_cut k_gemv_mxfp4_cv"),
        ("ops/gemv_n.cu", "CvSmem gemv_fp8_cv k_gemv_fp8_cv k_gemv_fp8_cv_m k_gemv_fp8_n k_gemv_wide_n k_gemv_fp8w_n kWvT "
                          "e4m3x4 wv_smem gemv_wv@1 k_gemv_wv k_gemv_wv_m"),
        ("ops/convert.cu", "k_mxfp4_pack k_f32_to_bf16 k_fp8_mismatch"),
        ("ops/gemv_bf16.cu", "gemv_bf16 k_gemv_bf16 k_gemv_bf16_m"),
        ("ops/gemv_f32.cu", "k_gemv_f32"),
        ("ops/norm.cu", "k_rms_norm"),
        ("ops/rope.cu", "k_rope"),
        ("ops/hc_mhc.cu", "g_hc_part k_hc_dot kHcChunk HcSmem hc_dot_block k_hc_dot_pos kLensCh^ g_lens_part^ k_lens_dot^ "
                          "k_lens_pre^ hc_sinkhorn_warp k_hc_mixes k_hc_pre k_hc_post"),
        ("ops/attn_mqa.cu", "kAttnMax kAttnHeads g_attn_sc AttnList AttnBatch kScoreHeads k_attn_scores warp_sum8 kScQ "
                            "k_attn_scores_t k_attn_out kAttnDims k_attn_out_list"),
        ("ops/router.cu", "k_sqrt_softplus k_rows_eq RowsMap k_rows_copy k_sqrt_softplus_to"),
        ("ops/swiglu.cu", "Weights k_swiglu"),
        ("ops/moe_sum.cu", "k_axpy k_moe_sum"),
        ("ops/weight_quant.cu", "k_quant_fp8_tiles k_scale_bf16"),
        (f"{DS}/kernels_engram.cu", "k_engram_rows k_engram_gate"),
        (f"{DS}/kernels_dsa.cu", "k_index_score k_compress_pool"),
        ("ops/hc_mean.cu", "k_hc_mean"),
        ("ops/embed.cu", "k_embed k_embed_dev"),
        ("ops/argmax.cu", "amax_merge k_argmax_add k_argmax_final amax2_merge k_argmax2_add k_argmax2_final"),
        ("ops/topk.cu", "fkey k_index_topk"),
        ("ops/kv_ring.cu", "k_attn_idx^ k_win_write"),
        ("ops/dispatch.cu", "pdl_on launch kernels_old wv_ok gemv_wv@2 mx_fma mx_ssm kSsmMax mx_cv_f mx_cv"),
        ("ops/head_screen.cu", "k_head_bound k_norm_ru kScreenTiny k_screen_lo k_screen_select k_screen_rows k_screen_reduce"),
        ("ops/gemv_mx6.cu", "mx6_pair mx6_scale mx6_value k_quant_mx6 k_head_bound_mx6 k_gemv_mx6 gemv_mx6"),
        ("ops/draft_screen.cu", "k_quant_mx4 k_ds_bound ds_err top2_merge k_ds_lo k_ds_select k_ds_rows k_ds_reduce "
                                "k_quant_mx4_6 k_ds_bound_6 k_ds_rows_6"),
        (f"{DS}/kernels_fused.cu", "quant8_warp quant4_warp rope_lane norm_r hc_pre_norm_block k_hc_pre_norm g_hc_done "
                                   "hc_dot_sinkhorn k_hc_fused g_hc_ride_done RideSmem hc_ride_block k_gemv_fp8_hc "
                                   "k_gemv_fp8_m_hc k_gemv_fp8_cv_hc k_gemv_fp8_cv_m_hc k_norm_q k_rope_quant per_launch "
                                   "k_swiglu_q"),
        ("ops/api.cu", "ride_ok kScreenParts glob:stbl_*"),
    ]),
    "prefill_kernels.cuh": ("ops/unsorted_prefill.cu", [
        ("ops/prefill_tree.cu", "PfMat kPfBC k_pf_tree pf_cp16 pf_cp4 pf_commit pf_wait pf_tree2_smem k_pf_tree2 k_pf_strided"),
        ("ops/prefill_ops.cu", "k_pf_hc_sq k_pf_hc_mixes k_pf_swiglu k_pf_moe_sum"),
        (f"{DS}/kernels_prefill.cu", "k_pf_compress_pool k_pf_engram_gate k_pf_index_score k_pf_index_score_q k_pf_index_topk "
                                     "k_pf_block_max k_pf_cand_set k_pf_cand_mask k_pf_cand_list cand_len "
                                     "k_pf_index_score_list topk_place k_pf_index_topk_list kTopkSeg topk_radix k_pf_topk_seg "
                                     "k_pf_topk_merge"),
        ("ops/prefill_attn.cu", "AttnPf k_pf_rope k_pf_to_bf16 k_pf_from_bf16 k_pf_scores2 k_pf_attn_out k_pf_embed"),
        ("ops/prefill_bench.cu", "k_pf_mma_blocksum k_pf_tree_blocksum k_pf_mma_rate k_pf_ffma_rate"),
    ]),
    "prefill_host.cuh": ("ops/unsorted_prefill_api.cu", [
        ("ops/prefill_api.cu", "g_pf_tree2 g_pf_scores2 g_idx_topk_mb pf_topk glob:stbl_*"),
    ]),
}

TAG = "// split_engine.py:"
MARK = {"*": "// generic: mixed", "^": "// generic: deepseek", "?": "// generic: unsorted"}
MARK_RE = re.compile(r"// generic: (mixed|deepseek|unsorted)(\s.*)?\n?$")
FRAG_DIRS = ("core", "ops", "models")
LINE_RE = re.compile(r'#line \d+ "[\w.]+"\n?$')
INCLUDE_RE = re.compile(r'#include "((?:core|ops|models)/[^"]+)"\n?$')
KW_SKIP = {"const", "constexpr", "static", "inline", "extern", "__global__", "__device__", "__host__", "__forceinline__",
           "__constant__", "__shared__", "unsigned", "signed", "volatile", "template", "typename", "class", "struct",
           "enum", "union", "auto", "void", "int", "float", "double", "bool", "char", "long", "short", "return",
           "operator", "__noinline__", "thread_local"}


# ---- scanning ----------------------------------------------------------------------------------------------------

def scan(text):
    """Top-level items: [(first code char, last char, kind, head)], kind 'pp' (a preprocessor line), 'open' / 'close'
    (a namespace or extern "C" brace) or 'code'; head is the item's code outside braces (comments dropped)."""
    n = len(text)
    items, stack, head = [], [], []
    i, start, paren, blocks, at_line_start = 0, None, 0, 0, True

    def lineno(k):
        return text.count("\n", 0, k) + 1

    def emit(end, kind):
        nonlocal head, start, paren
        items.append((start, end, kind, "".join(head)))
        head, start, paren = [], None, 0

    while i < n:
        ch = text[i]
        if ch == "\n" or ch in " \t\r\f\v":
            if ch == "\n":
                at_line_start = True
            if blocks == 0 and head:
                head.append(" ")
            i += 1
            continue
        if ch == "#" and at_line_start:  # a preprocessor line, with its continuations
            e = i
            while True:
                e = text.find("\n", e)
                if e < 0:
                    e = n
                if e < n and text[e - 1] == "\\":
                    e += 1
                    continue
                break
            if blocks == 0 and not "".join(head).strip():
                start, head = i, list(text[i:e])
                emit(e - 1, "pp")
            i = e
            continue
        at_line_start = False
        if text.startswith("//", i):
            e = text.find("\n", i)
            i = n if e < 0 else e
            continue
        if text.startswith("/*", i):
            e = text.find("*/", i + 2)
            if e < 0:
                sys.exit(f"unterminated comment at line {lineno(i)}")
            i = e + 2
            continue
        # a string or character literal (a quote right after a digit or letter is a digit separator: 0x3153'4c42)
        if ch == '"' or (ch == "'" and not (i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"))):
            if ch == '"' and i > 0 and text[i - 1] == "R":
                sys.exit(f"raw string literal at line {lineno(i)}: not supported")
            j = i + 1
            while text[j] != ch:
                if text[j] == "\n":
                    sys.exit(f"unterminated literal at line {lineno(i)}")
                j += 2 if text[j] == "\\" else 1
            if blocks == 0:
                if start is None:
                    start = i
                head.append(text[i:j + 1])
            i = j + 1
            continue
        if blocks == 0 and start is None:
            start = i
        if ch == "{":
            if blocks == 0 and paren == 0 and re.fullmatch(r'(inline\s+)?namespace(\s+\w+)?|extern\s+"C"', "".join(head).strip()):
                stack.append("C")
                emit(i, "open")
            else:
                stack.append("B")
                blocks += 1
                if blocks == 1:
                    head.append("{")
            i += 1
            continue
        if ch == "}":
            if not stack or stack[-1] == "C":  # a container's close (a header may close one its includer opened)
                if "".join(head).strip() and start != i:
                    sys.exit(f"code before a namespace close at line {lineno(i)}")
                if stack:
                    stack.pop()
                start = i
                emit(i, "close")
                i += 1
                continue
            stack.pop()
            blocks -= 1
            if blocks == 0:
                head.append("}")
                pre = strip_template("".join(head)).split("{", 1)[0]
                # a function body ends its item; a class, an aggregate or an initializer waits for its ';'
                if "(" in pre and "=" not in pre.split("(", 1)[0] and not re.match(r"\s*(struct|class|union|enum)\b", pre):
                    emit(i, "code")
            i += 1
            continue
        if blocks == 0:
            paren += (ch == "(") - (ch == ")")
            head.append(ch)
            if ch == ";" and paren == 0:
                emit(i, "code")
        i += 1
    if blocks or "".join(head).strip():  # containers may stay open (the includer closes them)
        sys.exit(f"unbalanced braces at the end ({blocks} blocks open)")
    return items


def strip_template(h):
    h = h.strip()
    while h.startswith("template"):
        k, d = h.find("<"), 0
        for j in range(k, len(h)):
            d += {"<": 1, ">": -1}.get(h[j], 0)
            if d == 0:
                break
        h = h[j + 1:].strip()
    return h


def name_of(kind, head):
    h = head.strip()
    if kind == "pp":
        return h.split()[0] if h else "#"
    if kind in ("open", "close"):
        return f"<{kind}>"
    h = strip_template(h)
    h = re.sub(r"(__launch_bounds__|alignas)\s*\([^)]*\)", "", h)
    m = re.match(r"(?:typedef\s+)?(?:struct|class|union|enum)(?:\s+class)?\s+(\w+)", h)
    if m:
        return m.group(1)
    m = re.match(r"using\s+(\w+)", h)
    if m:
        return m.group(1)
    pre = h.split("{", 1)[0]
    cut = min([k for k in (pre.find(c) for c in "=([;") if k >= 0] + [len(pre)])
    ids = [t for t in re.findall(r"[A-Za-z_]\w*", pre[:cut]) if t not in KW_SKIP]
    return ids[-1] if ids else h[:40]


def is_decl(kind, head):
    """A function declaration (no body)."""
    h = strip_template(head)
    return kind == "code" and "{" not in h and "(" in h and "=" not in h.split("(", 1)[0] and \
        not re.match(r"\s*(struct|class|union|enum|using|typedef)\b", h)


def segments(text, outer=()):
    """The source as consecutive line segments [(first line, last line (1-based, inclusive), kind, names, heads,
    container stack at its start)]: each item with the comment and blank lines before it; the lines after the last item
    form a pinned 'tail'."""
    lines = text.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def line_at(k):  # 1-based line of char k
        lo, hi = 0, len(lines)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= k:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    segs, depth = [], list(outer)
    for s, e, kind, head in scan(text):
        ls, le = line_at(s), line_at(e)
        if segs and ls <= segs[-1][1]:  # shares a line with the item before: one segment
            p = segs[-1]
            if p[2] != kind and "code" not in (p[2], kind):
                sys.exit(f"line {ls}: a namespace brace and other code on one line")
            segs[-1] = (p[0], le, "code" if "code" in (p[2], kind) else kind, p[3] + [name_of(kind, head)],
                        p[4] + [head], p[5])
        else:
            segs.append((segs[-1][1] + 1 if segs else 1, le, kind, [name_of(kind, head)], [head], tuple(depth)))
        if kind == "open":
            depth.append("namespace" if "namespace" in head else 'extern "C"')
        elif kind == "close" and depth:
            depth.pop()
    if segs and segs[-1][1] < len(lines):
        segs.append((segs[-1][1] + 1, len(lines), "tail", [], [], tuple(depth)))
    return lines, segs


# ---- the table ----------------------------------------------------------------------------------------------------

def parse_table(src):
    default, rows = TABLE[src]
    exact, globs = {}, []
    for target, names in rows:
        for tok in names.split():
            if tok.startswith("glob:"):
                globs.append((tok[5:], target, ""))
                continue
            mark = ""
            while tok[-1] in "*^":
                mark, tok = tok[-1], tok[:-1]
            occ = None
            if "@" in tok:
                tok, k = tok.split("@")
                occ = int(k)
            exact.setdefault(tok, []).append((occ, target, mark))
    return default, exact, globs


def assign(src, segs):
    """Per segment: (target or None for the index, mark); and the table names not found."""
    default, exact, globs = parse_table(src)
    seen, used, out, prev = {}, set(), [], None
    for first, last, kind, names, heads, _ in segs:
        if kind in ("pp", "open", "close", "tail"):
            out.append((None, ""))
            prev = None
            continue
        name = names[0]
        seen[name] = seen.get(name, 0) + 1
        k = seen[name]
        hit = None
        for occ, target, mark in exact.get(name, []):
            if occ == k:
                hit = (target, mark)
        if hit is None and is_decl(kind, heads[0]) and len(names) == 1 and prev is not None:
            hit = (prev, "")  # a declaration stays with the item before it
        if hit is None:
            for occ, target, mark in exact.get(name, []):
                if occ is None:
                    hit = (target, mark)
        if hit is None:
            for pat, target, mark in globs:
                if fnmatch.fnmatchcase(name, pat):
                    hit = (target, mark)
                    break
        if hit is None:
            hit = (default, "?")
        else:
            used.add(name)
        out.append(hit)
        prev = hit[0]
    missing = sorted(n for n in exact if n not in used)
    return out, missing


# ---- split / join -------------------------------------------------------------------------------------------------

def frag_lines(path):
    return open(path).read().splitlines(keepends=True)


def is_fragment(path):
    return os.path.isfile(path) and open(path).readline().startswith(TAG)


def join_text(stbl, src):
    """The source put back together from its index and fragments (the source itself when it is not split)."""
    out = []
    for ln in open(os.path.join(stbl, src)).read().splitlines(keepends=True):
        m = INCLUDE_RE.match(ln)
        if m and is_fragment(os.path.join(stbl, m.group(1))):
            out += [x for x in frag_lines(os.path.join(stbl, m.group(1))) if not x.startswith(TAG) and not MARK_RE.match(x)
                    and not LINE_RE.match(x)]
        elif not ln.startswith(TAG) and not LINE_RE.match(ln):
            out.append(ln)
    return "".join(out)


def fragments_of(stbl, src):
    return [m.group(1) for ln in open(os.path.join(stbl, src)) if (m := INCLUDE_RE.match(ln))
            and is_fragment(os.path.join(stbl, m.group(1)))]


def where(depth):
    ctx = list(depth)
    inner = {"namespace": "inside the anonymous namespace", 'extern "C"': 'inside extern "C"'}
    return inner[ctx[-1]] if ctx else "at file scope"


def plan(src, text):
    lines, segs = segments(text, INCLUDED[src][1])
    for i, ln in enumerate(lines):
        if ln.startswith(TAG) or MARK_RE.match(ln):
            sys.exit(f"{src}:{i + 1}: the source already has a generated comment line")
    targets, missing = assign(src, segs)
    runs = []  # [target, [segment indexes]]
    for k, (t, _) in enumerate(targets):
        if t is None:
            continue
        if runs and runs[-1][0] == t and runs[-1][1][-1] == k - 1:
            runs[-1][1].append(k)
        else:
            runs.append([t, [k]])
    return lines, segs, targets, missing, runs


def numbered(target, used):
    if target not in used:
        return target
    stem, ext = os.path.splitext(target)
    k = 2
    while f"{stem}.{k}{ext}" in used:
        k += 1
    return f"{stem}.{k}{ext}"


def build(src, lines, segs, targets, runs, used, line_directives):
    """(index text, {fragment path: text}, run report)."""
    first_of = {r[1][0]: r for r in runs}
    files, index, report = {}, [], []
    k = 0
    while k < len(segs):
        if k not in first_of:
            a, b = segs[k][0], segs[k][1]
            index += lines[a - 1:b]
            k += 1
            continue
        target, ks = first_of[k]
        path = numbered(target, used)
        used.add(path)
        a, b = segs[ks[0]][0], segs[ks[-1]][1]
        includer = src if INCLUDED[src][0] == "compile unit" else f"{src} (included by stbl/{INCLUDED[src][0]})"
        body = [f"{TAG} stbl/{src} lines {a}-{b}, moved verbatim (S1 of the generic-engine migration).\n",
                f"{TAG} not a compile unit: stbl/{includer} includes it in the original order, {where(segs[ks[0]][5])}.\n"]
        names = []
        for j in ks:
            sa, sb, kind, nm, heads, _ = segs[j]
            mark = targets[j][1]
            lead = 0  # the mark goes after the blank lines, on top of the item's comment
            while mark and sa + lead < sb and not lines[sa - 1 + lead].strip():
                lead += 1
            body += lines[sa - 1:sa - 1 + lead]
            if mark:
                body.append(f"{MARK[mark]}\n")
            if line_directives:
                body.append(f'#line {sa + lead} "{src}"\n')
            body += lines[sa - 1 + lead:sb]
            names.append((nm[0], mark))
        files[path] = "".join(body)
        index.append(f'#include "{path}"\n')
        if line_directives and b < len(lines):
            index.append(f'#line {b + 1} "{src}"\n')
        report.append((path, b - a + 1, names))
        k = ks[-1] + 1
    return "".join(index), files, report


def patch_makefile(stbl):
    path = os.path.join(stbl, "Makefile")
    text = open(path).read()
    if "$(SPLIT_SRCS)" in text:
        return False
    new, n = re.subn(r"^(libstbl\.so:[^\n]*)$", r"\1 $(SPLIT_SRCS)", text, count=1, flags=re.M)
    if n != 1:
        sys.exit("Makefile: no libstbl.so rule to add the split sources to")
    new = new.replace("\nlibstbl.so:", "\nSPLIT_SRCS = $(wildcard core/*.cu core/*.h core/*.cuh ops/*.cu ops/*.cuh "
                                        "models/*/*.cu models/*/*.h)  # scripts/split_engine.py\n\nlibstbl.so:", 1)
    open(path, "w").write(new)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    help="repository root (default: the one this script is in)")
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    ap.add_argument("--join", action="store_true", help="put the sources back together")
    ap.add_argument("--line-directives", action="store_true", help="add #line markers (V0 build comparison only)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every run's items")
    a = ap.parse_args()
    stbl = os.path.join(a.root, "stbl")
    originals = {src: join_text(stbl, src) for src in SOURCES}
    old_frags = {f for src in SOURCES for f in fragments_of(stbl, src)}

    if a.join:
        for src in SOURCES:
            open(os.path.join(stbl, src), "w").write(originals[src])
        for f in sorted(old_frags):
            os.remove(os.path.join(stbl, f))
        for d in sorted({os.path.dirname(f) for f in old_frags}, key=len, reverse=True):
            for p in (d, os.path.dirname(d)):  # the folders the split made, once empty
                if p and os.path.isdir(os.path.join(stbl, p)) and not os.listdir(os.path.join(stbl, p)):
                    os.rmdir(os.path.join(stbl, p))
        print(f"joined {len(SOURCES)} sources, removed {len(old_frags)} fragments")
        return 0

    used, all_files, indexes, problems, total = set(), {}, {}, [], {}
    print(f"{'file':44} {'lines':>6} {'items':>5}  marks")
    for src in SOURCES:
        lines, segs, targets, missing, runs = plan(src, originals[src])
        index, files, report = build(src, lines, segs, targets, runs, used, a.line_directives)
        # the split must give back the original bytes
        joined = []
        for ln in index.splitlines(keepends=True):
            m = INCLUDE_RE.match(ln)
            if m and m.group(1) in files:  # (an index may also include a file of its own: S2's models/*/state.h)
                joined += [x for x in files[m.group(1)].splitlines(keepends=True) if not x.startswith(TAG)
                           and not MARK_RE.match(x) and not LINE_RE.match(x)]
            elif not LINE_RE.match(ln):
                joined.append(ln)
        if "".join(joined) != originals[src]:
            sys.exit(f"{src}: joining the split does not give back the original (a bug in this script)")
        indexes[src], all_files = index, {**all_files, **files}
        kept = sum(1 for ln in index.splitlines(keepends=True) if not INCLUDE_RE.match(ln) and not LINE_RE.match(ln))
        print(f"stbl/{src:39} {kept:6} {'':5}  (index: what stays)")
        for path, n, names in report:
            total[path] = total.get(path, 0) + n
            marks = " ".join(f"{nm}{m}" for nm, m in names if m)
            print(f"  {path:42} {n:6} {len(names):5}  {marks}")
            if a.verbose:
                print("      " + " ".join(nm + m for nm, m in names))
        unsorted = [(nm, segs[k][0]) for k, (t, m) in enumerate(targets) if m == "?" for nm in segs[k][3][:1]]
        for nm, ln in unsorted:
            problems.append(f"{src}:{ln}: {nm} is not in the table: put in {TABLE[src][0]} (// generic: unsorted)")
        for nm in missing:
            problems.append(f"{src}: table name {nm} not in this source (not merged yet, or gone)")
        repeats = sorted({p for p, _, _ in report if re.search(r"\.\d+\.\w+$", p)})
        for p in repeats:
            problems.append(f"{src}: {p}: its target comes back after other code, so a numbered file")
    print(f"\n{len(all_files)} fragments, {sum(total.values())} lines moved")
    for p in problems:
        print("note:", p)
    if a.check:
        return 0
    for f in sorted(old_frags - set(all_files)):  # fragments of an earlier split that this one does not write
        os.remove(os.path.join(stbl, f))
    for path, text in all_files.items():
        os.makedirs(os.path.dirname(os.path.join(stbl, path)), exist_ok=True)
        open(os.path.join(stbl, path), "w").write(text)
    for src, index in indexes.items():
        open(os.path.join(stbl, src), "w").write(index)
    if patch_makefile(stbl):
        print("Makefile: the split sources added to libstbl.so's prerequisites")
    return 0


if __name__ == "__main__":
    sys.exit(main())
