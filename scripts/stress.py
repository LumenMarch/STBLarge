"""STBLarge 极限压力测试：整本书进上下文问答、长程智能体会话、超长故事，外加上下文上限探测。

每个测试一个引擎进程（_worker），父进程每 2 秒采样内存（MemAvailable、进程 RSS / 换出、系统 swap、nvidia-smi 进程显存）、
每个 CPU 核的占用（/proc/stat）、进程 CPU 与读盘量，按阶段（载入 / 预填 / 解码）汇总。解码循环与 bench_suite.py run 相同
（贪心、DSpark 草稿头、--conf=auto），输出不做任何改动。

用法：
  stress.py fetch [--bench DIR]                    下载古登堡《傲慢与偏见》（只这一本）
  stress.py build [--bench DIR]                    编码成 token id：DIR/stress/inputs/<名字>.json
  stress.py build-self [--bench DIR] [--rev REV] [--research DIR]  用本仓库自己填满 1M 上下文：DIR/stress/inputs/self-1m.json
  stress.py run OUT NAME [--bench DIR] [--lib SO] [--ctx N]  跑一个测试（--ctx：按更大的上下文打开）：OUT/NAME.{log,json,pt,turns.jsonl,events.jsonl,samples.csv}
  stress.py probe OUT [--lib SO]                   按几个 ctx 打开引擎再关掉，记录各项分配（不预填）
  stress.py report OUT [--bench DIR]               汇总：OUT/summary.txt

选样规则（运行前定好）：
  书：古登堡 #1342《傲慢与偏见》全文（START/END 标记之间，含 1894 年 George Allen 版的 Saintsbury 序言），约 17.2 万
      token——超过 128k 目标，测引擎实际能撑多长。5 个问题分别取自序言、第 1 章、第 35 章、第 49 章、第 61 章（全书最后一句），
      答案事先在原文里核对（行号见 QUESTIONS）。另跑一遍不给书的闭卷对照，看模型是否靠记忆就能答。
  智能体：τ-bench gpt-4o-airline.json 里 reward=1 的轨迹按助手轮数从多到少（并列取文件里靠前的）、task_id 不重复，取前 6 条
      （下标 113 167 24 165 180 84，共 117 个助手轮），共用同一个系统提示和工具表，按顺序接成一个连续会话（一个客服接连
      接待 6 位客户）。用户话语与工具结果按轨迹回放，助手每轮由模型贪心生成（每轮上限 512），模型的输出留在上下文里。
  故事：LongBench-Write 按文件行序，第一条要求 >= 10000 词的英文 Literature and Creative Writing（行 114），上限 32768 token。
  补充故事（行 114 在 9.6k token 处自己停了，没到 16k 后加跑）：LongBench-Write 要求长度最大的一条（行 119，20000 字中文小说）。
  自身 1M（self-1m）：上下文用 STBLarge 自己按顺序填：① REV（默认 main）的全部源码文件，② notes 分支的 .md（roadmap 在前），
      ③ REV 的 git log -p（新的在前，只留提交号、日期、说明与改动），④ 还有空间时 --research 目录下各实验的 summary.txt；
      截断到第一轮输入正好 SELF_TOKENS（1,000,000）个 token（模型分词器计）。先问优化建议，再问 5 个要在上下文里找具体事实的
      细节题（期望答案在运行前从源码 / 笔记 / 历史里核对，见 SELF_QUESTIONS）。
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import bench_suite as bs  # noqa: E402

CKPT = bs.CKPT
BOOK = {"id": 1342, "title": "Pride and Prejudice", "author": "Jane Austen", "url": "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "license": "Public domain in the USA; Project Gutenberg License (https://www.gutenberg.org/policy/license.html)"}
# (问题, 期望答案, 判对的关键词组：每组至少命中一个，不分大小写, 出处)
QUESTIONS = [
    ("This edition opens with a preface. Who wrote the preface, and which other Jane Austen novel does the preface say would share "
     "'the majority of at least competent votes' with Pride and Prejudice?", "George Saintsbury; Emma",
     [["Saintsbury"], ["Emma"]], "序言（书首约 0.2%，原文第 59、126-130 行）"),
    ("At the end of Chapter 1, how many years of experience does the narrator say had been insufficient to make Mrs. Bennet "
     "understand her husband's character?", "three-and-twenty (23) years",
     [["three-and-twenty", "twenty-three", "23"]], "第 1 章（约 5%，第 815 行）"),
    ("In Mr. Darcy's letter to Elizabeth, at which seaside town did Wickham persuade Georgiana to consent to an elopement, "
     "and how old was she then?", "Ramsgate; fifteen", [["Ramsgate"], ["fifteen", "15"]], "第 35 章达西的信（约 53%，第 7943-7951 行）"),
    ("In Mr. Gardiner's letter about Lydia and Wickham, what yearly allowance is Mr. Bennet asked to engage to give Lydia "
     "during his life?", "one hundred pounds per annum", [["hundred", "100"]], "第 49 章（约 76%，第 11350 行）"),
    ("According to the last sentence of the novel, who had been the means of uniting Elizabeth and Darcy, and how?",
     "the Gardiners (her uncle and aunt), by bringing her into Derbyshire", [["Gardiner", "uncle and aunt"]], "第 61 章最后一句（约 98%，第 14548 行）"),
]
BOOK_INTRO = ("Below is the complete text of a book from Project Gutenberg. Read it carefully; afterwards I will ask you questions "
              "about it. Answer each question briefly (one or two sentences), using only the book.\n\n<book>\n{body}\n</book>\n\n")
CLOSED_INTRO = ("I will ask you questions about Jane Austen's novel Pride and Prejudice (the 1894 George Allen edition with "
                "illustrations by Hugh Thomson). Answer each question briefly (one or two sentences), from memory.\n\n")
TAU_PICK = 6
LBW_ROWS = [114, 119]
SELF_TOKENS = 1_000_000
SELF_INTRO = ("Below is the STBLarge project itself: an inference engine for DeepSeek-V4.1-Flash on one DGX Spark. It contains, in order, "
              "the full source code, the project's design notes and research reports, and the git history with diffs (newest commit "
              "first), cut to fit the context. Read it carefully; afterwards I will ask you questions about it. Answer from the material."
              "\n\n<project>\n{body}\n</project>\n\n")
# (问题, 期望答案, 判对的关键词组, 出处)；第一题是开放题（不判对）
SELF_QUESTIONS = [
    ("What would you suggest to further optimize this engine? Give your most promising suggestions first, each with the evidence "
     "from the material behind it and the gain you expect.", "（开放题）", [], "全部"),
    ("In stbl/model.cu, what are the two constants that set the default turbo-mode expert cache headroom (the base in GiB and the "
     "bytes per context position)?", "kTurboBaseGiB = 4.0 GiB and kHostPerPos = 4096 bytes (4 KiB) per position",
     [["4096", "4 KiB", "4KiB"], ["4.0", "4 GiB", "4GiB"]], "源码 stbl/model.cu（kTurboBaseGiB / kHostPerPos）"),
    ("Which commit (short hash) turned the segmented CUDA Graph on by default (so that STBL_GRAPH=0 turns it off)?", "51b84c4",
     [["51b84c4"]], "提交历史 51b84c4（第 1M 上下文的后段）"),
    ("In stbl/kernels.cu, the MXFP4 GEMV kernels keep the old kernel's addition order. How are the products inside a block "
     "added, and in what order does the warp add the block sums?", "an xor-butterfly tree (warp shuffles); the block sums in block order",
     [["butterfly"], ["block order"]], "源码 stbl/kernels.cu（MXFP4 GEMV 注释）"),
    ("According to the roadmap, what pure-read bandwidth ceiling did the bandwidth probe measure on the GB10, in GB/s?",
     "about 240-245 GB/s (88-90% of the nominal 273)", [["240", "245"]], "notes roadmap.md（带宽上限探针）"),
    ("Which token id does the DSpark draft block use as its noise token?", "128799", [["128799"]], "源码 stbl/model.cu（kDsNoise）与 roadmap"),
]
TESTS = {"book-pp": 256, "book-closed": 256, "agent-tau6": 512, "story-lbw114": 32768, "story-lbw119": 32768,
         "self-1m": 2048}  # 名字 -> 每轮生成上限
PROBE_CTX = [131072, 262144, 524288, 1048576]


def book_body(bench):
    t = open(f"{bench}/gutenberg/pg{BOOK['id']}.txt", encoding="utf-8-sig").read()
    a = re.search(r"\*\*\* START OF TH(E|IS) PROJECT GUTENBERG EBOOK[^\n]*\n", t)
    b = re.search(r"\*\*\* END OF TH(E|IS) PROJECT GUTENBERG EBOOK", t)
    return t[a.end():b.start()].strip()


def fetch(bench):
    print(BOOK["title"], bs.get(BOOK["url"], f"{bench}/gutenberg/pg{BOOK['id']}.txt"))


def build(bench):
    sys.path.insert(0, os.path.join(CKPT, "encoding"))
    from encoding import encode_messages
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)

    def enc(msgs):
        return encode_messages(msgs, thinking_mode="chat")

    def turns_of(msgs):  # 每个助手轮之前新增的一段文本（同 bench_suite 的 τ-bench 处理）
        texts, prev = [], ""
        for i in [i for i, m in enumerate(msgs) if m["role"] == "assistant"]:
            full = enc(msgs[:i])
            assert full.startswith(prev), f"turn at message {i} does not extend the history"
            texts.append(full[len(prev):])
            prev = enc(msgs[:i + 1])
        return texts

    def qa(intro):  # 问答：助手位置先放占位回答，只为切出下一轮的新增段；实际上下文里是模型自己的回答
        msgs = []
        for k, (q, *_) in enumerate(QUESTIONS):
            msgs += [{"role": "user", "content": (intro if k == 0 else "") + f"Question {k + 1}: {q}"}, {"role": "assistant", "content": "X"}]
        return turns_of(msgs)

    out = f"{bench}/stress/inputs"
    os.makedirs(out, exist_ok=True)
    body = book_body(bench)
    import hashlib
    sha = hashlib.sha256(open(f"{bench}/gutenberg/pg{BOOK['id']}.txt", "rb").read()).hexdigest()
    qmeta = [{"q": q, "expect": e, "keys": k, "where": w} for q, e, k, w in QUESTIONS]
    specs = {"book-pp": (qa(BOOK_INTRO.format(body=body)), {**BOOK, "sha256": sha, "body_chars": len(body), "body_words": len(body.split()),
                                                           "body_tokens": len(tok.encode(body, add_special_tokens=False)), "questions": qmeta}),
             "book-closed": (qa(CLOSED_INTRO), {"questions": qmeta})}
    ep_all = json.load(open(f"{bench}/tau-bench/gpt-4o-airline.json"))
    order = sorted([i for i, e in enumerate(ep_all) if e["reward"] == 1],
                   key=lambda i: (-sum(m["role"] == "assistant" for m in ep_all[i]["traj"]), i))
    picks, seen = [], set()
    for i in order:
        if ep_all[i]["task_id"] not in seen and len(picks) < TAU_PICK:
            picks.append(i), seen.add(ep_all[i]["task_id"])
    tools = [bs.tau_tool(f"{bench}/tau-bench/tools/{t}.py") for t in bs.TAU_TOOLS]
    sysmsg = ep_all[picks[0]]["traj"][0]["content"]
    assert all(ep_all[i]["traj"][0]["content"] == sysmsg for i in picks)
    msgs, ref, owner = [{"role": "system", "content": sysmsg, "tools": tools}], [], []
    for n, i in enumerate(picks):
        for m in ep_all[i]["traj"][1:]:
            msgs.append(m)
            if m["role"] == "assistant":  # 数据集这一轮调用的工具名（只作对照，不进上下文）
                ref.append([c["function"]["name"] for c in (m.get("tool_calls") or [])])
                owner.append(n)
    specs["agent-tau6"] = (turns_of(msgs), {"episodes": picks, "task_ids": [ep_all[i]["task_id"] for i in picks],
                                            "trials": [ep_all[i]["trial"] for i in picks], "ref_tools": ref, "episode_of_turn": owner})
    for r in LBW_ROWS:
        row = [json.loads(l) for l in open(f"{bench}/longbench-write/longbench_write.jsonl")][r]
        specs[f"story-lbw{r}"] = ([enc([{"role": "user", "content": row["prompt"]}])], {"row": r, "type": row["type"], "length": row["length"],
                                                                                    "prompt": row["prompt"]})
    for name, (texts, meta) in specs.items():
        ids = [tok.encode(texts[0])] + [tok.encode(t, add_special_tokens=False) for t in texts[1:]]
        json.dump({"name": name, "cat": "stress", "tokens": TESTS[name], "meta": meta, "turns": [{"text": t, "ids": i} for t, i in zip(texts, ids)]},
                  open(f"{out}/{name}.json", "w"), ensure_ascii=False)
        print(f"{name}: {len(ids)} turns, input {sum(map(len, ids))} tokens (first {len(ids[0])}, later max {max(map(len, ids[1:]), default=0)})")


def build_self(bench, rev="main", research=None):
    """self-1m：用本仓库自己（源码、notes 笔记、提交历史，再有空间加实验总结）填满 SELF_TOKENS 个 token 的第一轮输入。"""
    sys.path.insert(0, os.path.join(CKPT, "encoding"))
    from encoding import encode_messages
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)

    def git(*a):
        return subprocess.run(["git", "-C", APP, *a], capture_output=True, check=True).stdout

    def files(r):
        return [f for f in git("ls-tree", "-r", "-z", "--name-only", r).decode().split("\0") if f]

    def show(r, f):
        try:
            return f"===== {f} =====\n" + git("show", f"{r}:{f}").decode("utf-8")
        except UnicodeDecodeError:  # 二进制文件跳过
            return None

    sha = git("rev-parse", rev).decode().strip()
    parts = [("source", f"##### Part 1: source code ({rev} {sha[:7]}) #####\n\n" + "\n".join(filter(None, (show(sha, f) for f in files(sha)))))]
    try:
        md = sorted((f for f in files("notes") if f.endswith(".md")), key=lambda f: (f != "roadmap.md", f))
        parts.append(("notes", "##### Part 2: design notes and research reports (notes branch) #####\n\n" + "\n".join(filter(None, (show("notes", f) for f in md)))))
    except subprocess.CalledProcessError:  # 没有 notes 分支（公开仓库）
        pass
    parts.append(("history", f"##### Part 3: git history of {rev} with diffs, newest first #####\n\n" +
                  git("log", "-p", "--no-color", "--format=commit %h%nDate: %ad%n%n%B", sha).decode("utf-8", "replace")))
    if research:
        import glob
        parts.append(("research", "##### Part 4: experiment summaries #####\n\n" + "\n".join(
            f"===== {os.path.relpath(f, research)} =====\n" + open(f, encoding="utf-8", errors="replace").read()
            for f in sorted(glob.glob(f"{research}/*/summary.txt")))))
    body = "\n\n".join(t for _, t in parts)
    starts, k = {}, 0
    for n, t in parts:
        starts[n], k = k, k + len(t) + 2
    msgs = []
    for k, (q, *_) in enumerate(SELF_QUESTIONS):
        msgs += [{"role": "user", "content": f"Question {k + 1}: {q}"}, {"role": "assistant", "content": "X"}]

    def first(c):  # 第一轮的文本与 token 数（正文截到 c 个字符）
        t = encode_messages([{"role": "user", "content": SELF_INTRO.format(body=body[:c]) + msgs[0]["content"]}], thinking_mode="chat")
        return t, len(tok.encode(t))

    lo, hi = 0, len(body)  # 最长的、第一轮不超过 SELF_TOKENS 的截断
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if first(mid)[1] <= SELF_TOKENS else (lo, mid - 1)
    text0, n0 = first(lo)
    msgs[0]["content"] = SELF_INTRO.format(body=body[:lo]) + msgs[0]["content"]
    texts, prev = [], ""
    for i in range(1, len(msgs), 2):
        full = encode_messages(msgs[:i], thinking_mode="chat")
        assert full.startswith(prev)
        texts.append(full[len(prev):])
        prev = encode_messages(msgs[:i + 1], thinking_mode="chat")
    assert texts[0] == text0
    ids = [tok.encode(texts[0])] + [tok.encode(t, add_special_tokens=False) for t in texts[1:]]
    meta = {"rev": rev, "sha": sha, "body_chars": lo, "body_chars_all": len(body), "first_turn_tokens": len(ids[0]),
            "parts": {n: {"chars_kept": max(0, min(lo - starts[n], len(t))), "chars": len(t)} for n, t in parts},
            "questions": [{"q": q, "expect": e, "keys": kk, "where": w} for q, e, kk, w in SELF_QUESTIONS]}
    os.makedirs(f"{bench}/stress/inputs", exist_ok=True)
    json.dump({"name": "self-1m", "cat": "stress", "tokens": TESTS["self-1m"], "meta": meta,
               "turns": [{"text": t, "ids": i} for t, i in zip(texts, ids)]}, open(f"{bench}/stress/inputs/self-1m.json", "w"), ensure_ascii=False)
    print(f"self-1m: {len(ids)} turns, first {len(ids[0])} tokens (body {lo} of {len(body)} chars); parts {meta['parts']}")


def open_lib(lib_path):
    lib = ctypes.CDLL(lib_path)
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    return lib


def worker(out_path, name, bench, lib_path, ctx=0):
    """bench_suite.run 的解码循环，加：阶段事件、每次验证的时间戳与累计缺失（算每 1k token 窗口）、每轮结果即时落盘。"""
    import torch
    sys.path[:0] = [os.path.dirname(os.path.abspath(lib_path)), os.path.join(APP, "stbl")]
    from run import VerifyCost, drafts_to_verify
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)
    eos = tok.eos_token_id
    spec = json.load(open(f"{bench}/stress/inputs/{name}.json"))
    turns, cap = [t["ids"] for t in spec["turns"]], spec["tokens"]
    ctx = ctx or -(-(sum(map(len, turns)) + len(turns) * (cap + 2) + 64) // 256) * 256  # --ctx: a larger context
    os.environ.setdefault("STBL_DSPARK", "1")
    evf = open(f"{out_path}/{name}.events.jsonl", "w")
    tf = open(f"{out_path}/{name}.turns.jsonl", "w")

    def ev(e, **kw):
        evf.write(json.dumps({"t": time.time(), "ev": e, **kw}) + "\n")
        evf.flush()

    lib = open_lib(lib_path)

    def check(r):
        if r < 0:
            ev("error", msg=lib.stbl_error(m).decode())
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    def step_n(toks):
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = torch.empty(len(toks), vocab, dtype=torch.float32)
        check(lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.data_ptr()), nx))
        return buf, list(nx)

    def misses():
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(m, ctypes.byref(h), ctypes.byref(mi))
        return mi.value

    err = ctypes.create_string_buffer(512)
    ev("load_start", ctx=ctx)
    t0 = time.time()
    m = lib.stbl_open(CKPT.encode(), ctx, 0, err, 512)
    if not m:
        ev("error", msg=err.value.decode())
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    ev("load_end")
    print(f"stress: {name} loaded in {time.time() - t0:.0f}s, ctx {ctx}, {len(turns)} turns, cap {cap}, "
          f"input {sum(map(len, turns))} tokens", flush=True)

    fed, gens, stats, plogs, pending = [], [], [], [], []
    for t, ids in enumerate(turns):
        feed = pending + ids
        ctx0 = sum(map(len, fed)) + sum(len(g) - 1 for g in gens)
        ev("prefill_start", turn=t, n=len(feed), pos=ctx0)
        t0 = time.time()
        buf = torch.empty(1, vocab, dtype=torch.float32)
        nx = [check(lib.stbl_prefill(m, (ctypes.c_int * len(feed))(*feed), len(feed), ctypes.c_void_p(buf.data_ptr())))]
        pre_s = time.time() - t0
        ev("decode_start", turn=t)
        fed.append(feed)
        out = [nx[-1]]
        m0, passes, t_draft, t_verify, verified = misses(), 0, 0.0, 0.0, 0
        dh0, dm0 = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh0), ctypes.byref(dm0))
        cost, draft_avg = VerifyCost(), 0.022
        plog = []  # 每次验证结束：(距解码开始秒数, 已生成 token 数, 本轮累计缺失)
        t0 = time.time()
        nxt_report = 1024
        while len(out) < cap and out[-1] != eos:
            d, conf = (ctypes.c_int * 5)(), (ctypes.c_float * 5)()
            t1 = time.time()
            check(lib.stbl_draft(m, out[-1], d, conf))
            t2 = time.time()
            draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            n_d = drafts_to_verify(list(conf), cost, draft_avg)
            buf, g = step_n([out[-1]] + list(d)[:n_d])
            cost.add(n_d + 1, time.time() - t2)
            t_draft, t_verify, verified = t_draft + t2 - t1, t_verify + time.time() - t2, verified + n_d
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            keep = min(next((q + 1 for q in range(k + 1) if g[q] == eos), k + 1), cap - len(out))
            check(lib.stbl_rollback(m, keep))
            passes += 1
            out += g[:keep]
            plog.append((round(time.time() - t0, 4), len(out), misses() - m0))
            if len(out) >= nxt_report:
                print(f"stress: turn {t} {len(out)} tokens, {time.time() - t0:.0f}s, {(len(out) - 1) / (time.time() - t0):.2f} tok/s", flush=True)
                nxt_report += 1024
        dec_s = time.time() - t0
        ev("decode_end", turn=t, n=len(out))
        dh, dm = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_draft_stats(m, ctypes.byref(dh), ctypes.byref(dm))
        steps = max(len(out) - 1, 1)
        st = {"turn": t, "context_start": ctx0, "prefill_tokens": len(feed), "prefill_s": round(pre_s, 3), "gen_tokens": len(out),
              "decode_s": round(dec_s, 3), "decode_tok_s": round((len(out) - 1) / dec_s, 3) if dec_s > 0 else None,
              "passes": passes, "tokens_per_pass": round((len(out) - 1) / max(passes, 1), 3),
              "drafts_verified_per_pass": round(verified / max(passes, 1), 3),
              "draft_ms": round(t_draft / max(passes, 1) * 1000, 1), "verify_ms": round(t_verify / max(passes, 1) * 1000, 1),
              "misses_per_token": round((misses() - m0) / steps, 2), "draft_misses_per_pass": round((dm.value - dm0.value) / max(passes, 1), 2),
              "eos": out[-1] == eos, "context_end": ctx0 + len(feed) + len(out) - 1}
        stats.append(st)
        plogs.append(plog)
        tf.write(json.dumps({**st, "text": tok.decode(out)}, ensure_ascii=False) + "\n")
        tf.flush()
        print(f"stress: turn {t} ctx {ctx0} prefill {len(feed)} tokens {pre_s:.1f}s ({len(feed) / pre_s:.1f} tok/s); "
              f"decode {len(out)} tokens {dec_s:.1f}s ({st['decode_tok_s']} tok/s), {st['tokens_per_pass']} tokens/pass, "
              f"verify {st['verify_ms']} ms, {st['misses_per_token']} misses/token, eos {st['eos']}", flush=True)
        gens.append(out)
        pending = [out[-1]] + ([] if out[-1] == eos else [eos])
    ev("close_start")
    lib.stbl_close(m)
    ev("close_end")
    gen = sum(len(g) - 1 for g in gens)
    dec, pre = sum(s["decode_s"] for s in stats), sum(s["prefill_s"] for s in stats)
    res = {"name": name, "lib": lib_path, "ctx": ctx, "turns": stats, "decode_tok_s": round(gen / dec, 3), "gen_tokens": sum(map(len, gens)),
           "prefill_tokens": sum(map(len, fed)), "prefill_s": round(pre, 1), "decode_s": round(dec, 1),
           "prefill_tok_s": round(sum(map(len, fed)) / pre, 2), "context_end": stats[-1]["context_end"],
           "misses_per_token": round(sum(s["misses_per_token"] * max(s["gen_tokens"] - 1, 1) for s in stats) / max(gen, 1), 2),
           "tokens_per_pass": round(gen / max(sum(s["passes"] for s in stats), 1), 3)}
    torch.save({"name": name, "fed_ids": fed, "gen_ids": gens, "pass_log": plogs, "text": [tok.decode(g) for g in gens]}, f"{out_path}/{name}.pt")
    json.dump(res, open(f"{out_path}/{name}.json", "w"), indent=1)
    print(f"stress: {name} decode {res['decode_tok_s']} tok/s over {gen} tokens; prefill {res['prefill_tokens']} tokens "
          f"{pre:.0f}s ({res['prefill_tok_s']} tok/s)", flush=True)


def probe_worker(out_path, ctx, lib_path):
    """只打开引擎（按 ctx 分配 KV、压缩 KV、索引、RoPE 表、逐层预填缓冲）再关掉。"""
    os.environ.setdefault("STBL_DSPARK", "1")
    lib = open_lib(lib_path)
    evf = open(f"{out_path}/probe-{ctx}.events.jsonl", "w")
    evf.write(json.dumps({"t": time.time(), "ev": "load_start", "ctx": ctx}) + "\n")
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(CKPT.encode(), ctx, 0, err, 512)
    evf.write(json.dumps({"t": time.time(), "ev": "load_end" if m else "error", "msg": err.value.decode()}) + "\n")
    evf.flush()
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    time.sleep(6)  # 让采样记下打开后的状态
    lib.stbl_close(m)
    evf.write(json.dumps({"t": time.time(), "ev": "close_end"}) + "\n")


# ---------------------------------------------------------------- 采样（父进程）
def read_meminfo():
    r = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        r[k] = int(v.split()[0])
    return r


def read_cpu():
    r = {}
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = line.split()
            v = list(map(int, f[1:9]))
            r[int(f[0][3:])] = (sum(v), v[3] + v[4], v[4])  # 总 jiffies、空闲（idle + iowait）、iowait
    return r


def read_proc(pid):
    try:
        st = open(f"/proc/{pid}/status").read()
        rss = int(re.search(r"VmRSS:\s+(\d+)", st).group(1))
        sw = int(re.search(r"VmSwap:\s+(\d+)", st).group(1))
        thr = int(re.search(r"Threads:\s+(\d+)", st).group(1))
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        cpu = int(f[11]) + int(f[12])
        try:
            rb = int(re.search(r"read_bytes:\s+(\d+)", open(f"/proc/{pid}/io").read()).group(1))
        except OSError:
            rb = -1
        return rss, sw, thr, cpu, rb
    except (OSError, AttributeError, IndexError):
        return None


def gpu_mem(pid):
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        rows = [l.split(",") for l in r.stdout.strip().splitlines() if "," in l]
        mine = sum(int(b) for a, b in rows if int(a) == pid)
        return mine, sum(int(b) for a, b in rows)
    except Exception:
        return -1, -1


def supervise(cmd, log_path, samples_path, timeout):
    """跑子进程，每 2 秒采样一行到 CSV；返回退出码。"""
    hz = os.sysconf("SC_CLK_TCK")
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    ncpu = len(read_cpu())
    cols = ["t", "mem_avail_mib", "mem_free_mib", "cached_mib", "swap_used_mib", "rss_mib", "proc_swap_mib", "threads",
            "proc_cpu_cores", "read_mib_s", "gpu_proc_mib", "gpu_all_mib", "sys_busy_pct", "sys_iowait_pct"] + [f"cpu{i}" for i in range(ncpu)]
    f = open(samples_path, "w")
    f.write(",".join(cols) + "\n")
    c0, p0, t_prev, gpu, t_gpu, t_start = read_cpu(), read_proc(p.pid), time.time(), (-1, -1), 0, time.time()
    rc = None
    while rc is None:
        time.sleep(2)
        rc = p.poll()
        if rc is None and time.time() - t_start > timeout:
            p.kill()  # 只杀自己启动的这个子进程（按 Popen 句柄，即 PID）
            rc = p.wait()
        now, mi, c1, p1 = time.time(), read_meminfo(), read_cpu(), read_proc(p.pid)
        if now - t_gpu >= 10:
            gpu, t_gpu = gpu_mem(p.pid), now
        dt = now - t_prev
        per = []
        for i in range(ncpu):
            tot = c1[i][0] - c0[i][0]
            per.append(100.0 * (tot - (c1[i][1] - c0[i][1])) / tot if tot > 0 else 0.0)
        tot = sum(c1[i][0] - c0[i][0] for i in range(ncpu))
        busy = 100.0 * (tot - sum(c1[i][1] - c0[i][1] for i in range(ncpu))) / tot if tot else 0.0
        iow = 100.0 * sum(c1[i][2] - c0[i][2] for i in range(ncpu)) / tot if tot else 0.0
        if p1 and p0:
            pc, rd = (p1[3] - p0[3]) / hz / dt, ((p1[4] - p0[4]) / dt / 2 ** 20 if p1[4] >= 0 else -1)
        else:
            pc, rd = 0.0, -1
        row = [round(now, 2), mi["MemAvailable"] // 1024, mi["MemFree"] // 1024, mi["Cached"] // 1024,
               (mi["SwapTotal"] - mi["SwapFree"]) // 1024, (p1[0] // 1024) if p1 else -1, (p1[1] // 1024) if p1 else -1,
               p1[2] if p1 else -1, round(pc, 2), round(rd, 1), gpu[0], gpu[1], round(busy, 1), round(iow, 1)] + [round(x, 1) for x in per]
        f.write(",".join(map(str, row)) + "\n")
        f.flush()
        c0, t_prev = c1, now
        if p1:
            p0 = p1
    f.close()
    return rc


def run(out, name, bench, lib, timeout=4 * 3600, ctx=0):
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.abspath(__file__), "_worker", out, name, "--bench", bench, "--lib", lib] + (["--ctx", str(ctx)] if ctx else [])
    rc = supervise(cmd, f"{out}/{name}.log", f"{out}/{name}.samples.csv", timeout)
    open(f"{out}/{name}.exit", "w").write(f"{rc}\n")
    return rc


def probe(out, lib):
    os.makedirs(out, exist_ok=True)
    for ctx in PROBE_CTX:
        cmd = [sys.executable, os.path.abspath(__file__), "_probe", out, str(ctx), "--lib", lib]
        rc = supervise(cmd, f"{out}/probe-{ctx}.log", f"{out}/probe-{ctx}.samples.csv", 900)
        open(f"{out}/probe-{ctx}.exit", "w").write(f"{rc}\n")


# ---------------------------------------------------------------- 汇总
def load_samples(path):
    lines = open(path).read().strip().splitlines()
    cols = lines[0].split(",")
    return cols, [dict(zip(cols, map(float, l.split(",")))) for l in lines[1:]]


def phases(events):
    """[(起, 止, 阶段名)]：load / prefill / decode / close。"""
    out, cur = [], None
    for e in events:
        k = {"load_start": "load", "prefill_start": "prefill", "decode_start": "decode", "close_start": "close"}.get(e["ev"])
        if k:
            if cur:
                out.append((cur[0], e["t"], cur[1]))
            cur = (e["t"], k)
        elif e["ev"] in ("load_end", "decode_end", "close_end", "error") and cur:
            out.append((cur[0], e["t"], cur[1]))
            cur = None
    if cur:
        out.append((cur[0], float("inf"), cur[1]))
    return out


def phase_of(t, ph):
    for a, b, k in ph:
        if a <= t - 1 and t <= b + 1:  # 采样窗口 2 秒：整段落在阶段里才算
            return k
    return "other"


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def phase_table(samples, ph, ncpu):
    lines = ["| 阶段 | 采样数 | MemAvailable 最低 GiB | 进程 RSS 最高 GiB | 系统 swap 最高 GiB | nvidia-smi 进程显存最高 GiB | "
             "进程 CPU（核，均值 / p95） | 全机忙 % 均值 | iowait % 均值 | 读盘 MiB/s 均值 |", "|---|---|---|---|---|---|---|---|---|---|"]
    core = ["| 阶段 | " + " | ".join(f"c{i}" for i in range(ncpu)) + " |", "|---|" + "---|" * ncpu]
    for k in ("load", "prefill", "decode", "close", "other"):
        s = [r for r in samples if phase_of(r["t"], ph) == k]
        if not s:
            continue
        g = [r["gpu_proc_mib"] for r in s if r["gpu_proc_mib"] >= 0]
        rd = [r["read_mib_s"] for r in s if r["read_mib_s"] >= 0]
        lines.append(f"| {k} | {len(s)} | {min(r['mem_avail_mib'] for r in s) / 1024:.1f} | {max(r['rss_mib'] for r in s) / 1024:.1f} | "
                     f"{max(r['swap_used_mib'] for r in s) / 1024:.1f} | {(max(g) / 1024) if g else float('nan'):.1f} | "
                     f"{sum(r['proc_cpu_cores'] for r in s) / len(s):.2f} / {pct([r['proc_cpu_cores'] for r in s], 0.95):.2f} | "
                     f"{sum(r['sys_busy_pct'] for r in s) / len(s):.1f} | {sum(r['sys_iowait_pct'] for r in s) / len(s):.1f} | "
                     f"{(sum(rd) / len(rd)) if rd else float('nan'):.0f} |")
        core.append(f"| {k} 均值 | " + " | ".join(f"{sum(r[f'cpu{i}'] for r in s) / len(s):.0f}" for i in range(ncpu)) + " |")
        core.append(f"| {k} p95 | " + " | ".join(f"{pct([r[f'cpu{i}'] for r in s], 0.95):.0f}" for i in range(ncpu)) + " |")
    return lines + ["", "每核占用 %（/proc/stat，忙 = 非 idle 非 iowait）："] + core


def timeline(samples, ph, n=40):
    t0 = samples[0]["t"]
    step = max(1, len(samples) // n)
    lines = ["| 秒 | 阶段 | MemAvailable GiB | RSS GiB | swap GiB | 进程显存 GiB | 进程 CPU 核 | 全机忙 % | 读盘 MiB/s |", "|---|---|---|---|---|---|---|---|---|"]
    for r in samples[::step]:
        lines.append(f"| {r['t'] - t0:.0f} | {phase_of(r['t'], ph)} | {r['mem_avail_mib'] / 1024:.1f} | {r['rss_mib'] / 1024:.1f} | "
                     f"{r['swap_used_mib'] / 1024:.1f} | {r['gpu_proc_mib'] / 1024:.1f} | {r['proc_cpu_cores']:.2f} | {r['sys_busy_pct']:.0f} | "
                     f"{r['read_mib_s']:.0f} |")
    return lines


def engine_lines(log):
    return [l for l in open(log).read().splitlines() if l.startswith("stbl:") and any(
        k in l for k in ("expert cache", "layer-wise prefill", "spec wait", "generation", "error", "context"))][:8]


def grade(text, keys):
    return all(any(k.lower() in text.lower() for k in grp) for grp in keys)


def report(out, bench):
    sys.path.insert(0, os.path.join(CKPT, "encoding"))
    from encoding import parse_message_from_completion_text
    L = [f"# STBLarge stress1（{time.strftime('%Y-%m-%d')}）", ""]
    # 上下文探测
    if os.path.exists(f"{out}/probe-{PROBE_CTX[0]}.log"):
        L += ["## 上下文上限探测（只打开引擎，不预填）", "", "| ctx | 退出码 | 载入 s | 专家缓存 / 逐层预填借用 | 打开后 MemAvailable GiB | 压缩 KV + 索引 K（算） GiB |",
              "|---|---|---|---|---|---|"]
        for ctx in PROBE_CTX:
            if not os.path.exists(f"{out}/probe-{ctx}.log"):
                continue
            ev = [json.loads(l) for l in open(f"{out}/probe-{ctx}.events.jsonl")] if os.path.exists(f"{out}/probe-{ctx}.events.jsonl") else []
            _, s = load_samples(f"{out}/probe-{ctx}.samples.csv")
            le = next((e["t"] for e in ev if e["ev"] == "load_end"), None)
            ls = next((e["t"] for e in ev if e["ev"] == "load_start"), None)
            after = [r["mem_avail_mib"] for r in s if le and le + 1 <= r["t"] <= le + 6]
            eng = "; ".join(l.replace("stbl: ", "") for l in engine_lines(f"{out}/probe-{ctx}.log") if "cache" in l or "prefill" in l)
            L.append(f"| {ctx} | {open(f'{out}/probe-{ctx}.exit').read().strip()} | {(le - ls) if le and ls else float('nan'):.0f} | {eng} | "
                     f"{(min(after) / 1024) if after else float('nan'):.1f} | {kv_gib(ctx):.2f} |")
        L.append("")
    for name in TESTS:
        if not os.path.exists(f"{out}/{name}.log"):
            continue
        spec = json.load(open(f"{bench}/stress/inputs/{name}.json"))
        rc = open(f"{out}/{name}.exit").read().strip() if os.path.exists(f"{out}/{name}.exit") else "?"
        turns = [json.loads(l) for l in open(f"{out}/{name}.turns.jsonl")] if os.path.exists(f"{out}/{name}.turns.jsonl") else []
        res = json.load(open(f"{out}/{name}.json")) if os.path.exists(f"{out}/{name}.json") else None
        log = open(f"{out}/{name}.log").read().splitlines()
        L += [f"## {name}", "", f"退出码 {rc}；输入 {sum(len(t['ids']) for t in spec['turns'])} token，{len(spec['turns'])} 轮，每轮上限 {spec['tokens']}；"
              f"完成 {len(turns)} 轮"]
        L += ["引擎：" + l for l in engine_lines(f"{out}/{name}.log")]
        L += [l for l in log if l.startswith(("stress: " + name, "Traceback", "stbl: context")) or "Error" in l or "error" in l][-6:]
        if res:
            L.append(f"合计：预填 {res['prefill_tokens']} token {res['prefill_s']} s（{res['prefill_tok_s']} tok/s）；生成 {res['gen_tokens']} token，"
                     f"解码 {res['decode_s']} s（{res['decode_tok_s']} tok/s），{res['tokens_per_pass']} token/次验证，{res['misses_per_token']} 缺失/token；"
                     f"上下文最终 {res['context_end']} token")
        L.append("")
        if name.startswith(("book", "self")) and turns:
            L += ["| 问 | 出处 | 起始上下文 | 预填 token | 预填 s | 预填 tok/s | 生成 token | 解码 tok/s | 判对 | 期望 | 模型回答 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for t in turns:
                q = spec["meta"]["questions"][t["turn"]]
                a = t["text"].replace("<｜end▁of▁sentence｜>", "").replace("\n", " ").replace("|", "/").strip()
                L.append(f"| Q{t['turn'] + 1} | {q['where']} | {t['context_start']} | {t['prefill_tokens']} | {t['prefill_s']:.1f} | "
                         f"{t['prefill_tokens'] / t['prefill_s']:.1f} | {t['gen_tokens']} | {t['decode_tok_s']} | {('对' if grade(a, q['keys']) else '错') if q['keys'] else '—'} | "
                         f"{q['expect']} | {a[:300]} |")
            graded = [t for t in turns if spec["meta"]["questions"][t["turn"]]["keys"]]
            L.append(f"自动判对 {sum(grade(t['text'], spec['meta']['questions'][t['turn']]['keys']) for t in graded)}/{len(graded)}"
                     "（关键词判定，回答全文见 turns.jsonl，已人工复核见 summary 结论）")
            L.append("")
        if name.startswith("agent") and turns:
            ref, own = spec["meta"]["ref_tools"], spec["meta"]["episode_of_turn"]
            L += ["| 轮 | 客户 | 起始上下文 | 预填 token | 预填 s | 生成 token | 解码 tok/s | EOS | DSML 解析 | 模型调用 | 数据集调用 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            ok = same = tc = 0
            for t in turns:
                try:
                    msg = parse_message_from_completion_text(t["text"], "chat")
                    names, parse = [c["function"]["name"] for c in msg["tool_calls"]], "ok"
                    ok += 1
                except Exception as e:  # noqa: BLE001
                    names, parse = [], ("截断" if not t["eos"] else f"失败: {str(e)[:40]}")
                tc += bool(names)
                same += names == ref[t["turn"]]
                L.append(f"| {t['turn']} | {own[t['turn']]} | {t['context_start']} | {t['prefill_tokens']} | {t['prefill_s']:.1f} | {t['gen_tokens']} | "
                         f"{t['decode_tok_s']} | {t['eos']} | {parse} | {','.join(names) or '（文字）'} | {','.join(ref[t['turn']]) or '（文字）'} |")
            L.append(f"DSML/格式解析通过 {ok}/{len(turns)}；含工具调用的轮 {tc}；与数据集同轮工具名（含都不调）一致 {same}/{len(turns)}")
            L += ["", "按起始上下文分段：", "| 上下文 | 轮数 | 平均预填 token | 平均预填 s | 预填 tok/s | 平均生成 token | 解码 tok/s |", "|---|---|---|---|---|---|---|"]
            for lo in range(0, max(t["context_start"] for t in turns) + 10000, 10000):
                g = [t for t in turns if lo <= t["context_start"] < lo + 10000]
                if g:
                    L.append(f"| {lo // 1000}k-{(lo + 10000) // 1000}k | {len(g)} | {sum(t['prefill_tokens'] for t in g) / len(g):.0f} | "
                             f"{sum(t['prefill_s'] for t in g) / len(g):.1f} | {sum(t['prefill_tokens'] for t in g) / sum(t['prefill_s'] for t in g):.1f} | "
                             f"{sum(t['gen_tokens'] for t in g) / len(g):.0f} | "
                             f"{sum(t['gen_tokens'] - 1 for t in g) / sum(t['decode_s'] for t in g):.2f} |")
            L.append("")
        if name.startswith("story") and os.path.exists(f"{out}/{name}.pt"):
            import torch
            pl = torch.load(f"{out}/{name}.pt")["pass_log"][0]
            L += ["每 1024 token 窗口：", "| token | 秒 | 解码 tok/s | token/次验证 | 缺失/token |", "|---|---|---|---|---|"]
            prev, edge = (0.0, 1, 0, 0), 1024
            for i, (tt, n, mi) in enumerate(pl):
                if n >= edge or i == len(pl) - 1:
                    np_ = i + 1 - prev[3]
                    L.append(f"| {prev[1]}-{n} | {tt - prev[0]:.1f} | {(n - prev[1]) / (tt - prev[0]):.2f} | {(n - prev[1]) / max(np_, 1):.2f} | "
                             f"{(mi - prev[2]) / max(n - prev[1], 1):.1f} |")
                    prev, edge = (tt, n, mi, i + 1), edge + 1024
            L.append("")
        if os.path.exists(f"{out}/{name}.samples.csv"):
            ev = [json.loads(l) for l in open(f"{out}/{name}.events.jsonl")] if os.path.exists(f"{out}/{name}.events.jsonl") else []
            cols, s = load_samples(f"{out}/{name}.samples.csv")
            ncpu = sum(c.startswith("cpu") for c in cols)
            ph = phases(ev)
            L += ["资源（每 2 秒采样，按阶段）："] + phase_table(s, ph, ncpu) + ["", "时间线（抽样）："] + timeline(s, ph) + [""]
    open(f"{out}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def kv_gib(ctx):
    """随 ctx 变的设备分配（model.cu load）：KV 源层的压缩 KV（ctx/ratio+1）× head_dim 与索引 K × index_head_dim（fp32），
    两张 RoPE 表 ctx × 64，idx_score ctx；不含逐层预填的借用缓冲（从专家缓存借，见引擎输出）。"""
    cfg = json.load(open(f"{CKPT}/config.json"))["text_config"]
    tot = 0
    for li in cfg["kv_source_layer_ids"]:
        r = max(cfg["compress_ratios"][li], 1)
        tot += (ctx // r + 1) * (cfg["head_dim"] + cfg["index_head_dim"]) * 4
    tot += 2 * ctx * cfg["qk_rope_head_dim"] * 4 + ctx * 4
    return tot / 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "build", "build-self", "run", "probe", "report", "_worker", "_probe"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--bench", default=bs.BENCH)
    ap.add_argument("--lib", default=os.path.join(APP, "stbl", "libstbl.so"))
    ap.add_argument("--ctx", type=int, default=0, help="run: open the engine with this context instead of the test's own")
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="run: seconds before the test is stopped")
    ap.add_argument("--rev", default="main", help="build-self: the commit whose source and history fill the context")
    ap.add_argument("--research", help="build-self: a directory of experiment folders (their summary.txt fill what space is left)")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.bench)
    elif a.cmd == "build":
        build(a.bench)
    elif a.cmd == "build-self":
        build_self(a.bench, a.rev, a.research)
    elif a.cmd == "run":
        sys.exit(run(a.args[0], a.args[1], a.bench, a.lib, timeout=a.timeout, ctx=a.ctx))
    elif a.cmd == "probe":
        probe(a.args[0], a.lib)
    elif a.cmd == "report":
        report(a.args[0], a.bench)
    elif a.cmd == "_worker":
        worker(a.args[0], a.args[1], a.bench, a.lib, a.ctx)
    else:
        probe_worker(a.args[0], int(a.args[1]), a.lib)


if __name__ == "__main__":
    main()
