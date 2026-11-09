"""小段预填诊断：长会话里的短预填时间花在哪、两条路径（逐 8 位置 stbl_step_n / 逐层 stbl_prefill）按长度谁快。

先按 stress.py 的智能体会话（agent-tau6）回放到上下文 >= --warm（预填按默认的分界：< 64 走逐 8 位置，>= 64 走逐层；
解码同 stress.py：贪心 + DSpark 草稿头、每轮上限 512）；然后接着把后面各轮的输入拼成一条 token 流，按 --sizes 的长度
轮流切一段喂进去，每段交替用两条路径（每轮先后对调），喂完生成 --gen 个 token（同样的解码循环，输出留在上下文里）。
每段记：墙钟秒数、缺失专家数（stbl_stats）、进程读盘字节（/proc/self/io read_bytes）、stbl_timing 分段差、路径。
打开引擎时设 STBL_PF_MIN=8（只影响 stbl_prefill 的分界；回放阶段在 Python 里按 64 分路，与默认相同）。

用法：smallpf.py diag OUT NAME [--warm 10000] [--sizes 8,16,24,40,63,64,96,128,256] [--rounds 3] [--gen 32] [--lib SO]
      结果：OUT/NAME.jsonl（每段一行）、OUT/NAME.log；smallpf.py report OUT NAME 打印按长度 / 路径的中位数表。
"""
import argparse
import ctypes
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress as st  # noqa: E402

SECT = ["hc/norm", "engram", "attention", "router", "expert read", "expert compute", "shared expert", "head", "attention per position"]


def read_bytes():
    for line in open("/proc/self/io"):
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1


def diag(out, name, bench, lib_path, warm, sizes, rounds, gen):
    import torch
    sys.path[:0] = [os.path.dirname(os.path.abspath(lib_path)), os.path.join(st.APP, "stbl")]
    from run import VerifyCost, drafts_to_verify
    os.environ.setdefault("STBL_DSPARK", "1")
    os.environ.setdefault("STBL_PF_MIN", "8")
    spec = json.load(open(f"{bench}/stress/inputs/agent-tau6.json"))
    turns, cap = [t["ids"] for t in spec["turns"]], spec["tokens"]
    lib = st.open_lib(lib_path)
    lib.stbl_timing.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    from transformers import AutoTokenizer
    eos = AutoTokenizer.from_pretrained(st.CKPT).eos_token_id
    ctx = 65536
    err = ctypes.create_string_buffer(512)
    t0 = time.time()
    m = lib.stbl_open(st.CKPT.encode(), ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    print(f"smallpf: loaded in {time.time() - t0:.0f}s", flush=True)

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    def misses():
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        lib.stbl_stats(m, ctypes.byref(h), ctypes.byref(mi))
        return mi.value

    def timing():
        sec = (ctypes.c_double * 16)()
        n = lib.stbl_timing(m, sec, 16)
        return list(sec)[:n]

    def feed(ids, path):  # -> 最后一个位置之后的贪心 token
        if path == "lw":
            buf = torch.empty(1, vocab, dtype=torch.float32)
            return check(lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), ctypes.c_void_p(buf.data_ptr())))
        nx = (ctypes.c_int * 8)()
        for a in range(0, len(ids), 8):
            c = ids[a:a + 8]
            check(lib.stbl_step_n(m, (ctypes.c_int * len(c))(*c), len(c), None, nx))
        return nx[len(c) - 1]

    def decode(first, limit):  # stress.py 的解码循环；返回生成的 token（含 first）
        out = [first]
        cost, draft_avg = VerifyCost(), 0.022
        while len(out) < limit and out[-1] != eos:
            d, conf = (ctypes.c_int * 5)(), (ctypes.c_float * 5)()
            t1 = time.time()
            check(lib.stbl_draft(m, out[-1], d, conf))
            t2 = time.time()
            draft_avg = 0.9 * draft_avg + 0.1 * (t2 - t1)
            n_d = drafts_to_verify(list(conf), cost, draft_avg)
            toks = [out[-1]] + list(d)[:n_d]
            nx = (ctypes.c_int * len(toks))()
            check(lib.stbl_step_n(m, (ctypes.c_int * len(toks))(*toks), len(toks), None, nx))
            cost.add(n_d + 1, time.time() - t2)
            g = list(nx)
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            keep = min(next((q + 1 for q in range(k + 1) if g[q] == eos), k + 1), limit - len(out))
            check(lib.stbl_rollback(m, keep))
            out += g[:keep]
        return out

    f = open(f"{out}/{name}.jsonl", "w")
    pos, pending, t = 0, [], 0

    def measure(ids, path, kind):
        nonlocal pos
        m0, b0, tm0, w0 = misses(), read_bytes(), timing(), time.time()
        nxt = feed(ids, path)
        dt = time.time() - w0
        rec = {"kind": kind, "n": len(ids), "path": path, "pos": pos, "s": round(dt, 4), "misses": misses() - m0,
               "read_gib": round((read_bytes() - b0) / 2 ** 30, 3), "timing": [round(b - a, 4) for a, b in zip(tm0, timing())]}
        pos += len(ids)
        g0, gt0 = misses(), time.time()
        out = decode(nxt, gen if kind == "probe" else cap)
        rec.update(gen=len(out), gen_s=round(time.time() - gt0, 3), gen_misses=misses() - g0)
        pos += len(out) - 1
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"smallpf: {kind} n {len(ids)} {path} pos {rec['pos']} {dt:.3f}s misses {rec['misses']} read {rec['read_gib']} GiB; "
              f"gen {len(out)} {rec['gen_s']}s", flush=True)
        return out

    while pos < warm:  # 回放：默认分界
        ids = pending + turns[t]
        out = measure(ids, "lw" if len(ids) >= 64 else "step", "warm")
        pending = [out[-1]] + ([] if out[-1] == eos else [eos])
        t += 1
    stream = pending + [x for tt in turns[t:] for x in tt]
    i = 0
    for r in range(rounds):
        for s in sizes:
            for path in (("step", "lw") if (r + sizes.index(s)) % 2 == 0 else ("lw", "step")):
                if pos + s + gen + 8 >= ctx:
                    break
                measure(stream[i:i + s], path, "probe")
                i += s
    lib.stbl_close(m)
    f.close()


def report(out, name):
    R = [json.loads(l) for l in open(f"{out}/{name}.jsonl")]
    P = [r for r in R if r["kind"] == "probe"]
    print(f"{name}: probe 段 {len(P)}，位置 {P[0]['pos']} → {P[-1]['pos']}" if P else f"{name}: 无 probe 段")
    print("| n | 路径 | 段数 | 秒（中位） | 缺失专家（中位） | 读盘 GiB（中位） | GiB/s | 生成后 32 token 秒（中位） | timing 分段（中位，s） |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in sorted({r["n"] for r in P}):
        for path in ("step", "lw"):
            g = [r for r in P if r["n"] == n and r["path"] == path]
            if not g:
                continue
            med = lambda k: statistics.median(r[k] for r in g)
            tm = [statistics.median(r["timing"][i] for r in g) for i in range(len(g[0]["timing"]))]
            tms = " ".join(f"{SECT[i]} {v:.3f}" for i, v in enumerate(tm) if v > 0.0005)
            print(f"| {n} | {path} | {len(g)} | {med('s'):.3f} | {med('misses'):.0f} | {med('read_gib'):.2f} | "
                  f"{med('read_gib') / med('s'):.1f} | {med('gen_s'):.2f} | {tms} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diag", "report"])
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("--bench", default=st.bs.BENCH)
    ap.add_argument("--lib", default=os.path.join(st.APP, "stbl", "libstbl.so"))
    ap.add_argument("--warm", type=int, default=10000)
    ap.add_argument("--sizes", default="8,16,24,40,63,64,96,128,256")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gen", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "diag":
        diag(a.out, a.name, a.bench, a.lib, a.warm, [int(x) for x in a.sizes.split(",")], a.rounds, a.gen)
    else:
        report(a.out, a.name)


if __name__ == "__main__":
    main()
