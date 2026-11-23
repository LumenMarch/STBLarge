"""教师强制重放：引擎按一次运行记下的 token 逐位置前向，记每个生成位置的 logits（任何模型，只用 libstbl 的 C 接口）。

输入是 bench_suite.py run 的 NAME.ids.json（fed_ids：每轮喂进去的 token；gen_ids：每轮生成的 token，含预填后的第一个）。
第 t 轮先 stbl_prefill(fed_ids[t])，最后一个位置的 logits 预测 gen_ids[t][0]；再把 gen_ids[t][:-1] 每 --block 个一组
喂 stbl_step_n（1 = 解码形状；≤ 8），第 j 个位置的 logits 预测 gen_ids[t][j+1]。每轮的最后一个生成 token 不在本轮喂，
它在下一轮的 fed_ids 开头（bench_suite 的 pending），所以重放的上下文和原运行逐 token 相同。

每个预测位置记：引擎 argmax、前两名 logit（领先量 = 第一 - 第二）、强制 token 的 logit 与名次。
引擎重放自己的输出时 argmax 应处处等于强制 token（多位置 = 单位置、预填 = 逐 token 的逐位一致性）；不等处列在 json 里。

  force_replay.py OUT NAME IDS_JSON [--lib SO] [--model DIR] [--block N] [--logits full|topk|tf|none] [--dtype float32|float16]
                  [--topk K] [--ref DIR] [--ref-dtype float32|float16]
输出：
  OUT/NAME.force.json   设置、每轮位置数、argmax 不等处、对参考的统计（有 --ref 时）
  OUT/NAME.force.npz    每轮 t：argmax_t [n] int32、top2_t [n,2] float32、forced_logit_t [n] float32、forced_rank_t [n] int32
                        （有 --ref 时另有 dmax_t：|Δlogit| 在全词表上的最大值；dref_t：参考 argmax 处的 |Δlogit|；
                         ref_argmax_t、ref_lead_t：参考的 argmax 与领先量）
  --logits full：OUT/NAME.logits.t<t>.npy [n, vocab]（--dtype）；topk：OUT/NAME.topk.npz（idx_t、val_t，[n, K]）
  --logits tf：参考实现 ref/run_ref_tf.py 的布局（ref/tf_compare.py 直接读）。OUT/NAME.tf.f32 是裸的小端 float32、行优先，
                所有轮的预测位置按顺序一行一个；OUT/NAME.tf.json 记 name、source、source_sha256、seq_len、vocab、n_scored、
                turns [[start, n_fed, n_gen]…]、positions（token 流 seq = Σ_t (fed_ids[t] + gen_ids[t][:-1]) 里的下标）、
                targets（= 各轮 gen_ids 拼起来）、logits_file、dtype、shape、layout 与引擎跑法。--dtype 不管，总是 float32。
--ref DIR：DIR/NAME.logits.t<t>.npy（同一布局：[n, vocab]，每轮一个文件，行 = 上面的预测位置）逐行读入、在线比，
  不必另存引擎的全量 logits。参考那边的文件格式定下来后在 load_ref 对齐。
大文件的写和读都不留在页缓存：每写 / 读约 256 MiB 做一次 fdatasync + posix_fadvise(DONTNEED)。
引擎设置：STBL_DSPARK=0（不载入草稿头，重放不需要），其余开关照环境变量（逐层预填默认开，同 bench_suite）。
"""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(APP, "stbl"))
DROP = 256 << 20


def uncache(fd, sync=False):
    """写过 / 读过的部分清出页缓存（没有这两个调用的系统上什么也不做）。"""
    if sync and hasattr(os, "fdatasync"):
        os.fdatasync(fd)
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


class NpyWriter:
    """一个 [n, vocab] 的 .npy，逐行追加；写过的部分定期刷盘并清出页缓存。"""

    def __init__(self, path, n, vocab, dtype, header=True):  # header=False：裸数据（--logits tf）
        self.f = open(path, "wb")
        if header:
            np.lib.format.write_array_header_1_0(self.f, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
                                                          "fortran_order": False, "shape": (n, vocab)})
        self.dtype, self.done = dtype, 0

    def add(self, rows):
        self.f.write(np.ascontiguousarray(rows, self.dtype).tobytes())
        if self.f.tell() - self.done >= DROP:
            self.drop()

    def drop(self):
        self.f.flush()
        uncache(self.f.fileno(), sync=True)
        self.done = self.f.tell()

    def close(self):
        self.drop()
        self.f.close()


class NpyReader:
    """逐行读一个 [n, vocab] 的 .npy；读过的部分清出页缓存。"""

    def __init__(self, path):
        self.f = open(path, "rb")
        ver = np.lib.format.read_magic(self.f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(self.f)
        if fortran or len(shape) != 2:
            sys.exit(f"{path}: need a C-order [n, vocab] array")
        self.shape, self.dtype, self.done = shape, dtype, self.f.tell()

    def rows(self, k):
        b = self.f.read(k * self.shape[1] * self.dtype.itemsize)
        if self.f.tell() - self.done >= DROP:
            uncache(self.f.fileno())
            self.done = self.f.tell()
        return np.frombuffer(b, self.dtype).reshape(k, self.shape[1]).astype(np.float32)

    def close(self):
        uncache(self.f.fileno())
        self.f.close()


def load_ref(ref_dir, name, t, n, vocab):
    r = NpyReader(os.path.join(ref_dir, f"{name}.logits.t{t}.npy"))
    if r.shape != (n, vocab):
        sys.exit(f"--ref turn {t}: shape {r.shape}, the replay has {(n, vocab)}")
    return r


def open_engine(lib_path, ckpt, ctx):
    lib = ctypes.CDLL(lib_path)
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(ckpt.encode(), ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    return lib, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("ids")
    ap.add_argument("--lib", default=os.path.join(APP, "stbl", "libstbl.so"))
    ap.add_argument("--model", default=None, help="官方检查点目录（默认 STBL_OFFICIAL，否则默认模型的）")
    ap.add_argument("--block", type=int, default=1, help="生成段每次前向喂几个 token（1～8）")
    ap.add_argument("--logits", default="none", choices=["full", "topk", "tf", "none"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--ref", default="", help="参考的 logits 目录（NAME.logits.t<t>.npy），在线比")
    a = ap.parse_args()
    if not 1 <= a.block <= 8:
        sys.exit("--block: 1..8 (stbl_step_n)")
    if a.model is None:
        import model_registry
        a.model = model_registry.default_dir()
    ckpt = os.path.expanduser(a.model)
    os.makedirs(a.out, exist_ok=True)
    raw = open(a.ids, "rb").read()
    src = json.loads(raw)
    fed, gen = src["fed_ids"], src["gen_ids"]
    if len(fed) != len(gen):
        sys.exit(f"{a.ids}: {len(fed)} fed turns, {len(gen)} generated")
    ctx = -(-(sum(map(len, fed)) + sum(map(len, gen)) + 64) // 256) * 256
    os.environ.setdefault("STBL_DSPARK", "0")

    t0 = time.time()
    lib, m = open_engine(a.lib, ckpt, ctx)
    vocab = lib.stbl_vocab(m)
    load_s = time.time() - t0
    print(f"force: {a.name} loaded in {load_s:.0f}s, ctx {ctx}, {len(fed)} turns, "
          f"{sum(map(len, gen))} positions, block {a.block}", flush=True)

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    arrays, topk, mism, turns = {}, {}, [], []
    tf = None
    if a.logits == "tf":  # 与 ref/run_ref_tf.py 的 stream() 同一定义
        seq, tturns, positions, targets = [], [], [], []
        for feed, g in zip(fed, gen):
            tturns.append([len(seq), len(feed), len(g)])
            seq += feed
            positions.append(len(seq) - 1)
            for tok in g[:-1]:
                seq.append(tok)
                positions.append(len(seq) - 1)
            targets += g
        tf = NpyWriter(os.path.join(a.out, f"{a.name}.tf.f32"), len(positions), vocab, "<f4", header=False)
    acc = {"dmax": [], "dref": [], "lead_where_differs": []}
    t_run = time.time()
    for t, (feed, g) in enumerate(zip(fed, gen)):
        n = len(g)
        w = NpyWriter(os.path.join(a.out, f"{a.name}.logits.t{t}.npy"), n, vocab, a.dtype) if a.logits == "full" else tf
        ref = load_ref(a.ref, a.name, t, n, vocab) if a.ref else None
        am, t2, fl, fr = (np.empty(n, np.int32), np.empty((n, 2), np.float32), np.empty(n, np.float32), np.empty(n, np.int32))
        tk_i, tk_v = (np.empty((n, a.topk), np.int32), np.empty((n, a.topk), np.float32)) if a.logits == "topk" else (None, None)
        cmp_ = {k: np.empty(n, np.float32) for k in ("dmax", "dref", "ref_lead")} if ref else {}
        ref_am = np.empty(n, np.int32) if ref else None

        def take(rows, j0):  # rows [k, vocab]: the predictions of g[j0 : j0 + k]
            k = len(rows)
            for i in range(k):
                row, j = rows[i], j0 + i
                top = np.argpartition(row, -2)[-2:]
                top = top[np.argsort(row[top])[::-1]]
                am[j], t2[j] = top[0], row[top]
                fl[j] = row[g[j]]
                fr[j] = int(np.count_nonzero(row > row[g[j]]))
                if am[j] != g[j]:
                    mism.append({"turn": t, "pos": j, "forced": int(g[j]), "engine": int(am[j]),
                                 "engine_lead": float(t2[j, 0] - t2[j, 1]), "forced_behind": float(t2[j, 0] - fl[j])})
                if tk_i is not None:
                    p = np.argpartition(row, -a.topk)[-a.topk:]
                    p = p[np.argsort(row[p])[::-1]]
                    tk_i[j], tk_v[j] = p, row[p]
            if w:
                w.add(rows)
            if ref:
                rr = ref.rows(k)
                for i in range(k):
                    j, d = j0 + i, np.abs(rows[i] - rr[i])
                    ra = np.argpartition(rr[i], -2)[-2:]
                    ra = ra[np.argsort(rr[i][ra])[::-1]]
                    ref_am[j] = ra[0]
                    cmp_["ref_lead"][j] = rr[i][ra[0]] - rr[i][ra[1]]
                    cmp_["dmax"][j], cmp_["dref"][j] = d.max(), d[ra[0]]

        buf = np.empty((1, vocab), np.float32)
        nx = check(lib.stbl_prefill(m, (ctypes.c_int * len(feed))(*feed), len(feed), ctypes.c_void_p(buf.ctypes.data)))
        take(buf, 0)
        rows = np.empty((a.block, vocab), np.float32)
        nxt = (ctypes.c_int * a.block)()
        for j in range(0, n - 1, a.block):
            part = g[j:min(j + a.block, n - 1)]
            check(lib.stbl_step_n(m, (ctypes.c_int * len(part))(*part), len(part), ctypes.c_void_p(rows.ctypes.data), nxt))
            take(rows[:len(part)], j + 1)
        if w and w is not tf:
            w.close()
        if ref:
            ref.close()
        arrays.update({f"argmax_{t}": am, f"top2_{t}": t2, f"forced_logit_{t}": fl, f"forced_rank_{t}": fr})
        if tk_i is not None:
            topk.update({f"idx_{t}": tk_i, f"val_{t}": tk_v})
        if ref:
            arrays.update({f"dmax_{t}": cmp_["dmax"], f"dref_{t}": cmp_["dref"], f"ref_argmax_{t}": ref_am,
                           f"ref_lead_{t}": cmp_["ref_lead"]})
            acc["dmax"].append(cmp_["dmax"])
            acc["dref"].append(cmp_["dref"])
            dif = ref_am != am
            acc["lead_where_differs"].append(cmp_["ref_lead"][dif])
        turns.append({"turn": t, "fed": len(feed), "positions": n})
        print(f"force: turn {t} fed {len(feed)}, {n} positions, argmax ≠ forced so far {len(mism)}", flush=True)
    lib.stbl_close(m)
    if tf:
        tf.close()
        json.dump({"name": a.name, "source": os.path.abspath(a.ids), "source_sha256": hashlib.sha256(raw).hexdigest(),
                   "seq_len": len(seq), "vocab": vocab, "n_scored": len(positions), "turns": tturns,
                   "positions": positions, "targets": targets, "logits_file": f"{a.name}.tf.f32",
                   "dtype": "float32", "shape": [len(positions), vocab],
                   "layout": "raw little-endian float32, row-major; row j = logits after feeding seq[0..positions[j]]",
                   "engine": {"lib": a.lib, "model": ckpt, "block": a.block,
                              "env": {k: v for k, v in os.environ.items() if k.startswith("STBL_")}}},
                  open(os.path.join(a.out, f"{a.name}.tf.json"), "w"))

    res = {"name": a.name, "ids": os.path.abspath(a.ids), "lib": a.lib, "model": ckpt, "ctx": ctx, "block": a.block,
           "logits": a.logits, "dtype": a.dtype, "env": {k: v for k, v in os.environ.items() if k.startswith("STBL_")},
           "load_s": round(load_s, 1), "run_s": round(time.time() - t_run, 1), "turns": turns,
           "positions": int(sum(x["positions"] for x in turns)), "argmax_differs": len(mism), "differs": mism}
    if a.ref:
        dm, dr = np.concatenate(acc["dmax"]), np.concatenate(acc["dref"])
        ld = np.concatenate(acc["lead_where_differs"])
        q = lambda v: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}
        res["ref"] = {"dir": os.path.abspath(a.ref), "dmax": q(dm), "dref": q(dr), "argmax_differs_from_ref": int(len(ld)),
                      "ref_lead_where_differs_max": float(ld.max()) if len(ld) else None}
    np.savez(os.path.join(a.out, f"{a.name}.force.npz"), **arrays)
    if topk:
        np.savez(os.path.join(a.out, f"{a.name}.topk.npz"), **topk)
    json.dump(res, open(os.path.join(a.out, f"{a.name}.force.json"), "w"), indent=1)
    print(f"force: {a.name} {res['positions']} positions in {res['run_s']}s, argmax ≠ forced {len(mism)}"
          + (f"; vs ref |Δlogit| max over vocab median {res['ref']['dmax']['median']:.4g} p90 {res['ref']['dmax']['p90']:.4g} "
             f"max {res['ref']['dmax']['max']:.4g}, argmax ≠ ref {res['ref']['argmax_differs_from_ref']}" if a.ref else ""), flush=True)


if __name__ == "__main__":
    main()
