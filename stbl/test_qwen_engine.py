"""Qwen3.8-Flash-Next's engine invariants on the real checkpoint (run alone on the machine; the 4-bit one by default).

usage: test_qwen_engine.py INPUT.json [--ckpt DIR] [--ctx C] [--steps S] [--checks a,b,...]
INPUT is a bench_suite.py input (its first turn's ids are the prompt). Checks (all by default), each printed as one line
"ok|FAIL <name>: ..." (exit status 1 when any fails):
  cols      a forward of n = 2 .. 8 positions = n one-position forwards (logits bit for bit; the decode role both ways)
  rollback  8 positions, keep k, go on = the kept prefix and the same tokens one by one (logits bit for bit)
  passes    the prompt's prefill in one pass = in two passes of over 8 positions each (the same role: last logits bit for bit)
  session   state saved after the prefill, another prompt run, the state loaded: the next S greedy steps bit for bit
  resident  (4-bit checkpoint) after the prefill and S steps: no expert read from the drive (stbl_stats' misses stay at the load's)
  record    the prompt by prefill vs one position at a time: the largest |logit| difference and whether the greedy token agrees
            (recorded, not a pass / fail: with STBL_QW_VLLM_PREFILL=1 the 4-bit checkpoint's prefill has a role of its own)
  pfdec     (not in the default list) the same two runs as record, the last logits bit for bit: the prefill computes as the
            decode path does
The draft head's on / off token identity is a separate run (scripts' qwen-e3 task: the same prompt decoded with STBL_DSPARK=1
and =0, the tokens compared).
"""

import argparse
import ctypes
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def lib_open(ckpt, ctx):
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    vp, ip, fp = ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
    lib.stbl_open.restype = vp
    lib.stbl_open.argtypes = [ctypes.c_char_p, ip, ip, ctypes.c_char_p, ip]
    lib.stbl_step.argtypes = [vp, ip, fp]
    lib.stbl_step_n.argtypes = [vp, vp, ip, fp, vp]
    lib.stbl_prefill.argtypes = [vp, vp, ip, fp]
    lib.stbl_rollback.argtypes = [vp, ip]
    lib.stbl_reset.argtypes = [vp]
    lib.stbl_vocab.argtypes = [vp]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [vp]
    lib.stbl_stats.argtypes = [vp, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    lib.stbl_state_size.restype = ctypes.c_size_t
    lib.stbl_state_size.argtypes = [vp]
    lib.stbl_state_save.restype = ctypes.c_int64
    lib.stbl_state_save.argtypes = [vp, vp, ctypes.c_size_t]
    lib.stbl_state_load.argtypes = [vp, vp, ctypes.c_size_t]
    err = ctypes.create_string_buffer(4096)
    m = lib.stbl_open(ckpt.encode(), ctx, 0, err, len(err))
    if not m:
        sys.exit(f"stbl_open: {err.value.decode()}")
    return lib, m


class Engine:
    def __init__(self, ckpt, ctx):
        self.lib, self.m = lib_open(ckpt, ctx)
        self.V = self.lib.stbl_vocab(self.m)

    def ok(self, r, what):
        if r < 0:
            sys.exit(f"{what}: {self.lib.stbl_error(self.m).decode()}")
        return r

    def step(self, tok):
        lg = np.empty(self.V, np.float32)
        nxt = self.ok(self.lib.stbl_step(self.m, tok, lg.ctypes.data), "stbl_step")
        return nxt, lg

    def step_n(self, toks):
        t = np.asarray(toks, np.int32)
        lg = np.empty((len(toks), self.V), np.float32)
        nx = np.empty(len(toks), np.int32)
        self.ok(self.lib.stbl_step_n(self.m, t.ctypes.data, len(toks), lg.ctypes.data, nx.ctypes.data), "stbl_step_n")
        return nx, lg

    def prefill(self, toks):
        t = np.asarray(toks, np.int32)
        lg = np.empty(self.V, np.float32)
        nxt = self.ok(self.lib.stbl_prefill(self.m, t.ctypes.data, len(toks), lg.ctypes.data), "stbl_prefill")
        return nxt, lg

    def misses(self):
        h, mi = ctypes.c_uint64(), ctypes.c_uint64()
        self.lib.stbl_stats(self.m, ctypes.byref(h), ctypes.byref(mi))
        return mi.value

    def save(self):
        buf = np.empty(self.lib.stbl_state_size(self.m), np.uint8)
        n = self.ok(self.lib.stbl_state_save(self.m, buf.ctypes.data, buf.size), "stbl_state_save")
        return buf[:n].copy()

    def load(self, buf):
        self.ok(self.lib.stbl_state_load(self.m, buf.ctypes.data, buf.size), "stbl_state_load")

    def greedy(self, tok, steps):
        out = []
        for _ in range(steps):
            tok, lg = self.step(tok)
            out.append((tok, lg))
        return out


def same(a, b):
    return np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--ckpt", default=os.path.expanduser(os.environ.get("STBL_QWEN", "~/models/Qwen3.8-Flash-Next-NVFP4")))
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--checks", default="cols,rollback,passes,session,resident,record")
    ap.add_argument("--max-prompt", type=int, default=2048, help="the prompt's first N ids (keeps the run short)")
    a = ap.parse_args()
    ids = json.load(open(a.input))["turns"][0]["ids"][:a.max_prompt]
    checks = a.checks.split(",")
    e = Engine(a.ckpt, a.ctx)
    if os.path.exists("/proc/self/status"):  # the load's memory: VmSwap > 0 is "swapped out at load" (the run is flagged)
        print(" ".join(l.replace("\t", " ") for l in open("/proc/self/status").read().splitlines() if l.startswith(("VmRSS", "VmSwap"))), flush=True)
    bad = 0

    def report(ok, name, text):
        nonlocal bad
        bad += not ok
        print(f"{'ok' if ok else 'FAIL'} {name}: {text}", flush=True)

    e.lib.stbl_reset(e.m)
    nxt, _ = e.prefill(ids)
    base = e.save()
    misses0 = e.misses()
    if "cols" in checks or "rollback" in checks:
        toks = [t for t, _ in e.greedy(nxt, 8)]
        e.load(base)
        one = [e.step(t)[1] for t in [nxt] + toks[:7]]
        if "cols" in checks:
            for n in range(2, 9):  # every width a verify forward takes (1 + up to 7 drafts: the draft head's default on the 4-bit one)
                e.load(base)
                _, lg = e.step_n([nxt] + toks[:n - 1])
                report(all(same(lg[j], one[j]) for j in range(n)), "cols", f"{n} positions in one forward vs one at a time")
        if "rollback" in checks:
            for k in (1, 3, 6):
                e.load(base)
                e.step_n([nxt] + toks[:7])
                e.lib.stbl_rollback(e.m, k)
                _, lg = e.step(([nxt] + toks)[k])
                report(same(lg, one[k]), "rollback", f"8 positions, keep {k}, the next position's logits vs one at a time")
    if "passes" in checks and len(ids) >= 40:
        # the same role and router variant in the whole pass and in both halves: each over 8 positions (W8A8), and all at most
        # 128 rows or all over 128 (the router's softmax variant splits there); 129 .. 257 ids cannot be halved so: the first 128
        pids = ids[:128] if 128 < len(ids) < 258 else ids
        cut = len(pids) // 2
        e.lib.stbl_reset(e.m)
        e.prefill(pids[:cut])
        _, lg2 = e.prefill(pids[cut:])
        e.lib.stbl_reset(e.m)
        _, lg1 = e.prefill(pids)
        report(same(lg1, lg2), "passes", f"{len(pids)} ids in one pass vs {cut} + {len(pids) - cut}")
    if "session" in checks:
        e.load(base)
        want = e.greedy(nxt, a.steps)
        e.lib.stbl_reset(e.m)
        e.prefill(ids[: max(9, len(ids) // 3)][::-1])  # another prompt in between
        e.greedy(7, 4)
        e.load(base)
        got = e.greedy(nxt, a.steps)
        report(all(w[0] == g[0] and same(w[1], g[1]) for w, g in zip(want, got)), "session", f"{a.steps} steps after a state load")
    if "resident" in checks:
        e.load(base)
        e.greedy(nxt, a.steps)
        report(e.misses() == misses0, "resident", f"misses {misses0} after the prefill, {e.misses()} after {a.steps} steps")
    if "record" in checks or "pfdec" in checks:
        e.lib.stbl_reset(e.m)
        lg_pf = e.prefill(ids)[1]
        e.lib.stbl_reset(e.m)
        lg_dec = None
        for t in ids:
            _, lg_dec = e.step(t)
        d = float(np.max(np.abs(lg_pf - lg_dec)))
        print(f"record prefill vs decode: max |logit diff| {d:.6g}, greedy {int(np.argmax(lg_pf))} vs {int(np.argmax(lg_dec))}", flush=True)
        if "pfdec" in checks:
            report(same(lg_pf, lg_dec), "pfdec", f"{len(ids)} ids by prefill vs one at a time, the last logits")
    print("errors:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
