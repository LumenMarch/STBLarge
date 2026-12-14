"""stbl_close frees a model's memory: open, generate, close, then the same or another model again, in one process, on the real
models (run alone on the machine). Each item is one load: MemAvailable before stbl_open and after stbl_close (five reads a
second apart, after a short settle), the greedy ids of the first turn of a bench_suite.py input, and the sha256 of every step's full logits (so a second load
can be compared with the first, and a library with another one, bit for bit).

usage: test_close.py OUT.json [--tokens N] [--lib SO] CKPT_DIR=INPUT.json [CKPT_DIR=INPUT.json ...]
The engine's expert cache line ("stbl: expert cache N slots") of each load is in the process's stderr. Exit 0 when every load
opened and generated; 1 otherwise (OUT.json says which). STBL_HEAD_SCREEN=0 (full logits), STBL_DSPARK=1 and STBL_BW_PROBE=2 (as
bench_suite.py: the load reads every resident buffer) are set unless given.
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


def avail_gib():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return round(int(ln.split()[1]) / 2**20, 3)
    except OSError:
        pass
    return None


def status():
    out = {}
    try:
        for ln in open("/proc/self/status"):
            k, _, v = ln.partition(":")
            if k in ("VmRSS", "VmSwap"):
                out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("items", nargs="+", metavar="CKPT_DIR=INPUT.json")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--lib", default=os.path.join(HERE, "libstbl.so"))
    ap.add_argument("--settle", type=float, default=2.0, help="seconds after stbl_close before MemAvailable is read")
    ap.add_argument("--idle", type=int, default=0, help="MemAvailable read this many times (5 s apart) before the first load")
    a = ap.parse_args()
    for k, v in (("STBL_HEAD_SCREEN", "0"), ("STBL_DSPARK", "1"), ("STBL_BW_PROBE", "2")):
        os.environ.setdefault(k, v)
    sys.path.insert(0, HERE)
    import run
    run.raise_memlock()
    lib = ctypes.CDLL(a.lib)
    V, I = ctypes.c_void_p, ctypes.c_int
    for name, args, res in [("stbl_open", [ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), ("stbl_vocab", [V], I),
                            ("stbl_error", [V], ctypes.c_char_p), ("stbl_prefill", [V, V, I, V], I), ("stbl_step", [V, I, V], I),
                            ("stbl_close", [V], None)]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, res
    rec = {"lib": os.path.abspath(a.lib), "lib_sha256": hashlib.sha256(open(a.lib, "rb").read()).hexdigest(), "tokens": a.tokens,
           "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("STBL_")}, "loads": []}
    rec["idle_gib"] = []
    for k in range(a.idle):
        rec["idle_gib"].append(avail_gib())
        if k + 1 < a.idle:
            time.sleep(5)
    ok = True
    for i, item in enumerate(a.items):
        ckpt, _, inp = item.partition("=")
        ids = json.load(open(inp))["turns"][0]["ids"]
        ctx = -(-(len(ids) + a.tokens + 64) // 256) * 256
        r = {"i": i, "ckpt": ckpt, "input": inp, "prompt_ids": len(ids), "ctx": ctx, "avail_before_gib": avail_gib()}
        print(f"test_close: load {i}: {ckpt} ({len(ids)} prompt ids, ctx {ctx}), MemAvailable {r['avail_before_gib']} GiB", file=sys.stderr, flush=True)
        err = ctypes.create_string_buffer(512)
        t0 = time.time()
        m = lib.stbl_open(ckpt.encode(), ctx, 0, err, 512)
        r["load_s"] = round(time.time() - t0, 1)
        if not m:
            r["error"] = err.value.decode(errors="replace")
            rec["loads"].append(r)
            ok = False
            break
        vocab = lib.stbl_vocab(m)
        lg, h, out = np.zeros(vocab, np.float32), hashlib.sha256(), []
        t = lib.stbl_prefill(m, (I * len(ids))(*ids), len(ids), lg.ctypes.data)
        h.update(lg.tobytes())
        while t >= 0 and len(out) < a.tokens:
            out.append(t)
            if len(out) == a.tokens:
                break
            lg[:] = 0
            t = lib.stbl_step(m, t, lg.ctypes.data)
            h.update(lg.tobytes())
        if t < 0:
            r["error"] = lib.stbl_error(m).decode(errors="replace")
            ok = False
        r.update(ids=out, logits_sha256=h.hexdigest(), avail_open_gib=avail_gib(), status_open=status())
        t0 = time.time()
        lib.stbl_close(m)
        r["close_s"] = round(time.time() - t0, 2)
        time.sleep(a.settle)
        after = []
        for k in range(5):
            after.append(avail_gib())
            if k < 4:
                time.sleep(1)
        r.update(avail_after_gib=sorted(x for x in after if x is not None)[len(after) // 2] if None not in after else None, after_reads_gib=after,
                 status_after=status())
        print(f"test_close: load {i}: {len(out)} ids, closed in {r['close_s']} s, MemAvailable {r['avail_after_gib']} GiB", file=sys.stderr, flush=True)
        rec["loads"].append(r)
        json.dump(rec, open(a.out + ".part", "w"), indent=1)
        if not ok:
            break
    rec["ok"] = ok and len(rec["loads"]) == len(a.items)
    json.dump(rec, open(a.out, "w"), indent=1)
    sys.exit(0 if rec["ok"] else 1)


if __name__ == "__main__":
    main()
