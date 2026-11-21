"""A forward that throws, then the same token again: the greedy decode must go on as if nothing had happened (real model; run
alone on the machine).

usage: test_throw.py ANCHOR.ids.json [--tokens N] [--throw-at K ...]
ANCHOR is a bench_suite result (NAME.ids.json: fed_ids, gen_ids of the first turn). The prompt is prefilled (a short prompt by
forwards in chunks, so a small K fails inside the prefill: it is retried from the position reached), then N tokens are
decoded one at a time (stbl_step). With STBL_TEST_THROW=K the K-th forward throws right after the recipe's begin (its Engram
history appended, the background row read started: STBL_ENGRAM_URING=0 here, so that read is a thread that may still run);
the step is retried with the same token. The tokens must equal the anchor's first N, and every injected failure must have
been seen once. Each K is a fresh process (the variable is read at open).
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))


def child(a):
    j = json.load(open(a.anchor))
    fed, want = j["fed_ids"][0], j["gen_ids"][0][:a.tokens]
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    V, I = ctypes.c_void_p, ctypes.c_int
    for name, args, res in [("stbl_open", [ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), ("stbl_error", [V], ctypes.c_char_p),
                            ("stbl_prefill", [V, V, I, V], I), ("stbl_step", [V, I, V], I), ("stbl_pos", [V], I), ("stbl_close", [V], None)]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, res
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(CKPT.encode(), len(fed) + a.tokens + 64, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    thrown = []
    while True:  # a short prompt is prefilled by forwards in chunks: an injected failure there is retried from the position reached
        pos = lib.stbl_pos(m)
        rest = fed[pos:]
        t = lib.stbl_prefill(m, (ctypes.c_int * len(rest))(*rest), len(rest), None)
        if t >= 0:
            break
        e = lib.stbl_error(m).decode()
        if "STBL_TEST_THROW" not in e or lib.stbl_pos(m) >= len(fed):
            sys.exit(f"prefill at position {pos}: {e} (position now {lib.stbl_pos(m)})")
        thrown.append(lib.stbl_pos(m))
    got = [t]
    while len(got) < len(want):
        pos = lib.stbl_pos(m)
        r = lib.stbl_step(m, got[-1], None)
        if r < 0:
            e = lib.stbl_error(m).decode()
            if "STBL_TEST_THROW" not in e or lib.stbl_pos(m) != pos:
                sys.exit(f"step at position {pos}: {e} (position now {lib.stbl_pos(m)})")
            thrown.append(pos)
            continue
        got.append(r)
    lib.stbl_close(m)
    same = got == want
    first = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), None)
    print(json.dumps({"throw_at": os.environ.get("STBL_TEST_THROW", ""), "thrown_at_positions": thrown, "tokens": len(got),
                      "same_as_anchor": same, "first_diff": first}))
    return 0 if same else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("anchor")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--throw-at", type=int, nargs="*", default=[1, 7, 30])
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child(a)
    bad = 0
    for k in a.throw_at:
        env = dict(os.environ, STBL_TEST_THROW=str(k), STBL_ENGRAM_URING="0", STBL_DSPARK="0")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), a.anchor, "--tokens", str(a.tokens), "--child"], env=env,
                           capture_output=True, text=True)
        res = (r.stdout.strip().splitlines() or [""])[-1]
        ok = r.returncode == 0 and '"thrown_at_positions": []' not in res
        print(f"test_throw: K {k}: {res or r.stderr.strip()[-400:]} -> {'PASS' if ok else 'FAIL'}", flush=True)
        bad += not ok
    print(f"test_throw: RESULT {'PASS' if not bad else 'FAIL'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
