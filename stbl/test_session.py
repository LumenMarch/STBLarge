"""Session state save / restore against an unswitched run, on the real model (run alone on the machine).

usage: test_session.py INPUT.json OTHER.json [--prefix N [N ...]] [--passes P] [--ctx C] [--no-drafts]
INPUT / OTHER are bench_suite.py inputs (their first turn's ids). Pass 1 prefills INPUT and decodes P passes (DSpark drafts,
verify with full logits, rollback), recording every pass's drafts, confidences and verify logits. Pass 2 does the same but
after P / 2 passes saves the state, runs OTHER (prefill + a few passes) in between, loads the state and goes on: the drafts,
confidences and logits of the rest must equal pass 1 bit for bit (draft windows, compressor state, rollback log, history).
Pass 3 (prefix reuse): prefills the first N ids, saves, runs OTHER, loads, prefills the rest: the last position's logits and
the greedy decode of the first P / 2 passes must equal pass 1 bit for bit (the drafts may differ: their windows are written
in other batches; they only steer the verification). Several N: pass 3 once for each (a cut anywhere, inside a message too).
--no-drafts: every pass verifies its one token, no draft (a draft head whose state is not in the saved state, as Hy4-flash's and
GLM-5.3-Flash's, drafts only after a forward, so pass 2 cannot draft right after the load); then pass 2 compares the verify logits.
"""

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1214"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("other")
    ap.add_argument("--prefix", type=int, nargs="+", default=[0], help="0: the input's system prefix (up to the first <｜User｜>)")
    ap.add_argument("--passes", type=int, default=48)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--no-drafts", action="store_true", help="each pass verifies its one token (no draft head call)")
    a = ap.parse_args()
    os.environ.setdefault("STBL_DSPARK", "1")
    os.environ["STBL_DRAFT_LAZY"] = "0"  # full drafts: all 5 confidences compared
    ids = json.load(open(a.input))["turns"][0]["ids"]
    other = json.load(open(a.other))["turns"][0]["ids"]
    sys.path.insert(0, HERE)
    if 0 in a.prefix:  # (the tokenizer only for this)
        from run import Tok
        user = Tok(CKPT).convert_tokens_to_ids("<｜User｜>")
        a.prefix = [ids.index(user) if x == 0 else x for x in a.prefix]
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    V, I = ctypes.c_void_p, ctypes.c_int
    for name, args, res in [("stbl_open", [ctypes.c_char_p, I, I, ctypes.c_char_p, I], V), ("stbl_vocab", [V], I),
                            ("stbl_error", [V], ctypes.c_char_p), ("stbl_step_n", [V, V, I, V, V], I), ("stbl_rollback", [V, I], I),
                            ("stbl_draft", [V, I, V, V], I), ("stbl_prefill", [V, V, I, V], I), ("stbl_reset", [V], None),
                            ("stbl_state_size", [V], ctypes.c_size_t), ("stbl_state_save", [V, V, ctypes.c_size_t], ctypes.c_int64),
                            ("stbl_state_load", [V, V, ctypes.c_size_t], I), ("stbl_pos", [V], I), ("stbl_close", [V], None)]:
        f = getattr(lib, name)
        f.argtypes, f.restype = args, res
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(CKPT.encode(), a.ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)

    def check(r):
        if r < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return r

    def prefill(x):
        lg = np.empty(vocab, np.float32)
        return check(lib.stbl_prefill(m, (I * len(x))(*x), len(x), lg.ctypes.data)), lg

    def passes(tok0, n, start=0):  # -> records [(drafts, conf, logits, tokens)], next token
        rec, t = [], tok0
        for i in range(n):
            d, conf = (I * 5)(), (ctypes.c_float * 5)()
            if not a.no_drafts:
                check(lib.stbl_draft(m, t, d, conf))
            n_d = 0 if a.no_drafts else 1 + (start + i) % 5  # 1..5 drafts verified, so the rollbacks drop 0..5 positions
            toks = [t] + list(d)[:n_d]
            lg, nx = np.empty((len(toks), vocab), np.float32), (I * len(toks))()
            check(lib.stbl_step_n(m, (I * len(toks))(*toks), len(toks), lg.ctypes.data, nx))
            k = 0
            while k < n_d and d[k] == nx[k]:
                k += 1
            check(lib.stbl_rollback(m, k + 1))
            rec.append((list(d), np.array(conf, np.float32), lg[:k + 1].copy(), list(nx)[:k + 1]))
            t = nx[k]
        return rec, t

    times = {"save": [], "load": []}

    def save():
        t0 = time.perf_counter()
        n = lib.stbl_state_size(m)
        buf = np.empty(n, np.uint8)
        check(lib.stbl_state_save(m, buf.ctypes.data, n))
        times["save"].append(time.perf_counter() - t0)
        return buf

    def load(buf):
        t0 = time.perf_counter()
        check(lib.stbl_state_load(m, buf.ctypes.data, buf.nbytes))
        times["load"].append(time.perf_counter() - t0)

    def same(r1, r2, drafts=True):
        bad = []
        for i, (x, y) in enumerate(zip(r1, r2)):
            if drafts and (x[0] != y[0] or x[1].tobytes() != y[1].tobytes()):
                bad.append(f"pass {i}: drafts/conf differ")
            if x[3] != y[3] or x[2].shape != y[2].shape or x[2].tobytes() != y[2].tobytes():
                bad.append(f"pass {i}: verify tokens/logits differ")
        return bad if len(r1) == len(r2) else bad + [f"pass counts {len(r1)} / {len(r2)}"]

    half = a.passes // 2
    t0, lg0 = prefill(ids)
    ref, _ = passes(t0, a.passes)
    print(f"test_session: pass 1: {len(ids)} prompt ids, {a.passes} passes, {sum(len(r[3]) for r in ref)} tokens, pos {lib.stbl_pos(m)}", flush=True)

    lib.stbl_reset(m)
    t, _ = prefill(ids)
    r1, t = passes(t, half)
    st = save()
    pos = lib.stbl_pos(m)
    lib.stbl_reset(m)
    u, _ = prefill(other)
    passes(u, 7)
    load(st)
    r2, _ = passes(t, a.passes - half, half)
    bad = same(ref, r1 + r2, drafts=not a.no_drafts)
    print(f"test_session: pass 2 (save at pos {pos}, {st.nbytes / 2**20:.1f} MiB, other sequence, load): "
          + ("bit for bit" if not bad else "DIFFER " + "; ".join(bad[:5])), flush=True)

    for cut in a.prefix:
        lib.stbl_reset(m)
        _ = prefill(ids[:cut])
        snap = save()
        lib.stbl_reset(m)
        u, _ = prefill(other)
        passes(u, 3)
        load(snap)
        t, lg = prefill(ids[cut:])
        r3, _ = passes(t, half)
        bad = same(ref[:half], r3, drafts=False) + ([] if lg.tobytes() == lg0.tobytes() and t == t0 else ["prompt logits differ"])
        dsame = sum(x[0] == y[0] and x[1].tobytes() == y[1].tobytes() for x, y in zip(ref, r3))
        print(f"test_session: pass 3 (prefix {cut} of {len(ids)} ids, {snap.nbytes / 2**20:.1f} MiB): "
              + ("bit for bit" if not bad else "DIFFER " + "; ".join(bad[:5])) + f"; drafts identical in {dsame}/{half} passes", flush=True)
    old = snap.copy()  # the format before the state list (STBLSES1) must be refused, the engine left as it was
    old[:8] = np.frombuffer(b"STBLSES1", np.uint8)
    p0, r = lib.stbl_pos(m), lib.stbl_state_load(m, old.ctypes.data, old.nbytes)
    why = lib.stbl_error(m).decode() if r < 0 else ""
    ok = r < 0 and "STBLSES1" in why and lib.stbl_pos(m) == p0
    print(f"test_session: older format (STBLSES1): " + ("refused" if ok else f"NOT refused as expected ({r}, {why!r})"), flush=True)
    print("test_session: " + ", ".join(f"{k} {' / '.join(f'{x * 1e3:.1f}' for x in v)} ms" for k, v in times.items()), flush=True)
    lib.stbl_close(m)


if __name__ == "__main__":
    main()
