"""Several-position forwards against one-position forwards, on the real model (run as an stb task).

usage: test_batch.py REF.pt [--extra N]
REF.pt is a run.py output (prompt_ids, ids, logits). Pass 1 feeds prompt + generated ids one position
at a time and keeps going greedily for N more positions, checking the generated part against REF's
logits; pass 2 feeds the same sequence in chunks of 2..8 positions (stbl_step_n); pass 3 feeds chunks
with garbage positions appended and rolls them back (stbl_rollback). Passes 2 and 3 must reproduce
pass 1's logits bit for bit. With STBL_HEAD_SCREEN=1, pass 4 feeds chunks without logits (the screened head) and checks
the greedy tokens and top two logits against pass 1.
"""

import argparse
import ctypes
import os
import random
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.environ.get("STBL_OFFICIAL", "/home/joyzhang14/models/DeepSeek-V4.1-Flash-1017")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("--extra", type=int, default=64)
    a = ap.parse_args()
    ref = torch.load(a.ref)
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_reset.argtypes = [ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(CKPT.encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)

    def check(rc):
        if rc < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return rc

    # pass 1: one position at a time
    seq = list(ref["prompt_ids"])
    seq_logits = []
    lg = torch.empty(vocab, dtype=torch.float32)
    t0 = time.time()
    for t in seq:
        nxt = check(lib.stbl_step(m, t, ctypes.c_void_p(lg.data_ptr())))
        seq_logits.append(lg.clone())
    n_gen = len(ref["ids"]) + a.extra
    for step in range(n_gen):
        if step < len(ref["ids"]):
            same = torch.equal(lg, ref["logits"][step])
            if not same or nxt != ref["ids"][step]:
                print(f"pass 1: step {step} differs from {a.ref} (token {nxt} vs {ref['ids'][step]})", flush=True)
                break
        seq.append(nxt)
        nxt = check(lib.stbl_step(m, nxt, ctypes.c_void_p(lg.data_ptr())))
        seq_logits.append(lg.clone())
    else:
        print(f"pass 1: {len(ref['ids'])} generated steps identical to {a.ref}", flush=True)
    L = torch.stack(seq_logits)
    print(f"pass 1: {len(seq)} positions in {time.time() - t0:.0f}s", flush=True)

    def run_chunks(sizes, garbage):
        lib.stbl_reset(m)
        out, p, k = [], 0, 0
        rng = random.Random(0)
        t0 = time.time()
        while p < len(seq):
            n = min(sizes[k % len(sizes)], len(seq) - p)
            g = min(garbage[k % len(garbage)], 8 - n)
            k += 1
            toks = seq[p:p + n] + [rng.randrange(vocab) for _ in range(g)]
            arr = (ctypes.c_int * len(toks))(*toks)
            nx = (ctypes.c_int * len(toks))()
            buf = torch.empty(len(toks), vocab, dtype=torch.float32)
            check(lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.data_ptr()), nx))
            if g:
                check(lib.stbl_rollback(m, n))
            out.append(buf[:n].clone())
            p += n
        got = torch.cat(out)
        rows = [i for i in range(len(seq)) if not torch.equal(got[i], L[i])]
        return rows, time.time() - t0

    rows, dt = run_chunks([3, 8, 1, 5, 6, 2, 7, 4], [0])
    print(f"pass 2 (chunks 1..8): {len(rows)} of {len(seq)} positions differ {rows[:10]} ({dt:.0f}s)", flush=True)
    rows, dt = run_chunks([2, 3, 1, 4, 5], [3, 1, 4, 2])
    print(f"pass 3 (chunks + rolled-back garbage): {len(rows)} of {len(seq)} positions differ {rows[:10]} ({dt:.0f}s)", flush=True)
    if hasattr(lib, "stbl_head_screen_mode"):
        lib.stbl_head_screen_mode.argtypes = [ctypes.c_void_p]
        lib.stbl_top2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    if hasattr(lib, "stbl_head_screen_mode") and lib.stbl_head_screen_mode(m) == 1:
        lib.stbl_reset(m)
        bad, p, k, t0 = [], 0, 0, time.time()
        sizes = [3, 8, 1, 5, 6, 2, 7, 4]
        while p < len(seq):
            n = min(sizes[k % len(sizes)], len(seq) - p)
            k += 1
            nx, t2 = (ctypes.c_int * n)(), torch.empty(n, 2, dtype=torch.float32)
            check(lib.stbl_step_n(m, (ctypes.c_int * n)(*seq[p:p + n]), n, None, nx))
            if lib.stbl_top2(m, ctypes.c_void_p(t2.data_ptr())) != n:
                sys.exit("pass 4: no top two logits")
            bad += [p + j for j in range(n) if nx[j] != int(L[p + j].argmax()) or not torch.equal(t2[j], L[p + j].topk(2).values)]
            p += n
        print(f"pass 4 (screened head, chunks 1..8): {len(bad)} of {len(seq)} positions differ in token or top two {bad[:10]} "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
