"""Engine DSpark drafts against the official reference's (ref/run_ref.py --dspark), on the real model.

usage: test_draft.py REF.pt   (REF has prompt_ids, ids, drafts; run as an stb task)
Feeds prompt + the reference's tokens one position at a time; before feeding ids[s] (s >= 1) it drafts
after ids[s] and compares with the reference's drafts[s - 1]. Prints how many of the 5 draft tokens
match the reference's, and the accepted length of each against the reference's greedy tokens.
"""
import ctypes
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = os.environ.get("STBL_GGUF", "/home/joyzhang14/models/stbl/DeepSeek-V4.1-Flash-1017-STBL.gguf")
os.environ.setdefault("STBL_DSPARK", GGUF.removesuffix(".gguf") + "-dspark.gguf")


def accepted(d, ids, s):
    k = 0
    while k < len(d) and s + 1 + k < len(ids) and d[k] == ids[s + 1 + k]:
        k += 1
    return k


def main():
    ref = torch.load(sys.argv[1])
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(GGUF.encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    for t in ref["prompt_ids"]:
        if lib.stbl_step(m, t, None) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    ids, drafts = ref["ids"], ref["drafts"]
    same, prefix, acc_e, acc_r, n = 0, 0, [], [], 0
    d = (ctypes.c_int * 5)()
    conf = (ctypes.c_float * 5)()
    for s in range(len(ids)):
        if 1 <= s and s - 1 < len(drafts) and s + 5 < len(ids):
            if lib.stbl_draft(m, ids[s], d, conf) < 0:
                sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
            mine, theirs = list(d), drafts[s - 1]
            same += mine == theirs
            k = 0
            while k < 5 and mine[k] == theirs[k]:
                k += 1
            prefix += k
            acc_e.append(accepted(mine, ids, s))
            acc_r.append(accepted(theirs, ids, s))
            n += 1
            if n <= 3:
                print(f"step {s}: engine {mine} conf {[round(x, 2) for x in conf]} reference {theirs}", flush=True)
        if lib.stbl_step(m, ids[s], None) < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    print(f"drafts identical {same}/{n}, mean agreeing prefix {prefix / max(n, 1):.2f} of 5; accepted per step "
          f"engine {sum(acc_e) / max(n, 1):.2f}, reference {sum(acc_r) / max(n, 1):.2f}", flush=True)


if __name__ == "__main__":
    main()
