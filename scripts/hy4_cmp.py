"""Greedy generation with the engine from the prompt ids of reference runs (ref/run_ref_hy4.py's OUT.pt: prompt_ids, ids,
logits), saved in the same form for scripts/kl_stats.py / compare.py, so that the engine and the reference read the very same
prompt (no tokenizer involved). One engine load for every prompt (stbl_reset between them).

usage: hy4_cmp.py OUT_DIR REF_DIR [--names a,b,...] [--tokens N] [--ctx N] [--stepwise] [--spec] [--model DIR] [--lib PATH]
--stepwise feeds the prompt one position per forward (with STBL_DUMP: the residual streams after every layer of every
position, as scripts/layer_diff.py reads them against STBL_REF_DUMP); else stbl_prefill (forwards of 8 positions for
Hy4-flash). --spec decodes with the draft head (STBL_DSPARK=1: DFly), each pass verifying the token and its 5 drafts and
keeping the agreeing prefix; the tokens must equal the plain run's. Per prompt the reply line gives the first position
where the engine's greedy token differs from the reference's.
"""
import argparse
import ctypes
import glob
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("ref")
    ap.add_argument("--names", default="")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--stepwise", action="store_true")
    ap.add_argument("--spec", action="store_true")
    ap.add_argument("--model", default=os.path.expanduser(os.environ.get("STBL_HY4", "~/models/Hy4-flash")))
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "stbl", "libstbl.so"))
    a = ap.parse_args()
    if a.spec:
        os.environ.setdefault("STBL_DSPARK", "1")
    names = a.names.split(",") if a.names else sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(a.ref, "*.pt")))
    os.makedirs(a.out, exist_ok=True)
    lib = ctypes.CDLL(a.lib)
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_prefill.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_reset.argtypes = [ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    t0 = time.time()
    m = lib.stbl_open(a.model.encode(), a.ctx, 0, err, 512)
    if not m:
        sys.exit(f"stbl: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)
    print(f"hy4_cmp: loaded in {time.time() - t0:.0f}s", flush=True)

    def check(rc):
        if rc < 0:
            sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
        return rc

    def step_n(toks):  # -> logits [n][vocab], greedy next tokens
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = torch.empty(len(toks), vocab, dtype=torch.float32)
        check(lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.data_ptr()), nx))
        return buf, list(nx)

    for name in names:
        ref = torch.load(os.path.join(a.ref, name + ".pt"))
        ids = list(ref["prompt_ids"])
        lib.stbl_reset(m)
        t1 = time.time()
        if a.stepwise:
            for t in ids:
                lg, nx = step_n([t])
            logits, nxt = lg[0], nx[0]
        else:
            logits = torch.empty(vocab, dtype=torch.float32)
            nxt = check(lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), ctypes.c_void_p(logits.data_ptr())))
        t2 = time.time()
        out, lgs, passes = [nxt], [logits.clone()], 0
        while len(out) < a.tokens and out[-1] != 120025:  # <｜hy_end:opensource｜>
            if a.spec:
                d, c = (ctypes.c_int * 8)(), (ctypes.c_float * 8)()
                nd = check(lib.stbl_draft(m, out[-1], d, c))
                lg, nx = step_n([out[-1]] + list(d[:nd]))
                k = 0
                while k < nd and d[k] == nx[k]:
                    k += 1
                check(lib.stbl_rollback(m, k + 1))
                for i in range(k + 1):
                    out.append(nx[i]), lgs.append(lg[i].clone())
            else:
                lg, nx = step_n([out[-1]])
                out.append(nx[0]), lgs.append(lg[0].clone())
            passes += 1
        end = out.index(120025) + 1 if 120025 in out else a.tokens  # a pass may accept drafts past the end token
        out, lgs = out[:min(end, a.tokens)], lgs[:min(end, a.tokens)]
        div = next((i for i in range(min(len(out), len(ref["ids"]))) if out[i] != ref["ids"][i]), None)
        torch.save({"prompt_ids": ids, "ids": out, "logits": torch.stack(lgs), "text": ""}, os.path.join(a.out, name + ".pt"))
        print(f"hy4_cmp: {name}: prompt {len(ids)}, {len(out)} tokens in {passes} passes, prefill {t2 - t1:.1f}s, "
              f"decode {time.time() - t2:.1f}s; first difference from the reference: {div}", flush=True)


if __name__ == "__main__":
    main()
