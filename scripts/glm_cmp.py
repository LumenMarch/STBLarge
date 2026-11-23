"""GLM-5.3-Flash: greedy generation with the engine from the prompt ids of reference runs (branch glm-ref ref/run_ref_glm.py:
REF_DIR/logits/NAME.npz with prompt_ids, ids, logits; or NAME.pt as hy4_cmp.py reads), saved as OUT_DIR/logits/NAME.npz for
scripts/kl_stats.py / compare.py, so that the engine and the reference read the very same prompt. One engine load for every
prompt (stbl_reset between them). Generation stops at any of generation_config's eos ids.

usage: glm_cmp.py OUT_DIR REF_DIR [--names a,b,...] [--tokens N] [--ctx N] [--stepwise] [--spec] [--junk N] [--model DIR] [--lib PATH]
--stepwise feeds the prompt one position per forward; else stbl_prefill (the layer-wise prefill from 64 positions).
--spec decodes with the draft head (STBL_DSPARK=1: the MTP layer), each pass verifying the token and its drafts and keeping
the agreeing prefix; --junk N verifies the token and N wrong drafts every pass (rollback to 1: the KDA states' deferred commit
dropping every recorded position). Both must give the plain run's tokens. Per prompt the reply line gives the first position
where the engine's greedy token differs from the reference's.
"""
import argparse
import ctypes
import glob
import os
import sys
import time

import numpy as np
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
    ap.add_argument("--junk", type=int, default=0)
    ap.add_argument("--model", default=os.path.expanduser(os.environ.get("STBL_GLM", "~/models/GLM-5.3-Flash")))
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "stbl", "libstbl.so"))
    a = ap.parse_args()
    if a.spec:
        os.environ.setdefault("STBL_DSPARK", "1")
    refdir = os.path.join(a.ref, "logits") if os.path.isdir(os.path.join(a.ref, "logits")) else a.ref
    names = a.names.split(",") if a.names else sorted(os.path.basename(p).rsplit(".", 1)[0] for p in glob.glob(os.path.join(refdir, "*.np[z]"))
                                                      + glob.glob(os.path.join(refdir, "*.pt")))
    os.makedirs(os.path.join(a.out, "logits"), exist_ok=True)
    import json
    eos = json.load(open(os.path.join(a.model, "generation_config.json"))).get("eos_token_id", [])
    eos = set(eos if isinstance(eos, list) else [eos])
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
    print(f"glm_cmp: loaded in {time.time() - t0:.0f}s", flush=True)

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
        rp = os.path.join(refdir, name + ".npz")
        ref = dict(np.load(rp)) if os.path.exists(rp) else torch.load(os.path.join(refdir, name + ".pt"))
        ids = [int(t) for t in ref["prompt_ids"]]
        ref_ids = [int(t) for t in ref["ids"]]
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
        while len(out) < a.tokens and out[-1] not in eos:
            if a.junk:
                junk = [(out[-1] + 1 + i) % vocab for i in range(a.junk)]
                lg, nx = step_n([out[-1]] + junk)
                k = 0
                while k < a.junk and junk[k] == nx[k]:
                    k += 1
                check(lib.stbl_rollback(m, k + 1))
                for i in range(k + 1):
                    out.append(nx[i]), lgs.append(lg[i].clone())
            elif a.spec:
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
        out, lgs = out[:a.tokens], lgs[:a.tokens]
        div = next((i for i in range(min(len(out), len(ref_ids))) if out[i] != ref_ids[i]), None)
        np.savez(os.path.join(a.out, "logits", name + ".npz"), prompt_ids=np.array(ids), ids=np.array(out),
                 logits=torch.stack(lgs).numpy())
        print(f"glm_cmp: {name}: prompt {len(ids)}, {len(out)} tokens in {passes} passes, prefill {t2 - t1:.1f}s, "
              f"decode {time.time() - t2:.1f}s; first difference from the reference: {div}", flush=True)


if __name__ == "__main__":
    main()
