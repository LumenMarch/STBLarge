"""Router inputs and routes of speculative decoding, for predictor work (run as an stb task).

usage: collect_moe.py OUTDIR [--prompts scripts/prompts_train.json] [--tokens 64] [--conf 1]
Loads the engine once and decodes every prompt as run.py --spec does (8-position prefill, DSpark drafts
verified while confident), with STBL_DUMP_MOE writing each MoE layer's routes and router inputs to
OUTDIR/moe-<k>.bin and STBL_DUMP_ATTN each layer's attention input to OUTDIR/attn-<k>.bin. A run picks up after the prompts already saved, in a new moe-<k>.bin; OUTDIR/<name>.pt
holds each finished prompt (part file, order in it, prompt ids, generated ids, passes). Records start a
new prompt where layer 0 has first position 0.
"""
import argparse
import ctypes
import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
CKPT = os.environ.get("STBL_OFFICIAL", "/home/joyzhang14/models/DeepSeek-V4.1-Flash-1017")
GGUF = os.environ.get("STBL_GGUF", "/home/joyzhang14/models/stbl/DeepSeek-V4.1-Flash-1017-STBL.gguf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--prompts", default=os.path.join(HERE, "prompts_train.json"))
    ap.add_argument("--system", default="You are a helpful assistant")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--conf", type=float, default=1.0)
    a = ap.parse_args()
    prompts = json.load(open(a.prompts))
    todo = [n for n in prompts if not os.path.exists(os.path.join(a.out, f"{n}.pt"))]
    if not todo:
        print("collect: all prompts done", flush=True)
        return
    os.makedirs(a.out, exist_ok=True)
    part = f"moe-{len(glob.glob(os.path.join(a.out, 'moe-*.bin')))}.bin"
    os.environ["STBL_DUMP_MOE"] = os.path.join(a.out, part)
    os.environ["STBL_DUMP_ATTN"] = os.path.join(a.out, part.replace("moe-", "attn-"))  # attention inputs, same order
    os.environ.setdefault("STBL_DSPARK", GGUF.removesuffix(".gguf") + "-dspark.gguf")

    sys.path.insert(0, os.path.join(CKPT, "encoding"))
    from encoding import encode_messages
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CKPT)

    lib = ctypes.CDLL(os.path.join(APP, "stbl", "libstbl.so"))
    lib.stbl_open.restype = ctypes.c_void_p
    lib.stbl_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.stbl_step_n.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_draft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.stbl_rollback.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.stbl_reset.argtypes = [ctypes.c_void_p]
    lib.stbl_vocab.argtypes = [ctypes.c_void_p]
    lib.stbl_error.restype = ctypes.c_char_p
    lib.stbl_error.argtypes = [ctypes.c_void_p]
    err = ctypes.create_string_buffer(512)
    m = lib.stbl_open(GGUF.encode(), 4096, 0, err, 512)
    if not m:
        sys.exit(f"collect: {err.value.decode()}")
    vocab = lib.stbl_vocab(m)

    def check(rc):
        if rc < 0:
            sys.exit(f"collect: {lib.stbl_error(m).decode()}")

    def step_n(toks):
        arr, nx = (ctypes.c_int * len(toks))(*toks), (ctypes.c_int * len(toks))()
        buf = torch.empty(len(toks), vocab, dtype=torch.float32)
        check(lib.stbl_step_n(m, arr, len(toks), ctypes.c_void_p(buf.data_ptr()), nx))
        return list(nx)

    for order, name in enumerate(todo):
        lib.stbl_reset(m)
        msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": prompts[name]}]
        ids = tok.encode(encode_messages(msgs, thinking_mode="chat"))
        for p in range(0, len(ids), 8):
            nx = step_n(ids[p:p + 8])
        out_ids, passes = [nx[-1]], []
        while len(out_ids) < a.tokens and out_ids[-1] != tok.eos_token_id:
            d, conf = (ctypes.c_int * 5)(), (ctypes.c_float * 5)()
            check(lib.stbl_draft(m, out_ids[-1], d, conf))
            n_d = 1
            while n_d < 5 and conf[n_d] >= a.conf:
                n_d += 1
            g = step_n([out_ids[-1]] + list(d)[:n_d])
            k = 0
            while k < n_d and d[k] == g[k]:
                k += 1
            passes.append((list(conf), n_d, k))
            check(lib.stbl_rollback(m, k + 1))
            out_ids += g[:k + 1]
            if tok.eos_token_id in g[:k + 1]:
                del out_ids[out_ids.index(tok.eos_token_id) + 1:]
        torch.save({"part": part, "order": order, "prompt_ids": ids, "ids": out_ids[:a.tokens], "passes": passes},
                   os.path.join(a.out, f"{name}.pt"))
        print(f"collect: {name} {len(ids)} prompt + {len(out_ids)} generated in {len(passes)} passes", flush=True)
    lib.stbl_close.argtypes = [ctypes.c_void_p]
    lib.stbl_close(m)  # flushes STBL_DUMP_MOE


if __name__ == "__main__":
    main()
