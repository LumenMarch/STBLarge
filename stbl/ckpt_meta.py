"""The numbers stbl_open takes from the official checkpoint directory, as lines "key value value ...": config.json's
text_config (rope_scaling.* flattened; compress_ratios cut to num_hidden_layers, the main layers'), which the engine reads
itself (safetensors.cpp), and the Engram hash layout as the checkpoint's own inference/engram.py builds it
(engram.layer_ids, .primes [layer][n-gram size][head], .multipliers [layer][lookback], .token_map, .pad_id: the compressed
id of engram_pad_token_id). The token map needs the official tokenizer's Unicode normalizer, so the layout is made once,
here, and kept in stbl/meta/<the first 16 hex digits of tokenizer.json's sha256>.engram, which stbl_open reads and checks
against config.json.

usage: ckpt_meta.py CKPT            print every record (what stbl_open reads; STBL_META_DUMP=FILE writes its copy)
       ckpt_meta.py CKPT --write    write the Engram layout file into stbl/meta/
Needs the dev dependencies (pip install -e ".[dev]"): the official engram.py imports torch, numpy and sympy.
"""

import hashlib
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
# the config numbers the layout is made from (stbl_open checks them against config.json)
SOURCE = ["vocab_size", "engram_compressed_vocab_size", "engram_pad_token_id", "engram_layer_ids", "engram_max_ngram_size",
          "engram_vocab_size", "engram_n_heads", "engram_num_embeddings"]
LAYOUT = ["engram.layer_ids", "engram.primes", "engram.multipliers", "engram.pad_id", "engram.token_map"]


def records(ckpt):
    with open(os.path.join(ckpt, "config.json")) as f:
        cfg = json.load(f)["text_config"]
    out = dict(cfg)
    out.update({f"rope_scaling.{k}": v for k, v in cfg["rope_scaling"].items()})
    out["compress_ratios"] = cfg["compress_ratios"][:cfg["num_hidden_layers"]]

    spec = importlib.util.spec_from_file_location("official_engram", os.path.join(ckpt, "inference", "engram.py"))
    eng = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json"))

    class Tok:  # what build_compressed_token_map uses of the transformers tokenizer
        backend_tokenizer = tok

        def __len__(self):
            return tok.get_vocab_size(with_added_tokens=True)

    token_map, vocab = eng.build_compressed_token_map(Tok())
    if vocab != cfg["engram_compressed_vocab_size"] or len(token_map) != cfg["vocab_size"]:
        raise ValueError(f"Engram vocabulary mismatch: {vocab} compressed ids, {len(token_map)} tokens")
    layout = eng.EngramLayout.from_args(SimpleNamespace(**cfg))
    primes = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
    if [sum(row) for row in primes] != list(layout.num_embeddings):
        raise ValueError("Engram table size differs from the hash bucket layout")
    out["engram.layer_ids"] = list(layout.layer_ids)
    out["engram.primes"] = sum(primes, [])
    out["engram.multipliers"] = eng.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab).flatten().tolist()
    out["engram.token_map"] = token_map
    out["engram.pad_id"] = token_map[cfg["engram_pad_token_id"]]
    return out


def text(rec):
    """The numeric records, one per line; repr gives each float's double exactly (stbl_open reads it with strtod)."""
    lines = []
    for k, v in rec.items():
        vals = v if isinstance(v, (list, tuple)) else [v]
        if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vals):
            lines.append(" ".join([k, *map(repr, vals)]))
    return "\n".join(lines) + "\n"


def layout_file(ckpt):
    """(sha256 of tokenizer.json, the Engram layout file's text)."""
    with open(os.path.join(ckpt, "tokenizer.json"), "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    rec = records(ckpt)
    head = ("# STBLarge: the Engram hash layout of the DeepSeek checkpoint whose tokenizer.json has this sha256, made by\n"
            "# stbl/ckpt_meta.py --write with the checkpoint's inference/engram.py; stbl_open checks the config numbers.\n"
            f"tokenizer.sha256 {sha}\n")
    return sha, head + text({k: rec[k] for k in SOURCE + LAYOUT})


if __name__ == "__main__":
    if "--write" in sys.argv[2:]:
        sha, body = layout_file(sys.argv[1])
        path = os.path.join(HERE, "meta", f"{sha[:16]}.engram")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(body)
        print(path)
    else:
        sys.stdout.write(text(records(sys.argv[1])))
