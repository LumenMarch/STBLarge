"""The numbers stbl_open needs from the official checkpoint directory, as lines "key value value ...":
config.json's text_config (rope_scaling.* flattened; compress_ratios cut to num_hidden_layers, the main
layers'), and the Engram hash layout as the checkpoint's own inference/engram.py builds it (engram.layer_ids,
.primes [layer][n-gram size][head], .multipliers [layer][lookback], .token_map, .pad_id: the compressed id of
engram_pad_token_id). The token map needs the official tokenizer's normalizer, so stbl_open runs give() in the
calling Python process (numpy, sympy, tokenizers and torch, as the official inference code).
"""

import ctypes
import importlib.util
import json
import os
from types import SimpleNamespace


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


def give(ckpt, fn, out):
    """Hands the records to stbl_open: fn(data, size, out) is its C callback."""
    data = text(records(ckpt)).encode()
    ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p)(fn)(data, len(data), out)


if __name__ == "__main__":
    import sys
    sys.stdout.write(text(records(sys.argv[1])))
