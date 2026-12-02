"""Hy4-flash checks without a GPU or the weights (run.sh builds the C++ sides and calls these).

  check.py fake HEADERS CKPT_FILES OUT      a stand-in checkpoint: every shard of the real one (HEADERS: scripts/hy4/read_headers.py's
                                           dump) with its header at its real length and its data offsets, the data a hole (a sparse
                                           file: zeros, no disk), plus config.json and the index from CKPT_FILES
  check.py segments HEADERS OUTPUT          segments.cpp's lines (hy_expert_srcs) against the headers: every expert of every MoE
                                           layer, gate_up and down at shard data start + e * slice
  check.py engram CONFIG ENGRAM_BIN         HyEngramHash (engram_hash.h) against a transcription of the reference hash on random and
                                           edge-case token sequences, with the multipliers the engine draws (hy_hash_multipliers) checked against a
                                           transcription of draw_hash_multipliers
  check.py resident HEADERS OUTPUT          the bytes stbl_open's load uploaded (resident.cpp) against the tensors the recipe is meant
                                           to keep resident, by kind, next to the design's account (12.53 GB, the head, DFly)
"""
import json
import os
import random
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def headers(path):
    return json.load(open(path))


def tensors(h):
    """name -> (shard name, dtype, shape, absolute offset, bytes)."""
    out = {}
    for f, v in h.items():
        for n, t in v["tensors"].items():
            if n != "__metadata__":
                a, b = t["data_offsets"]
                out[n] = (f, t["dtype"], t["shape"], 8 + v["header_len"] + a, b - a)
    return out


def fake(hp, files, out):
    os.makedirs(out, exist_ok=True)
    for f, v in headers(hp).items():
        body = json.dumps(v["tensors"], separators=(",", ":")).encode()
        n = v["header_len"]
        if len(body) > n:
            raise SystemExit(f"{f}: header longer than the real one")
        end = max((t["data_offsets"][1] for k, t in v["tensors"].items() if k != "__metadata__"), default=0)
        with open(os.path.join(out, f), "wb") as fh:
            fh.write(struct.pack("<Q", n) + body + b" " * (n - len(body)))
            fh.truncate(8 + n + end)
    for name in ("config.json", "model.safetensors.index.json"):
        with open(os.path.join(files, name), "rb") as a, open(os.path.join(out, name), "wb") as b:
            b.write(a.read())
    print(f"fake: {len(headers(hp))} shards in {out}")


def segments(hp, outp):
    T = tensors(headers(hp))
    shards = sorted({v[0] for v in T.values()})  # StDir numbers the shards in name order
    idx = {s: i for i, s in enumerate(shards)}
    got = {}
    for line in open(outp):
        il, e, s0, o0, b0, s1, o1, b1, slot, down = map(int, line.split())
        got[(il, e)] = (s0, o0, b0, s1, o1, b1, slot, down)
    bad, n, layers = 0, 0, set()
    for name, (f, dt, shape, off, nbytes) in T.items():
        if not name.endswith("mlp.experts.gate_up_proj"):
            continue
        il = int(name.split(".")[2])
        dn = T[name.replace("gate_up_proj", "down_proj")]
        sg, sd = nbytes // shape[0], dn[4] // dn[2][0]
        layers.add(il)
        for e in range(shape[0]):
            want = (idx[f], off + e * sg, sg, idx[dn[0]], dn[3] + e * sd, sd, sg + sd, sg)
            n += 1
            if got.get((il, e)) != want:
                bad += 1
                if bad <= 5:
                    print(f"  layer {il} expert {e}: got {got.get((il, e))}, want {want}")
    same_shard = sum(1 for il in layers if T[f"model.layers.{il}.mlp.experts.gate_up_proj"][0] == T[f"model.layers.{il}.mlp.experts.down_proj"][0])
    print(f"segments: {n - bad} of {n} experts ({len(layers)} layers) at the headers' positions; E = {sg + sd} B "
          f"({sg} + {sd}); gate_up and down in one shard in {same_shard} of {len(layers)} layers")
    return bad == 0 and n == len(got) and n == 41 * 512


def draw_ref(seed, layer_id, ngram, vocab):
    """HYV4FlashEngramLayer.draw_hash_multipliers, line by line (PR #50903 c2ec850)."""
    import numpy as np
    half_bound = max(1, np.iinfo(np.int64).max // vocab // 2)
    generator = np.random.default_rng(seed + 10007 * layer_id)
    drawn = generator.integers(0, half_bound, size=ngram, dtype=np.int64)
    return (drawn * 2 + 1).tolist()


def hash_ref(tokens, lookup, pad, mult, primes, ngram, heads):
    """build_ngram_tokens + hash_ngrams + the head offsets, line by line in numpy int64 (PR #50903 c2ec850)."""
    import numpy as np
    ids = np.array(tokens, dtype=np.int64)[None]
    shifted = [ids]
    for offset in range(1, ngram):
        previous = np.pad(ids, ((0, 0), (offset, 0)), constant_values=pad)[:, :ids.shape[1]]
        doc = np.arange(ids.shape[1])[None]
        shifted.append(np.where(doc < offset, pad, previous))
    ng = np.stack(shifted, axis=-1)
    table_size = lookup.shape[0]
    compressed = lookup[np.minimum(ng, table_size - 1)]
    compressed = np.where(ng < table_size, compressed, lookup[pad])
    mixed = compressed.astype(np.int64) * np.array(mult, dtype=np.int64)
    out = []
    for size in range(2, ngram + 1):
        mix = mixed[..., 0]
        for o in range(1, size):
            mix = np.bitwise_xor(mix, mixed[..., o])
        start = (size - 2) * heads
        out.append(mix[..., None] % np.array(primes[start:start + heads], dtype=np.int64))
    hid = np.concatenate(out, axis=-1)[0]
    offs = np.cumsum([0] + list(primes[:-1]))
    return hid + offs


def engram(cfg_path, binary):
    import numpy as np
    cfg = json.load(open(cfg_path))["text_config"]
    ids, ngram, heads, pad = cfg["engram_layer_ids"], cfg["engram_max_ngram_size"], cfg["engram_n_head_per_ngram"], cfg["engram_pad_id"]
    vocab = 92620  # the checkpoint's compressed_vocab_size (shard metadata); the real map is read on Sparky
    ok = True
    rng = np.random.default_rng(7)
    n = 120818
    lookup = rng.integers(0, vocab, size=n, dtype=np.int64).astype(np.int32)
    lookup[pad] = 5
    seqs = [list(rng.integers(0, 120832, size=40)), [pad] * 5 + [0, 1, 2], [120817, 120818, 120831, pad, 0, 120000],
            list(rng.integers(0, 50, size=12)), [7]]
    lines = [f"lookup {n} {pad} {ngram} {heads}", " ".join(map(str, lookup.tolist()))]
    for i in ids:
        primes = [p for order in cfg["engram_layer_head_vocab_sizes"][str(i)] for p in order]
        lines.append(f"layer {i} {cfg['engram_seed']} {vocab} " + " ".join(map(str, primes)))
    for s in seqs:
        lines.append(f"seq {len(s)} " + " ".join(map(str, s)))
    out = subprocess.run([binary], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True).stdout.split("\n")
    got, mults = {}, {}
    for line in out:
        if line.startswith("mult "):
            v = line.split()
            mults[int(v[1])] = list(map(int, v[2:]))
        elif line:
            v = list(map(int, line.split()))
            got[tuple(v[:3])] = v[3:]
    for li, i in enumerate(ids):
        b = draw_ref(cfg["engram_seed"], i, ngram, vocab)
        if mults.get(li) != b:
            ok = False
            print(f"  multipliers of layer {i}: engine {mults.get(li)}, reference {b}")
    bad = total = 0
    for li, i in enumerate(ids):
        mult = mults.get(li)
        primes = [p for order in cfg["engram_layer_head_vocab_sizes"][str(i)] for p in order]
        for si, s in enumerate(seqs):
            want = hash_ref(s, lookup.astype(np.int64), pad, mult, primes, ngram, heads)
            for p in range(len(s)):
                total += 1
                if got.get((li, si, p)) != want[p].tolist():
                    bad += 1
                    if bad <= 3:
                        print(f"  layer {i} seq {si} pos {p}: got {got.get((li, si, p))}, want {want[p].tolist()}")
    print(f"engram: multipliers {'equal' if ok else 'DIFFER'} (4 layers); rows {total - bad} of {total} positions x {heads * (ngram - 1)} "
          f"heads equal to the reference hash")
    return ok and bad == 0


def resident(hp, outp):
    """The tensors the recipe keeps resident (models/hy_v4_flash/load.cu), by kind, in the bytes the load uploads (BF16 weights as
    they are, F32 as they are, small BF16 vectors widened to fp32 by upload_f32), against the load's count."""
    T = tensors(headers(hp))
    kinds = {}

    def add(kind, b):
        kinds[kind] = kinds.get(kind, 0) + b

    def numel(shape):
        n = 1
        for x in shape:
            n *= x
        return n
    for name, (f, dt, shape, off, nbytes) in T.items():
        if name.startswith("vit.") or name.startswith("model.dfly_layers.confidence_head"):
            continue
        dfly = name.startswith("model.dfly_layers.")
        widened = (dt == "BF16" and len(shape) == 1)  # upload_f32 (norms, biases, gates, the DFly sink)
        b = numel(shape) * 4 if widened else nbytes
        if dfly:
            add("dfly", b)
        elif name == "lm_head.weight":
            add("head", b)
        elif "experts.gate_up_proj" in name or "experts.down_proj" in name and "shared" not in name or "multi_head_embedding" in name \
                or name == "model.embed_tokens.weight" or name.endswith("lookup_table"):
            continue  # on the drive (experts, Engram tables, the embedding), or read to the host (the map)
        elif ".self_attn.compressed_indexer." in name:
            add("indexer", b)
        elif ".self_attn." in name:
            add("attention o_proj + gate" if ("o_proj" in name or "linear_gate" in name) else "attention q / kv (+ norms, sinks)", b)
        elif "shared_experts" in name:
            add("shared expert", b)
        elif "routed_expert_" in name:
            add("latent projections", b)
        elif ".mlp.gate." in name:
            add("router", b)
        elif "engram_layer" in name:
            add("Engram dense", b)
        elif "hc_" in name:
            add("hc", b)
        elif ".mlp." in name:
            add("dense FFN (layer 0)" if ".layers.0." in name else "norms", b)
        else:
            add("norms", b)
    got = {}
    for line in open(outp):
        k, v = line.split(":")
        got[k.strip()] = float(v)
    main = sum(v for k, v in kinds.items() if k not in ("dfly", "head"))
    for k in sorted(kinds, key=lambda k: -kinds[k]):
        print(f"  {k:40s} {kinds[k] / 1e9:7.3f} GB")
    print(f"  {'main model without the head (W_fix)':40s} {main / 1e9:7.3f} GB   (design: 12.53 GB, BF16 bytes)")
    want_main, want_dfly = main + kinds["head"], kinds["dfly"]
    ok = got["resident"] == want_main and got["resident_dfly"] - got["resident"] == want_dfly
    print(f"resident: the load uploaded {got['resident'] / 1e9:.3f} GB (expected {want_main / 1e9:.3f} = W_fix + head "
          f"{kinds['head'] / 1e9:.3f}), with DFly {got['resident_dfly'] / 1e9:.3f} (+{(got['resident_dfly'] - got['resident']) / 1e9:.3f}, "
          f"expected +{want_dfly / 1e9:.3f}); {'equal' if ok else 'DIFFER'}")
    print(f"  load's other device memory at ctx {int(got['ctx'])}: {got['device'] / 1e9:.3f} GB (KV, RoPE tables, scratch); with DFly "
          f"{got['device_dfly'] / 1e9:.3f} GB (its buffers; the output head's MXFP6 copy, about 0.29 GB, is sized by a kernel stub here: 0)")
    return ok


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    ok = {"fake": lambda: fake(*args) or True, "segments": lambda: segments(*args), "engram": lambda: engram(*args),
          "resident": lambda: resident(*args)}[cmd]()
    sys.exit(0 if ok else 1)
