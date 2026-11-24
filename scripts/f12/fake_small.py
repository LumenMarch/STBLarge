"""A stand-in Hy4-flash checkpoint with fewer routed experts, for the f12 checks without a GPU (scripts/f12/run.sh): the real
shard headers (scripts/hy4/read_headers.py's dump) with every per-expert tensor (experts.gate_up_proj, experts.down_proj,
mlp.gate.weight, mlp.gate.e_score_correction_bias) cut to E experts and the shards' data offsets laid out again, config.json's
n_routed_experts set to E, the data holes (sparse files: zeros) but for the layers given to --fill, whose routed experts'
tensors get random BF16 values of weight-like exponents (a 1 MiB random tile repeated; about 1 in 2000 values far from the
others, so that the converter sees escapes). --fill-experts N: only the first N experts of those layers (the rest zeros), which
keeps the stand-in and its f12 directory small on disk (both sparse).

  fake_small.py HEADERS CKPT_FILES OUT E [--fill SEED LAYERS] [--fill-experts N]     LAYERS: comma-separated layer numbers, e.g. 1,41
"""
import json
import os
import random
import struct
import sys

PER_EXPERT = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj", "mlp.gate.weight", "mlp.gate.e_score_correction_bias")
SIZE = {"BF16": 2, "F32": 4, "I32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}


def main(hp, files, out, E, fill, fill_layers, fill_experts=0):
    h = json.load(open(hp))
    os.makedirs(out, exist_ok=True)
    rnd = random.Random(fill)
    tile = bytearray(1 << 20)
    for i in range(0, len(tile), 2):
        ex = 118 + rnd.randrange(9) - (12 if rnd.randrange(2000) == 0 else 0)
        b = (rnd.randrange(2) << 15) | (ex << 7) | rnd.randrange(128)
        tile[i], tile[i + 1] = b & 0xFF, b >> 8
    for f, v in h.items():
        ts = [(n, t) for n, t in v["tensors"].items() if n != "__metadata__"]
        ts.sort(key=lambda x: x[1]["data_offsets"][0])
        new, at, fills = {}, 0, []
        for n, t in ts:
            shape = list(t["shape"])
            if n.endswith(PER_EXPERT):
                shape[0] = E
            nb = SIZE[t["dtype"]]
            for d in shape:
                nb *= d
            new[n] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [at, at + nb]}
            if n.endswith(PER_EXPERT[:2]) and n.split(".")[2] in fill_layers:
                fills.append((at, nb // shape[0] * min(fill_experts, shape[0]) if fill_experts else nb))
            at += nb
        body = json.dumps(new, separators=(",", ":")).encode()
        n = v["header_len"]
        with open(os.path.join(out, f), "wb") as fh:
            fh.write(struct.pack("<Q", n) + body + b" " * (n - len(body)))
            fh.truncate(8 + n + at)
            for off, nb in fills:
                fh.seek(8 + n + off)
                for o in range(0, nb, len(tile)):
                    fh.write(tile[:min(len(tile), nb - o)])
    cfg = json.load(open(os.path.join(files, "config.json")))
    (cfg["text_config"] if "text_config" in cfg else cfg)["n_routed_experts"] = E
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    with open(os.path.join(files, "model.safetensors.index.json"), "rb") as a, open(os.path.join(out, "model.safetensors.index.json"), "wb") as b:
        b.write(a.read())
    print(f"fake_small: {len(h)} shards, {E} routed experts a layer, layers {sorted(fill_layers) or 'none'} filled"
          f"{f' (their first {fill_experts} experts)' if fill_experts else ''}, in {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    fill, layers = 0, set()
    if "--fill" in a:
        i = a.index("--fill")
        fill, layers = int(a[i + 1]), set(a[i + 2].split(","))
        del a[i:i + 3]
    fe = 0
    if "--fill-experts" in a:
        i = a.index("--fill-experts")
        fe = int(a[i + 1])
        del a[i:i + 2]
    main(a[0], a[1], a[2], int(a[3]), fill, layers, fe)
