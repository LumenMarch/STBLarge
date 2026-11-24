"""A small stand-in checkpoint for the STBL_ENT converter's tests (no GPU, no weights): GLM-5.3-Flash's routed-expert tensor
names and shapes (FP8 e4m3 gate / up [2048, 4096], down [4096, 2048], and their F32 block scales) for layer 3 and the MTP layer
45, EXPERTS experts each, in two shards (layer 45's expert 1 split across them, as the real MTP expert 197 is); the values random
with an exponent distribution like the real one's. config.json is the given one (GLM's), as the converter's identity reads it.
  fake_small.py CONFIG_JSON OUT [EXPERTS] [SEED]"""
import json
import os
import struct
import sys

import numpy as np

cfg, out = sys.argv[1], sys.argv[2]
E = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 7)
os.makedirs(out, exist_ok=True)
P = "model.language_model.layers.{L}.mlp.experts.{E}.{k}_proj."
SH = {"gate": (2048, 4096), "up": (2048, 4096), "down": (4096, 2048)}
EXP_P = np.array([1, 1, 2, 4, 9, 20, 45, 90, 160, 220, 200, 140, 70, 25, 8, 3], float)  # exponent field 0..15 (made up, weights-like)


def fp8(n, shift):
    p = np.roll(EXP_P, shift)
    e = rng.choice(16, size=n, p=p / p.sum()).astype(np.uint8)
    return ((rng.integers(0, 2, n, dtype=np.uint8) << 7) | (e << 3) | rng.integers(0, 8, n, dtype=np.uint8)).astype(np.uint8)


shards = {0: [], 1: []}
for L in (3, 45):
    for e in range(E):
        for i, (k, (r, c)) in enumerate(SH.items()):
            name = P.format(L=L, E=e, k=k)
            s = 0 if L == 3 or (e < 1) or (e == 1 and k != "up") else 1  # layer 45 expert 1: gate / down in shard 0, up in shard 1
            shards[s].append((name + "weight", "F8_E4M3", [r, c], fp8(r * c, L % 3 + i).tobytes()))
            shards[s].append((name + "weight_scale_inv", "F32", [r // 128, c // 128], np.full((r // 128) * (c // 128), 2.0 ** -9, np.float32).tobytes()))
wmap = {}
for s, ts in shards.items():
    fn = f"model-{s + 1:05d}-of-00002.safetensors"
    head, off = {}, 0
    for name, dt, shape, data in ts:
        head[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
        wmap[name] = fn
    hj = json.dumps(head).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(f"{out}/{fn}", "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj)
        for _, _, _, data in ts:
            f.write(data)
json.dump({"metadata": {}, "weight_map": wmap}, open(f"{out}/model.safetensors.index.json", "w"))
with open(cfg) as f, open(f"{out}/config.json", "w") as g:
    g.write(f.read())
print(f"fake_small: {out}: layers 3 and 45, {E} experts each, {sum(len(t[3]) for ts in shards.values() for t in ts) / 1e6:.0f} MB")
