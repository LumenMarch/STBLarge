"""A stand-in STBL_ENT directory for a checkpoint whose data are not there (scripts/glm_v1/fake_ckpt.py's: real headers, the data a
hole): ent.manifest exactly as stbl/entconv.cpp writes it (the checkpoint's identity, every expert's sources), tables.bin, and
index.bin saying every piece is stored as is; the layer files are holes of the right size. For the engine's load checks without
the weights (the pieces stored as is, their CRC32C the hole's zeros: the sample check passes). Writes almost nothing to the disk.
  fake_ent.py CKPT OUT [--bad-config]   (--bad-config: a wrong config CRC32C, which the load must refuse)"""
import json
import os
import re
import struct
import sys
import zlib  # noqa: F401  (crc32c below is our own: zlib's is CRC32, not Castagnoli)

ckpt, out = sys.argv[1], sys.argv[2]
bad = "--bad-config" in sys.argv
os.makedirs(out, exist_ok=True)
T = []
for i in range(256):
    c = i
    for _ in range(8):
        c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
    T.append(c)


def crc32c(b):
    c = 0xFFFFFFFF
    for x in b:
        c = T[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


wm = json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"]
heads = {}


def tensor(name):
    fn = wm[name]
    if fn not in heads:
        with open(f"{ckpt}/{fn}", "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hb = f.read(n)
        heads[fn] = (8 + n, json.loads(hb), struct.pack("<Q", n) + hb)
    start, h, _ = heads[fn]
    t = h[name]
    return fn, start + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0], t["shape"]


pats = ["model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight", "model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight",
        "model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight"]
layers = sorted({int(m.group(1)) for k in wm for m in [re.match(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.0\.gate_proj\.weight$", k)] if m})
E = 0
while f"model.language_model.layers.{layers[0]}.mlp.experts.{E}.gate_proj.weight" in wm:
    E += 1
segs = []
at = 0
for p in pats:
    fn, off, nb, shape = tensor(p.format(L=layers[0], E=0))
    segs.append((nb, shape[0], shape[1], at))
    at += nb
stride, PE = at, at // (2 << 20)
srcs, used = [], set()
for L in layers:
    for p, pat in enumerate(pats):
        for e in range(E):
            fn, off, nb, _ = tensor(pat.format(L=L, E=e))
            srcs.append(f"src {L} {p} {e} {fn} {off}")
            used.add(fn)
cfg = open(f"{ckpt}/config.json", "rb").read()
man = ["stbl-ent 1", "tag fake", "model_type glm5_next", f"config_crc32c {crc32c(cfg) ^ (1 if bad else 0):08x}"]
for fn in sorted(used):
    tensor(next(k for k, v in wm.items() if v == fn))
    man.append(f"shard {fn} {os.path.getsize(f'{ckpt}/{fn}')} {crc32c(heads[fn][2]):08x}")
tables = bytes([4] * 16) * (len(layers) * len(pats))  # 16 codes of 4 bits: a complete code
z = crc32c(bytes(2 << 20))  # a hole's 2 MiB: what a piece "as is" of the stand-in reads, and its checkpoint bytes
index = struct.pack("<4I", 2 << 20, 1, z, z) * (len(layers) * E * PE)
man += [f"experts {E}", f"expert_stride {stride}", f"pieces {PE}", f"segs {len(pats)}", f"index_crc32c {crc32c(index):08x}",
        f"tables_crc32c {crc32c(tables):08x}"]
man += [f"seg {p} {pat} {s[0]} {s[1]} {s[2]} {s[3]}" for p, (pat, s) in enumerate(zip(pats, segs))]
for i, L in enumerate(layers):
    man.append(f"layer {L} L{L:03d}.ent {i}")
    man += [s for s in srcs if s.startswith(f"src {L} ")]
raw = stride * E * len(layers)
man += [f"total {raw} {raw} {raw} 0 1.000000", "end"]
open(f"{out}/ent.manifest", "w").write("\n".join(man) + "\n")
open(f"{out}/tables.bin", "wb").write(tables)
open(f"{out}/index.bin", "wb").write(index)
for L in layers:
    with open(f"{out}/L{L:03d}.ent", "wb") as f:
        f.truncate(stride * E)
print(f"fake_ent: {out}: {len(layers)} layers x {E} experts, stride {stride}")
