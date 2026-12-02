"""A stand-in of the GLM-5.3-Flash checkpoint for the host-side checks: the real shard headers (read_headers.py's JSON) and the
data a sparse hole (no disk), with config.json and model.safetensors.index.json copied. As scripts/hy4_v1/check.py fake.
usage: fake_ckpt.py HEADERS_JSON FILES_DIR OUT_DIR"""
import json
import os
import struct
import sys

hp, files, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
h = json.load(open(hp))
for f, v in h.items():
    body = json.dumps(v["tensors"], separators=(",", ":")).encode()
    n = v["header_len"]
    if len(body) > n:
        raise SystemExit(f"{f}: header longer than the real one")
    end = max((t["data_offsets"][1] for k, t in v["tensors"].items() if k != "__metadata__"), default=0)
    with open(os.path.join(out, f), "wb") as fh:
        fh.write(struct.pack("<Q", n) + body + b" " * (n - len(body)))
        fh.truncate(8 + n + end)
for name in ("config.json", "model.safetensors.index.json", "generation_config.json"):
    with open(os.path.join(files, name), "rb") as a, open(os.path.join(out, name), "wb") as b:
        b.write(a.read())
print(f"fake: {len(h)} shards in {out}")
