"""GLM-5.3-Flash without GPU or weights: the engine's segment table, resident bytes and draft-head group from the safetensors
headers (as read by the design doc's read_headers.py: {shard: {"header_len", "tensors": {name: {dtype, shape, data_offsets}}}}),
written the way models/glm5_next/load.cu builds them (glm_expert_srcs, glm_weights, glm_mla_weights), and checked:
every routed expert (42 layers + the MTP layer) has gate / up / down FP8 codes of 8 MiB and F32 128 x 128 block scales of
2 KiB, each matrix's codes in one shard (the MTP layer's expert 197 has its up_proj in another shard than its gate / down: the
per-matrix segments take it without a special case), the codes 8-byte aligned (the slot's phase mod 4 holds for direct slots),
the slot 24 MiB + 6 KiB; the resident bytes per class (what the engine uploads) and the resident scale tables.
usage: check_layout.py HEADERS.json [config.json]
"""
import json
import re
import sys
from collections import Counter, defaultdict

hdr = json.load(open(sys.argv[1]))
cfg = json.load(open(sys.argv[2]))["text_config"] if len(sys.argv) > 2 else None
T = {}
for shard, h in hdr.items():
    base = 8 + h["header_len"]
    for name, t in h["tensors"].items():
        a, b = t["data_offsets"]
        T[name] = (shard, t["dtype"], t["shape"], base + a, b - a)
P = "model.language_model."
L = cfg["num_hidden_layers"] if cfg else 45
E = cfg["n_routed_experts"] if cfg else 288
errors = 0


def err(msg):
    global errors
    errors += 1
    if errors <= 20:
        print("ERROR", msg)


# the expert segment table
slot, cross = None, []
scale_bytes = 0
for il in list(range(3, L)) + [L]:
    for e in range(E):
        shards = set()
        for mat, rows, k in (("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)):
            b = f"{P}layers.{il}.mlp.experts.{e}.{mat}"
            w, s = T.get(b + ".weight"), T.get(b + ".weight_scale_inv")
            if not w or not s:
                err(f"missing {b}")
                continue
            if w[1] != "F8_E4M3" or w[2] != [rows, k] or w[4] != rows * k:
                err(f"{b}.weight {w[1]} {w[2]}")
            if s[1] != "F32" or s[2] != [rows // 128, k // 128] or s[4] != 2048:
                err(f"{b}.weight_scale_inv {s[1]} {s[2]}")
            if w[3] % 8:
                err(f"{b}.weight at {w[3]}: not 8-byte aligned")
            shards.add(w[0])
            scale_bytes += s[4]
        if len(shards) > 1:
            cross.append((il, e, sorted(shards)))
seg = [(at, 8 * 2**20, at + 8 * 2**20, 2048) for at in (0, 8 * 2**20 + 2048, 16 * 2**20 + 4096)]
slot = seg[-1][2] + 2048
print(f"slot {slot} bytes (24 MiB + {slot - 24 * 2**20} B); segments (codes at, bytes, scales at, bytes): {seg}")
print(f"experts whose matrices span shards: {cross}")
if cross != [(L, 197, sorted({T[f'{P}layers.{L}.mlp.experts.197.{m}_proj.weight'][0] for m in ('gate', 'up', 'down')}))]:
    err("expected exactly the MTP layer's expert 197 across shards")
print(f"resident scale tables {scale_bytes / 1e6:.1f} MB ({(L - 3 + 1) * E} experts)")

# resident bytes as the engine uploads them (main layers; the MTP layer's non-expert part apart)
cls = Counter()
for name, (shard, dt, shape, off, nb) in T.items():
    if not name.startswith(P) and name != "lm_head.weight":
        continue
    if "visual" in name or ".experts." in name:
        continue
    m = re.match(re.escape(P) + r"layers\.(\d+)\.(.*)", name)
    if name == f"{P}embed_tokens.weight":
        cls["embedding (on the drive, rows read)"] += nb
        continue
    if not m:
        cls["head + norm"] += nb
        continue
    il, rest = int(m.group(1)), m.group(2)
    kdal = f"{P}layers.{il}.self_attn.A_log" in T
    key = ("mtp (draft head)" if il == L else "indexer" if ".indexer." in rest else ("kda" if kdal else "mla") if "self_attn" in rest
           else "mhc" if rest.startswith("hc_") else "shared expert" if "shared_experts" in rest else "router" if "mlp.gate." in rest
           else "dense ffn" if rest.startswith("mlp.") else "norms")
    cls[key] += nb
tot = 0
for k, v in sorted(cls.items(), key=lambda x: -x[1]):
    print(f"  {k:36s} {v / 1e9:7.3f} GB")
    if not k.startswith("embedding"):
        tot += v
conv = sum(T[n][4] for n in T if n.endswith("conv1d.weight") and "visual" not in n)  # widened BF16 -> F32 at load
print(f"resident uploads {tot / 1e9:.3f} GB (+ {conv / 1e9:.4f} GB the convolutions widened to F32) + scale tables {scale_bytes / 1e9:.3f} GB")
kda = sum(1 for il in range(L) if f"{P}layers.{il}.self_attn.A_log" in T)
print(f"KDA layers {kda}: recurrent state {kda * 64 * 128 * 128 * 4 / 2**20:.0f} MiB, records 2 x {kda} x 8 positions "
      f"{2 * kda * 8 * 64 * 388 * 4 / 2**20:.1f} MiB")
print("errors:", errors)
sys.exit(1 if errors else 0)
