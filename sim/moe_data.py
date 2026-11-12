"""Reader for collect_moe.py output (STBL_DUMP_MOE parts + per-prompt .pt) and the official router weights.

load(dir, with_x=True) -> list of prompts (x None with with_x=False), each {"name", "meta", "fwd": [forward, ...], "pos": [first position, ...]}; a forward is a list of 40
layers, each (routes int64 [n, 6], x bfloat16 [n, 5120]); the first forwards are the 8-position prefill
chunks, then one forward per spec pass (meta["passes"]). gates(layers) -> {layer: (weight f32 [384, 5120],
bias f32 [384])} from the official checkpoint.
"""
import glob
import json
import os

import numpy as np
import torch

L, K, DIM, E = 40, 6, 5120, 384
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))


def read_part(path, with_x=True):
    """Segments of a part file: each a list of forwards (lists of 40 (routes, x)); and each forward's first position."""
    raw = np.fromfile(path, dtype=np.uint8)
    segs, pos, at = [], [], 0
    while at + 12 <= raw.size:
        il, n, pos0 = (int(v) for v in np.frombuffer(raw[at:at + 12], dtype=np.int32))  # Python ints: offsets pass 2 GiB
        if at + 12 + n * K * 4 + n * DIM * 2 > raw.size:
            break  # cut short (the writer did not close the file): its prompt is dropped by load()
        at += 12
        routes = torch.from_numpy(np.frombuffer(raw[at:at + n * K * 4], dtype=np.int32).reshape(n, K).astype(np.int64))
        at += n * K * 4
        x = torch.from_numpy(np.frombuffer(raw[at:at + n * DIM * 2], dtype=np.int16).reshape(n, DIM).copy()).view(torch.bfloat16) if with_x else None
        at += n * DIM * 2
        if il == 0:
            if pos0 == 0:
                segs.append([]), pos.append([])
            segs[-1].append([]), pos[-1].append(pos0)
        segs[-1][-1].append((routes, x))
    return segs, pos


def load(d, with_x=True):
    metas = {}
    for f in glob.glob(os.path.join(d, "*.pt")):
        metas[os.path.basename(f)[:-3]] = torch.load(f)
    parts = {}
    out = []
    for name, meta in sorted(metas.items(), key=lambda kv: (kv[1]["part"], kv[1]["order"])):
        if meta["part"] not in parts:
            parts[meta["part"]] = read_part(os.path.join(d, meta["part"]), with_x)
        segs, pos = parts[meta["part"]]
        fwd = segs[meta["order"]] if meta["order"] < len(segs) else []
        npre = (len(meta["prompt_ids"]) + 7) // 8
        if len(fwd) != npre + len(meta["passes"]) or any(len(f) != L for f in fwd):
            print(f"moe_data: {name} incomplete in {meta[part]}, skipped", flush=True)
            continue
        out.append({"name": name, "meta": meta, "fwd": fwd, "pos": pos[meta["order"]]})
    return out


def gates():
    from safetensors import safe_open
    wm = json.load(open(os.path.join(CKPT, "model.safetensors.index.json")))["weight_map"]
    g = {}
    for il in range(L):
        w, b = f"layers.{il}.ffn.gate.weight", f"layers.{il}.ffn.gate.bias"
        with safe_open(os.path.join(CKPT, wm[w]), "pt") as f:
            gw = f.get_tensor(w).float()
        with safe_open(os.path.join(CKPT, wm[b]), "pt") as f:
            gb = f.get_tensor(b).float()
        g[il] = (gw, gb)
    return g
