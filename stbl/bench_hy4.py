"""Hy4-flash's kernels at the decode shapes, builds of libstbl.so side by side: every output compared bit for bit with the
first build, and the GPU time per call (CUDA events; builds interleaved, best of 3 rounds). Real weights from the checkpoint
(read with O_DIRECT), rotated over layers whose total is many times the 24 MiB L2; the KV rows rotated over 32 caches.
Positions n = 1, 2, 4, 8. GB/s counts the bytes a call must read and write once (weights, keys, activations); "floor" is
those bytes at 240 GB/s.

A case runs a build's fused / faster entry point where the build has it (stbl_hy_ihc_pre_norm, ...) and the older sequence
of calls where it does not, so the bitwise check also covers a fusion against the kernels it replaces.

usage: bench_hy4.py [--ckpt DIR] [--only SUBSTR] REF.so [OTHER.so ...]   (uses the GPU: run alone on the machine)
"""
import argparse
import ctypes
import json
import mmap
import os
import re

import torch

ap = argparse.ArgumentParser()
ap.add_argument("libs", nargs="+")
ap.add_argument("--ckpt", default=os.path.expanduser("~/models/Hy4-flash"))
ap.add_argument("--only", default="")
ap.add_argument("--json", default="")
args = ap.parse_args()
libs = [(p_, ctypes.CDLL(p_)) for p_ in args.libs]
P, I, Z, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
dev = "cuda"
p = lambda t: P(t.data_ptr())  # noqa: E731
B = 240e9  # GB10 read bandwidth (probe_bw)
bad, rows_out = 0, []
torch.manual_seed(0)

# ---- the checkpoint (safetensors), read with O_DIRECT (no page cache)
CK = args.ckpt
cfg = json.load(open(f"{CK}/config.json"))
tc = cfg.get("text_config", cfg)
wmap = json.load(open(f"{CK}/model.safetensors.index.json"))["weight_map"]
_hdr = {}


def _header(path):
    if path not in _hdr:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            _hdr[path] = (8 + n, json.loads(f.read(n)))
    return _hdr[path]


def _pread_direct(path, off, n):
    a0, a1 = off // 4096 * 4096, (off + n + 4095) // 4096 * 4096
    buf = mmap.mmap(-1, a1 - a0)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        got = 0
        while got < a1 - a0:
            k = os.preadv(fd, [memoryview(buf)[got:]], a0 + got)
            if k <= 0:
                break
            got += k
    finally:
        os.close(fd)
    return bytes(memoryview(buf)[off - a0:off - a0 + n])


DT = {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32}


def tensor(name, part=None):
    """name's tensor on the GPU; part (start, count) along dim 0 reads only those rows."""
    path = f"{CK}/{wmap[name]}"
    base, h = _header(path)
    e = h[name]
    a, b = e["data_offsets"]
    shape = list(e["shape"])
    dt = DT[e["dtype"]]
    if part:
        per = (b - a) // shape[0]
        a, b, shape[0] = a + part[0] * per, a + (part[0] + part[1]) * per, part[1]
    t = torch.frombuffer(bytearray(_pread_direct(path, base + a, b - a)), dtype=dt).view(shape)
    return t.to(dev)


L = tc["num_hidden_layers"]
sparse = [t != "sliding_attention" for t in tc["layer_types"][:L]]
SWA = [i for i in range(L) if not sparse[i]]
SPA = [i for i in range(L) if sparse[i]]
MOE = [i for i in range(L) if tc["mlp_layer_types"][i] != "dense"]
DIM, HC, NOPE, ROPE, VD, RANK = tc["hidden_size"], tc["hc_mult"], tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"], tc["kv_lora_rank"]
QR, LA, WIN = tc["q_lora_rank"], RANK + ROPE, tc["sliding_window"]
HSWA, HSP = tc["swa_num_attention_heads"], tc["num_attention_heads"]
DMAX = tc["compressed_indexer_group_topk"] * tc["compressed_indexer_compress_ratio"]
LDS = max(DMAX, WIN) + 8
EPS = tc["rms_norm_eps"]
NS = (1, 2, 4, 8)


def lw(il, s):
    return f"model.layers.{il}.{s}"


def timed(call, reps=40):
    for i in range(4):
        call(i)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for i in range(reps):
        call(i)
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000


def race(name, n, mk_call, nbytes, rounds=3):
    """mk_call(lib) -> call(i); us per call of each build (best of rounds, interleaved)."""
    best = [1e30] * len(libs)
    for _ in range(rounds):
        for j, (_, lib) in enumerate(libs):
            best[j] = min(best[j], timed(mk_call(lib)))
    cells = "  ".join(f"{t:8.1f} us {nbytes / t / 1e3:6.1f} GB/s" for t in best)
    print(f"{name:34s} n={n}  {nbytes / 1e6:8.3f} MB floor {nbytes / B * 1e6:7.1f} us  {cells}", flush=True)
    rows_out.append({"case": name, "n": n, "bytes": nbytes, "floor_us": nbytes / B * 1e6, "us": best})


def variants(name, n, mk_call, out_of, nbytes, which):
    """The last build's register-blocked forms (stbl_hy_attn_tune): for each (scores, value) heads-per-thread setting, the
    output against the first build's (bitwise) and the us per call; then the defaults back."""
    lib = libs[-1][1]
    if not has(lib, "stbl_hy_attn_tune"):
        return
    ref = out_of(libs[0][1])
    for v in (0, 2, 4):
        lib.stbl_hy_attn_tune(*((v, -1) if which == "scores" else (-1, v)))
        same(f"{name} n={n} form {v}", [ref, out_of(lib)])
        t = min(timed(mk_call(lib)) for _ in range(3))
        print(f"{name:34s} n={n}  form {v}: {t:8.1f} us {nbytes / t / 1e3:6.1f} GB/s (floor {nbytes / B * 1e6:6.1f} us)", flush=True)
        rows_out.append({"case": f"{name} form {v}", "n": n, "bytes": nbytes, "floor_us": nbytes / B * 1e6, "us": [t]})
    lib.stbl_hy_attn_tune(-1, -1)


def same(name, outs):
    global bad
    torch.cuda.synchronize()
    for j in range(1, len(outs)):
        a, b = outs[0], outs[j]
        d = (a.view(torch.int32) != b.view(torch.int32)).sum().item() if a.dtype == torch.float32 else (a != b).sum().item()
        bad += d
        if d:
            print(f"DIFF {name}: build {j} differs in {d} of {a.numel()} values", flush=True)


def want(name):
    return not args.only or any(s in name for s in args.only.split(","))


def has(lib, sym):
    try:
        getattr(lib, sym)
        return True
    except AttributeError:
        return False


def bf(x):
    return x.bfloat16().float()


print("builds:", *[f"[{j}] {n}" for j, (n, _) in enumerate(libs)], flush=True)


# ---- absorbed MLA: q_absorb, scores, softmax, value, vup_gate
class HyKeys(ctypes.Structure):
    _fields_ = [("nk", I * 8), ("lo", I * 8), ("ng", I * 8), ("own", I * 8), ("grp", P * 8), ("dpos", P), ("win", I), ("dense_max", I), ("gng", I), ("picks", P)]


NC = 32
CROWS = 4608
caches = torch.empty(NC, CROWS, LA, device=dev, dtype=torch.bfloat16)
for c in range(NC):
    caches[c] = torch.randn(CROWS, LA, device=dev).bfloat16()
kvs_new = torch.randn(8, LA, device=dev).bfloat16()
GTK = tc["compressed_indexer_group_topk"] - 1
picks_t = torch.stack([torch.randperm(1000, device=dev)[:GTK].sort().values.int() for _ in range(8)])


dpos_t = torch.zeros(1, dtype=torch.int32, device=dev)


def keys_of(kind, n, q0):
    """HyKeys of positions q0 .. q0 + n - 1 (hy_keys): ring = WIN for the sliding layers; "swadev": also the device position
    (a graph replay's form; builds without it read the host fields, so the comparison checks one against the other)."""
    K = HyKeys()
    if kind == "swadev":
        dpos_t.fill_(q0)
        K.dpos, K.win = dpos_t.data_ptr(), WIN
    if kind in ("densedev", "pickeddev"):  # an indexed layer's graph form: the keys from the device position
        dpos_t.fill_(q0)
        K.dpos, K.dense_max, K.gng, K.picks = dpos_t.data_ptr(), DMAX, GTK, picks_t.data_ptr()
        kind = kind[:-3]
    for j in range(n):
        q = q0 + j
        K.ng[j], K.grp[j], K.own[j] = 0, None, 0
        if kind in ("swa", "swadev"):
            K.lo[j] = max(0, q - WIN + 1)
            K.nk[j] = q - K.lo[j] + 1
        elif kind == "dense":
            K.lo[j], K.nk[j] = 0, q + 1
        else:
            K.ng[j], K.grp[j] = GTK, picks_t[j].data_ptr()
            K.own[j], K.lo[j] = q // 4 * 4, 0
            K.nk[j] = 4 * GTK + (q - K.own[j] + 1)
    return K


def kvb_set(layers):
    return [tensor(lw(il, "self_attn.kv_b_proj.weight")) for il in layers]


attn_sets = [("swa", HSWA, SWA[:12]), ("sparse", HSP, SPA[:12])]
if any(want(s) for s in ("attn", "absorb", "scores", "softmax", "value", "vup")):
    for kind, H, layers in attn_sets:
        kvbs = kvb_set(layers)
        NW = len(kvbs)
        sinks = torch.randn(H, device=dev)
        WUK, WUV = H * NOPE * RANK * 2, H * VD * RANK * 2
        for n in NS:
            q = bf(torch.randn(n, H, NOPE + ROPE, device=dev))
            gate = bf(torch.randn(n, H * VD, device=dev) * 2)
            # q_absorb
            if want("absorb"):
                outs = []
                for _, lib in libs:
                    qa = torch.full((n, H, LA), float("nan"), device=dev)
                    lib.stbl_hy_q_absorb(p(qa), p(q), p(kvbs[0]), I(n), I(H), I(NOPE), I(ROPE), I(VD), I(RANK), None)
                    outs.append(qa)
                same(f"q_absorb {kind} n={n}", outs)
                qa = torch.empty(n, H, LA, device=dev)
                race(f"q_absorb {kind} {H}h", n, lambda lib: (lambda i: lib.stbl_hy_q_absorb(
                    p(qa), p(q), p(kvbs[i % NW]), I(n), I(H), I(NOPE), I(ROPE), I(VD), I(RANK), None)), WUK + n * H * (NOPE + LA) * 4)
            qa_in = bf(torch.randn(n, H, LA, device=dev))
            olat_in = torch.randn(n, H, RANK, device=dev)
            # vup_gate
            if want("vup"):
                outs = []
                for _, lib in libs:
                    ao = torch.full((n, H * VD), float("nan"), device=dev)
                    lib.stbl_hy_attn_vup_gate(p(ao), p(olat_in), p(kvbs[0]), p(gate), I(n), I(H), I(NOPE), I(VD), I(RANK), None)
                    outs.append(ao)
                same(f"vup_gate {kind} n={n}", outs)
                ao = torch.empty(n, H * VD, device=dev)
                race(f"vup_gate {kind} {H}h", n, lambda lib: (lambda i: lib.stbl_hy_attn_vup_gate(
                    p(ao), p(olat_in), p(kvbs[i % NW]), p(gate), I(n), I(H), I(NOPE), I(VD), I(RANK), None)), WUV + n * H * (RANK + 2 * VD) * 4)
            # RoPE of the absorbed query and the latent rows, then the rows as BF16 (stbl_hy_attn_rope fuses the three)
            if want("rope"):
                inv = 1.0 / (tc["rope_parameters"]["sliding_attention"]["rope_theta"] ** (torch.arange(0, ROPE, 2, dtype=torch.float) / ROPE))
                table = torch.empty(4096, ROPE // 2, 2, device=dev)
                inv_d = inv.to(dev)
                libs[0][1].stbl_rope_table_il(p(table), p(inv_d), I(ROPE), I(4096), None)
                kv0 = bf(torch.randn(n, LA, device=dev))

                def rope3(lib, qa, kv, kvb16, pos0):
                    if has(lib, "stbl_hy_attn_rope"):
                        lib.stbl_hy_attn_rope(p(qa), p(kv), p(kvb16), p(table), None, I(pos0), I(n), I(H), I(RANK), I(ROPE), None)
                        return
                    lib.stbl_rope_il(p(qa), Z(H * LA), I(n), I(H), I(LA), I(RANK), I(ROPE), p(table), I(pos0), None)
                    lib.stbl_rope_il(p(kv), Z(LA), I(n), I(1), I(LA), I(RANK), I(ROPE), p(table), I(pos0), None)
                    lib.stbl_hy_to_bf16(p(kvb16), p(kv), I(n * LA), None)
                outs = []
                for _, lib in libs:
                    qa, kv, kvb16 = qa_in.clone(), kv0.clone(), torch.zeros(n, LA, device=dev, dtype=torch.int16)
                    rope3(lib, qa, kv, kvb16, 3000)
                    outs.append(torch.cat([qa.flatten(), kv.flatten(), kvb16.float().flatten()]))
                same(f"attn rope + bf16 {kind} n={n}", outs)
                qa, kv, kvb16 = qa_in.clone(), kv0.clone(), torch.zeros(n, LA, device=dev, dtype=torch.int16)
                race(f"attn rope q, kv + bf16 {kind}", n, lambda lib: (lambda i: rope3(lib, qa, kv, kvb16, 3000)), n * (H + 1) * LA * 8)
            # the key side at several context lengths
            ctxs = [("swa", 176), ("swa", 3000), ("swadev", 3000)] if kind == "swa" else [("dense", 176), ("dense", 2040), ("picked", 4000), ("densedev", 2040), ("pickeddev", 4000)]
            for kk, qlast in ctxs:
                q0 = qlast - n + 1
                K = keys_of(kk, n, q0)
                ring = WIN if kk in ("swa", "swadev") else 0
                most = max(K.nk[j] for j in range(n))
                kv_bytes = (min(most + n - 1, (most if kk != "picked" else most)) * LA * 2)
                tag = f"{kind} {kk} nk={most}"
                kvn = kvs_new[:n].contiguous()

                def sc_call(lib, S, c):
                    lib.stbl_hy_attn_scores(p(S), Z(LDS), p(qa_in), P(caches[c].data_ptr()), I(ring), p(kvn), I(q0), ctypes.byref(K),
                                            I(n), I(H), I(RANK), I(ROPE), F(1 / (NOPE + ROPE) ** 0.5), None)
                if want("scores"):
                    outs = []
                    for _, lib in libs:
                        S = torch.full((n, H, LDS), float("nan"), device=dev)
                        sc_call(lib, S, 0)
                        outs.append(torch.cat([S[j, :, :K.nk[j]].flatten() for j in range(n)]))
                    same(f"scores {tag} n={n}", outs)
                    S = torch.empty(n, H, LDS, device=dev)
                    race(f"scores {tag}", n, lambda lib: (lambda i: sc_call(lib, S, i % NC)),
                         kv_bytes + n * H * LA * 4 + n * H * most * 4)

                    def sc_out(lib):
                        S2 = torch.full((n, H, LDS), float("nan"), device=dev)
                        sc_call(lib, S2, 0)
                        torch.cuda.synchronize()
                        return torch.cat([S2[j, :, :K.nk[j]].flatten() for j in range(n)])
                    variants(f"scores {tag}", n, lambda lib: (lambda i: sc_call(lib, S, i % NC)), sc_out,
                             kv_bytes + n * H * LA * 4 + n * H * most * 4, "scores")
                Sp = torch.empty(n, H, LDS, device=dev)
                sc_call(libs[0][1], Sp, 0)
                if want("softmax"):
                    outs = []
                    for _, lib in libs:
                        S = Sp.clone()
                        lib.stbl_hy_attn_softmax(p(S), Z(LDS), p(sinks), ctypes.byref(K), I(n), I(H), None)
                        outs.append(torch.cat([S[j, :, :K.nk[j]].flatten() for j in range(n)]))
                    same(f"softmax {tag} n={n}", outs)
                    S = Sp.clone()  # repeated in place: the timing does not depend on the values
                    race(f"softmax {tag}", n, lambda lib: (lambda i: lib.stbl_hy_attn_softmax(
                        p(S), Z(LDS), p(sinks), ctypes.byref(K), I(n), I(H), None)), 2 * n * H * most * 4)
                libs[0][1].stbl_hy_attn_softmax(p(Sp), Z(LDS), p(sinks), ctypes.byref(K), I(n), I(H), None)

                def va_call(lib, o, c):
                    lib.stbl_hy_attn_value(p(o), p(Sp), Z(LDS), P(caches[c].data_ptr()), I(ring), p(kvn), I(q0), ctypes.byref(K),
                                           I(n), I(H), I(RANK), I(ROPE), None)
                if want("value"):
                    outs = []
                    for _, lib in libs:
                        o = torch.full((n, H, RANK), float("nan"), device=dev)
                        va_call(lib, o, 0)
                        outs.append(o)
                    same(f"value {tag} n={n}", outs)
                    o = torch.empty(n, H, RANK, device=dev)
                    race(f"value {tag}", n, lambda lib: (lambda i: va_call(lib, o, i % NC)),
                         most * RANK * 2 + n * H * most * 4 + n * H * RANK * 4)

                    def va_out(lib):
                        o2 = torch.full((n, H, RANK), float("nan"), device=dev)
                        va_call(lib, o2, 0)
                        torch.cuda.synchronize()
                        return o2
                    variants(f"value {tag}", n, lambda lib: (lambda i: va_call(lib, o, i % NC)), va_out,
                             most * RANK * 2 + n * H * most * 4 + n * H * RANK * 4, "value")
        del kvbs

# ---- the indexer's device-position forms (a graph's replay) against the host forms, in the last build that has them
if want("indexer") and has(libs[-1][1], "stbl_hy_index_topk_dev"):
    lib = libs[-1][1]
    GL = 2600  # groups
    tk = torch.randn(GL * 4, 128, device=dev).bfloat16()
    il0 = SPA[1]
    wkv, wg = tensor(lw(il0, "self_attn.compressed_indexer.key_value_projection.weight")).float(), tensor(lw(il0, "self_attn.compressed_indexer.key_gate_projection.weight")).float()
    ape, kw = tensor(lw(il0, "self_attn.compressed_indexer.intra_group_ape")).float(), bf(tensor(lw(il0, "self_attn.compressed_indexer.key_norm.weight")).float())
    inv = 1.0 / (tc["rope_parameters"]["deepseek_sparse_attention"]["rope_theta"] ** (torch.arange(0, ROPE, 2, dtype=torch.float) / ROPE))
    table = torch.empty(GL * 4 + 16, ROPE // 2, 2, device=dev)
    inv_d = inv.to(dev)
    lib.stbl_rope_table_il(p(table), p(inv_d), I(ROPE), I(GL * 4 + 16), None)
    for q0, n in ((2045, 4), (4001, 1), (4093, 8), (9998, 3)):
        dpos_t.fill_(q0)
        a, b2 = torch.zeros(GL, 128, device=dev), torch.zeros(GL, 128, device=dev)
        g0 = q0 // 4
        lib.stbl_pool4_keys(p(a), p(tk), I(g0), I((q0 + n) // 4 - g0), p(wkv), p(wg), p(ape), p(kw), F(EPS), p(table), I(ROPE), None)
        lib.stbl_pool4_keys_dev(p(b2), p(tk), p(dpos_t), I(n), p(wkv), p(wg), p(ape), p(kw), F(EPS), p(table), I(ROPE), None)
        same(f"pool4 dev q0={q0} n={n}", [a, b2])
        IH = tc["compressed_indexer_num_attention_heads"]
        qq, hw = bf(torch.randn(n, IH, 128, device=dev)), torch.randn(n, IH, device=dev)
        keys = bf(torch.randn(GL, 128, device=dev))
        glds = GL + 8
        ns = [(q0 + j) // 4 if q0 + j >= DMAX else 0 for j in range(n)]
        sa, sb = torch.zeros(n, glds, device=dev), torch.zeros(n, glds, device=dev)
        lib.stbl_group_score(p(sa), Z(glds), p(qq), p(hw), p(keys), (I * n)(*ns), I(max(ns)), I(n), I(IH), None)
        lib.stbl_group_score_dev(p(sb), Z(glds), p(qq), p(hw), p(keys), p(dpos_t), I(DMAX), I(4096), I(n), I(IH), None)
        same(f"group score dev q0={q0} n={n}", [sa, sb])
        pa, pb = torch.full((n, GTK), -1, dtype=torch.int32, device=dev), torch.full((n, GTK), -1, dtype=torch.int32, device=dev)
        for j in range(n):
            if ns[j]:
                lib.stbl_index_topk(P(pa[j].data_ptr()), P(sa[j].data_ptr()), I(ns[j]), I(GTK), I(0), None)
        lib.stbl_hy_index_topk_dev(p(pb), p(sa), Z(glds), p(dpos_t), I(DMAX), I(4), I(GTK), I(n), None)
        same(f"index top-k dev q0={q0} n={n}", [pa, pb])
        x = bf(torch.randn(n, IH * 128, device=dev))
        r1, r2 = x.clone(), x.clone()
        lib.stbl_rope_il(p(r1), Z(IH * 128), I(n), I(IH), I(128), I(128 - ROPE), I(ROPE), p(table), I(q0), None)
        lib.stbl_rope_il_dev(p(r2), Z(IH * 128), I(n), I(IH), I(128), I(128 - ROPE), I(ROPE), p(table), p(dpos_t), None)
        same(f"rope dev q0={q0} n={n}", [r1, r2])
        t1 = torch.zeros(GL * 4 + 16, 128, dtype=torch.int16, device=dev)
        t2 = t1.clone()
        xk = bf(torch.randn(n, 128, device=dev))
        lib.stbl_hy_to_bf16(P(t1[q0:].data_ptr()), p(xk), I(n * 128), None)
        lib.stbl_hy_tk_write(p(t2), p(xk), p(dpos_t), I(n), I(128), None)
        same(f"tk write dev q0={q0} n={n}", [t1, t2])
    print("indexer device forms checked", flush=True)

# ---- iHC and the norms
if any(want(s) for s in ("ihc", "norm")):
    fns = [tensor(lw(il, f"{site}.hc_pre.hc_fn")) for il in range(L) for site in ("hc_attn_layer", "hc_mlp_layer")]
    NF = len(fns)
    scl, base_ = torch.rand(2, device=dev), torch.randn(2 * HC, device=dev)
    nw = tensor(lw(1, "input_layernorm.weight")).float()
    scr = torch.zeros(8 * 9 * 8 + 64, device=dev)  # the split mixes' partial sums and counter
    NSB = 16
    for n in NS:
        Ss = [bf(torch.randn(n, HC, DIM, device=dev) * 2) for _ in range(NSB)]
        if want("ihc"):
            def mixes(lib, pre, post, S, fn):
                if has(lib, "stbl_hy_ihc_mixes_s"):
                    lib.stbl_hy_ihc_mixes_s(p(pre), p(post), p(S), p(fn), p(scl), p(base_), I(2 * HC), I(HC), I(DIM), F(EPS), F(1e-6),
                                            F(2.0), I(n), p(scr), None)
                else:
                    lib.stbl_hy_ihc_mixes(p(pre), p(post), p(S), p(fn), p(scl), p(base_), I(2 * HC), I(HC), I(DIM), F(EPS), F(1e-6),
                                          F(2.0), I(n), None)
            outs = []
            for _, lib in libs:
                pre, post = torch.full((n, HC), float("nan"), device=dev), torch.full((n, HC), float("nan"), device=dev)
                mixes(lib, pre, post, Ss[0], fns[0])
                mixes(lib, pre, post, Ss[1], fns[1])  # twice: the counter resets itself
                outs.append(torch.cat([pre.flatten(), post.flatten()]))
            same(f"ihc_mixes n={n}", outs)
            pre, post = torch.empty(n, HC, device=dev), torch.empty(n, HC, device=dev)
            race("ihc_mixes", n, lambda lib: (lambda i: mixes(lib, pre, post, Ss[i % NSB], fns[i % NF])),
                 2 * HC * HC * DIM * 4 + n * HC * DIM * 4)
            # the last layer's ffn_hc post (S = post * sub + res) then the mixes: stbl_hy_ihc_post_mixes fuses them
            res_, sub_ = Ss[2], bf(torch.randn(n, DIM, device=dev))
            pold = torch.rand(n, HC, device=dev) * 2

            def post_mixes(lib, S, pre, post, fn):
                post.copy_(pold)
                if has(lib, "stbl_hy_ihc_post_mixes"):
                    lib.stbl_hy_ihc_post_mixes(p(S), p(res_), p(sub_), p(pre), p(post), p(fn), p(scl), p(base_), I(2 * HC), I(HC), I(DIM),
                                               F(EPS), F(1e-6), F(2.0), I(n), p(scr), None)
                else:
                    lib.stbl_hy_ihc_post(p(S), p(res_), p(sub_), p(post), I(HC), I(DIM), I(n), None)
                    lib.stbl_hy_ihc_mixes(p(pre), p(post), p(S), p(fn), p(scl), p(base_), I(2 * HC), I(HC), I(DIM), F(EPS), F(1e-6),
                                          F(2.0), I(n), None)
            outs = []
            for _, lib in libs:
                S3, pre3, post3 = torch.full_like(Ss[0], float("nan")), torch.full((n, HC), float("nan"), device=dev), torch.empty(n, HC, device=dev)
                post_mixes(lib, S3, pre3, post3, fns[3])
                outs.append(torch.cat([S3.flatten(), pre3.flatten(), post3.flatten()]))
            same(f"ihc_post + mixes n={n}", outs)
            S3, pre3, post3 = torch.empty_like(Ss[0]), torch.empty(n, HC, device=dev), torch.empty(n, HC, device=dev)
            race("ihc_post + mixes", n, lambda lib: (lambda i: post_mixes(lib, S3, pre3, post3, fns[i % NF])),
                 2 * HC * HC * DIM * 4 + n * (2 * HC + 1) * DIM * 4)
            prv = torch.rand(n, HC, device=dev) + 0.5

            def pre_norm(lib, out, t0, S):
                if has(lib, "stbl_hy_ihc_pre_norm"):
                    lib.stbl_hy_ihc_pre_norm(p(out), p(t0), p(S), p(prv), p(nw), I(HC), I(DIM), F(EPS), I(n), None)
                else:
                    lib.stbl_hy_ihc_pre(p(t0), p(S), p(prv), I(HC), I(DIM), I(n), None)
                    lib.stbl_hy_rms_norm(p(out), Z(DIM), p(t0), Z(DIM), p(nw), I(n), I(DIM), F(EPS), None)
            outs = []
            for _, lib in libs:
                out, t0 = torch.full((n, DIM), float("nan"), device=dev), torch.full((n, DIM), float("nan"), device=dev)
                pre_norm(lib, out, t0, Ss[0])
                outs.append(torch.cat([out.flatten(), t0.flatten()]))
            same(f"ihc_pre + rms_norm n={n}", outs)
            out, t0 = torch.empty(n, DIM, device=dev), torch.empty(n, DIM, device=dev)
            race("ihc_pre + rms_norm", n, lambda lib: (lambda i: pre_norm(lib, out, t0, Ss[i % NSB])), n * (HC + 3) * DIM * 4)
            xa = bf(torch.randn(n, DIM, device=dev))
            outs = []
            for _, lib in libs:
                S2 = torch.full_like(Ss[0], float("nan"))
                lib.stbl_hy_ihc_post(p(S2), p(Ss[0]), p(xa), p(prv), I(HC), I(DIM), I(n), None)
                outs.append(S2)
            same(f"ihc_post n={n}", outs)
            S2 = torch.empty_like(Ss[0])
            race("ihc_post", n, lambda lib: (lambda i: lib.stbl_hy_ihc_post(p(S2), p(Ss[i % NSB]), p(xa), p(prv), I(HC), I(DIM), I(n), None)),
                 n * (2 * HC + 1) * DIM * 4)
            # o_proj's output: post_proj_norm, then attn_hc's post into the streams (stbl_hy_norm_post fuses them)
            xo = bf(torch.randn(n, DIM, device=dev) * 3)

            def norm_post(lib, sub, S2, S):
                if has(lib, "stbl_hy_norm_post"):
                    lib.stbl_hy_norm_post(p(sub), p(S2), p(S), p(xo), p(nw), p(prv), I(HC), I(DIM), F(EPS), I(n), None)
                else:
                    lib.stbl_hy_rms_norm(p(sub), Z(DIM), p(xo), Z(DIM), p(nw), I(n), I(DIM), F(EPS), None)
                    lib.stbl_hy_ihc_post(p(S2), p(S), p(sub), p(prv), I(HC), I(DIM), I(n), None)
            outs = []
            for _, lib in libs:
                sub, S2 = torch.full((n, DIM), float("nan"), device=dev), torch.full_like(Ss[0], float("nan"))
                norm_post(lib, sub, S2, Ss[0])
                outs.append(torch.cat([sub.flatten(), S2.flatten()]))
            same(f"rms_norm + ihc_post n={n}", outs)
            sub, S2 = torch.empty(n, DIM, device=dev), torch.empty_like(Ss[0])
            race("rms_norm + ihc_post", n, lambda lib: (lambda i: norm_post(lib, sub, S2, Ss[i % NSB])), n * (2 * HC + 3) * DIM * 4)
        if want("norm"):
            xb, sh = bf(torch.randn(n, DIM, device=dev) * 3), bf(torch.randn(n, DIM, device=dev))

            def add_norm(lib, out, up):
                if has(lib, "stbl_hy_add_norm"):
                    lib.stbl_hy_add_norm(p(out), p(up), p(xb), p(sh), p(nw), I(DIM), F(EPS), I(n), None)
                else:
                    lib.stbl_hy_add_bf16(p(up), p(xb), p(sh), I(0), I(n * DIM), None)
                    lib.stbl_hy_rms_norm(p(out), Z(DIM), p(up), Z(DIM), p(nw), I(n), I(DIM), F(EPS), None)
            outs = []
            for _, lib in libs:
                out, up = torch.full((n, DIM), float("nan"), device=dev), torch.full((n, DIM), float("nan"), device=dev)
                add_norm(lib, out, up)
                outs.append(torch.cat([out.flatten(), up.flatten()]))
            same(f"add + rms_norm n={n}", outs)
            out, up = torch.empty(n, DIM, device=dev), torch.empty(n, DIM, device=dev)
            race("add + rms_norm (combine)", n, lambda lib: (lambda i: add_norm(lib, out, up)), n * 5 * DIM * 4)
            qa_, kv_ = bf(torch.randn(n, QR, device=dev) * 2), bf(torch.randn(n, LA, device=dev) * 2)
            qw, kw = tensor(lw(1, "self_attn.q_a_layernorm.weight")).float(), tensor(lw(1, "self_attn.kv_a_layernorm.weight")).float()

            def qkv_norm(lib, qr, kv):
                kv.copy_(kv_)
                if has(lib, "stbl_hy_rms_norm2"):
                    lib.stbl_hy_rms_norm2(p(qr), Z(QR), p(qa_), Z(QR), p(qw), I(QR), p(kv), Z(LA), p(kv), Z(LA), p(kw), I(RANK), I(n), F(EPS), None)
                else:
                    lib.stbl_hy_rms_norm(p(qr), Z(QR), p(qa_), Z(QR), p(qw), I(n), I(QR), F(EPS), None)
                    lib.stbl_hy_rms_norm(p(kv), Z(LA), p(kv), Z(LA), p(kw), I(n), I(RANK), F(EPS), None)
            outs = []
            for _, lib in libs:
                qr, kv = torch.full((n, QR), float("nan"), device=dev), torch.empty(n, LA, device=dev)
                qkv_norm(lib, qr, kv)
                outs.append(torch.cat([qr.flatten(), kv.flatten()]))
            same(f"q / kv norms n={n}", outs)
            qr, kv = torch.empty(n, QR, device=dev), torch.empty(n, LA, device=dev)
            race("q_a + kv_a norms", n, lambda lib: (lambda i: qkv_norm(lib, qr, kv)), n * 2 * (QR + LA) * 4)
    del fns

# ---- the BF16 GEMVs at Hy4's shapes (stbl_gemv_bf16_n; merged launches through stbl_gemv_multi where a build fuses them)
GEMVS = [  # name, weight per layer, layers
    ("gate (linear_gate) 64h", "self_attn.linear_gate.weight", SWA[:3]),
    ("gate (linear_gate) 32h", "self_attn.linear_gate.weight", SPA[:3]),
    ("q_a 1024x3072", "self_attn.q_a_proj.weight", list(range(12))),
    ("kv_a 576x3072", "self_attn.kv_a_proj_with_mqa.weight", list(range(12))),
    ("q_b 64h", "self_attn.q_b_proj.weight", SWA[:4]),
    ("o_proj 64h", "self_attn.o_proj.weight", SWA[:3]),
    ("o_proj 32h", "self_attn.o_proj.weight", SPA[:3]),
    ("shared w1 1536x3072", "mlp.shared_experts.gate_proj.weight", MOE[:12]),
    ("shared w2 3072x1536", "mlp.shared_experts.down_proj.weight", MOE[:12]),
    ("lat_down 1536x3072", "mlp.routed_expert_down_proj.weight", MOE[:12]),
    ("lat_up 3072x1536", "mlp.routed_expert_up_proj.weight", MOE[:12]),
    ("dense up 13824x3072", "mlp.up_proj.weight", [0]),
    ("dense down 3072x13824", "mlp.down_proj.weight", [0]),
]
if want("gemv"):
    for name, wn, layers in GEMVS:
        ws = [tensor(lw(il, wn)) for il in layers]
        NW, (rows, k) = len(ws), ws[0].shape
        for n in NS:
            x = bf(torch.randn(n, k, device=dev))
            outs = []
            for _, lib in libs:
                y = torch.full((n, rows), float("nan"), device=dev)
                lib.stbl_gemv_bf16_n(p(y), p(ws[0]), p(x), Z(k), I(rows), I(k), I(1), I(0), I(n), None)
                outs.append(y)
            same(f"gemv {name} n={n}", outs)
            y = torch.empty(n, rows, device=dev)
            race(f"gemv {name}", n, lambda lib: (lambda i: lib.stbl_gemv_bf16_n(
                p(y), p(ws[i % NW]), p(x), Z(k), I(rows), I(k), I(1), I(0), I(n), None)), rows * k * 2 + n * (k + rows) * 4)
        del ws
    # same-input pairs in one launch (stbl_gemv_multi) against two launches: q_a + kv_a, shared w1 + w3
    for name, (wa, wb), layers in (("q_a + kv_a", ("self_attn.q_a_proj.weight", "self_attn.kv_a_proj_with_mqa.weight"), list(range(12))),
                                   ("shared w1 + w3", ("mlp.shared_experts.gate_proj.weight", "mlp.shared_experts.up_proj.weight"), MOE[:12])):
        A = [tensor(lw(il, wa)) for il in layers]
        Bw = [tensor(lw(il, wb)) for il in layers]
        NW, ra, rb, k = len(A), A[0].shape[0], Bw[0].shape[0], A[0].shape[1]
        for n in NS:
            x = bf(torch.randn(n, k, device=dev))
            ya, yb = torch.empty(n, ra, device=dev), torch.empty(n, rb, device=dev)

            def two(lib, i, merged):
                if merged:
                    Y = (P * 2)(ya.data_ptr(), yb.data_ptr())
                    W = (P * 2)(A[i % NW].data_ptr(), Bw[i % NW].data_ptr())
                    if lib.stbl_gemv_multi(I(0), I(2), Y, W, None, (I * 2)(ra, rb), (I * 2)(1, 1), p(x), Z(k), I(k), I(n), None):
                        return
                lib.stbl_gemv_bf16_n(p(ya), p(A[i % NW]), p(x), Z(k), I(ra), I(k), I(1), I(0), I(n), None)
                lib.stbl_gemv_bf16_n(p(yb), p(Bw[i % NW]), p(x), Z(k), I(rb), I(k), I(1), I(0), I(n), None)
            outs = []
            for merged in (False, True):
                ya.fill_(float("nan")), yb.fill_(float("nan"))
                two(libs[-1][1], 0, merged)
                outs.append(torch.cat([ya.flatten(), yb.flatten()]))
            same(f"{name} merged vs two launches n={n}", outs)
            for merged in (False, True):
                race(f"{name} {'one launch' if merged else 'two launches'}", n, lambda lib: (lambda i: two(lib, i, merged)),
                     (ra + rb) * k * 2 + n * (k + ra + rb) * 4)
        del A, Bw

# ---- the routed experts (BF16 multi-column kernel): gate_up 3072x1536 and down 1536x1536 of 16 experts
if want("expert"):
    il = MOE[0]
    gu = tensor(lw(il, "mlp.experts.gate_up_proj"), (0, 64))
    dn = tensor(lw(il, "mlp.experts.down_proj"), (0, 64))
    XW = tc["routed_expert_hidden_size"]
    for nm_, W3 in (("gate_up", gu), ("down", dn)):
        mats = [W3[e] for e in range(64)]  # [experts][rows][k]: expert e's matrix, contiguous
        rows, k = mats[0].shape
        for cname, cols in (("1 col", [1] * 16), ("mix 1.6", [1, 2, 1, 3, 1, 2, 1, 2] * 2), ("mix 2.5", [2, 3, 1, 4, 2, 3, 2, 3] * 2)):
            xs = [[bf(torch.randn(k, device=dev)) for _ in range(8)] for _ in range(16)]
            ys = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(16)]
            Xp = (P * 128)(*[xs[j][c].data_ptr() for j in range(16) for c in range(8)])
            Yp = (P * 128)(*[ys[j][c].data_ptr() for j in range(16) for c in range(8)])
            sets = [(P * 16)(*[mats[(s * 16 + e) % 64].data_ptr() for e in range(16)]) for s in range(4)]
            NC_ = (I * 16)(*cols)
            race(f"experts {nm_} {rows}x{k} x16 {cname}", sum(cols) // 16, lambda lib: (lambda i: lib.stbl_gemv_bf16_cols(
                sets[i % 4], NC_, Xp, Yp, I(16), I(rows), I(k), I(1), None)), 16 * rows * k * 2)
    del gu, dn

if args.json:
    json.dump({"builds": args.libs, "rows": rows_out, "diff": bad}, open(args.json, "w"), indent=1)
print("bitwise identical across builds (all compared outputs)" if bad == 0 else f"{bad} differing values across builds")
raise SystemExit(1 if bad else 0)
