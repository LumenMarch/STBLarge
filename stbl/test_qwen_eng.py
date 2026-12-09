"""Qwen3.8-Flash-Next's engineering switches at the kernel level (models/qwen4_exp/kernels_*.cu), no model loaded: each launch path a
switch turns on against the path it replaces, bit for bit (counted), on random inputs with edge values (zeros of both signs, the
largest finite values, and one case with inf / NaN in the weights), 1 .. 9 positions (9: two launches, as qw_lin splits them), row
counts with a partial last block; with --ckpt also on the checkpoint's own tensors. Then (reported, not counted) each path's time per
call by CUDA events (median of 21), on the model's shapes, several copies of the weights taken in turn (the large ones then come from
memory, not L2; the small ones stay in L2).
  STBL_QW_PREREAD: stbl_qw_mxfp8_a16 with pre 1 = with pre 0.
  STBL_QW_MERGE:   stbl_qw_mxfp8_a16_multi (pre 0 and 1) = stbl_qw_mxfp8_a16 on each matrix (the GDN / QSA / shared-expert groups,
                   single matrices, an uneven K split); stbl_gemv_multi = stbl_gemv_bf16_n on the Gated Residual's down + inject.
  STBL_QW_FUSE:    stbl_qw_gdn_conv_prep = stbl_qw_gdn_conv then stbl_qw_gdn_prep (both forms, the vLLM form with fma 0 and 1,
                   positions 1 .. 8 at several pos0, the ring written or not); stbl_qw_mxfp8_a16_multi's epilogues =
                   stbl_qw_shared_act (both forms, pre-read off and on, inputs that take the gate past +-100) after the gate and up
                   projections, = stbl_qw_shared_gate after the down projection.
  STBL_QW_EMBED1:  stbl_qw_embed = stbl_embed a position (every BF16 bit pattern in the table, rows repeated).
usage: test_qwen_eng.py [--ckpt DIR] [--json OUT] [--no-speed]   (the library: STBL_QWENG_LIB, default libstbl.so next to this file)
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.environ.get("STBL_QWENG_LIB") or os.path.join(HERE, "libstbl.so"))
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
dev = "cuda"
torch.manual_seed(1202)
res = {"counted": {}, "reported": {}}
bad = 0
SECTION_ERRORS = []


def p(t):
    return P(t.data_ptr()) if t is not None else P(0)


def report(name, a, b):
    """a, b compared bit for bit as their 32-bit patterns."""
    global bad
    torch.cuda.synchronize()
    a, b = a.contiguous().reshape(-1), b.contiguous().reshape(-1)
    d = int((a.view(torch.int32) != b.view(torch.int32)).sum())
    res["counted"][name] = {"differ": d, "of": a.numel()}
    bad += d
    print(f"{name}: {d} of {a.numel()} differ", flush=True)


def bf(x):
    return x.bfloat16().float()


def acts(n, k, edge=True):
    """n rows of k BF16 values (fp32 storage); edge: zeros of both signs and the largest finite BF16 values in place."""
    x = bf(torch.randn(n, k, device=dev))
    if edge:
        x[:, 0] = 0.0
        x[:, 1] = -0.0
        x[0, 2] = 3.3895313892515355e38
        x[-1, 3] = -3.3895313892515355e38
    return x


def mx8_weights(rows, k, extreme=False):
    """E4M3 codes [rows][k] and E8M0 scales [rows][k / 32]: finite codes and moderate scales; extreme: every code (NaN 0x7f / 0xff
    included) and scales up to 254."""
    if extreme:
        w = torch.randint(0, 256, (rows, k), dtype=torch.uint8, device=dev)
        s = torch.randint(100, 255, (rows, k // 32), dtype=torch.uint8, device=dev)
    else:
        w = torch.randint(0, 255, (rows, k), dtype=torch.uint8, device=dev)
        w[w == 0x7F] = 0x80  # -0
        s = torch.randint(118, 132, (rows, k // 32), dtype=torch.uint8, device=dev)
    return w, s


def a16(w, s, x, pre=0):
    """stbl_qw_mxfp8_a16 as qw_lin calls it: at most 8 positions a launch."""
    rows, k = w.shape
    n = x.shape[0]
    y = torch.full((n, rows), float("nan"), device=dev)
    for j in range(0, n, 8):
        c = min(8, n - j)
        ws = torch.zeros(4 * c * rows, device=dev)
        lib.stbl_qw_mxfp8_a16(p(y[j:]), p(w), p(s), p(x[j:]), Z(x.stride(0)), I(rows), I(k), I(c), p(ws), I(pre), None)
    torch.cuda.synchronize()
    return y


# the A16 shapes (rows, k): the model's (GDN qkv / z / a / out, QSA q / k / idx / o, the shared expert's) and small ones with a
# partial last block of 64 rows, one K part (k 64) and an uneven split (k 192: 3 parts of one tile)
A16_SHAPES = [(10240, 2560), (6144, 2560), (48, 2560), (2560, 6144), (12288, 2560), (512, 2560), (640, 2560), (2560, 640),
              (8, 64), (520, 128), (72, 192)]
NS = [1, 2, 3, 5, 8, 9]


def a16_multi(ws_, x, pre=0, epi=0, sg=None):
    """stbl_qw_mxfp8_a16_multi on [(codes, scales)] as qw_lin_group calls it: at most 8 positions a launch."""
    k = ws_[0][0].shape[1]
    n, nm = x.shape[0], len(ws_)
    ys = [torch.full((n, w.shape[0]), float("nan"), device=dev) for w, _ in ws_]
    W = (P * nm)(*[p(w) for w, _ in ws_])
    S = (P * nm)(*[p(s) for _, s in ws_])
    R = (I * nm)(*[w.shape[0] for w, _ in ws_])
    for j in range(0, n, 8):
        c = min(8, n - j)
        Y = (P * nm)(*[p(y[j:]) for y in ys])
        lib.stbl_qw_mxfp8_a16_multi(W, S, Y, R, I(nm), p(x[j:]), Z(x.stride(0)), I(k), I(c), I(epi), p(sg[j:]) if sg is not None else P(0),
                                    I(pre), None)
    torch.cuda.synchronize()
    return ys


def gemv_bf16_n(w, x):
    rows, k = w.shape
    n = x.shape[0]
    y = torch.full((n, rows), float("nan"), device=dev)
    lib.stbl_gemv_bf16_n(p(y), p(w), p(x), Z(x.stride(0)), I(rows), I(k), I(1), I(0), I(n), None)
    torch.cuda.synchronize()
    return y


def gemv_multi(ws_, x):
    n, nm, k = x.shape[0], len(ws_), ws_[0].shape[1]
    ys = [torch.full((n, w.shape[0]), float("nan"), device=dev) for w in ws_]
    ok = lib.stbl_gemv_multi(I(0), I(nm), (P * nm)(*[p(y) for y in ys]), (P * nm)(*[p(w) for w in ws_]), None,
                             (I * nm)(*[w.shape[0] for w in ws_]), (I * nm)(*([1] * nm)), p(x), Z(x.stride(0)), I(k), I(n), None)
    torch.cuda.synchronize()
    return ys if ok else None


MERGE_GROUPS = {"GDN qkv z a b": [(10240, 2560), (6144, 2560), (48, 2560), (48, 2560)],
                "QSA q k v idx": [(12288, 2560), (512, 2560), (512, 2560), (640, 2560)],
                "shared gate up": [(640, 2560), (640, 2560)], "out": [(2560, 6144)], "shared down": [(2560, 640)],
                "k 64": [(8, 64), (24, 64)], "k 192 (3 parts)": [(72, 192), (520, 192), (8, 192)]}


def check_multi(name, ws_, x):
    ref = [a16(w, s, x) for w, s in ws_]
    for pre in (0, 1):
        for i, (y, r) in enumerate(zip(a16_multi(ws_, x, pre), ref)):
            report(f"a16_multi pre={pre} vs a16 {name} [{i}] {tuple(ws_[i][0].shape)} n={x.shape[0]}", y, r)


def section_merge(ck):
    for name, shapes in MERGE_GROUPS.items():
        ws_ = [mx8_weights(r, k) for r, k in shapes]
        for n in NS:
            check_multi(name, ws_, acts(n, shapes[0][1]))
    check_multi("every code, scales to 254", [mx8_weights(640, 2560, extreme=True), mx8_weights(48, 2560, extreme=True)], acts(8, 2560))
    real = ck.mx8()
    for name, keys in (("L0 GDN", ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"]),
                       ("L3 QSA", ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"]),
                       ("L0 shared", ["shared_expert.gate_proj", "shared_expert.up_proj"])):
        ws_ = [real[f"{name[:2]}.{k}"] for k in keys] if real else []
        if ws_:
            for n in (1, 4, 8):
                check_multi(name, ws_, acts(n, 2560))
    # the core's merged BF16 GEMV on the Gated Residual's down (320 x 10240) and inject (4 x 10240), and the shared expert's B-line pair
    for shapes in ([(320, 10240), (4, 10240)], [(640, 2560), (640, 2560), (1, 2560)]):
        ws_ = [bf(torch.randn(r, k, device=dev) * 0.02).bfloat16() for r, k in shapes]
        for n in range(1, 9):
            x = acts(n, shapes[0][1])
            got = gemv_multi(ws_, x)
            if got is None:
                print(f"stbl_gemv_multi {shapes} n={n}: not taken (qw_lin_group then launches each; not counted)", flush=True)
                continue
            for i, w in enumerate(ws_):
                report(f"gemv_multi vs gemv_bf16_n {tuple(w.shape)} n={n}", got[i], gemv_bf16_n(w, x))


KH, HD, VH, CONV = 16, 128, 48, 10240
REC = KH * HD + VH * (HD + 2)


def gdn_inputs(n, R):
    q = lambda *s: bf(torch.randn(*s, device=dev))  # noqa: E731
    x, ring = q(n, CONV), q(R, CONV)
    x[0, :4] = torch.tensor([0.0, -0.0, 3.0e38, -3.0e38])
    w = (torch.randn(CONV, 4, device=dev) * 0.5).bfloat16()
    a, b = q(n, VH) * 4, q(n, VH) * 4
    a[0, 0], b[0, 1] = 30.0, -0.0  # past softplus' threshold, a negative zero
    A_log, dt_bias = (torch.randn(VH, device=dev) * 0.5).bfloat16(), (torch.randn(VH, device=dev)).bfloat16()
    return x, ring, w, a, b, A_log, dt_bias


def section_fuse(ck):
    R = 11  # QwCfg::ring: conv_kw - 1 + kMaxPos
    for mode, fma in ((0, 0), (0, 1), (1, 0)):  # the vLLM form with its multiply-adds separate and contracted
        for n in range(1, 9):
            for pos0 in (0, 1, 2, 5, 3001):
                for write in (1, 0):
                    x, ring, w, a, b, A_log, dt_bias = gdn_inputs(n, R)
                    outs = []
                    for fused in (0, 1):
                        rg = ring.clone()
                        out = torch.full((n, CONV), float("nan"), device=dev)
                        rec = torch.full((n, REC), float("nan"), device=dev)
                        qn = torch.full((n, KH * HD), float("nan"), device=dev)
                        if fused:
                            lib.stbl_qw_gdn_conv_prep(p(out), p(rg), p(x), p(w), I(pos0), I(R), I(write), p(rec), p(qn), p(a), p(b),
                                                      p(A_log), p(dt_bias), I(n), I(48), I(mode), I(fma), None, I(-1), I(0))
                        else:
                            lib.stbl_qw_gdn_conv(p(out), p(rg), p(x), p(w), I(n), I(pos0), I(R), I(write), I(48), I(mode), None)
                            lib.stbl_qw_gdn_prep(p(rec), p(qn), p(out), p(a), p(b), p(A_log), p(dt_bias), I(n), I(48), I(mode), I(fma), None)
                        outs.append((out, rg, rec, qn))
                    for nm_, f, u in zip(("out", "ring", "rec", "qn"), outs[1], outs[0]):
                        report(f"gdn_conv_prep vs conv + prep mode={mode} fma={fma} n={n} pos0={pos0} write={write}: {nm_}", f, u)
    # the shared expert: gate / up with SiLU(gate) up, down with sigmoid(gate)
    real = ck.mx8()
    cases = [("random", mx8_weights(640, 2560), mx8_weights(640, 2560), mx8_weights(2560, 640))]
    if real:
        cases.append(("L0", real["L0.shared_expert.gate_proj"], real["L0.shared_expert.up_proj"], real["L0.shared_expert.down_proj"]))
    for name, g, u, d in cases:
        for n in NS:
            # the activation's epilogue with and without the pre-read (the instance PREREAD + FUSE run together), on ordinary inputs and
            # on inputs 64 times larger (gate outputs far past +-100: expf's overflow and underflow, the division's large operands)
            for big, x in ((0, acts(n, 2560)), (1, acts(n, 2560, edge=False) * 64)):
                for mode in (0, 1):
                    sg_, su_ = a16(*g, x), a16(*u, x)
                    mid = torch.full((n, 640), float("nan"), device=dev)
                    lib.stbl_qw_shared_act(p(mid), p(sg_), p(su_), I(n), I(640), I(mode), None)
                    for pre in (0, 1):
                        got = a16_multi([g, u], x, pre, 1 + mode)[0]
                        report(f"a16_multi act (form {mode}) pre={pre}{' big' if big else ''} vs a16 gate, up + shared_act {name} n={n}", got, mid)
                    if big and mode == 0:
                        fin = sg_[torch.isfinite(sg_)]
                        print(f"(coverage, not counted) a16_multi act big {name} n={n}: gate outputs past +-100: "
                              f"{int((fin.abs() > 100).sum())} of {sg_.numel()}, max |gate| {float(fin.abs().max()) if fin.numel() else 0:.3g}")
            xm = acts(n, 640)
            gate = bf(torch.randn(n, device=dev) * 4)
            gate[0] = -0.0
            if n > 2:
                gate[1], gate[2] = 100.0, -100.0
            ref = a16(*d, xm)
            lib.stbl_qw_shared_gate(p(ref), p(ref), p(gate), I(n), I(2560), I(0), None)
            for pre in (0, 1):
                report(f"a16_multi gate pre={pre} vs a16 down + shared_gate {name} n={n}", a16_multi([d], xm, pre, 3, gate)[0], ref)


def section_embed():
    table = torch.randint(-32768, 32768, (1000, 2560), dtype=torch.int16, device=dev)  # every pattern: zeros, inf, NaN included
    for n in range(1, 9):
        rows = [int(r) for r in torch.randint(0, 1000, (n,))]
        if n > 1:
            rows[1] = rows[0]
        ref = torch.full((n, 4, 2560), float("nan"), device=dev)
        for j, r in enumerate(rows):
            lib.stbl_embed(p(ref[j]), p(table), I(r), I(2560), I(4), None)
        got = torch.full((n, 4, 2560), float("nan"), device=dev)
        lib.stbl_qw_embed(p(got), p(table), (I * n)(*rows), I(n), I(2560), None)
        report(f"qw_embed vs stbl_embed a position n={n}", got, ref)


def section_preread(ck):
    for rows, k in A16_SHAPES:
        w, s = mx8_weights(rows, k)
        for n in NS:
            x = acts(n, k)
            report(f"a16 pre=1 vs pre=0 {rows}x{k} n={n}", a16(w, s, x, 1), a16(w, s, x, 0))
    w, s = mx8_weights(640, 2560, extreme=True)
    x = acts(8, 2560)
    report("a16 pre=1 vs pre=0 640x2560 n=8, every code, scales to 254", a16(w, s, x, 1), a16(w, s, x, 0))
    for name, (w, s) in ck.mx8().items():
        x = acts(8, w.shape[1])
        report(f"a16 pre=1 vs pre=0 {name} n=8", a16(w, s, x, 1), a16(w, s, x, 0))


def timed(fn, inputs, reps=21):
    """Median microseconds of fn(i) over reps calls, inputs[i % len] (distinct buffers: the weights come from memory, not L2)."""
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for i in range(3):
        fn(inputs[i % len(inputs)])
    torch.cuda.synchronize()
    for i, (a, b) in enumerate(ev):
        a.record()
        fn(inputs[i % len(inputs)])
        b.record()
    torch.cuda.synchronize()
    return float(np.median([a.elapsed_time(b) * 1e3 for a, b in ev]))


def mats(shapes, copies=6):
    """copies of each (rows, k) weight pair, ~ copies x the shapes' bytes (a set larger than L2 for the big ones)."""
    return [[mx8_weights(r, k) for r, k in shapes] for _ in range(copies)]


def speed_report(name, us_old, us_new):
    res["reported"][name] = {"old_us": round(us_old, 2), "new_us": round(us_new, 2)}
    print(f"time {name}: {us_old:.2f} -> {us_new:.2f} us (reported, not counted)", flush=True)


def section_speed():
    for rows, k in [(10240, 2560), (48, 2560), (2560, 6144), (640, 2560), (2560, 640)]:
        sets = mats([(rows, k)])
        for n in (1, 3, 5, 8):
            x = acts(n, k, edge=False)
            ws = torch.zeros(4 * n * rows, device=dev)
            y = torch.zeros(n, rows, device=dev)
            run = lambda m, pre: lib.stbl_qw_mxfp8_a16(p(y), p(m[0][0]), p(m[0][1]), p(x), Z(k), I(rows), I(k), I(n), p(ws), I(pre),
                                                       None)  # noqa: E731
            speed_report(f"a16 {rows}x{k} n={n} pre", timed(lambda m: run(m, 0), sets), timed(lambda m: run(m, 1), sets))
    for name in ("GDN qkv z a b", "QSA q k v idx", "shared gate up", "out", "shared down"):
        shapes = MERGE_GROUPS[name]
        k = shapes[0][1]
        sets = mats(shapes, copies=3)
        for n in (1, 3, 5, 8):
            x = acts(n, k, edge=False)
            ws = torch.zeros(4 * n * max(r for r, _ in shapes), device=dev)
            ys = [torch.zeros(n, r, device=dev) for r, _ in shapes]
            nm = len(shapes)
            Y, R = (P * nm)(*[p(y) for y in ys]), (I * nm)(*[r for r, _ in shapes])

            def old(m):
                for (w, s), y in zip(m, ys):
                    lib.stbl_qw_mxfp8_a16(p(y), p(w), p(s), p(x), Z(k), I(w.shape[0]), I(k), I(n), p(ws), I(0), None)

            def new(m):
                lib.stbl_qw_mxfp8_a16_multi((P * nm)(*[p(w) for w, _ in m]), (P * nm)(*[p(s) for _, s in m]), Y, R, I(nm), p(x), Z(k),
                                            I(k), I(n), I(0), P(0), I(0), None)
            speed_report(f"merge {name} n={n}", timed(old, sets), timed(new, sets))
    R = 11
    for n in (1, 3, 5, 8):
        x, ring, w, a, b, A_log, dt_bias = gdn_inputs(n, R)
        out, rec, qn = torch.zeros(n, CONV, device=dev), torch.zeros(n, REC, device=dev), torch.zeros(n, KH * HD, device=dev)
        ins = [0]

        def old(_):
            lib.stbl_qw_gdn_conv(p(out), p(ring), p(x), p(w), I(n), I(100), I(R), I(1), I(48), I(0), None)
            lib.stbl_qw_gdn_prep(p(rec), p(qn), p(out), p(a), p(b), p(A_log), p(dt_bias), I(n), I(48), I(0), I(0), None)

        def new(_):
            lib.stbl_qw_gdn_conv_prep(p(out), p(ring), p(x), p(w), I(100), I(R), I(1), p(rec), p(qn), p(a), p(b), p(A_log), p(dt_bias),
                                      I(n), I(48), I(0), I(0), None, I(-1), I(0))
        speed_report(f"fuse gdn conv + prep n={n}", timed(old, ins), timed(new, ins))
    sets = mats([(640, 2560), (640, 2560), (2560, 640)], copies=3)
    for n in (1, 3, 5, 8):
        x, xm = acts(n, 2560, edge=False), acts(n, 640, edge=False)
        sg_, su_, mid, out = (torch.zeros(n, 640, device=dev), torch.zeros(n, 640, device=dev), torch.zeros(n, 640, device=dev),
                              torch.zeros(n, 2560, device=dev))
        gate, ws = torch.zeros(n, device=dev), torch.zeros(4 * n * 2560, device=dev)

        def old(m):
            for (wq, sq), y, xx in ((m[0], sg_, x), (m[1], su_, x)):
                lib.stbl_qw_mxfp8_a16(p(y), p(wq), p(sq), p(xx), Z(2560), I(640), I(2560), I(n), p(ws), I(0), None)
            lib.stbl_qw_shared_act(p(mid), p(sg_), p(su_), I(n), I(640), I(0), None)
            lib.stbl_qw_mxfp8_a16(p(out), p(m[2][0]), p(m[2][1]), p(xm), Z(640), I(2560), I(640), I(n), p(ws), I(0), None)
            lib.stbl_qw_shared_gate(p(out), p(out), p(gate), I(n), I(2560), I(0), None)

        def new(m):
            lib.stbl_qw_mxfp8_a16_multi((P * 2)(p(m[0][0]), p(m[1][0])), (P * 2)(p(m[0][1]), p(m[1][1])), (P * 2)(p(mid), P(0)),
                                        (I * 2)(640, 640), I(2), p(x), Z(2560), I(2560), I(n), I(1), P(0), I(0), None)
            lib.stbl_qw_mxfp8_a16_multi((P * 1)(p(m[2][0])), (P * 1)(p(m[2][1])), (P * 1)(p(out)), (I * 1)(2560), I(1), p(xm), Z(640),
                                        I(640), I(n), I(3), p(gate), I(0), None)
        speed_report(f"fuse shared expert (without its gate GEMV) n={n}", timed(old, sets), timed(new, sets))


# ---- the checkpoint's tensors (safetensors read directly)
class Ckpt:
    def __init__(self, d):
        self.d = d
        self.where = {}
        self.hdr = {}
        if d:
            with open(os.path.join(d, "model.safetensors.index.json")) as f:
                self.where = json.load(f)["weight_map"]

    def raw(self, name):
        shard = os.path.join(self.d, self.where[name])
        if shard not in self.hdr:
            with open(shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.hdr[shard] = (8 + n, json.loads(f.read(n)))
        base, h = self.hdr[shard]
        a, b = h[name]["data_offsets"]
        return torch.from_numpy(np.fromfile(shard, dtype=np.uint8, count=b - a, offset=base + a)).to(dev), h[name]["shape"]

    def mx8(self):
        """A GDN layer's (0) and a QSA layer's (3) MXFP8 projections and layer 0's shared expert: {name: (codes, scales)}."""
        if not self.d:
            return {}
        out = {}
        pre = "model.language_model.layers."
        for il, part, names in ((0, "linear_attn", ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"]),
                                (3, "self_attn", ["q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"]),
                                (0, "mlp", ["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj"])):
            for nm in names:
                b = f"{pre}{il}.{part}.{nm}."
                w, shape = self.raw(b + "weight")
                s, _ = self.raw(b + "weight_scale")
                out[f"L{il}.{nm}"] = (w.view(shape[0], shape[1]), s.view(shape[0], shape[1] // 32))
        return out


def run_section(name, fn, *args):
    """One section raising prints its traceback and "SECTION <name> ERROR"; the sections after it still run."""
    try:
        fn(*args)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print(f"SECTION {name} ERROR", flush=True)
        SECTION_ERRORS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--json")
    ap.add_argument("--no-speed", action="store_true")
    a = ap.parse_args()
    ck = Ckpt(a.ckpt)
    run_section("preread", section_preread, ck)
    run_section("merge", section_merge, ck)
    run_section("fuse", section_fuse, ck)
    run_section("embed", section_embed)
    if not a.no_speed:
        run_section("speed", section_speed)
    res["bad"] = bad
    res["section_errors"] = SECTION_ERRORS
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(f"total counted differences: {bad}")
    print("sections that raised:", ", ".join(SECTION_ERRORS) or "none")
    sys.exit(1 if bad or SECTION_ERRORS else 0)


if __name__ == "__main__":
    main()
