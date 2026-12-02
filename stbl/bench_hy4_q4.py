"""Hy4-flash: the scout's MXFP4 copies (STBL_HY_SCOUT_Q4) at the decode shapes. Real weights of one sliding and one indexed
MoE layer from the checkpoint (O_DIRECT reads). Checks, against a numpy reference of the same arithmetic:
- stbl_hy_quant_mx4: codes and scales bit for bit (the engine's MXFP4 rounding, ops/draft_screen.cu k_quant_mx4);
- stbl_gemv_mxfp4_cols_split on each copy: bit for bit (per 32-block products of an e2m1 value and a BF16 input are exact, the
  block's halving tree, times its scale, the blocks summed in order, BF16 output); n = 1, 2, 4 against n = 8's columns;
- stbl_hy_q_absorb_q4 (an fma chain over d; the reference rounds each fma through float64, so within 1 ULP) and
  stbl_hy_vup_gate_q4 (fma chains of 16 per lane, warp_sum, the gate's sigmoid: within one BF16 ULP).
Times (CUDA events, best of 3 rounds) each 4-bit kernel and the BF16 kernel it stands in for, the copies rotated so that each
case's working set is several times the 24 MiB L2. "floor": the bytes read at 240 GB/s.

usage: bench_hy4_q4.py LIB.so [--ckpt DIR] [--json F] [--skip-ref]   (uses the GPU: run alone on the machine)
"""
import argparse
import ctypes
import json
import math
import mmap
import os
import time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("lib")
ap.add_argument("--ckpt", default=os.path.expanduser("~/models/Hy4-flash"))
ap.add_argument("--json", default="")
ap.add_argument("--skip-ref", action="store_true")
args = ap.parse_args()
lib = ctypes.CDLL(args.lib)
P, I, Z, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
p = lambda t: P(t.data_ptr())  # noqa: E731
B = 240e9
L2 = 24 << 20
rows_out, bad = [], 0
torch.manual_seed(0)
rng = np.random.default_rng(0)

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


def tensor(name):
    """name's BF16 tensor on the GPU."""
    path = f"{CK}/{wmap[name]}"
    base, h = _header(path)
    e = h[name]
    a, b = e["data_offsets"]
    assert e["dtype"] == "BF16", name
    return torch.frombuffer(bytearray(_pread_direct(path, base + a, b - a)), dtype=torch.bfloat16).view(e["shape"]).cuda()


L = tc["num_hidden_layers"]
sparse = [t != "sliding_attention" for t in tc["layer_types"][:L]]
MOE = [i for i in range(L) if tc["mlp_layer_types"][i] != "dense"]
DIM, NOPE, ROPE, VD, RANK, QR = tc["hidden_size"], tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"], tc["kv_lora_rank"], tc["q_lora_rank"]
LA, QK = RANK + ROPE, NOPE + ROPE
HSWA, HSP = tc["swa_num_attention_heads"], tc["num_attention_heads"]
NS = (1, 2, 4, 8)
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def lw(il, s):
    return f"model.layers.{il}.{s}"


MATS = [("gate", "self_attn.linear_gate.weight"), ("q_a", "self_attn.q_a_proj.weight"), ("kv_a", "self_attn.kv_a_proj_with_mqa.weight"),
        ("q_b", "self_attn.q_b_proj.weight"), ("kv_b", "self_attn.kv_b_proj.weight"), ("o", "self_attn.o_proj.weight"),
        ("sh_w1", "mlp.shared_experts.gate_proj.weight"), ("sh_w3", "mlp.shared_experts.up_proj.weight"),
        ("sh_w2", "mlp.shared_experts.down_proj.weight"), ("lat_down", "mlp.routed_expert_down_proj.weight"),
        ("lat_up", "mlp.routed_expert_up_proj.weight")]


def bf16r(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def bf16_values(shape, scale=1.0):
    return bf16r((rng.standard_normal(shape) * scale).astype(np.float32))


# ---- the numpy reference
def quant_ref(w16):
    """w16 [rows][k] uint16 (BF16 bits) -> codes [rows][k / 2] uint8, scales [rows][k / 32] uint8."""
    rows, k = w16.shape
    v = (w16.astype(np.uint32) << 16).view(np.float32).reshape(rows, k // 32, 32)
    a = np.maximum(np.abs(v).max(-1), np.float32(6 * 2.0 ** -126))
    t = (a * np.float32(1.0 / 6.0)).astype(np.float32)
    b = t.view(np.uint32)
    e = ((b >> 23) & 0xFF).astype(np.int64) - 127 + ((b & 0x7FFFFF) != 0)
    sc = ((e + 127).astype(np.uint32) << 23).view(np.float32)
    f = np.clip(v / sc[..., None], -6, 6).astype(np.float32)
    af = np.abs(f)
    step = np.where(af < 2, np.float32(.5), np.where(af < 4, np.float32(1), np.float32(2))).astype(np.float32)
    f = np.copysign(np.rint(af / step) * step, f).astype(np.float32)
    m = np.abs(f)
    c = np.where(m <= 2, m * 2, np.where(m <= 4, m + 2, 7)).astype(np.uint8) | np.where(f < 0, 8, 0).astype(np.uint8)
    c = c.reshape(rows, k)
    return (c[:, 0::2] | (c[:, 1::2] << 4)).astype(np.uint8), (e + 127).astype(np.uint8)


def decode(codes, scales, scaled=True):
    rows = codes.shape[0]
    c = np.empty((rows, codes.shape[1] * 2), np.uint8)
    c[:, 0::2], c[:, 1::2] = codes & 15, codes >> 4
    v = LUT[c]
    if scaled:
        v = (v.reshape(rows, -1, 32) * (scales.astype(np.uint32) << 23).view(np.float32)[..., None]).reshape(rows, -1)
    return v.astype(np.float32)


def gemv_ref(codes, scales, x):
    """x [n][k] (BF16 values) -> [n][rows] as k_gemv_mxfp4_cv computes it."""
    n, k = x.shape
    rows, nb = codes.shape[0], k // 32
    vals = decode(codes, scales, scaled=False)
    sc = (scales.astype(np.uint32) << 23).view(np.float32)
    y = np.empty((n, rows), np.float32)
    R = max(1, (64 << 20) // (n * k * 4))
    for r0 in range(0, rows, R):
        pr = (x[:, None, :] * vals[None, r0:r0 + R]).reshape(n, -1, nb, 32)  # exact products
        for h in (16, 8, 4, 2, 1):
            pr = pr[..., :h] + pr[..., h:2 * h]
        blk = pr[..., 0] * sc[None, r0:r0 + R]
        acc = np.zeros(blk.shape[:2], np.float32)
        for b in range(nb):
            acc = acc + blk[..., b]
        y[:, r0:r0 + R] = acc
    return bf16r(y)


def fma_chain(acc, a, b):
    """acc + a * b rounded once (via float64: a * b exact for an e2m1 value times a float32; the sum may round twice)."""
    return (a.astype(np.float64) * b.astype(np.float64) + acc.astype(np.float64)).astype(np.float32)


def ulps(a, b):
    ia, ib = a.view(np.int32).astype(np.int64), b.view(np.int32).astype(np.int64)
    ia = np.where(ia < 0, -(ia & 0x7FFFFFFF), ia)
    ib = np.where(ib < 0, -(ib & 0x7FFFFFFF), ib)
    return np.abs(ia - ib)


def report(name, got, ref, unit=1):
    """bit for bit, or the ULP spread (unit 65536: BF16 ULPs of BF16 values)."""
    global bad
    d = ulps(np.ascontiguousarray(got, np.float32), np.ascontiguousarray(ref, np.float32)) // unit
    ok = d.max() <= (0 if unit == 1 and name.startswith(("quant", "gemv")) else 1)
    bad += not ok
    print(f"check {name:36s} {'bitwise same' if d.max() == 0 else f'max {int(d.max())} ULP ({(d > 0).mean() * 100:.4f}% differ)'}"
          f"{'' if ok else '  FAIL'}", flush=True)
    rows_out.append({"check": name, "max_ulp": int(d.max()), "differ": float((d > 0).mean())})


# ---- GPU helpers
lib.stbl_hy_quant_mx4.restype = I
lib.stbl_hy_q_absorb_q4.restype = I
lib.stbl_hy_vup_gate_q4.restype = I
st = P(torch.cuda.current_stream().cuda_stream)


def quant_gpu(w):
    rows, k = w.shape
    c = torch.empty(rows * k // 2, dtype=torch.uint8, device="cuda")
    s = torch.empty(rows * k // 32, dtype=torch.uint8, device="cuda")
    assert lib.stbl_hy_quant_mx4(p(c), p(s), p(w), I(rows), I(k), st)
    return c, s


def gemv_q4(cs, ys, xs, n, rows, k):
    """cs: [(codes, scales)] of one shape (nm <= 2), xs / ys per matrix: [n][k] / [n][rows]."""
    nm = len(cs)
    W, S, NC = (P * nm)(*[p(c) for c, _ in cs]), (P * nm)(*[p(s) for _, s in cs]), (I * nm)(*([n] * nm))
    X, Y = (P * (8 * nm))(), (P * (8 * nm))()
    for i in range(nm):
        for j in range(n):
            X[i * 8 + j] = xs[i].data_ptr() + j * k * 4
            Y[i * 8 + j] = ys[i].data_ptr() + j * rows * 4
    lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, I(nm), I(rows), I(k), st)


def gemv_bf16(y, w, x, n, rows, k):
    lib.stbl_gemv_bf16_n(p(y), p(w), p(x), Z(k), I(rows), I(k), I(1), I(0), I(n), st)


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


def race(name, n, calls):
    """calls: {label: (call(i), bytes)}; us per call, best of 3 rounds interleaved."""
    best = {k: 1e30 for k in calls}
    for _ in range(3):
        for k, (c, _) in calls.items():
            best[k] = min(best[k], timed(c))
    cells = "  ".join(f"{k} {best[k]:8.1f} us ({calls[k][1] / 1e6:6.2f} MB floor {calls[k][1] / B * 1e6:6.1f} us)" for k in calls)
    print(f"time {name:28s} n={n}  {cells}", flush=True)
    rows_out.append({"case": name, "n": n, **{f"{k}_us": best[k] for k in calls}, **{f"{k}_bytes": calls[k][1] for k in calls}})
    return best


def copies(t, extra=0):
    """Enough clones of t (bytes each) that the rotation is >= 4 x L2."""
    nb = t.numel() * t.element_size() + extra
    return max(2, math.ceil(4 * L2 / nb))


def rot(ts, r):
    return [ts] + [tuple(x.clone() for x in ts) for _ in range(r - 1)]


# ---- the layers: one sliding, one indexed (MoE, no Engram)
eng = {i for i in range(L) if lw(i, "engram_layer.value_proj.weight") in wmap}
swa = next(i for i in MOE if not sparse[i] and i not in eng and i > 2)
spa = next(i for i in MOE if sparse[i] and i not in eng)
print(f"layers: sliding {swa} ({HSWA} heads), indexed {spa} ({HSP} heads)", flush=True)
summary = {}
for il, H in ((swa, HSWA), (spa, HSP)):
    t0 = time.time()
    W = {m: tensor(lw(il, nm)) for m, nm in MATS}
    torch.cuda.synchronize()
    tq = time.time()
    Q = {m: quant_gpu(w) for m, w in W.items()}
    torch.cuda.synchronize()
    tq = time.time() - tq
    qbytes = sum(c.numel() + s.numel() for c, s in Q.values())
    print(f"layer {il}: BF16 {sum(w.numel() * 2 for w in W.values()) / 1e6:.1f} MB -> MXFP4 {qbytes / 1e6:.1f} MB "
          f"(quantized in {tq * 1e3:.1f} ms; read {time.time() - t0:.1f} s)", flush=True)
    summary[f"layer{il}"] = {"bf16_mb": sum(w.numel() * 2 for w in W.values()) / 1e6, "q4_mb": qbytes / 1e6, "quant_ms": tq * 1e3}

    # -- correctness
    if not args.skip_ref:
        for m, w in W.items():
            rows, k = w.shape
            cr, sr = quant_ref(w.view(torch.int16).cpu().numpy().view(np.uint16))
            c, s = Q[m]
            report(f"quant {m} L{il}", np.concatenate([c.cpu().numpy(), s.cpu().numpy()]).view(np.uint8).astype(np.float32),
                   np.concatenate([cr.reshape(-1), sr.reshape(-1)]).astype(np.float32))
            if m == "kv_b":
                continue
            x = bf16_values((8, k))
            xg = torch.from_numpy(x).cuda()
            y8 = torch.empty(8, rows, device="cuda")
            gemv_q4([Q[m]], [y8], [xg], 8, rows, k)
            torch.cuda.synchronize()
            report(f"gemv {m} L{il} n=8", y8.cpu().numpy(), gemv_ref(cr.reshape(rows, -1), sr.reshape(rows, -1), x))
            for n in (1, 2, 4):
                yn = torch.empty(n, rows, device="cuda")
                gemv_q4([Q[m]], [yn], [xg], n, rows, k)
                torch.cuda.synchronize()
                report(f"gemv {m} L{il} n={n} vs n=8", yn.cpu().numpy(), y8[:n].cpu().numpy())
        # the pair launch (shared expert gate / up): each matrix as alone
        x = torch.from_numpy(bf16_values((8, DIM))).cuda()
        ya, yb, y1, y3 = (torch.empty(8, W["sh_w1"].shape[0], device="cuda") for _ in range(4))
        gemv_q4([Q["sh_w1"], Q["sh_w3"]], [ya, yb], [x, x], 8, W["sh_w1"].shape[0], DIM)
        gemv_q4([Q["sh_w1"]], [y1], [x], 8, W["sh_w1"].shape[0], DIM)
        gemv_q4([Q["sh_w3"]], [y3], [x], 8, W["sh_w1"].shape[0], DIM)
        torch.cuda.synchronize()
        report(f"gemv pair sh_w1+sh_w3 L{il}", torch.cat([ya, yb]).cpu().numpy(), torch.cat([y1, y3]).cpu().numpy())
        # q_absorb / vup_gate on kv_b
        c, s = Q["kv_b"]
        wd = decode(c.cpu().numpy().reshape(H * (NOPE + VD), -1), s.cpu().numpy().reshape(H * (NOPE + VD), -1)).reshape(H, NOPE + VD, RANK)
        for n in (1, 8):
            q = bf16_values((n, H, QK))
            qa, qg = torch.empty(n, H, LA, device="cuda"), torch.from_numpy(q).cuda()  # kept alive until the kernel has run
            assert lib.stbl_hy_q_absorb_q4(p(qa), p(qg), p(c), p(s), I(n), I(H), I(NOPE), I(ROPE), I(VD), I(RANK), st)
            torch.cuda.synchronize()
            acc = np.zeros((n, H, RANK), np.float32)
            for d in range(NOPE):
                acc = fma_chain(acc, q[:, :, d, None], wd[None, :, d, :])
            ref = np.concatenate([acc, q[:, :, NOPE:]], -1)
            report(f"q_absorb_q4 L{il} n={n}", qa.cpu().numpy(), ref)
            olat = rng.standard_normal((n, H, RANK)).astype(np.float32) * np.float32(.05)
            gate = rng.standard_normal((n, H, VD)).astype(np.float32)
            out, og, gg = torch.empty(n, H, VD, device="cuda"), torch.from_numpy(olat).cuda(), torch.from_numpy(gate).cuda()
            assert lib.stbl_hy_vup_gate_q4(p(out), p(og), p(c), p(s), p(gg), I(n), I(H), I(NOPE), I(VD), I(RANK), st)
            torch.cuda.synchronize()
            wv = wd[:, NOPE:, :]  # [H][VD][RANK]
            part = np.zeros((n, H, VD, 32), np.float32)
            for i in range(16):
                cols = np.arange(32) * 16 + i
                part = fma_chain(part, olat[:, :, None, cols], wv[None, :, :, cols])
            for o in (16, 8, 4, 2, 1):
                part = part + part[..., np.arange(32) ^ o]
            g = bf16r(np.float32(1) / (np.float32(1) + np.exp(-gate).astype(np.float32)))
            report(f"vup_gate_q4 L{il} n={n}", out.cpu().numpy(), bf16r(bf16r(part[..., 0]) * g), unit=65536)

    # -- times: 4-bit against the BF16 kernel it stands in for
    tot = {n: {"q4": 0.0, "bf16": 0.0} for n in NS}
    for m in ("gate", "q_a", "kv_a", "q_b", "o", "sh_w2", "lat_down", "lat_up"):
        rows, k = W[m].shape
        rq, rb = rot(Q[m], copies(Q[m][0], Q[m][1].numel())), rot((W[m],), copies(W[m]))
        for n in NS:
            x = torch.from_numpy(bf16_values((n, k))).cuda()
            y = torch.empty(n, rows, device="cuda")
            qb = rows * k // 2 + rows * k // 32 + n * k * 4 + n * rows * 4
            bb = rows * k * 2 + n * k * 4 + n * rows * 4
            r = race(f"{m} L{il} [{rows}x{k}]", n, {
                "q4": (lambda i, x=x, y=y, n=n: gemv_q4([rq[i % len(rq)]], [y], [x], n, rows, k), qb),
                "bf16": (lambda i, x=x, y=y, n=n: gemv_bf16(y, rb[i % len(rb)][0], x, n, rows, k), bb)})
            if m in ("gate", "q_a", "kv_a", "q_b", "o"):
                tot[n]["q4"] += r["q4"]
                tot[n]["bf16"] += r["bf16"]
    rows, k = W["sh_w1"].shape
    rq = rot(Q["sh_w1"] + Q["sh_w3"], copies(Q["sh_w1"][0], Q["sh_w1"][1].numel()) // 2 + 1)
    rb = rot((W["sh_w1"], W["sh_w3"]), copies(W["sh_w1"]) // 2 + 1)
    for n in NS:
        x = torch.from_numpy(bf16_values((n, k))).cuda()
        ya, yb = torch.empty(n, rows, device="cuda"), torch.empty(n, rows, device="cuda")
        qb, bb = 2 * (rows * k // 2 + rows * k // 32) + n * k * 4, 2 * rows * k * 2 + n * k * 4

        def bfpair(i, x=x, n=n):
            w1, w3 = rb[i % len(rb)]
            gemv_bf16(ya, w1, x, n, rows, k)
            gemv_bf16(yb, w3, x, n, rows, k)
        race(f"sh_w1+sh_w3 L{il} [2x{rows}x{k}]", n, {
            "q4": (lambda i, x=x, n=n: gemv_q4([rq[i % len(rq)][0:2], rq[i % len(rq)][2:4]], [ya, yb], [x, x], n, rows, k), qb),
            "bf16x2": (bfpair, bb)})
    kvb_rows = H * (NOPE + VD)
    rq = rot(Q["kv_b"], copies(Q["kv_b"][0], Q["kv_b"][1].numel()))
    rb = rot((W["kv_b"],), copies(W["kv_b"]))
    for n in NS:
        q = torch.from_numpy(bf16_values((n, H, QK))).cuda()
        qa = torch.empty(n, H, LA, device="cuda")
        uk_q = H * NOPE * RANK // 2 + H * NOPE * RANK // 32
        uk_b = H * NOPE * RANK * 2
        r = race(f"q_absorb L{il} [{H}x{NOPE}x{RANK}]", n, {
            "q4": (lambda i, q=q, qa=qa, n=n: lib.stbl_hy_q_absorb_q4(p(qa), p(q), p(rq[i % len(rq)][0]), p(rq[i % len(rq)][1]), I(n), I(H),
                                                                       I(NOPE), I(ROPE), I(VD), I(RANK), st), uk_q),
            "bf16": (lambda i, q=q, qa=qa, n=n: lib.stbl_hy_q_absorb(p(qa), p(q), p(rb[i % len(rb)][0]), I(n), I(H), I(NOPE), I(ROPE), I(VD),
                                                                      I(RANK), st), uk_b)})
        tot[n]["q4"] += r["q4"]
        tot[n]["bf16"] += r["bf16"]
        olat = torch.randn(n, H, RANK, device="cuda") * .05
        gate = torch.randn(n, H, VD, device="cuda")
        out = torch.empty(n, H, VD, device="cuda")
        uv_q = H * VD * RANK // 2 + H * VD * RANK // 32
        uv_b = H * VD * RANK * 2
        r = race(f"vup_gate L{il} [{H}x{VD}x{RANK}]", n, {
            "q4": (lambda i, n=n, olat=olat, gate=gate, out=out: lib.stbl_hy_vup_gate_q4(
                p(out), p(olat), p(rq[i % len(rq)][0]), p(rq[i % len(rq)][1]), p(gate), I(n), I(H), I(NOPE), I(VD), I(RANK), st), uv_q),
            "bf16": (lambda i, n=n, olat=olat, gate=gate, out=out: lib.stbl_hy_attn_vup_gate(
                p(out), p(olat), p(rb[i % len(rb)][0]), p(gate), I(n), I(H), I(NOPE), I(VD), I(RANK), st), uv_b)})
        tot[n]["q4"] += r["q4"]
        tot[n]["bf16"] += r["bf16"]
    for n in NS:
        print(f"layer {il} attention's weight kernels n={n}: MXFP4 {tot[n]['q4']:.1f} us, BF16 {tot[n]['bf16']:.1f} us", flush=True)
    summary[f"layer{il}"]["attn_weight_kernels_us"] = tot
    del W, Q
    torch.cuda.empty_cache()

print(f"{'all checks passed' if not bad else f'{bad} checks FAILED'}", flush=True)
if args.json:
    json.dump({"rows": rows_out, "summary": summary, "bad": bad}, open(args.json, "w"), indent=1)
raise SystemExit(1 if bad else 0)
