"""Checks of the STBL_HEAD_MX6 kernels: the MXFP6 (E2M3) copy of BF16 rows (stbl_quant_mx6) against a reference quantizer
and decoder written here from the layout, its GEMV (stbl_gemv_mx6_n) against float64 within the rounding bound, its row
bounds (stbl_head_bound_mx6), and the certified screening on them (stbl_head_screen): the full BF16 head's argmax and top
value bit for bit, the true argmax always among the candidates. STBL_HEAD_MX6=2 (the draft's head on the MXFP6 copy): its
MXFP4 copy (stbl_quant_mx4 with no scale) against a reference, its bound, and stbl_ds_screen's window rows bit for bit the
full MXFP6 head's.
  python test_head_mx6.py            random matrices only (seconds, under 1 GB)
  python test_head_mx6.py --real     also the checkpoint's head.weight on the ds1 dumps' head inputs (STBL_HEAD_DUMP
                                     main.bin) and random inputs, next to the FP8 screen: candidate counts (about 5 GB: run
                                     it as an stb task)
  python test_head_mx6.py --bench    also the GEMVs' bandwidth on the real head copies (two copies each, read in turn)
"""

import ctypes
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))
DUMP = os.environ.get("STBL_HEAD_DUMP", "")  # one STBL_HEAD_DUMP directory per prompt under it; --real skips missing ones
PROMPTS = ["c-hashtable", "py-lru", "en-story", "zh-essay", "chat"]
dev = "cuda"
lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
P, I, S = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
lib.stbl_mx6_bytes.restype = S
lib.stbl_mx6_bytes.argtypes = [I, I]
lib.stbl_head_screen_scratch.restype = S
lib.stbl_head_screen_scratch.argtypes = [I, I]
lib.stbl_quant_mx6.argtypes = [P, P, I, I, P]
lib.stbl_head_bound_mx6.argtypes = [P, P, P, I, I, P]
lib.stbl_gemv_mx6_r.argtypes = [P, P, P, S, I, I, I, I, P]
lib.stbl_gemv_mx6_n.argtypes = [P, P, P, S, I, I, I, P]
lib.stbl_gemv_fp8w_n.argtypes = [P, P, P, P, S, I, I, I, I, I, P]
lib.stbl_gemv_bf16_n.argtypes = [P, P, P, S, I, I, I, I, I, P]
lib.stbl_quant_fp8_tiles.argtypes = [P, P, P, I, I, P]
lib.stbl_head_bound.argtypes = [P, P, P, P, I, I, P]
lib.stbl_head_screen.argtypes = [P, P, P, P, P, I, I, I, I, P, P]
lib.stbl_quant_mx4.argtypes = [P, P, P, P, I, I, P]
lib.stbl_ds_bound.argtypes = [P, P, P, P, P, I, I, P]
lib.stbl_ds_screen_scratch.restype = S
lib.stbl_ds_screen_scratch.argtypes = [I]
lib.stbl_ds_screen.argtypes = [P, P, P, P, P, P, P, P, P, P, ctypes.c_float, I, I, I, P, P]
lib.stbl_norm_ru.argtypes = [P, P, I, I, P]
CAP = 4096
results = []


def p(t):
    return P(t.data_ptr())


def ok(name, cond, info=""):
    print(f"{'ok  ' if cond else 'FAIL'} {name}{': ' + info if info else ''}", flush=True)
    results.append(bool(cond))


def gamma(k):
    n = k // 32 + 5
    return n * 2.0 ** -24 / (1 - n * 2.0 ** -24)


# ---- reference quantizer and decoder (written from the layout in kernels.cu, not from the kernels) ----
def ref_quant(w):
    """bf16 [rows][k] -> float32 values of the MXFP6 copy (scale 2^ceil(log2(fl(amax / 7.5))) <= 2^114, RNE)."""
    rows, k = w.shape
    v = w.float().view(rows, k // 32, 32)
    q = (v.abs().amax(-1, keepdim=True).clamp_min(7.5 * 2.0 ** -126) / 7.5).float()
    m, e = torch.frexp(q)
    sc = torch.ldexp(torch.ones_like(q), torch.where(m == 0.5, e - 1, e)).clamp_max(2.0 ** 114)
    t = (v / sc).clamp(-7.5, 7.5)
    a = t.abs()
    step = torch.where(a < 2, 0.125, torch.where(a < 4, 0.25, 0.5))
    f = torch.round(a / step) * step  # torch.round: half to even
    return (torch.sign(t) * f * sc).view(rows, k)


def ref_decode(q6, rows, k):
    """The MXFP6 planes -> float64 values [rows][k]."""
    rk = rows * k
    b = q6.to(torch.int64)
    lo = b[: rk // 2].view(-1, 4)
    lo = lo[:, 0] | lo[:, 1] << 8 | lo[:, 2] << 16 | lo[:, 3] << 24  # words of 8 values
    hi = b[rk // 2: rk // 2 + rk // 4].view(-1, 4)
    hi = hi[:, 0] | hi[:, 1] << 8 | hi[:, 2] << 16 | hi[:, 3] << 24  # words of 16 values
    sc = b[rk // 2 + rk // 4:]
    i = torch.arange(rk, device=q6.device)
    v8, v16 = i % 8, i % 16
    h = i % 2
    nib = (lo[i // 8] >> (4 * (v8 // 2) + 16 * h)) & 15
    pp = v16 // 2
    pos = pp % 4 + 8 * (pp // 4) + 16 * h
    e1, sg = (hi[i // 16] >> pos) & 1, (hi[i // 16] >> (pos + 4)) & 1
    code = e1 << 4 | nib
    e, mt = code >> 3, (code & 7).double()
    mag = torch.where(e == 0, mt / 8, torch.ldexp(1 + mt / 8, (e - 1).clamp_min(0)))
    val = torch.ldexp(torch.where(sg == 1, -mag, mag), sc[i // 32] - 127)  # (ldexp: exact powers of two)
    return val.view(rows, k)


def quant(w):
    rows, k = w.shape
    q6 = torch.empty(lib.stbl_mx6_bytes(rows, k), device=dev, dtype=torch.uint8)
    lib.stbl_quant_mx6(p(q6), p(w), rows, k, None)
    cb = torch.empty(rows, device=dev)
    lib.stbl_head_bound_mx6(p(cb), p(w), p(q6), rows, k, None)
    torch.cuda.synchronize()
    return q6, cb


def gemv6(q6, x, rows, k, r=0, xs=None):
    n = x.shape[0]
    z = torch.empty(n, rows, device=dev)
    assert lib.stbl_gemv_mx6_r(p(z), p(q6), p(x), xs or x.stride(0), rows, k, n, r, None)
    return z


def full_bf16(w, x):
    rows, k = w.shape
    y = torch.empty(x.shape[0], rows, device=dev)
    lib.stbl_gemv_bf16_n(p(y), p(w), p(x), x.stride(0), rows, k, 0, 0, x.shape[0], None)
    return y


def screen(z, cb, w, x, scr, out):
    n = x.shape[0]
    rows, k = w.shape
    lib.stbl_head_screen(p(out), p(z), p(cb), p(w), p(x), rows, k, n, CAP, p(scr), None)
    torch.cuda.synchronize()
    return out[:n].cpu()


def check_screen(name, w, q6, cb, xs_list, scr, out, q8=None, quiet=False):
    """Every input [n][k]: the MXFP6 screen (and the FP8 one, q8 = (codes, scales, cb8)) against the full head."""
    rows, k = w.shape
    bad = miss = fb = 0
    cnt6, cnt8, uni6 = [], [], []
    for x in xs_list:
        n = x.shape[0]
        y = full_bf16(w, x)
        top = y.argmax(1)  # the first of equal values
        topv = y.gather(1, top[:, None])[:, 0]
        z = gemv6(q6, x, rows, k)
        o = screen(z, cb, w, x, scr, out)
        X = x.double().norm(dim=1, keepdim=True)
        e = cb.double()[None] * X
        lo_ = (z.double() - e).max(1, keepdim=True).values
        cand = (z.double() + e) >= lo_ - 1e-6 * lo_.abs()  # (looser than the kernel's rounding: a superset)
        miss += int((~cand.gather(1, top[:, None])).sum())
        uni6.append(int(cand.any(0).sum()))
        for j in range(n):
            c = int(o[j, 1])
            cnt6.append(c)
            if c < 1 or c > CAP:
                fb += 1
                continue
            if int(o[j, 0]) != int(top[j]) or o[j, 2:3].view(torch.float32).item() != topv[j].item():
                bad += 1
        if q8 is not None:
            z8 = torch.empty(n, rows, device=dev)
            lib.stbl_gemv_fp8w_n(p(z8), p(q8[0]), p(q8[1]), p(x), x.stride(0), rows, k, 0, 0, n, None)
            o8 = screen(z8, q8[2], w, x, scr, out)
            cnt8 += [int(o8[j, 1]) for j in range(n)]
            for j in range(n):
                c = int(o8[j, 1])
                if 1 <= c <= CAP and int(o8[j, 0]) != int(top[j]):
                    bad += 1
    ok(name, bad == 0 and miss == 0, f"{len(cnt6)} positions, {bad} differ, {miss} true argmax outside the candidates, "
       f"{fb} over {CAP} (full head)")
    return cnt6, cnt8, uni6


def pct(a):
    a = np.asarray(a)
    if not len(a):
        return "-"
    return " ".join(f"p{q} {np.percentile(a, q):.0f}" for q in (50, 90, 99)) + f" max {a.max():.0f} mean {a.mean():.1f}"


# ---- random matrices ----
def test_random():
    g = torch.Generator(device=dev).manual_seed(1)
    for rows, k in [(2048, 5120), (1000, 1024), (64, 512)]:
        w = (torch.randn(rows, k, device=dev, generator=g) * 0.02)
        w[1] *= 100
        w[2] *= 1e-3
        w[3] = 0
        w[4] = 0.37
        w[5, :] = 0
        w[5, 7] = 3.0e4
        w[6] *= 1e-36  # BF16 subnormals and their neighbours
        w[7, : k // 2] = 0
        w[9] = w[8]  # equal rows: ties
        w = w.to(torch.bfloat16)
        q6, cb = quant(w)
        dq = ref_decode(q6, rows, k)
        rq = ref_quant(w).double()
        ok(f"quant_mx6 {rows}x{k} = reference quantizer", torch.equal(dq, rq),
           f"{int((dq != rq).sum())} values differ" if not torch.equal(dq, rq) else "")
        wd = w.double()
        need = (wd - dq).norm(dim=1) + gamma(k) * (wd.norm(dim=1) + dq.norm(dim=1))
        ok(f"head_bound_mx6 {rows}x{k} >= exact", bool((cb.double() >= need * (1 - 1e-12)).all()) and
           bool((cb.double() <= need * 1.001 + 1e-30).all()), f"row error median {float((wd - dq).norm(dim=1).median()):.4f}")
        # GEMV: n columns, a strided input, rows per warp 1 / 2 / 4 all bit for bit the same and within the bound
        good = True
        for n in range(1, 9):
            xs = k + 4
            xb = torch.randn(n * xs, device=dev, generator=g)
            xb[:: 7] *= 30
            x = xb.view(n, xs)[:, :k]
            zs = [gemv6(q6, x, rows, k, r, xs) for r in (1, 2, 4)]
            z1 = torch.cat([gemv6(q6, x[c:c + 1].contiguous(), rows, k, 1) for c in range(n)])
            same = all(torch.equal(zs[0], zz) for zz in zs[1:]) and torch.equal(zs[0], z1)
            ref = x.double() @ dq.T
            lim = gamma(k) * (x.double().abs() @ dq.abs().T) + 1e-30
            good &= same and bool(((zs[0].double() - ref).abs() <= lim).all())
        ok(f"gemv_mx6 {rows}x{k} n 1..8: rows per warp 1/2/4 and single columns equal, within the rounding bound", good)
        # screening
        scr = torch.empty(lib.stbl_head_screen_scratch(8, CAP), device=dev, dtype=torch.uint8)
        out = torch.zeros(8 * 4, device=dev, dtype=torch.int32).view(8, 4)
        xl = []
        for n in range(1, 9):
            xl.append(torch.randn(n, k, device=dev, generator=g))
            xl.append(torch.randn(n, k, device=dev, generator=g) * 1e3)
            xl.append(torch.randn(n, k, device=dev, generator=g) * 1e-3)
        xl.append(w[[8, 0, 1, 2]].float().contiguous())  # rows 8 and 9 tie: the lower one
        xl.append(w[[4, 6, 7, 3]].float().contiguous())
        xl.append(torch.zeros(2, k, device=dev))  # every row 0: row 0
        xl.append((w[10:18].float() + torch.randn(8, k, device=dev, generator=g) * 0.01).contiguous())
        check_screen(f"head_screen on mx6 {rows}x{k}", w, q6, cb, xl, scr, out)


# ---- STBL_HEAD_MX6=2: the draft's head on the MXFP6 copy ----
def ref_mx4(v):
    """float32 values [rows][k] -> the MXFP4 copy's values (k_quant_mx4's rule)."""
    rows, k = v.shape
    b = v.float().view(rows, k // 32, 32)
    a = b.abs().amax(-1, keepdim=True).clamp_min(6.0 * 2.0 ** -126) * torch.tensor(1 / 6, dtype=torch.float32)
    m, e = torch.frexp(a)
    sc = torch.ldexp(torch.ones_like(a), torch.where(m == 0.5, e - 1, e))
    t = (b / sc).clamp(-6, 6)
    x = t.abs()
    step = torch.where(x < 2, 0.5, torch.where(x < 4, 1.0, 2.0))
    return (torch.sign(t) * torch.round(x / step) * step * sc).view(rows, k)


FP4 = [0, .5, 1, 1.5, 2, 3, 4, 6]


def dec_mx4(codes, s4, rows, k):
    c = codes.to(torch.int64).view(rows, k // 2)
    nib = torch.stack([c & 15, c >> 4], -1).view(rows, k)
    mag = torch.tensor(FP4, dtype=torch.float64, device=dev)[nib & 7]
    v = torch.where(nib >= 8, -mag, mag)
    return torch.ldexp(v, (s4.to(torch.int64).view(rows, k // 32) - 127).repeat_interleave(32, 1))


def test_draft6():
    g = torch.Generator(device=dev).manual_seed(3)
    rows, k = 2048, 5120
    w = (torch.randn(rows, k, device=dev, generator=g) * 0.02)
    w[1] *= 50
    w[9] = w[8]
    w = w.to(torch.bfloat16)
    q6, _ = quant(w)
    dq = ref_decode(q6, rows, k)
    codes = torch.empty(rows * k // 2, device=dev, dtype=torch.uint8)
    s4 = torch.empty(rows * k // 32, device=dev, dtype=torch.uint8)
    cb = torch.empty(rows, device=dev)
    lib.stbl_quant_mx4(p(codes), p(s4), p(q6), None, rows, k, None)
    lib.stbl_ds_bound(p(cb), p(q6), None, p(codes), p(s4), rows, k, None)
    torch.cuda.synchronize()
    d4 = dec_mx4(codes, s4, rows, k)
    r4 = ref_mx4(dq.float()).double()
    ok("quant_mx4 from the MXFP6 copy = reference", torch.equal(d4, r4), f"{int((d4 != r4).sum())} differ")
    n4 = k // 32 + 8
    gm = n4 * 2.0 ** -24 / (1 - n4 * 2.0 ** -24)
    need = (dq - d4).norm(dim=1) + gm * (dq.norm(dim=1) + d4.norm(dim=1))
    ok("ds_bound on the MXFP6 copy >= exact", bool((cb.double() >= need * (1 - 1e-12)).all()))
    scr = torch.empty(lib.stbl_ds_screen_scratch(CAP), device=dev, dtype=torch.uint8)
    out = torch.zeros(4, device=dev, dtype=torch.int32)
    vals = torch.zeros(2, device=dev)
    cnt = torch.zeros(1, device=dev, dtype=torch.int32)
    xn = torch.zeros(1, device=dev)
    bad = 0
    tests = 0
    for i in range(40):
        x = torch.randn(1, k, device=dev, generator=g) * (10.0 if i % 3 == 0 else 1.0)
        if i % 5 == 0:
            x = w[[8 if i % 2 else 100]].float() * 3
        bias = torch.randn(rows, device=dev, generator=g) * 0.1
        z = gemv6(q6, x, rows, k)[0]
        full = z + bias
        top = int(full.argmax())
        other = full.clone()
        other[top] = -float("inf")
        lib.stbl_norm_ru(p(xn), p(x), 1, k, None)
        lib.stbl_ds_screen(p(out), p(vals), p(cnt), p(z), p(bias), p(cb), p(q6), None, p(x), p(xn), 1.0, rows, k, CAP, p(scr), None)
        torch.cuda.synchronize()
        tests += 1
        if int(cnt) > CAP:
            continue
        if int(out[0]) != top or vals[0].item() != full[top].item() or vals[1].item() != other.max().item():
            bad += 1
    ok("ds_screen on the MXFP6 copy: window pick, top and second bit for bit the full head's", bad == 0, f"{tests} drafts, {bad} differ")


def load_head():
    from safetensors import safe_open
    import json
    idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]["head.weight"]
    with safe_open(f"{CKPT}/{idx}", "pt", device="cpu") as f:
        return f.get_tensor("head.weight").to(dev)


def read_main(path, D, KMAX=8):
    b = np.fromfile(path, np.uint8)
    o, recs = 0, []
    while o < len(b):
        h = np.frombuffer(b[o:o + 4 * (2 + 2 * KMAX)], np.int32)
        n = int(h[1])
        o += 4 * (2 + 2 * KMAX)
        recs.append(np.frombuffer(b[o:o + 4 * n * D], np.float32).reshape(n, D).copy())
        o += 4 * n * D
    return recs


def test_real(bench):
    w = load_head()
    V, D = w.shape
    print(f"head.weight {V}x{D}", flush=True)
    q6, cb = quant(w)
    q8 = torch.empty(V * D, device=dev, dtype=torch.uint8)
    s8 = torch.empty(V // 32 * (D // 32), device=dev, dtype=torch.uint8)
    lib.stbl_quant_fp8_tiles(p(q8), p(s8), p(w), V, D, None)
    cb8 = torch.empty(V, device=dev)
    lib.stbl_head_bound(p(cb8), p(w), p(q8), p(s8), V, D, None)
    torch.cuda.synchronize()
    # the quantizer on a slice against the reference
    R0 = 2048
    for r0 in (0, V // 2, V - R0):
        sub = w[r0:r0 + R0].contiguous()
        sq, _ = quant(sub)
        ok(f"quant_mx6 real rows {r0}.. = reference", torch.equal(ref_decode(sq, R0, D), ref_quant(sub).double()))
    print(f"row bound median: MXFP6 {float(cb.median()):.4f} FP8 {float(cb8.median()):.4f}; MXFP6 bytes "
          f"{lib.stbl_mx6_bytes(V, D) / 1e6:.0f} MB, FP8 {(q8.numel() + s8.numel()) / 1e6:.0f} MB", flush=True)
    scr = torch.empty(lib.stbl_head_screen_scratch(8, CAP), device=dev, dtype=torch.uint8)
    out = torch.zeros(8 * 4, device=dev, dtype=torch.int32).view(8, 4)
    first = None
    for name in PROMPTS:
        path = f"{DUMP}/{name}/main.bin"
        if not os.path.exists(path):
            print(f"skip {name}: no {path}")
            continue
        xl = [torch.from_numpy(r).to(dev) for r in read_main(path, D)]
        if first is None or name == "en-story":  # en-story (622 forwards) for the inputs below and the bench
            first = xl
        c6, c8, u6 = check_screen(f"real {name} ({len(xl)} forwards)", w, q6, cb, xl, scr, out, (q8, s8, cb8))
        print(f"    candidates per position  MXFP6 {pct(c6)} | FP8 {pct(c8)}; over {CAP}: MXFP6 "
              f"{sum(c > CAP for c in c6)} FP8 {sum(c > CAP for c in c8)}; per forward (union, MXFP6) {pct(u6)}", flush=True)
    if first:
        g = torch.Generator(device=dev).manual_seed(2)
        sd = torch.cat(first[:200]).std(0)
        xl = []
        for i in range(0, 200, 4):  # real states with noise, random of the real per-coordinate scale, scaled real
            n = 1 + i % 8
            a = torch.cat([first[(i + d) % len(first)] for d in range(8)])[:n]
            xl.append((a + torch.randn(a.shape, device=dev, generator=g) * sd * 0.3).contiguous())
            xl.append((torch.randn(n, D, device=dev, generator=g) * sd).contiguous())
            xl.append((a * (0.1 if i % 8 < 4 else 10.0)).contiguous())
        c6, c8, _ = check_screen("real head, random / noisy / scaled inputs", w, q6, cb, xl, scr, out, (q8, s8, cb8))
        print(f"    candidates per position  MXFP6 {pct(c6)} | FP8 {pct(c8)}", flush=True)
    if bench:
        bench_gemv(w, q6, cb, q8, s8, cb8, first, scr, out)


def timed(fns, reps=40):
    for f in fns:
        f()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for i in range(reps):
        fns[i % len(fns)]()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def bench_gemv(w, q6, cb, q8, s8, cb8, real, scr, out):
    V, D = w.shape
    q6b, q8b = q6.clone(), q8.clone()  # a second copy each, read in turn: nothing left in L2 from the last call
    b6, b8 = lib.stbl_mx6_bytes(V, D), q8.numel() + s8.numel()
    z = torch.empty(8, V, device=dev)
    print("-- GEMV over the whole head (ms, GB/s); two copies read in turn", flush=True)
    for n in range(1, 9):
        x = torch.randn(n, D, device=dev)
        row = []
        for r in (1, 2, 4):
            t = timed([lambda q=q: lib.stbl_gemv_mx6_r(p(z), p(q), p(x), D, V, D, n, r, None) for q in (q6, q6b)])
            row.append(f"mx6 R{r} {t:.3f} ms {b6 / t / 1e6:.0f} GB/s")
        t = timed([lambda q=q: lib.stbl_gemv_mx6_n(p(z), p(q), p(x), D, V, D, n, None) for q in (q6, q6b)])
        t8 = timed([lambda q=q: lib.stbl_gemv_fp8w_n(p(z), p(q), p(s8), p(x), D, V, D, 0, 0, n, None) for q in (q8, q8b)])
        print(f"n {n}: {' | '.join(row)} | mx6 auto {t:.3f} ms {b6 / t / 1e6:.0f} GB/s | fp8w {t8:.3f} ms {b8 / t8 / 1e6:.0f} GB/s"
              f" | saves {t8 - t:.3f} ms", flush=True)
    if real:
        print("-- screen (GEMV + stbl_head_screen) on real inputs (en-story-like first dump), ms", flush=True)
        for n in (1, 2, 3, 4):
            xs = [r for r in real if r.shape[0] == n][:20]
            if not xs:
                continue

            def run6(q, x):
                lib.stbl_gemv_mx6_n(p(z), p(q), p(x), D, V, D, n, None)
                lib.stbl_head_screen(p(out), p(z), p(cb), p(w), p(x), V, D, n, CAP, p(scr), None)

            def run8(q, x):
                lib.stbl_gemv_fp8w_n(p(z), p(q), p(s8), p(x), D, V, D, 0, 0, n, None)
                lib.stbl_head_screen(p(out), p(z), p(cb8), p(w), p(x), V, D, n, CAP, p(scr), None)
            t6 = timed([lambda i=i: run6((q6, q6b)[i % 2], xs[i % len(xs)]) for i in range(2 * len(xs))])
            t8 = timed([lambda i=i: run8((q8, q8b)[i % 2], xs[i % len(xs)]) for i in range(2 * len(xs))])
            print(f"n {n}: mx6 {t6:.3f} ms, fp8 {t8:.3f} ms, saves {t8 - t6:.3f} ms ({len(xs)} inputs)", flush=True)


if __name__ == "__main__":
    test_random()
    test_draft6()
    if "--real" in sys.argv or "--bench" in sys.argv:
        test_real("--bench" in sys.argv)
    print(f"{sum(results)}/{len(results)} passed")
    sys.exit(0 if all(results) else 1)
