"""STBL_FUSE kernels against the sequences they replace, bit for bit, and their time (random inputs, under 1 GB).

usage: cmp_fuse.py NEW.so OLD.so [--time]   (the fused calls of NEW.so against the plain kernels of OLD.so)
"""
import ctypes, sys
import torch
new = ctypes.CDLL(sys.argv[1]); old = ctypes.CDLL(sys.argv[2])
TIME = "--time" in sys.argv
P, I, F, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
dev = "cuda"
p = lambda t: P(t.data_ptr()) if t is not None else None
bad = 0
times = {}


def act(shape, blk=32):  # bf16 values, per-32 scales spread over 1e-6 .. 1e2, some zero blocks
    x = torch.randn(shape, device=dev).bfloat16().float()
    s = 10 ** torch.empty(x.numel() // blk, device=dev).uniform_(-6, 2)
    s[torch.rand(s.numel(), device=dev) < 0.02] = 0
    return (x.view(-1, blk) * s[:, None]).bfloat16().float().view(shape)


def check(name, a, b):
    global bad
    for u, v in zip(a, b):
        d = (u.view(torch.int32) != v.view(torch.int32)).sum().item()
        bad += d
        if d: print(f"{name}: {d} values differ")


def timed(name, f, reps=200):
    if not TIME: return
    f(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(reps): f()
    e1.record(); torch.cuda.synchronize()
    times.setdefault(name, []).append(e0.elapsed_time(e1) / reps * 1000)


hc, dim, eps, rope, ctx = 4, 5120, 1e-6, 64, 4096
table = torch.randn(ctx * rope, device=dev)
pos_dev = torch.zeros(1, device=dev, dtype=torch.int32)
for seed in range(12):
    torch.manual_seed(seed)
    n = seed % 8 + 1
    pos = int(torch.randint(0, ctx - 8, (1,)))
    pos_dev.fill_(pos)
    graph = seed % 2 == 0  # position read on the device (graph forwards) or the table offset on the host
    cs, cpos = (table, pos_dev) if graph else (table[pos * rope:], None)
    w = torch.randn(dim, device=dev).bfloat16().float()
    # 1. hc_pre + rms_norm + act_quant
    x = act((n, hc, dim)); pre = torch.rand(n, hc, device=dev)
    for withq in (True, False):
        A = [torch.empty(n, dim, device=dev) for _ in range(3)]; B = [torch.empty(n, dim, device=dev) for _ in range(3)]
        fn = lambda: new.stbl_hc_pre_norm(p(A[0]), p(A[1]) if withq else None, p(A[2]), p(x), p(pre), p(w), I(hc), I(dim), F(eps), I(n), None)
        assert fn() == 1

        def fo():
            old.stbl_hc_pre_n(p(B[2]), p(x), p(pre), I(hc), I(dim), I(n), None)
            old.stbl_rms_norm(p(B[0]), p(B[2]), p(w), I(n), I(dim), F(eps), None)
            if withq: old.stbl_act_quant_fp8_to(p(B[1]), p(B[0]), I(n * dim), None)
        fo(); torch.cuda.synchronize()
        check(f"hc_pre_norm seed {seed} q {withq}", A if withq else [A[0], A[2]], B if withq else [B[0], B[2]])
        timed(f"hc_pre+norm{'+quant' if withq else ''} n={n}", fn); timed(f"  old n={n} q {withq}", fo)
    # 2. q_norm + act_quant (1280)
    for d in (1280, 5120):
        x = act((n, d)); wq = torch.randn(d, device=dev).bfloat16().float()
        A = [torch.empty(n, d, device=dev) for _ in range(2)]; B = [torch.empty(n, d, device=dev) for _ in range(2)]
        fn = lambda: new.stbl_norm_q(p(A[0]), p(A[1]), p(x), p(wq), I(n), I(d), F(eps), None, None, I(0), None)
        assert fn() == 1

        def fo():
            old.stbl_rms_norm(p(B[0]), p(x), p(wq), I(n), I(d), F(eps), None)
            old.stbl_act_quant_fp8_to(p(B[1]), p(B[0]), I(n * d), None)
        fo(); torch.cuda.synchronize()
        check(f"norm_q {d} seed {seed}", A, B)
        timed(f"norm+quant {d} n={n}", fn); timed(f"  old norm+quant {d} n={n}", fo)
    # 3. kv: rms_norm + rope + act_quant (512)
    d = 512
    x = act((n, d)); wk = torch.randn(d, device=dev).bfloat16().float()
    A = torch.empty(n, d, device=dev); B = torch.empty(n, d, device=dev)
    fn = lambda: new.stbl_norm_q(p(A), None, p(x), p(wk), I(n), I(d), F(eps), p(cs), p(cpos), I(rope), None)
    assert fn() == 1

    def fo():
        old.stbl_rms_norm(p(B), p(x), p(wk), I(n), I(d), F(eps), None)
        if graph: old.stbl_rope_n_at(p(B), Z(d), p(table), p(pos_dev), I(n), I(1), I(d), I(rope), I(0), None)
        else: old.stbl_rope_n(p(B), Z(d), p(cs), I(n), I(1), I(d), I(rope), I(0), None)
        old.stbl_act_quant_fp8(p(B), I(n * d), None)
    fo(); torch.cuda.synchronize()
    check(f"kv norm_rope_q seed {seed}", [A], [B])
    timed(f"kv norm+rope+quant n={n}", fn); timed(f"  old kv n={n}", fo)
    # 4. o: inverse rope + act_quant (64 x 512); 5. index q: rope + fp4 quant (64 x 128)
    for heads, width, inv, fp4 in ((64, 512, 1, 0), (64, 128, 0, 1)):
        xs = heads * width
        x0 = act((n, xs))
        A = x0.clone(); B = x0.clone()
        assert new.stbl_rope_quant_n(p(A), Z(xs), p(cs), p(cpos), I(n), I(heads), I(width), I(rope), I(inv), I(fp4), None) == 1
        if graph: old.stbl_rope_n_at(p(B), Z(xs), p(table), p(pos_dev), I(n), I(heads), I(width), I(rope), I(inv), None)
        else: old.stbl_rope_n(p(B), Z(xs), p(cs), I(n), I(heads), I(width), I(rope), I(inv), None)
        if fp4: old.stbl_act_quant_fp4(p(B), I(n * xs), I(32), I(0), None)
        else: old.stbl_act_quant_fp8(p(B), I(n * xs), None)
        torch.cuda.synchronize()
        check(f"rope_quant {heads}x{width} fp4 {fp4} seed {seed}", [A], [B])
        A = x0.clone(); B = x0.clone()  # the RoPE alone (the quantization hides most rounding differences)
        new.stbl_rope_quant_n(p(A), Z(xs), p(cs), p(cpos), I(n), I(heads), I(width), I(rope), I(inv), I(-1), None)
        old.stbl_rope_n(p(B), Z(xs), p(table if graph else cs), I(n), I(heads), I(width), I(rope), I(inv), None) if not graph else \
            old.stbl_rope_n_at(p(B), Z(xs), p(table), p(pos_dev), I(n), I(heads), I(width), I(rope), I(inv), None)
        torch.cuda.synchronize()
        check(f"rope alone {heads}x{width} inv {inv} seed {seed}", [A], [B])
        T = x0.clone()
        timed(f"rope+quant {heads}x{width} n={n}", lambda: new.stbl_rope_quant_n(p(T), Z(xs), p(cs), p(cpos), I(n), I(heads), I(width), I(rope), I(inv), I(fp4), None))
        timed(f"  old rope+quant {heads}x{width} n={n}", lambda: (old.stbl_rope_n(p(T), Z(xs), p(cs), I(n), I(heads), I(width), I(rope), I(inv), None),
                                                               old.stbl_act_quant_fp8(p(T), I(n * xs), None)))
    # 6. SwiGLU + act_quant (experts: count segments of 2304; shared: one of n * 2304)
    for count, seg in ((min(16, 2 * n), 2304), (1, n * 2304)):
        g = act((count, seg)) * 50; u = act((count, seg)) * 50
        wts = (torch.rand(count) + 0.01).tolist()
        wa = (ctypes.c_float * count)(*wts)
        lim = 10.0 if seed % 3 else 0.0
        for sep in (False, True):
            A = torch.empty(count, seg, device=dev); Aq = torch.empty(count, seg, device=dev) if sep else A
            B = torch.empty(count, seg, device=dev); Bq = torch.empty(count, seg, device=dev)
            fn = lambda: new.stbl_swiglu_q_batch(p(A) if sep else None, p(Aq), p(g), p(u), wa, I(count), F(lim), I(seg), None)
            assert fn() == 1

            def fo():
                old.stbl_swiglu_batch(p(B), p(g), p(u), wa, I(count), F(lim), I(seg), None)
                old.stbl_act_quant_fp8_to(p(Bq), p(B), I(count * seg), None)
            fo(); torch.cuda.synchronize()
            check(f"swiglu_q {count}x{seg} sep {sep} seed {seed}", [Aq] + ([A] if sep else []), [Bq] + ([B] if sep else []))
            if not sep:
                timed(f"swiglu+quant {count}x{seg}", fn); timed(f"  old swiglu+quant {count}x{seg}", fo)
# 7. router scores straight into pinned host memory
for seed in range(4):
    torch.manual_seed(seed)
    s = torch.randn(2 * 8 * 384, device=dev) * 8
    hp = torch.empty(s.numel()).pin_memory()
    new.stbl_sqrt_softplus_to(P(hp.data_ptr()), p(s), I(s.numel()), None)
    B = s.clone()
    old.stbl_sqrt_softplus(p(B), I(B.numel()), None)
    torch.cuda.synchronize()
    check(f"sqrt_softplus_to seed {seed}", [hp], [B.cpu()])
# 8. STBL_HC_FUSE: hc_mixes_n + hc_pre_norm in one launch (called 3 times in a row: the done counter resets itself)
if hasattr(new, "stbl_hc_fused"):
    mix = (2 + hc) * hc
    for seed in range(16):
        torch.manual_seed(200 + seed)
        n = seed % 8 + 1
        x = act((n, hc, dim)) * 3; fnw = torch.randn(mix, hc * dim, device=dev) * 0.02
        scale = torch.rand(3, device=dev); base = torch.randn(mix, device=dev)
        pin = torch.rand(n, hc, device=dev); w = torch.randn(dim, device=dev).bfloat16().float()
        for withq in (True, False):
            def outs():
                return [torch.full((n, k), float("nan"), device=dev) for k in (hc, hc, hc * hc, dim, dim, dim)]
            B = outs()
            old.stbl_hc_mixes_n(*(p(t) for t in (B[0], B[1], B[2], x, fnw, scale, base)), I(hc), I(dim), I(20), F(eps), F(1e-6), I(n), None)
            assert old.stbl_hc_pre_norm(p(B[3]), p(B[4]) if withq else None, p(B[5]), p(x), p(pin), p(w), I(hc), I(dim), F(eps), I(n), None) == 1
            torch.cuda.synchronize()
            for rep in range(3):
                A = outs()
                fn = lambda: new.stbl_hc_fused(*(p(t) for t in (A[0], A[1], A[2], A[3])), p(A[4]) if withq else None, p(A[5]), p(x), p(fnw),
                                               p(scale), p(base), p(pin), p(w), I(hc), I(dim), I(20), F(eps), F(1e-6), I(n), None)
                assert fn() == 1
                torch.cuda.synchronize()
                sel = [0, 1, 2, 3, 5] + ([4] if withq else [])
                check(f"hc_fused seed {seed} n {n} q {withq} rep {rep}", [A[i] for i in sel], [B[i] for i in sel])
            if withq:
                def fo():
                    old.stbl_hc_mixes_n(*(p(t) for t in (B[0], B[1], B[2], x, fnw, scale, base)), I(hc), I(dim), I(20), F(eps), F(1e-6), I(n), None)
                    old.stbl_hc_pre_norm(p(B[3]), p(B[4]), p(B[5]), p(x), p(pin), p(w), I(hc), I(dim), F(eps), I(n), None)
                timed(f"hc_fused n={n}", fn); timed(f"  old hc_mixes_n+hc_pre_norm n={n}", fo)
# 9. STBL_HC_RIDE: hc dot products + Sinkhorn in front of a GEMV's grid (wq_b; the shared expert's w1 + w3 merged) against
# OLD's stbl_hc_fused (its pre / post / comb) and OLD's GEMVs, 3 times in a row (the counter resets itself); then the hc_pre_norm
# left in place against stbl_hc_fused's; --time: the ride launch against the GEMV alone and GEMV + stbl_hc_fused
if hasattr(new, "stbl_gemv_fp8_n_hc"):
    class Ride(ctypes.Structure):
        _fields_ = [(f, P) for f in ("pre", "post", "comb", "scale", "base", "x", "fn")] + \
                   [(f, I) for f in ("hc", "dim", "iters")] + [(f, F) for f in ("eps", "hc_eps")]
    mix = (2 + hc) * hc
    nride = 0

    def fp8w(r, k):
        w = torch.randint(0, 256, (r, k), device=dev, dtype=torch.uint8)
        w[(w & 0x7f) == 0x7f] = 0
        return w, torch.randint(110, 130, ((r + 31) // 32, k // 32), device=dev, dtype=torch.uint8)
    shapes = (("wq_b", (32768,), 1280), ("shared", (2304, 2304), 5120), ("tiny", (16,), 1280), ("tiny2", (16, 48), 5120))
    W = {name: [fp8w(r, k) for r in rows] for name, rows, k in shapes}
    for seed in range(16):
        torch.manual_seed(300 + seed)
        n = seed % 8 + 1
        x = act((n, hc, dim)) * 3; fnw = torch.randn(mix, hc * dim, device=dev) * 0.02
        scale = torch.rand(3, device=dev); base = torch.randn(mix, device=dev)
        pin = torch.rand(n, hc, device=dev); w = torch.randn(dim, device=dev).bfloat16().float()
        B = [torch.full((n, k), float("nan"), device=dev) for k in (hc, hc, hc * hc, dim, dim, dim)]
        assert old.stbl_hc_fused(*(p(t) for t in B[:6]), p(x), p(fnw), p(scale), p(base), p(pin), p(w), I(hc), I(dim), I(20),
                                 F(eps), F(1e-6), I(n), None) == 1
        A = [torch.full((n, k), float("nan"), device=dev) for k in (dim, dim, dim)]  # hc_pre_norm in place
        assert new.stbl_hc_pre_norm(p(A[0]), p(A[1]), p(A[2]), p(x), p(pin), p(w), I(hc), I(dim), F(eps), I(n), None) == 1
        torch.cuda.synchronize()
        check(f"ride pre_norm seed {seed} n {n}", A, B[3:])
        assert new.stbl_hc_ride_ok(I(hc), I(dim), p(x), p(fnw), I(n)) == 1
        for name, rows, k in shapes:
            xq = torch.randn(n * k, device=dev).bfloat16().float() * (10 ** torch.empty(n * k, device=dev).uniform_(-2, 1))
            new.stbl_act_quant_fp8(p(xq), I(n * k), None)
            ws = W[name]
            yb = [torch.full((n * r,), float("nan"), device=dev) for r in rows]
            for i, r in enumerate(rows):
                old.stbl_gemv_fp8_n(p(yb[i]), p(ws[i][0]), p(ws[i][1]), p(xq), I(r), I(k), I(1), I(n), None)
            nm = len(rows)
            arr = lambda T, v: (T * nm)(*v)
            for rep in range(3):
                C = [torch.full((n, k), float("nan"), device=dev) for k in (hc, hc, hc * hc)]
                rd = Ride(p(C[0]), p(C[1]), p(C[2]), p(scale), p(base), p(x), p(fnw), hc, dim, 20, eps, 1e-6)
                ya = [torch.full((n * r,), float("nan"), device=dev) for r in rows]
                if nm == 1:
                    fn = lambda: new.stbl_gemv_fp8_n_hc(ctypes.byref(rd), p(ya[0]), p(ws[0][0]), p(ws[0][1]), p(xq), I(rows[0]), I(k), I(1), I(n), None)
                else:
                    fn = lambda: new.stbl_gemv_multi_hc(ctypes.byref(rd), I(nm), arr(P, [y.data_ptr() for y in ya]), arr(P, [t[0].data_ptr() for t in ws]),
                                                        arr(P, [t[1].data_ptr() for t in ws]), arr(I, rows), arr(I, [1] * nm), p(xq), I(k), I(n), None)
                assert fn() == 1
                torch.cuda.synchronize()
                nride += 1
                check(f"ride {name} seed {seed} n {n} rep {rep}", C + ya, B[:3] + yb)
            C = [torch.full((n, k), float("nan"), device=dev) for k in (hc, hc, hc * hc)]
            ra = Ride(p(C[0]), p(C[1]), p(C[2]), p(scale), p(base), p(x), p(fnw), hc, dim, 20, eps, 1e-6)
            assert new.stbl_hc_ride_alone(ctypes.byref(ra), I(n), None) == 1
            torch.cuda.synchronize()
            check(f"ride alone seed {seed} n {n}", C, B[:3])
            if name in ("wq_b", "shared") and seed < 8:
                yo = [torch.empty(n * r, device=dev) for r in rows]
                if nm == 1:
                    go = lambda: old.stbl_gemv_fp8_n(p(yo[0]), p(ws[0][0]), p(ws[0][1]), p(xq), I(rows[0]), I(k), I(1), I(n), None)
                else:
                    go = lambda: old.stbl_gemv_multi(I(1), I(nm), arr(P, [y.data_ptr() for y in yo]), arr(P, [t[0].data_ptr() for t in ws]),
                                                     arr(P, [t[1].data_ptr() for t in ws]), arr(I, rows), arr(I, [1] * nm), p(xq),
                                                     ctypes.c_size_t(0), I(k), I(n), None)
                D = [torch.empty(n, k, device=dev) for k in (hc, hc, hc * hc, dim, dim, dim)]
                hf = lambda: old.stbl_hc_fused(*(p(t) for t in D), p(x), p(fnw), p(scale), p(base), p(pin), p(w), I(hc), I(dim), I(20),
                                               F(eps), F(1e-6), I(n), None)
                pn = lambda: new.stbl_hc_pre_norm(p(D[3]), p(D[4]), p(D[5]), p(x), p(pin), p(w), I(hc), I(dim), F(eps), I(n), None)
                timed(f"ride {name} n={n}: pre_norm + ride", lambda: (pn(), fn()))
                timed(f"  old {name} n={n}: hc_fused + gemv", lambda: (hf(), go()))
                timed(f"  old {name} n={n}: gemv alone", go)
    print(f"ride: {nride} ride launches compared")
print("bitwise identical" if bad == 0 else f"{bad} differences")
for k, v in times.items():
    print(f"{k:40s} {sum(v) / len(v):7.2f} us")
