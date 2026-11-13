"""Bitwise comparison of kernels in two builds of libstbl.so (MXFP4 / FP8 GEMV, the experts on the checkpoint layout, hc_mixes, sparse_attn), random inputs.

usage: cmp_kernels.py NEW.so OLD.so   (seconds, under 1 GB: may run next to other work)
"""
import ctypes, sys
import torch
new = ctypes.CDLL(sys.argv[1]); old = ctypes.CDLL(sys.argv[2])
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
dev = "cuda"
p = lambda t: P(t.data_ptr())
bad = 0
for seed in range(20):
    torch.manual_seed(seed)
    for rows, k in ((2304, 5120), (5120, 2304)):
        w = torch.randint(0, 256, (rows, k // 32 * 17), device=dev, dtype=torch.uint8)
        w[:, ::17] = torch.randint(110, 130, (rows, k // 32), device=dev, dtype=torch.uint8)
        x = torch.randn(k, device=dev).bfloat16().float() * (10 ** torch.empty(k, device=dev).uniform_(-2, 1))
        new.stbl_act_quant_fp8(p(x), I(k), None)
        a, b = torch.empty(rows, device=dev), torch.empty(rows, device=dev)
        new.stbl_gemv_mxfp4(p(a), p(w), p(x), I(rows), I(k), None)
        old.stbl_gemv_mxfp4(p(b), p(w), p(x), I(rows), I(k), None)
        torch.cuda.synchronize()
        d = (a != b).sum().item(); bad += d
        if d: print(f"mxfp4 seed {seed} {rows}x{k}: {d} rows differ")
    hc, dim = 4, 5120
    n, mix = hc * dim, (2 + hc) * hc
    x = torch.randn(n, device=dev) * 3
    fn = torch.randn(mix, n, device=dev) * 0.02
    scale = torch.rand(3, device=dev); base = torch.randn(mix, device=dev)
    outs = []
    for lib in (new, old):
        pre, post, comb = (torch.empty(t, device=dev) for t in (hc, hc, hc * hc))
        lib.stbl_hc_mixes(*(p(t) for t in (pre, post, comb, x, fn, scale, base)), I(hc), I(dim), I(20), F(1e-6), F(1e-6), None)
        torch.cuda.synchronize(); outs.append(torch.cat([pre, post, comb]))
    d = (outs[0] != outs[1]).sum().item(); bad += d
    if d: print(f"hc_mixes seed {seed}: {d} values differ")
    for rows, k in ((32768, 1280), (5120, 8192), (512, 5120), (2304, 5120), (5120, 2304)):
        w = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
        w[(w & 0x7f) == 0x7f] = 0  # no NaN codes
        sc = torch.randint(110, 130, ((rows + 31) // 32, k // 32), device=dev, dtype=torch.uint8)
        x = torch.randn(k, device=dev).bfloat16().float() * (10 ** torch.empty(k, device=dev).uniform_(-2, 1))
        new.stbl_act_quant_fp8(p(x), I(k), None)
        outs = []
        for lib in (new, old):
            o = torch.empty(rows, device=dev)
            lib.stbl_gemv_fp8(p(o), p(w), p(sc), p(x), I(rows), I(k), I(seed % 2), None)
            torch.cuda.synchronize(); outs.append(o)
        dd = (outs[0] != outs[1]).sum().item(); bad += dd
        if dd: print(f"fp8 seed {seed} {rows}x{k}: {dd} rows differ")
    heads, d, window = 64, 512, 128
    for n_idx in (13, 128, 300, 640):
        q = torch.randn(heads * d, device=dev).bfloat16().float()
        kv = torch.randn(window + 2048, d, device=dev).bfloat16().float()
        idx = torch.randint(0, window + 2048, (n_idx,), device=dev, dtype=torch.int32)
        idx[torch.rand(n_idx, device=dev) < 0.05] = -1
        sink = torch.randn(heads, device=dev)
        outs = []
        for lib in (new, old):
            o = torch.empty(heads * d, device=dev)
            lib.stbl_sparse_attn(p(o), p(q), p(kv), I(window), P(kv[window:].data_ptr()), p(idx), I(n_idx), p(sink), I(heads), I(d), F(0.044), None)
            torch.cuda.synchronize(); outs.append(o)
        dd = (outs[0] != outs[1]).sum().item(); bad += dd
        if dd: print(f"sparse_attn seed {seed} n_idx {n_idx}: {dd} values differ")
# STBL_GEMV_MERGE: NEW's stbl_gemv_multi (2 or 3 matrices in one launch) against OLD's separate calls, n = 1..8 columns
if hasattr(new, "stbl_gemv_multi"):
    cases = ((1, (2304, 2304), (1, 1)), (1, (1280, 512), (1, 1)), (1, (1280, 512), (0, 1)),
             (0, (384, 384), (0, 0)), (0, (384, 384, 384), (0, 0, 0)), (0, (512, 512), (0, 0)), (0, (512, 512), (1, 0)))
    k, nmul = 5120, 0
    for seed in range(4):
        torch.manual_seed(100 + seed)
        for fp8, rows, rnd in cases:
            ws, ss = [], []
            for r in rows:
                if fp8:
                    w = torch.randint(0, 256, (r, k), device=dev, dtype=torch.uint8)
                    w[(w & 0x7f) == 0x7f] = 0
                    ss.append(torch.randint(110, 130, ((r + 31) // 32, k // 32), device=dev, dtype=torch.uint8))
                else:
                    w = (torch.randn(r, k, device=dev) * 0.02).bfloat16()
                ws.append(w)
            for n in range(1, 9):
                x = torch.randn(n * k, device=dev).bfloat16().float() * (10 ** torch.empty(n * k, device=dev).uniform_(-2, 1))
                if fp8:
                    new.stbl_act_quant_fp8(p(x), I(n * k), None)
                nm = len(rows)
                ya = [torch.full((n * r,), float("nan"), device=dev) for r in rows]
                yb = [torch.full((n * r,), float("nan"), device=dev) for r in rows]
                arr = lambda T, v: (T * nm)(*v)
                ok = new.stbl_gemv_multi(I(fp8), I(nm), arr(P, [y.data_ptr() for y in ya]), arr(P, [w.data_ptr() for w in ws]),
                                         arr(P, [t.data_ptr() for t in ss]) if fp8 else None, arr(I, rows), arr(I, rnd), p(x),
                                         ctypes.c_size_t(k), I(k), I(n), None)
                for i in range(nm):
                    if fp8:
                        old.stbl_gemv_fp8_n(p(yb[i]), p(ws[i]), p(ss[i]), p(x), I(rows[i]), I(k), I(rnd[i]), I(n), None)
                    else:
                        old.stbl_gemv_bf16_n(p(yb[i]), p(ws[i]), p(x), ctypes.c_size_t(k), I(rows[i]), I(k), I(rnd[i]), I(0), I(n), None)
                torch.cuda.synchronize()
                if not ok:
                    print(f"multi fp8={fp8} rows {rows} n {n}: not covered"); bad += 1; continue
                nmul += 1
                dd = sum((a.view(torch.int32) != b.view(torch.int32)).sum().item() for a, b in zip(ya, yb)); bad += dd
                if dd: print(f"multi seed {seed} fp8={fp8} rows {rows} round {rnd} n {n}: {dd} values differ")
    print(f"multi: {nmul} merged launches compared")
# The routed experts' kernels on the checkpoint layout (stbl_gemv_mxfp4_cols_split): NEW against OLD, n matrices of the
# expert shapes with random columns per matrix (1..8), in one buffer per matrix as in a cache slot
nsp = 0
for seed in range(6):
    torch.manual_seed(200 + seed)
    for rows, k, ns in ((2304, 5120, (1, 2, 4, 8, 12, 16)), (5120, 2304, (1, 2, 3, 4, 6, 8))):
        nb = rows * k // 32
        for n in ns:
            mats = []
            for j in range(n):
                t = torch.empty(nb * 17, device=dev, dtype=torch.uint8)
                t[: nb * 16] = torch.randint(0, 256, (nb * 16,), device=dev, dtype=torch.uint8)
                t[nb * 16:] = torch.randint(118, 131, (nb,), device=dev, dtype=torch.uint8)
                mats.append(t)
            hi = (1, 2, 3, 8)[(seed + n) % 4]
            nc = [int(v) for v in torch.randint(1, hi + 1, (n,))]
            xs = torch.randn(n * 8, k, device=dev).bfloat16().float() * (10 ** torch.empty(n * 8, k, device=dev).uniform_(-2, 1))
            new.stbl_act_quant_fp8(p(xs), I(n * 8 * k), None)
            W = (P * n)(*[m.data_ptr() for m in mats]); S = (P * n)(*[m.data_ptr() + nb * 16 for m in mats]); NC = (I * n)(*nc)
            X = (P * (n * 8))(*[xs[i].data_ptr() for i in range(n * 8)])
            outs = []
            for lib in (new, old):
                ys = torch.full((n * 8, rows), float("nan"), device=dev)
                Y = (P * (n * 8))(*[ys[i].data_ptr() for i in range(n * 8)])
                lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, I(n), I(rows), I(k), None)
                torch.cuda.synchronize(); outs.append(ys)
            mask = torch.tensor([c < nc[j] for j in range(n) for c in range(8)], device=dev)
            dd = (outs[0][mask].view(torch.int32) != outs[1][mask].view(torch.int32)).sum().item(); bad += dd; nsp += 1
            if dd: print(f"mxfp4 split seed {seed} {rows}x{k} n {n} cols {nc}: {dd} values differ")
print(f"mxfp4 split: {nsp} launches compared")
print("bitwise identical" if bad == 0 else f"{bad} differences")
