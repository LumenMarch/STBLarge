"""Microbenchmark: GEMVs that read the same input, separate launches against one stbl_gemv_multi launch (GPU).

usage: bench_gm.py LIB.so
Real shapes (routers BF16 384 x 5120 x 2 / x 3, shared w1 + w3 FP8 2304 x 5120, wq_a + wkv FP8 1280 / 512 x 5120,
compressor BF16 512 x 5120 x 2), n = 1, 2, 3, 4, 8 columns; the weights rotate over copies of >= 512 MB so that the L2
holds none of them. Prints us per call (all matrices) and GB/s for both, and checks the outputs are bitwise equal.
"""
import ctypes
import sys

import torch

lib = ctypes.CDLL(sys.argv[1])
P, I = ctypes.c_void_p, ctypes.c_int
dev = "cuda"
K = 5120
PAIRS = (("router x2", 0, (384, 384)), ("router x3", 0, (384, 384, 384)), ("shared w1+w3", 1, (2304, 2304)),
         ("wq_a+wkv", 1, (1280, 512)), ("comp wkv+wgate", 0, (512, 512)))


def nbytes(fp8, r):
    return r * K + -(-r // 32) * (K // 32) if fp8 else r * K * 2


torch.manual_seed(0)
for name, fp8, rows in PAIRS:
    per = sum(nbytes(fp8, r) for r in rows)
    C = max(4, -(-512 * 2 ** 20 // per))
    ws, ss = [], []
    for c in range(C):
        wc, sc = [], []
        for r in rows:
            if fp8:
                w = torch.randint(0, 256, (r, K), device=dev, dtype=torch.uint8)
                w[(w & 0x7f) == 0x7f] = 0
                sc.append(torch.randint(110, 130, ((r + 31) // 32, K // 32), device=dev, dtype=torch.uint8))
            else:
                w = (torch.randn(r, K, device=dev) * 0.02).bfloat16()
            wc.append(w)
        ws.append(wc), ss.append(sc)
    for n in (1, 2, 3, 4, 8):
        x = torch.randn(n * K, device=dev).bfloat16().float()
        if fp8:
            lib.stbl_act_quant_fp8(P(x.data_ptr()), I(n * K), None)
        ya = [torch.empty(n * r, device=dev) for r in rows]
        yb = [torch.empty(n * r, device=dev) for r in rows]
        nm = len(rows)
        ys = (P * nm)(*[y.data_ptr() for y in yb])
        rr, rnd = (I * nm)(*rows), (I * nm)(*([1] * nm if fp8 else [0] * nm))
        wp = [(P * nm)(*[w.data_ptr() for w in ws[c]]) for c in range(C)]
        sp = [(P * nm)(*[s.data_ptr() for s in ss[c]]) if fp8 else None for c in range(C)]

        def sep(c):
            for i, r in enumerate(rows):
                if fp8:
                    lib.stbl_gemv_fp8_n(P(ya[i].data_ptr()), P(ws[c][i].data_ptr()), P(ss[c][i].data_ptr()), P(x.data_ptr()),
                                        I(r), I(K), I(1), I(n), None)
                else:
                    lib.stbl_gemv_bf16_n(P(ya[i].data_ptr()), P(ws[c][i].data_ptr()), P(x.data_ptr()), ctypes.c_size_t(K),
                                         I(r), I(K), I(0), I(0), I(n), None)

        def mrg(c):
            assert lib.stbl_gemv_multi(I(fp8), I(nm), ys, wp[c], sp[c], rr, rnd, P(x.data_ptr()), ctypes.c_size_t(K), I(K),
                                       I(n), None)

        res = {}
        for tag, f in (("sep", sep), ("merged", mrg), ("sep2", sep), ("merged2", mrg)):
            for c in range(C):
                f(c)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            it = 10 * C
            e0.record()
            for j in range(it):
                f(j % C)
            e1.record()
            torch.cuda.synchronize()
            res[tag] = e0.elapsed_time(e1) * 1e3 / it
        same = all(torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(ya, yb))
        s, m = min(res["sep"], res["sep2"]), min(res["merged"], res["merged2"])
        print(f"{name:15s} n {n}: separate {s:7.1f} us {per / s / 1e3:6.1f} GB/s | merged {m:7.1f} us {per / m / 1e3:6.1f} GB/s "
              f"| {100 * (s - m) / s:+5.1f}% | {'bitwise same' if same else 'DIFFER'}", flush=True)
    del ws, ss
    torch.cuda.empty_cache()
