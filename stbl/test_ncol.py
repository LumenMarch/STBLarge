"""Multi-column GEMVs (stbl_gemv_*_n) against n one-column calls: bitwise, plus time per call.

usage: test_ncol.py   (seconds, under 1 GB: may run outside an stb task)
"""
import ctypes, os
import torch

lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
dev = "cuda"
p = lambda t: P(t.data_ptr())
bad = 0


def timed(fn, reps=50):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn(); a.record()
    for _ in range(reps): fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000


for rows, k in ((32768, 1280), (5120, 8192), (2304, 5120)):
    w = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
    w[(w & 0x7f) == 0x7f] = 0
    sc = torch.randint(110, 130, ((rows + 31) // 32, k // 32), device=dev, dtype=torch.uint8)
    for n in (2, 3, 6, 8):
        x = torch.randn(n, k, device=dev)
        for c in range(n): lib.stbl_act_quant_fp8(p(x[c]), I(k), None)
        ya, yb = torch.empty(n, rows, device=dev), torch.empty(n, rows, device=dev)
        lib.stbl_gemv_fp8_n(p(ya), p(w), p(sc), p(x), I(rows), I(k), I(1), I(n), None)
        for c in range(n): lib.stbl_gemv_fp8(p(yb[c]), p(w), p(sc), p(x[c]), I(rows), I(k), I(1), None)
        torch.cuda.synchronize(); d = (ya != yb).sum().item(); bad += d
        t = timed(lambda: lib.stbl_gemv_fp8_n(p(ya), p(w), p(sc), p(x), I(rows), I(k), I(1), I(n), None))
        t1 = timed(lambda: lib.stbl_gemv_fp8(p(yb[0]), p(w), p(sc), p(x[0]), I(rows), I(k), I(1), None))
        print(f"fp8 {rows}x{k} n={n}: diff {d}, {t:.1f} us (one column {t1:.1f} us)")
for rows, k, g in ((8192, 4096, 1024), (4096, 5120, 0)):
    w = torch.randn(rows, k, device=dev).bfloat16()
    xs = (rows // g) * k if g else k
    for n in (2, 6):
        x = torch.randn(n, xs, device=dev)
        ya, yb = torch.empty(n, rows, device=dev), torch.empty(n, rows, device=dev)
        lib.stbl_gemv_bf16_n(p(ya), p(w), p(x), Z(xs), I(rows), I(k), I(1), I(g), I(n), None)
        for c in range(n): lib.stbl_gemv_bf16(p(yb[c]), p(w), p(x[c]), I(rows), I(k), I(1), I(g), None)
        torch.cuda.synchronize(); d = (ya != yb).sum().item(); bad += d
        t = timed(lambda: lib.stbl_gemv_bf16_n(p(ya), p(w), p(x), Z(xs), I(rows), I(k), I(1), I(g), I(n), None))
        print(f"bf16 {rows}x{k} group {g} n={n}: diff {d}, {t:.1f} us")
w = torch.randn(384, 5120, device=dev)
for n in (2, 6):
    x = torch.randn(n, 5120, device=dev)
    ya, yb = torch.empty(n, 384, device=dev), torch.empty(n, 384, device=dev)
    lib.stbl_gemv_f32_n(p(ya), p(w), p(x), I(384), I(5120), I(0), I(n), None)
    for c in range(n): lib.stbl_gemv_f32(p(yb[c]), p(w), p(x[c]), I(384), I(5120), I(0), None)
    torch.cuda.synchronize(); d = (ya != yb).sum().item(); bad += d
    print(f"f32 384x5120 n={n}: diff {d}")

# MXFP4 with column lists (experts shared by several positions); the column counts pick each grouping of the kernel
for rows, k, cols in ((r, k, c) for r, k in ((2304, 5120), (5120, 2304))
                      for c in ([1, 1, 2, 1, 1, 2], [2, 3, 1, 4, 2, 3], [1, 3, 6, 2, 8, 4], [8, 8, 7, 8, 6, 8])):
    nm = len(cols)
    ws = [torch.randint(0, 256, (rows, k // 32 * 17), device=dev, dtype=torch.uint8) for _ in range(nm)]
    for w in ws: w[:, ::17] = torch.randint(110, 130, (rows, k // 32), device=dev, dtype=torch.uint8)
    xs = [[torch.randn(k, device=dev) for _ in range(8)] for _ in range(nm)]
    ya = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
    yb = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
    W = (P * nm)(*[w.data_ptr() for w in ws]); NC = (I * nm)(*cols)
    X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
    Y = (P * (nm * 8))(*[ya[j][c].data_ptr() for j in range(nm) for c in range(8)])
    lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, I(nm), I(rows), I(k), None)
    for j in range(nm):
        for c in range(cols[j]):
            lib.stbl_gemv_mxfp4(p(yb[j][c]), p(ws[j]), p(xs[j][c]), I(rows), I(k), None)
    torch.cuda.synchronize()
    d = sum((ya[j][c] != yb[j][c]).sum().item() for j in range(nm) for c in range(cols[j])); bad += d
    t = timed(lambda: lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, I(nm), I(rows), I(k), None))
    print(f"mxfp4 cols {rows}x{k} ({sum(cols)} columns over {nm} matrices): diff {d}, {t:.1f} us")
print("bitwise identical (all)" if bad == 0 else f"{bad} differences (all)")
