"""Groupings of the expert GEMV on the checkpoint layout (STBL_MX_G = 41 / 21 / 12, set by the caller) against the 17-byte
blocks' default, for column patterns of decode (verify forwards: about 1..2 columns per expert) on the real shapes.

usage: STBL_MX_G=21 bench_split_g.py LIB.so   (uses the GPU: run alone on the machine)
"""
import ctypes, os, random, sys
import torch

lib = ctypes.CDLL(sys.argv[1])
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
dev = "cuda"
random.seed(1)
torch.manual_seed(1)


def timed(fn, reps=200):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(5): fn()
    torch.cuda.synchronize(); a.record()
    for _ in range(reps): fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000


g = os.environ.get("STBL_MX_G", "default")
for rows, k, nm in ((2304, 5120, 16), (5120, 2304, 8)):
    ws = [torch.randint(0, 256, (rows * k // 32 * 17,), device=dev, dtype=torch.uint8) for _ in range(nm)]
    xs = [[torch.randn(k, device=dev) for _ in range(8)] for _ in range(nm)]
    ys = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
    W = (P * nm)(*[w.data_ptr() for w in ws]); S = (P * nm)(*[w.data_ptr() + rows * k // 2 for w in ws])
    X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
    Y = (P * (nm * 8))(*[ys[j][c].data_ptr() for j in range(nm) for c in range(8)])
    for avg in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0):
        cols = [1] * nm
        for _ in range(int(round((avg - 1) * nm))): cols[random.randrange(nm)] = min(8, cols[random.randrange(nm)] + 1)
        NC = (I * nm)(*cols)
        ts = timed(lambda: lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, I(nm), I(rows), I(k), None))
        tp = timed(lambda: lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, I(nm), I(rows), I(k), None))
        print(f"G={g} {rows}x{k} {nm} matrices, columns {sum(cols)}: split {ts:.1f} us, 17-byte default {tp:.1f} us", flush=True)
