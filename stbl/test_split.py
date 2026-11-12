"""The expert kernels on the checkpoint's MXFP4 layout (codes [rows][k / 2] + scales [rows][k / 32], as read from the
safetensors) against the same experts repacked into 17-byte blocks by stbl_mxfp4_pack (the earlier landing): bit for bit,
for the decode kernels (stbl_gemv_mxfp4_cols_split vs stbl_gemv_mxfp4_cols, 1..16 matrices x 1..8 columns, plus the
one-column stbl_gemv_mxfp4; and with the experts in pinned host memory, codes at an 8-byte offset or aligned) and the prefill tree GEMM (stbl_pf_tree fmt 2 vs 1, both row counts per thread), on the real
expert shapes (gate / up 2304 x 5120, down 5120 x 2304); then the time per call of both layouts.

usage: test_split.py LIB.so   (uses the GPU: run alone on the machine)
"""
import ctypes, random, struct, sys
import torch

lib = ctypes.CDLL(sys.argv[1])
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
dev = "cuda"
p = lambda t: P(t.data_ptr()) if t is not None else P(0)
torch.manual_seed(0)
random.seed(0)
lib.stbl_mxfp4_pack.argtypes = [P, P, P, Z, P]
lib.stbl_gemv_mxfp4.argtypes = [P, P, P, I, I, P]
lib.stbl_pf_tree.argtypes = [P, I, I, I, I, I, I, I, I, I, I, P]
bad = 0
SHAPES = (("gate/up", 2304, 5120), ("down", 5120, 2304))


def act_quant(x):  # the engine's k_act_quant_fp8 (power-of-two scale, e4m3 RNE, bf16 exact)
    b = x.view(-1, 32)
    amax = b.abs().amax(1, keepdim=True).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    q = (b / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.view_as(x).bfloat16().float().contiguous()


def acts(n, k):
    x = torch.randn(n, k, device=dev) * torch.exp(torch.randn(n, k // 32, 1, device=dev)).repeat_interleave(32, 1).view(n, k)
    x[torch.rand(n, k, device=dev) < 0.002] *= 50
    return act_quant(x)


def expert(rows, k):
    """One matrix in the checkpoint's layout (codes then scales, one buffer as in a cache slot) and its 17-byte blocks."""
    nb = rows * k // 32
    split = torch.empty(nb * 17, device=dev, dtype=torch.uint8)
    split[: nb * 16] = torch.randint(0, 256, (nb * 16,), device=dev, dtype=torch.uint8)
    split[nb * 16:] = torch.randint(118, 131, (nb,), device=dev, dtype=torch.uint8)
    packed = torch.empty(nb * 17, device=dev, dtype=torch.uint8)
    assert lib.stbl_mxfp4_pack(p(packed), p(split), P(split.data_ptr() + nb * 16), Z(nb), None) == 0
    return split, packed


def check(name, a, b):
    global bad
    d = sum((x.view(torch.int32) != y.view(torch.int32)).sum().item() for x, y in zip(a, b))
    bad += d
    return d


def timed(fn, reps=50):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn(); torch.cuda.synchronize(); a.record()
    for _ in range(reps): fn()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000  # us


# ---- decode: stbl_gemv_mxfp4_cols(_split)
POOL = 16
for name, rows, k in SHAPES:
    ex = [expert(rows, k) for _ in range(POOL)]
    xs = [[acts(1, k)[0] for _ in range(8)] for _ in range(POOL)]
    ya = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(POOL)]
    yb = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(POOL)]
    off = rows * k // 2

    def args(cols, which, ys):
        nm = len(cols)
        W = (P * nm)(*[ex[j][which].data_ptr() for j in range(nm)])
        S = (P * nm)(*[ex[j][0].data_ptr() + off for j in range(nm)])
        X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
        Y = (P * (nm * 8))(*[ys[j][c].data_ptr() for j in range(nm) for c in range(8)])
        return W, S, (I * nm)(*cols), X, Y, I(nm)

    cases = [[c] * n for n in range(1, POOL + 1) for c in range(1, 9)]
    cases += [[random.randint(1, 8) for _ in range(n)] for n in range(1, POOL + 1) for _ in range(4)]
    diffs, single = 0, 0
    for cols in cases:
        W, S, NC, X, Y, N = args(cols, 1, ya)
        lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, N, I(rows), I(k), None)
        W, S, NC, X, Y, N = args(cols, 0, yb)
        lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, N, I(rows), I(k), None)
        torch.cuda.synchronize()
        diffs += check("", [ya[j][c] for j in range(len(cols)) for c in range(cols[j])],
                       [yb[j][c] for j in range(len(cols)) for c in range(cols[j])])
    for j in range(4):  # against the one-column kernel on the 17-byte blocks
        for c in range(8):
            lib.stbl_gemv_mxfp4(p(ya[j][c]), p(ex[j][1]), p(xs[j][c]), I(rows), I(k), None)
        W, S, NC, X, Y, N = args([8] * (j + 1), 0, yb)
        lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, N, I(rows), I(k), None)
        torch.cuda.synchronize()
        single += check("", [ya[j][c] for c in range(8)], [yb[j][c] for c in range(8)])
    print(f"cols {name} {rows}x{k}: {len(cases)} launches (1..{POOL} matrices x 1..8 columns, uniform and mixed): "
          f"split vs 17-byte {'bit for bit' if diffs == 0 else f'DIFF {diffs}'}; vs one-column kernel "
          f"{'bit for bit' if single == 0 else f'DIFF {single}'}", flush=True)
    # time: decode (8 experts, one column each: gate+up 16 matrices or down 8) and a verify forward (columns 1..5)
    for label, cols in (("1 col", [1] * 8), ("verify", [3, 1, 2, 5, 1, 1, 2, 4]), ("8 col", [8] * 8)):
        cols2 = cols * 2 if name == "gate/up" else cols
        A = args(cols2, 1, ya)
        B = args(cols2, 0, yb)
        ta = timed(lambda: lib.stbl_gemv_mxfp4_cols(A[0], A[2], A[3], A[4], A[5], I(rows), I(k), None))
        tb = timed(lambda: lib.stbl_gemv_mxfp4_cols_split(*B, I(rows), I(k), None))
        gb = len(cols2) * rows * k * 17 / 32 / 1e3
        print(f"  time {name} {label} ({len(cols2)} matrices): 17-byte {ta:.1f} us ({gb / ta:.0f} GB/s), "
              f"split {tb:.1f} us ({gb / tb:.0f} GB/s)", flush=True)

# ---- decode with the experts in pinned host memory (STBL_NURSERY: computed where the drive wrote them): codes at an 8-byte
# offset (the checkpoint's alignment) and 16-byte aligned, bit for bit against device memory; then the time per call
for name, rows, k in SHAPES:
    ex = [expert(rows, k) for _ in range(POOL)]
    nb = rows * k // 32
    host = {}
    for o in (8, 0):
        hb = [torch.empty(nb * 17 + 64, dtype=torch.uint8, pin_memory=True) for _ in range(POOL)]
        for j in range(POOL): hb[j][o:o + nb * 17].copy_(ex[j][0].cpu())
        host[o] = hb
    xs = [[acts(1, k)[0] for _ in range(8)] for _ in range(POOL)]
    yd = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(POOL)]
    yh = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(POOL)]

    def hargs(cols, o, ys):
        nm = len(cols)
        base = [host[o][j].data_ptr() + o for j in range(nm)] if o is not None else [ex[j][0].data_ptr() for j in range(nm)]
        W = (P * nm)(*base)
        S = (P * nm)(*[b + nb * 16 for b in base])
        X = (P * (nm * 8))(*[xs[j][c].data_ptr() for j in range(nm) for c in range(8)])
        Y = (P * (nm * 8))(*[ys[j][c].data_ptr() for j in range(nm) for c in range(8)])
        return W, S, (I * nm)(*cols), X, Y, I(nm)

    cases = [[c] * n for n in range(1, POOL + 1) for c in range(1, 9)]
    cases += [[random.randint(1, 8) for _ in range(n)] for n in range(1, POOL + 1) for _ in range(4)]
    diffs = {8: 0, 0: 0}
    for cols in cases:
        lib.stbl_gemv_mxfp4_cols_split(*hargs(cols, None, yd), I(rows), I(k), None)
        for o in (8, 0):
            lib.stbl_gemv_mxfp4_cols_split(*hargs(cols, o, yh), I(rows), I(k), None)
            torch.cuda.synchronize()
            diffs[o] += check("", [yd[j][c] for j in range(len(cols)) for c in range(cols[j])],
                              [yh[j][c] for j in range(len(cols)) for c in range(cols[j])])
    print(f"pinned {name} {rows}x{k}: {len(cases)} launches: codes at +8 {'bit for bit' if diffs[8] == 0 else f'DIFF {diffs[8]}'}, "
          f"16-byte aligned {'bit for bit' if diffs[0] == 0 else f'DIFF {diffs[0]}'} (against device memory)", flush=True)
    for label, cols in (("1 col", [1] * 8), ("verify", [3, 1, 2, 5, 1, 1, 2, 4])):
        cols2 = cols * 2 if name == "gate/up" else cols
        gb = len(cols2) * rows * k * 17 / 32 / 1e3
        t = {}
        for o in (None, 0, 8):
            A = hargs(cols2, o, yh)
            t[o] = timed(lambda: lib.stbl_gemv_mxfp4_cols_split(*A, I(rows), I(k), None))
        print(f"  time pinned {name} {label} ({len(cols2)} matrices): device {t[None]:.1f} us ({gb / t[None]:.0f} GB/s), "
              f"pinned 16-byte {t[0]:.1f} us ({gb / t[0]:.0f} GB/s), pinned +8 {t[8]:.1f} us ({gb / t[8]:.0f} GB/s)", flush=True)

# ---- prefill: tree GEMM fmt 1 (17-byte) vs fmt 2 (split)
MB = lib.stbl_pf_mat_bytes()


def mats(lst):  # [(w, s, x, xi, y, yi, n)]
    raw = b"".join(struct.pack("QQQQQQi", *[t if isinstance(t, int) else (t.data_ptr() if t is not None else 0) for t in m[:6]], m[6])
                   .ljust(MB, b"\0") for m in lst)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)


for name, rows, k in SHAPES:
    NE = 16
    ex = [expert(rows, k) for _ in range(NE)]
    off = rows * k // 2
    NPOS = 2100
    x = acts(NPOS, k)
    out_bf16 = 1 if name == "down" else 0
    for percol in ([1, 7, 64, 65, 130, 300, 2048], [5] * 16, [128] * 16):
        ne = len(percol)
        xi = [torch.tensor(random.sample(range(NPOS), c), device=dev, dtype=torch.int32) for c in percol]
        tot = sum(percol)
        ya = torch.zeros(tot, rows, device=dev, dtype=torch.bfloat16 if out_bf16 else torch.float32)
        yb = torch.zeros_like(ya)
        la, lb, q = [], [], 0
        for j, c in enumerate(percol):
            la.append((ex[j][1], None, x, xi[j], ya.data_ptr() + q * rows * ya.element_size(), None, c))
            lb.append((ex[j][0], ex[j][0].data_ptr() + off, x, xi[j], yb.data_ptr() + q * rows * yb.element_size(), None, c))
            q += c
        ma, mb = mats(la), mats(lb)
        for tr in (1, 2):
            ya.zero_(); yb.zero_()
            lib.stbl_pf_tree(p(ma), ne, max(percol), 1, tr, rows, k, k, rows, 1, out_bf16, None)
            lib.stbl_pf_tree(p(mb), ne, max(percol), 2, tr, rows, k, k, rows, 1, out_bf16, None)
            torch.cuda.synchronize()
            d = check("", [ya.float()], [yb.float()])
            ta = timed(lambda: lib.stbl_pf_tree(p(ma), ne, max(percol), 1, tr, rows, k, k, rows, 1, out_bf16, None), reps=5)
            tb = timed(lambda: lib.stbl_pf_tree(p(mb), ne, max(percol), 2, tr, rows, k, k, rows, 1, out_bf16, None), reps=5)
            print(f"tree {name} {rows}x{k} tr {tr} columns {percol if len(set(percol)) > 1 else f'{ne} x {percol[0]}'}: "
                  f"{'bit for bit' if d == 0 else f'DIFF {d}'}; 17-byte {ta:.0f} us, split {tb:.0f} us", flush=True)

print("split layout: all bit for bit" if bad == 0 else f"split layout: {bad} differences", flush=True)
