"""Builds of libstbl.so side by side at the decode shapes: bitwise comparison with the first build and GPU time per call
(weights and caches rotated over copies larger than L2, builds interleaved), for the wo_a FP8 GEMV (n = 1..8), the
hc_mixes dot products (positions 1..8), sparse attention, the routed experts' MXFP4 GEMVs (column counts 1..8, random shapes
bitwise), the FP8 GEMVs of the attention and shared expert (n = 2..8) and the BF16 router and output head GEMVs (n >= 2).

usage: bench_kern.py REF.so [OTHER.so ...]   (uses the GPU: run alone on the machine)
"""
import ctypes, random, re, sys
import torch

libs = [(p, ctypes.CDLL(p)) for p in sys.argv[1:]]
P, I, Z, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
dev = "cuda"
p = lambda t: P(t.data_ptr())
bad = 0


def timed(call, reps=60):
    for i in range(5):
        call(i)
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for i in range(reps):
        call(i)
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps * 1000


def kernel_us(call, reps=30):
    """GPU time per call of each kernel the call launches (CUPTI, via the torch profiler)."""
    from torch.profiler import profile, ProfilerActivity
    call(0)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(reps):
            call(i)
        torch.cuda.synchronize()
    out = {}
    for e in prof.key_averages():
        t = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if t and "Memcpy" not in e.key and "Memset" not in e.key:
            m = re.search(r"k_\w+", e.key)
            out[m.group(0) if m else e.key[:24]] = out.get(m.group(0) if m else e.key[:24], 0) + t / reps
    return out


def race(name, mk_call, nbytes, rounds=3):
    """mk_call(lib) -> call(i); prints us per call (best of rounds, builds interleaved) and GB/s of nbytes, then the
    kernels' GPU time per call."""
    best = [1e30] * len(libs)
    for _ in range(rounds):
        for j, (_, lib) in enumerate(libs):
            best[j] = min(best[j], timed(mk_call(lib)))
    cells = "  ".join(f"{t:8.1f} us {nbytes / t / 1e3:6.1f} GB/s" for t in best)
    print(f"{name:34s} {cells}", flush=True)
    ks = [kernel_us(mk_call(lib)) for _, lib in libs]
    cells = "  |  ".join(" ".join(f"{k} {v:.1f}" for k, v in sorted(d.items())) for d in ks)
    print(f"{'':34s} kernels: {cells}", flush=True)


def same(name, outs):
    global bad
    for j in range(1, len(outs)):
        d = (outs[j] != outs[0]).sum().item()
        bad += d
        if d:
            print(f"DIFF {name}: build {j} differs in {d} values", flush=True)


torch.manual_seed(0)
print("builds:", *[f"[{j}] {n}" for j, (n, _) in enumerate(libs)], flush=True)

# wo_a: FP8 [8192, 4096] in 8 groups of 1024 rows, x columns of 32768 (o of all heads)
ROWS, K, G, XS = 8192, 4096, 1024, 32768
NW = 4
ws = []
for _ in range(NW):
    w = torch.randint(0, 256, (ROWS, K), device=dev, dtype=torch.uint8)
    w[(w & 0x7f) == 0x7f] = 0  # no NaN codes
    ws.append((w, torch.randint(110, 130, (ROWS // 32, K // 32), device=dev, dtype=torch.uint8)))
for n in range(1, 9):
    x = (torch.randn(n, XS, device=dev) * (10 ** torch.empty(n, XS, device=dev).uniform_(-2, 1))).bfloat16().float()
    for ro in (0, 1):
        outs = []
        for _, lib in libs:
            y = torch.full((n, ROWS), float("nan"), device=dev)
            lib.stbl_gemv_fp8w_n(p(y), p(ws[0][0]), p(ws[0][1]), p(x), Z(XS), I(ROWS), I(K), I(ro), I(G), I(n), None)
            torch.cuda.synchronize()
            outs.append(y)
        same(f"fp8w n={n} round_out={ro}", outs)
    y = torch.empty(n, ROWS, device=dev)
    race(f"wo_a fp8w 8192x4096 n={n}", lambda lib: (lambda i: lib.stbl_gemv_fp8w_n(
        p(y), p(ws[i % NW][0]), p(ws[i % NW][1]), p(x), Z(XS), I(ROWS), I(K), I(1), I(G), I(n), None)),
         ROWS * K + ROWS * K // 1024)
# other FP8 shapes the kernel accepts (ungrouped), bitwise only
for rows, k in ((1024, 512), (4096, 2048), (2048, 8192)):
    w = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
    w[(w & 0x7f) == 0x7f] = 0
    s = torch.randint(100, 140, (rows // 32, k // 32), device=dev, dtype=torch.uint8)
    for n in (1, 3, 8):
        x = torch.randn(n, k, device=dev).bfloat16().float()
        outs = []
        for _, lib in libs:
            y = torch.full((n, rows), float("nan"), device=dev)
            lib.stbl_gemv_fp8w_n(p(y), p(w), p(s), p(x), Z(k), I(rows), I(k), I(1), I(0), I(n), None)
            torch.cuda.synchronize()
            outs.append(y)
        same(f"fp8w {rows}x{k} n={n}", outs)
del ws

# hc_mixes: fn [24][4 * 5120] f32 per layer
HC, DIM = 4, 5120
N, MIX = HC * DIM, (2 + HC) * HC
NF = 16
fns = [torch.randn(MIX, N, device=dev) * 0.02 for _ in range(NF)]
scale, base = torch.rand(3, device=dev), torch.randn(MIX, device=dev)
for npos in range(1, 9):
    x = torch.randn(npos, N, device=dev) * 3
    outs = []
    for _, lib in libs:
        pre, post, comb = (torch.empty(npos, t, device=dev) for t in (HC, HC, HC * HC))
        lib.stbl_hc_mixes_n(*(p(t) for t in (pre, post, comb, x, fns[0], scale, base)), I(HC), I(DIM), I(20), F(1e-6),
                            F(1e-6), I(npos), None)
        torch.cuda.synchronize()
        outs.append(torch.cat([pre.flatten(), post.flatten(), comb.flatten()]))
    same(f"hc_mixes n_pos={npos}", outs)
    pre, post, comb = (torch.empty(npos, t, device=dev) for t in (HC, HC, HC * HC))
    race(f"hc_mixes (dot + mixes) n_pos={npos}", lambda lib: (lambda i: lib.stbl_hc_mixes_n(
        *(p(t) for t in (pre, post, comb, x, fns[i % NF], scale, base)), I(HC), I(DIM), I(20), F(1e-6), F(1e-6), I(npos),
        None)), MIX * N * 4)
del fns

# sparse attention: 64 heads x 512, window 128 + compressed rows
HEADS, D, WIN = 64, 512, 128
NKV = 8
kvs = [torch.randn(WIN + 2048, D, device=dev).bfloat16().float() for _ in range(NKV)]
sink = torch.randn(HEADS, device=dev)
for n_idx in (13, 128, 300, 384, 640):
    q = torch.randn(HEADS * D, device=dev).bfloat16().float()
    idx = torch.randint(0, WIN + 2048, (n_idx,), device=dev, dtype=torch.int32)
    idx[torch.rand(n_idx, device=dev) < 0.05] = -1
    outs = []
    for _, lib in libs:
        o = torch.full((HEADS * D,), float("nan"), device=dev)
        lib.stbl_sparse_attn(p(o), p(q), p(kvs[0]), I(WIN), P(kvs[0][WIN:].data_ptr()), p(idx), I(n_idx), p(sink),
                             I(HEADS), I(D), F(0.044), None)
        torch.cuda.synchronize()
        outs.append(o)
    same(f"sparse_attn n_idx={n_idx}", outs)
    o = torch.empty(HEADS * D, device=dev)
    race(f"sparse_attn (scores + out) n_idx={n_idx}", lambda lib: (lambda i: lib.stbl_sparse_attn(
        p(o), p(q), p(kvs[i % NKV]), I(WIN), P(kvs[i % NKV][WIN:].data_ptr()), p(idx), I(n_idx), p(sink), I(HEADS), I(D),
        F(0.044), None)), n_idx * D * 4)
del kvs

# routed experts: MXFP4 (17-byte blocks) with column lists, bitwise on random shapes and column counts (sizes that are not
# a multiple of 16 bytes take the old kernel); timed as moe() calls it: 16 matrices 2304x5120 (gate and up of 8 experts),
# then 8 of 5120x2304 (down), every matrix with the same column count, and two mixes
def mx_w(rows, k):
    w = torch.randint(0, 256, (rows, k // 32 * 17), device=dev, dtype=torch.uint8)
    w[:, ::17] = torch.randint(110, 135, (rows, k // 32), device=dev, dtype=torch.uint8)
    return w


def mx_args(ws, cols, xs, ys):
    nm = len(ws)
    return ((P * nm)(*[w.data_ptr() for w in ws]), (I * nm)(*cols),
            (P * (nm * 8))(*[xs[j][c].data_ptr() if c < cols[j] else 0 for j in range(nm) for c in range(8)]),
            (P * (nm * 8))(*[ys[j][c].data_ptr() if c < cols[j] else 0 for j in range(nm) for c in range(8)]))


rng = random.Random(0)
for rows, k in ((2304, 5120), (5120, 2304), (24, 512), (100, 256), (40, 2304), (13, 768)):
    for t in range(10):
        nm = 16 if t % 3 == 0 else rng.randint(1, 16)
        cols = [t % 8 + 1] * nm if t < 8 else [rng.randint(1, 8) for _ in range(nm)]
        ws = [mx_w(rows, k) for _ in range(nm)]
        xs = [[torch.randn(k, device=dev) * 10 ** torch.empty(k, device=dev).uniform_(-3, 2) for _ in range(8)]
              for _ in range(nm)]
        for x in (x for xc in xs for x in xc):
            x.view(-1, 32)[torch.rand(k // 32, device=dev) < 0.05] = 0  # zero blocks: signed zero sums
        outs = []
        for _, lib in libs:
            ys = [[torch.full((rows,), float("nan"), device=dev) for _ in range(8)] for _ in range(nm)]
            lib.stbl_gemv_mxfp4_cols(*mx_args(ws, cols, xs, ys), I(nm), I(rows), I(k), None)
            torch.cuda.synchronize()
            outs.append(torch.cat([ys[j][c] for j in range(nm) for c in range(cols[j])]).view(torch.int32))
        same(f"mxfp4 cols {rows}x{k} cols={cols}", outs)
for name, rows, k, nm in (("gate+up 16x2304x5120", 2304, 5120, 16), ("down 8x5120x2304", 5120, 2304, 8)):
    NS = 6
    sets = [[mx_w(rows, k) for _ in range(nm)] for _ in range(NS)]
    xs = [[torch.randn(k, device=dev) for _ in range(8)] for _ in range(nm)]
    ys = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(nm)]
    for cname, cols in [(f"{c} col", [c] * nm) for c in range(1, 9)] + [
            ("mix 1.6", ([1, 2, 1, 3, 1, 2, 1, 2] * 2)[:nm]), ("mix 2.5", ([2, 3, 1, 4, 2, 3, 2, 3] * 2)[:nm])]:
        a = [mx_args(s, cols, xs, ys) for s in sets]
        race(f"mxfp4 {name} {cname}", lambda lib: (lambda i: lib.stbl_gemv_mxfp4_cols(
            *a[i % NS], I(nm), I(rows), I(k), None)), nm * rows * (k // 32) * 17)
    del sets

# FP8 GEMVs with n >= 2 columns (stbl_gemv_fp8_n): wq_b, wo_b, shared expert w1 / w2, wq_a, indexer wq_b, wkv
for name, rows, k in (("wq_b", 32768, 1280), ("wo_b", 5120, 8192), ("sh_w1", 2304, 5120), ("sh_w2", 5120, 2304),
                      ("wq_a", 1280, 5120), ("idx_wq_b", 4096, 1280), ("wkv", 512, 5120), ("odd", 100, 512)):
    NW8 = max(2, min(16, (200 << 20) // (rows * k)))
    ws = []
    for _ in range(NW8):
        w = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
        w[(w & 0x7f) == 0x7f] = 0
        ws.append((w, torch.randint(110, 135, ((rows + 31) // 32, k // 32), device=dev, dtype=torch.uint8)))
    for n in range(2, 9):
        x = torch.randn(n, k, device=dev) * 10 ** torch.empty(n, k, device=dev).uniform_(-3, 2)
        x.view(-1, 32)[torch.rand(n * k // 32, device=dev) < 0.05] = 0
        for c in range(n):
            libs[0][1].stbl_act_quant_fp8(p(x[c]), I(k), None)
        for ro in (0, 1):
            outs = []
            for _, lib in libs:
                y = torch.full((n, rows), float("nan"), device=dev)
                lib.stbl_gemv_fp8_n(p(y), p(ws[0][0]), p(ws[0][1]), p(x), I(rows), I(k), I(ro), I(n), None)
                torch.cuda.synchronize()
                outs.append(y.view(torch.int32))
            same(f"fp8_n {name} {rows}x{k} n={n} round_out={ro}", outs)
        if name != "odd" and n in (2, 3, 4, 6, 8):
            y = torch.empty(n, rows, device=dev)
            race(f"fp8_n {name} {rows}x{k} n={n}", lambda lib: (lambda i: lib.stbl_gemv_fp8_n(
                p(y), p(ws[i % NW8][0]), p(ws[i % NW8][1]), p(x), I(rows), I(k), I(1), I(n), None)), rows * k + rows * k // 1024)
    del ws

# router: BF16 [384, 5120]
NR = 16
gws = [torch.randn(384, DIM, device=dev).bfloat16() for _ in range(NR)]
for n in range(1, 9):
    x = torch.randn(n, DIM, device=dev)
    outs = []
    for _, lib in libs:
        y = torch.full((n, 384), float("nan"), device=dev)
        lib.stbl_gemv_bf16_n(p(y), p(gws[0]), p(x), Z(DIM), I(384), I(DIM), I(0), I(0), I(n), None)
        torch.cuda.synchronize()
        outs.append(y)
    same(f"router bf16 n={n}", outs)
    y = torch.empty(n, 384, device=dev)
    race(f"router bf16 384x5120 n={n}", lambda lib: (lambda i: lib.stbl_gemv_bf16_n(
        p(y), p(gws[i % NR]), p(x), Z(DIM), I(384), I(DIM), I(0), I(0), I(n), None)), 384 * DIM * 2)
del gws

# output head: BF16 [129280, 5120] (1.3 GB), the draft passes' columns
hw = torch.randn(129280, DIM, device=dev).bfloat16()
for n in (2, 3, 6):
    x = torch.randn(n, DIM, device=dev)
    outs = []
    for _, lib in libs:
        y = torch.full((n, 129280), float("nan"), device=dev)
        lib.stbl_gemv_bf16_n(p(y), p(hw), p(x), Z(DIM), I(129280), I(DIM), I(0), I(0), I(n), None)
        torch.cuda.synchronize()
        outs.append(y)
    same(f"head bf16 n={n}", outs)
    y = torch.empty(n, 129280, device=dev)
    race(f"head bf16 129280x5120 n={n}", lambda lib: (lambda i: lib.stbl_gemv_bf16_n(
        p(y), p(hw), p(x), Z(DIM), I(129280), I(DIM), I(0), I(0), I(n), None)), 129280 * DIM * 2, rounds=2)
print("bitwise identical (all)" if bad == 0 else f"{bad} differences (all)", flush=True)
