"""Prefill kernels (prefill_kernels.cuh): bitwise checks against the decode GEMVs and throughput, plus the FP8 tensor-core
comparison (how often an m16n8k32 e4m3 MMA's block sum differs from the GEMV tree's) and peak rates.

usage: bench_prefill.py LIB.so [tree]   (uses the GPU: run as an stb task; `tree`: only the tree GEMMs)
"""
import ctypes, struct, sys, time
import torch

lib = ctypes.CDLL(sys.argv[1])
P, I, Z, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
dev = "cuda"
p = lambda t: P(t.data_ptr()) if t is not None else P(0)
torch.manual_seed(0)
bad = 0
prop = torch.cuda.get_device_properties(0)
print(f"device {prop.name}, {prop.multi_processor_count} SMs", flush=True)
st = P(0)


def timed(call, reps=10):
    call()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        call()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps / 1000  # seconds


def check(name, a, b):
    global bad
    d = (a.view(torch.int32) != b.view(torch.int32)).sum().item()
    bad += d
    print(f"  {name}: {'bit for bit' if d == 0 else f'DIFF in {d} of {a.numel()} values'}", flush=True)


def act_quant(x):  # rows of x, per 32: the engine's k_act_quant_fp8 (power-of-two scale, e4m3 RNE, bf16 exact)
    b = x.view(-1, 32)
    amax = b.abs().amax(1, keepdim=True).clamp_min(1e-4)
    s = torch.exp2(torch.ceil(torch.log2(amax / 448)))
    q = (b / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.view_as(x).bfloat16().float().contiguous()


def rand_fp8(rows, k):
    w = torch.randint(0, 256, (rows, k), device=dev, dtype=torch.uint8)
    w[(w & 0x7f) == 0x7f] = 0
    s = torch.randint(110, 125, (rows // 32, k // 32), device=dev, dtype=torch.uint8)
    return w, s


def rand_mx(rows, k):
    b = torch.randint(0, 256, (rows, k // 32, 17), device=dev, dtype=torch.uint8)
    b[:, :, 0] = torch.randint(118, 130, (rows, k // 32), device=dev, dtype=torch.uint8)
    return b.contiguous()


def acts(n, k):
    x = torch.randn(n, k, device=dev) * torch.exp(torch.randn(n, k // 32, 1, device=dev)).repeat_interleave(32, 1).view(n, k)
    x[torch.rand(n, k, device=dev) < 0.002] *= 50  # outliers
    return act_quant(x)


MB = lib.stbl_pf_mat_bytes()


def mats(lst):  # [(w, s, x, xi, y, yi, n)]
    raw = b"".join(struct.pack("QQQQQQi", *[t.data_ptr() if isinstance(t, torch.Tensor) else (t or 0) for t in m[:6]], m[6])
                   .ljust(MB, b"\0") for m in lst)
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dev)
    return t


lib.stbl_pf_tree.argtypes = [P, I, I, I, I, I, I, I, I, I, I, P]
lib.stbl_gemv_fp8.argtypes = [P, P, P, P, I, I, I, P]
lib.stbl_gemv_mxfp4.argtypes = [P, P, P, I, I, P]
lib.stbl_pf_strided.argtypes = [P, P, I, P, P, I, I, I, I, I, I, I, P]
lib.stbl_gemv_bf16.argtypes = [P, P, P, I, I, I, I, P]
lib.stbl_gemv_f32.argtypes = [P, P, P, I, I, I, P]
lib.stbl_gemv_fp8w_n.argtypes = [P, P, P, P, Z, I, I, I, I, I, P]
lib.stbl_pf_mma_blocksum.argtypes = [P, P, P, P, I, P]
lib.stbl_pf_rate.argtypes = [P, I, I, I, P]
lib.stbl_pf_hc_mixes.argtypes = [P, P, P, P, P, P, P, I, I, I, F, F, I, P, P]
lib.stbl_hc_mixes_n.argtypes = [P, P, P, P, P, P, P, I, I, I, F, F, I, P]
lib.stbl_pf_index_score.argtypes = [P, Z, P, P, P, P, I, I, I, P]
lib.stbl_index_score.argtypes = [P, P, P, P, I, I, I, P]
lib.stbl_pf_index_topk.argtypes = [P, I, P, Z, P, I, I, I, P]
lib.stbl_index_topk.argtypes = [P, P, I, I, I, P]
SMS = prop.multi_processor_count
TREE_ONLY = len(sys.argv) > 2 and sys.argv[2] == "tree"

if not TREE_ONLY:
    # ---- peak rates
    o = torch.zeros(4, device=dev)
    it = 4096
    t = timed(lambda: lib.stbl_pf_rate(p(o), 0, SMS * 8, it, st))
    ffma = SMS * 8 * 256 * it * 8 / t
    print(f"FP32 FMA: {ffma / 1e12:.2f} T FMA/s ({2 * ffma / 1e12:.1f} TFLOPS)", flush=True)
    t = timed(lambda: lib.stbl_pf_rate(p(o), 1, SMS * 8, it, st))
    mma = SMS * 8 * 8 * it * 4 * 16 * 8 * 32 / t
    print(f"FP8 MMA m16n8k32 (mma.sync): {mma / 1e12:.1f} T MAC/s ({2 * mma / 1e12:.0f} TFLOPS)", flush=True)

    # ---- tensor-core block sums vs the GEMV tree (e4m3 activations as act_quant makes them, checkpoint-like e4m3 weights)
    tiles = 20000
    xa = acts(tiles * 8, 32)
    sa = torch.exp2(torch.ceil(torch.log2(xa.view(-1, 32).abs().amax(1, keepdim=True).clamp_min(1e-4) / 448)))
    qa = (xa.view(-1, 32) / sa).to(torch.float8_e4m3fn).view(torch.uint8).view(tiles, 8, 32).contiguous()
    wt, _ = rand_fp8(tiles * 16, 32)
    mm, tr = torch.zeros(tiles * 128, device=dev), torch.zeros(tiles * 128, device=dev)
    lib.stbl_pf_mma_blocksum(p(mm), p(tr), p(wt), p(qa), tiles, st)
    torch.cuda.synchronize()
    d = (mm != tr)
    print(f"FP8 MMA block sum vs GEMV tree: {d.sum().item()} of {d.numel()} block sums differ ({d.float().mean().item():.2%}); "
          f"max rel diff {((mm - tr).abs() / tr.abs().clamp_min(1e-30))[d].max().item() if d.any() else 0:.2e}", flush=True)


# ---- tree GEMM: FP8 dense shapes
def gemv_cols_fp8(w, s, x, rows, k, rnd):
    y = torch.zeros(x.shape[0], rows, device=dev)
    for c in range(x.shape[0]):
        lib.stbl_gemv_fp8(p(y[c]), p(w), p(s), p(x[c]), rows, k, rnd, st)
    return y


for name, rows, k in (("wq_b", 32768, 1280), ("wo_b", 5120, 8192), ("shared w1", 2304, 5120), ("wq_a", 1280, 5120),
                      ("eng_kv", 25600, 6144)):
    w, s = rand_fp8(rows, k)
    xc = acts(64, k)
    ref = gemv_cols_fp8(w, s, xc[:24], rows, k, 1)
    for tr_ in (1, 2):
        y = torch.zeros(64, rows, device=dev)
        m = mats([(w, s, xc, None, y, None, 24)])
        lib.stbl_pf_tree(p(m), 1, 24, 0, tr_, rows, k, k, rows, 1, 0, st)
        torch.cuda.synchronize()
        check(f"FP8 tree {name} TR={tr_} (24 columns)", y[:24], ref)
    for N in (512, 2048):
        x = acts(N, k)
        y = torch.zeros(N, rows, device=dev)
        for tr_ in (1, 2):
            m = mats([(w, s, x, None, y, None, N)])
            t = timed(lambda: lib.stbl_pf_tree(p(m), 1, N, 0, tr_, rows, k, k, rows, 1, 0, st), reps=3)
            print(f"  FP8 tree {name} N={N} TR={tr_}: {t * 1e3:.2f} ms, {rows * k * N / t / 1e12:.2f} T MAC/s", flush=True)

# ---- tree GEMM: MXFP4 experts, gathered columns
for name, rows, k in (("expert gate", 2304, 5120), ("expert down", 5120, 2304)):
    E = 8
    ws = [rand_mx(rows, k) for _ in range(E)]
    X = acts(512, k)
    idx = [torch.randint(0, 512, (n,), device=dev, dtype=torch.int32) for n in (1, 7, 33, 64, 65, 100, 130, 3)]
    outs = [torch.zeros(len(i), rows, device=dev) for i in idx]
    m = mats([(ws[e], None, X, idx[e], outs[e], None, len(idx[e])) for e in range(E)])
    for tr_ in (1, 2):
        for o_ in outs:
            o_.zero_()
        lib.stbl_pf_tree(p(m), E, 130, 1, tr_, rows, k, k, rows, 1, 0, st)
        torch.cuda.synchronize()
        good = 0
        for e in range(E):
            for c in range(len(idx[e])):
                ref = torch.zeros(rows, device=dev)
                lib.stbl_gemv_mxfp4(p(ref), p(ws[e]), p(X[idx[e][c].item()]), rows, k, st)
                torch.cuda.synchronize()
                good += (ref.view(torch.int32) != outs[e][c].view(torch.int32)).sum().item()
        bad += good
        print(f"  MXFP4 tree {name} TR={tr_} (8 experts, 1..130 gathered columns): "
              f"{'bit for bit' if good == 0 else f'DIFF in {good} values'}", flush=True)
    for per in (32, 128, 512):
        E2 = 16
        ws2 = [rand_mx(rows, k) for _ in range(E2)]
        X2 = acts(per * E2, k)
        Y2 = torch.zeros(per * E2, rows, device=dev)
        for tr_ in (1, 2):
            m = mats([(ws2[e], None, X2[e * per:], None, Y2[e * per:], None, per) for e in range(E2)])
            t = timed(lambda: lib.stbl_pf_tree(p(m), E2, per, 1, tr_, rows, k, k, rows, 1, 0, st), reps=3)
            print(f"  MXFP4 tree {name} 16 experts x {per} columns TR={tr_}: {t * 1e3:.2f} ms, "
                  f"{E2 * per * rows * k / t / 1e12:.2f} T MAC/s ({E2 * rows * k / 32 * 17 / t / 1e9:.0f} GB/s weights)", flush=True)

# ---- tree GEMM, FP8 and MXFP4 in the checkpoint's layout (fmt 2): k_pf_tree2 (STBL_PF_TREE2) against k_pf_tree
lib.stbl_pf_tree_mode.argtypes = [I]


def split_mx(b):  # 17-byte blocks -> (codes [rows][k / 2], scales [rows][k / 32]): byte i holds values 2i (low), 2i + 1
    v = torch.cat([b[:, :, 1:] & 15, b[:, :, 1:] >> 4], 2)  # values 0..31 of each block (fmt 1: byte j holds j - 1, j + 15)
    codes = (v[:, :, 0::2] | (v[:, :, 1::2] << 4)).contiguous()
    return codes.view(b.shape[0], -1).contiguous(), b[:, :, 0].contiguous()


for name, rows, k in (("wq_b", 32768, 1280), ("wo_b", 5120, 8192), ("shared w1", 2304, 5120)):
    w, s = rand_fp8(rows, k)
    x = acts(300, k)
    ys = []
    for mode in (0, 1, 2):
        lib.stbl_pf_tree_mode(mode)
        y = torch.zeros(300, rows, device=dev)
        m = mats([(w, s, x, None, y, None, 300)])
        lib.stbl_pf_tree(p(m), 1, 300, 0, 2, rows, k, k, rows, 1, 0, st)
        torch.cuda.synchronize()
        ys.append(y)
        for N in (256, 2048):
            xx = acts(N, k)
            yy = torch.zeros(N, rows, device=dev)
            mm = mats([(w, s, xx, None, yy, None, N)])
            t = timed(lambda: lib.stbl_pf_tree(p(mm), 1, N, 0, 2, rows, k, k, rows, 1, 0, st), reps=3)
            print(f"  FP8 {('tree ', 'tree2', 'tree2/3')[mode]} {name} N={N}: {t * 1e3:.2f} ms, {rows * k * N / t / 1e12:.2f} T MAC/s", flush=True)
    check(f"FP8 tree2 vs tree {name} (300 columns)", ys[1], ys[0])
    check(f"FP8 tree2/3 vs tree {name} (300 columns)", ys[2], ys[0])
for name, rows, k in (("expert gate", 2304, 5120), ("expert down", 5120, 2304)):
    E = 8
    ws = [rand_mx(rows, k) for _ in range(E)]
    sp = [split_mx(b) for b in ws]
    X = acts(512, k)
    idx = [torch.randint(0, 512, (n,), device=dev, dtype=torch.int32) for n in (1, 7, 33, 64, 65, 100, 130, 3)]
    res = []
    for fmt, mode in ((1, 0), (2, 0), (2, 1), (2, 2)):
        lib.stbl_pf_tree_mode(mode)
        outs = [torch.zeros(len(i), rows, device=dev) for i in idx]
        m = mats([((ws[e], None) if fmt == 1 else sp[e]) + (X, idx[e], outs[e], None, len(idx[e])) for e in range(E)])
        lib.stbl_pf_tree(p(m), E, 130, fmt, 2, rows, k, k, rows, 1, 0, st)
        torch.cuda.synchronize()
        res.append(torch.cat(outs))
    check(f"MXFP4 fmt 2 tree vs fmt 1 tree {name} (8 experts, 1..130 gathered columns)", res[1], res[0])
    check(f"MXFP4 fmt 2 tree2 vs fmt 1 tree {name} (8 experts, 1..130 gathered columns)", res[2], res[0])
    check(f"MXFP4 fmt 2 tree2/3 vs fmt 1 tree {name} (8 experts, 1..130 gathered columns)", res[3], res[0])
    for per in (32, 64, 128, 512):
        E2 = 16
        sp2 = [split_mx(rand_mx(rows, k)) for _ in range(E2)]
        X2 = acts(per * E2, k)
        Y2 = torch.zeros(per * E2, rows, device=dev)
        m = mats([sp2[e] + (X2[e * per:], None, Y2[e * per:], None, per) for e in range(E2)])
        for mode in (0, 1, 2):
            lib.stbl_pf_tree_mode(mode)
            t = timed(lambda: lib.stbl_pf_tree(p(m), E2, per, 2, 2, rows, k, k, rows, 1, 0, st), reps=3)
            print(f"  MXFP4 fmt 2 {('tree ', 'tree2', 'tree2/3')[mode]} {name} 16 experts x {per} columns: {t * 1e3:.2f} ms, "
                  f"{E2 * per * rows * k / t / 1e12:.2f} T MAC/s", flush=True)
lib.stbl_pf_tree_mode(0)

# ---- prefill sparse attention: k_pf_scores2 / k_pf_attn_out 2 dims per thread (STBL_PF_SCORES2=1 / 2) against the defaults
lib.stbl_pf_scores_mode.argtypes = [I]
lib.stbl_pf_sparse_attn.argtypes = [P, P, P, I, P, P, P, I, I, I, I, I, I, I, P, I, I, F, P, P]
heads, d, w, nq, P0, nkv2 = 64, 512, 128, 48, 4000, 1100
qa = torch.randn(nq, heads * d, device=dev)
win = torch.randn(w, d, device=dev)
kvs = torch.randn(nq, d, device=dev)
kv2 = torch.randn(nkv2, d, device=dev)
picks = torch.randint(w, w + nkv2, (nq, 512), device=dev, dtype=torch.int32)
picks[:, -7:] = -1
sink = torch.randn(heads, device=dev)
sc = torch.zeros(nq * 64 * 1024, device=dev)
outs = []
for mode in (0, 1, 2):
    lib.stbl_pf_scores_mode(mode)
    o = torch.zeros(nq, heads * d, device=dev)
    lib.stbl_pf_sparse_attn(p(o), p(qa), p(win), w, p(kv2), p(kvs), p(picks), 512, 512, 4, P0, 0, nq, w + 512, p(sink), heads, d,
                            1 / 512 ** 0.5, p(sc), st)
    torch.cuda.synchronize()
    outs.append(o)
    t = timed(lambda: lib.stbl_pf_sparse_attn(p(o), p(qa), p(win), w, p(kv2), p(kvs), p(picks), 512, 512, 4, P0, 0, nq, w + 512, p(sink),
                                              heads, d, 1 / 512 ** 0.5, p(sc), st), reps=3)
    print(f"  sparse attention {nq} queries x {w + 512} picks, mode {mode}: {t * 1e3:.2f} ms", flush=True)
check("sparse attention scores2 vs default (48 queries)", outs[1], outs[0])
check("sparse attention scores2 + out 2 dims vs default (48 queries)", outs[2], outs[0])
lib.stbl_pf_scores_mode(0)

if not TREE_ONLY:
    # ---- strided GEMM: BF16 router, F32 compressor gate / hc_fn, FP8 wo_a grouped
    for name, rows, k, wt_, grp in (("router bf16", 384, 5120, 1, 0), ("comp gate f32", 512, 5120, 0, 0),
                                    ("hc_fn f32", 24, 20480, 0, 0), ("wo_a fp8 grouped", 8192, 4096, 2, 1024)):
        if wt_ == 2:
            w, s = rand_fp8(rows, k)
        else:
            w = (torch.randn(rows, k, device=dev) * 0.02).to(torch.bfloat16 if wt_ == 1 else torch.float32)
            s = None
        ldx = k * (rows // grp if grp else 1)
        x = acts(64, ldx)
        ref = torch.zeros(24, rows, device=dev)
        for c in range(24):
            if wt_ == 2:
                lib.stbl_gemv_fp8w_n(p(ref[c]), p(w), p(s), p(x[c]), ldx, rows, k, 1, grp, 1, st)
            elif wt_ == 1:
                lib.stbl_gemv_bf16(p(ref[c]), p(w), p(x[c]), rows, k, 1, grp, st)
            else:
                lib.stbl_gemv_f32(p(ref[c]), p(w), p(x[c]), rows, k, 0, st)
        y = torch.zeros(24, rows, device=dev)
        lib.stbl_pf_strided(p(y), p(w), wt_, p(s), p(x), ldx, rows, rows, k, 24, int(wt_ != 0), grp, st)
        torch.cuda.synchronize()
        check(f"strided {name} (24 columns)", y, ref)
        for N in (512, 2048):
            xx = acts(N, ldx)
            yy = torch.zeros(N, rows, device=dev)
            t = timed(lambda: lib.stbl_pf_strided(p(yy), p(w), wt_, p(s), p(xx), ldx, rows, rows, k, N, 1, grp, st), reps=3)
            print(f"  strided {name} N={N}: {t * 1e3:.2f} ms, {rows * k * N / t / 1e12:.2f} T MAC/s", flush=True)


    # ---- hc mixes for many positions
    hc, dim = 4, 5120
    fn = torch.randn(24, hc * dim, device=dev) * 0.01
    scale = torch.rand(3, device=dev)
    base = torch.randn(24, device=dev) * 0.1
    for npos in (8, 300):
        xh = acts(npos, hc * dim)
        pre, post, comb = torch.zeros(npos, 4, device=dev), torch.zeros(npos, 4, device=dev), torch.zeros(npos, 16, device=dev)
        pr2, po2, co2 = torch.zeros_like(pre), torch.zeros_like(post), torch.zeros_like(comb)
        part = torch.zeros(npos, 65, device=dev)
        lib.stbl_pf_hc_mixes(p(pre), p(post), p(comb), p(xh), p(fn), p(scale), p(base), hc, dim, 20, 1e-20, 1e-6, npos, p(part), st)
        for j in range(npos):
            lib.stbl_hc_mixes_n(p(pr2[j]), p(po2[j]), p(co2[j]), p(xh[j]), p(fn), p(scale), p(base), hc, dim, 20, 1e-20, 1e-6, 1, st)
        torch.cuda.synchronize()
        check(f"hc_mixes {npos} positions (pre / post / comb)", torch.cat([pre, post, comb], 1), torch.cat([pr2, po2, co2], 1))
        t = timed(lambda: lib.stbl_pf_hc_mixes(p(pre), p(post), p(comb), p(xh), p(fn), p(scale), p(base), hc, dim, 20, 1e-20,
                                               1e-6, npos, p(part), st), reps=3)
        print(f"  hc_mixes {npos} positions: {t * 1e3:.2f} ms", flush=True)


    # ---- indexer scores and top-k
    def fp4q(x, block=32):
        b = x.view(-1, block)
        amax = b.abs().amax(1, keepdim=True).clamp_min(6 * 2 ** -126)
        s = torch.exp2(torch.ceil(torch.log2(amax / 6)))
        v = (b / s).clamp(-6, 6)
        a = v.abs()
        step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
        r = torch.sign(v) * torch.round(a / step) * step
        return (r * s).view_as(x).bfloat16().float().contiguous()


    heads, nk, nq = 32, 3000, 40
    kk = fp4q(torch.randn(nk, 128, device=dev))
    qq = fp4q(torch.randn(nq, heads * 128, device=dev))
    ww = (torch.randn(nq, heads, device=dev) * 0.05).bfloat16().float()
    nn = torch.randint(1, nk, (nq,), device=dev, dtype=torch.int32)
    nn[0] = nk
    sc = torch.full((nq, nk), -1.0, device=dev)
    lib.stbl_pf_index_score(p(sc), nk, p(qq), p(kk), p(ww), p(nn), nk, heads, nq, st)
    ref = torch.full((nq, nk), -1.0, device=dev)
    for j in range(nq):
        lib.stbl_index_score(p(ref[j]), p(qq[j]), p(kk), p(ww[j]), int(nn[j]), heads, 128, st)
    torch.cuda.synchronize()
    check("index scores (40 queries, up to 3000 keys)", sc, ref)
    pk = torch.zeros(nq, 512, device=dev, dtype=torch.int32)
    pk2 = torch.zeros(nq, 512, device=dev, dtype=torch.int32)
    lib.stbl_pf_index_topk(p(pk), 512, p(sc), nk, p(nn), nq, 512, 128, st)
    for j in range(nq):
        lib.stbl_index_topk(p(pk2[j]), p(ref[j]), int(nn[j]), 512, 128, st)
    torch.cuda.synchronize()
    check("index top-k (40 queries)", pk.float(), pk2.float())
    nq2, nk2 = 512, 16384
    kk2 = fp4q(torch.randn(nk2, 128, device=dev))
    qq2 = fp4q(torch.randn(nq2, heads * 128, device=dev))
    ww2 = (torch.randn(nq2, heads, device=dev) * 0.05).bfloat16().float()
    nn2 = torch.full((nq2,), nk2, device=dev, dtype=torch.int32)
    sc2 = torch.zeros(nq2, nk2, device=dev)
    t = timed(lambda: lib.stbl_pf_index_score(p(sc2), nk2, p(qq2), p(kk2), p(ww2), p(nn2), nk2, heads, nq2, st), reps=3)
    print(f"  index scores 512 queries x 16384 keys: {t * 1e3:.1f} ms ({nq2 * nk2 * heads * 128 / t / 1e12:.2f} T MAC/s)", flush=True)
    t = timed(lambda: lib.stbl_pf_index_topk(p(pk), 512, p(sc2), nk2, p(nn2), 40, 512, 128, st), reps=3)
    print(f"  index top-k 40 queries x 16384: {t * 1e3:.2f} ms", flush=True)

print(f"\nbitwise differences: {bad}", flush=True)
