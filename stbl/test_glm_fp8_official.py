"""The engine's FP8 128-block W8A8 GEMV (ops/gemv_fp8_b128.cu, dot 1: the chain of four m16n8k32 e4m3 MMAs) against the
official kernel itself: kernels-community/finegrained-fp8 v4 @ 3c8fcc8 matmul_2d (w8a8_block_dynamic_fp8_matmul_kernel, what
Transformers @ 671aa77 runs for GLM-5.3-Flash's FP8 linears), from its pinned source (imported as the reference's
check_fp8_kernel.py does: matmul.py / utils.py as a package, no network), on the GPU. Needs triton (the reference's venv).
Counted, bit for bit: the activation codes and scales against the kernel's own inline quantization; the fp32 accumulators
(output dtype float32) and the BF16 outputs, 5 layer shapes x M = 1, 8, 64 x 3 dynamic ranges. Reported: the fp32 adder tree
(dot 0) against the kernel; the bandwidth of both at M = 1 / 8 and the prefill's throughput at M = 64 / 256.
usage: test_glm_fp8_official.py HUB_DIR"""
import ctypes
import importlib
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
P, I, Z, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_float
lib.stbl_qa128_floats.restype = Z
p = lambda t: P(t.data_ptr())
dev, FP8 = "cuda", torch.float8_e4m3fn
pkg = types.ModuleType("hubfp8")
pkg.__path__ = [sys.argv[1]]
sys.modules["hubfp8"] = pkg
MM, U = importlib.import_module("hubfp8.matmul"), importlib.import_module("hubfp8.utils")
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _quant(X, Y, S, K: tl.constexpr):  # the kernel's own fp8_act_quant_inline on one 128 block of one row
    row, kb = tl.program_id(0), tl.program_id(1)
    offs = row * K + kb * 128 + tl.arange(0, 128)[None, :]
    a = tl.load(X + offs).to(tl.float32)
    q, s = U.fp8_act_quant_inline(a)
    tl.store(Y + offs, q)
    tl.store(S + row * (K // 128) + kb + tl.arange(0, 1), s)


bad = 0


def report(name, a, b, exact=True):
    global bad
    torch.cuda.synchronize()
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    d = (a != b).sum().item()
    if exact:
        bad += d
    extra = ""
    if d:
        ai, bi = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
        extra = f", max {(ai - bi).abs().max().item()} fp32-bit ulp"
    print(f"{name}: {d} of {a.numel()} differ{'' if exact else ' (not counted)'}{extra}", flush=True)


def weights(rows, k):
    w = torch.randn(rows, k, device=dev) * 0.05
    wb = w.view(rows // 128, 128, k // 128, 128)
    s = wb.abs().amax(dim=(1, 3)) / 448.0
    return (wb / s[:, None, :, None]).to(FP8).view(rows, k).contiguous(), s.contiguous()


def acts(m, k, spread):
    x = torch.randn(m, k, device=dev) * torch.exp(torch.randn(m, k, device=dev) * spread)
    x[:, torch.randint(0, k, (4,))] *= 20  # a few outlier channels
    return x.bfloat16()


def engine(x16, codes, s, round_out, dot):
    m, k = x16.shape
    rows = codes.shape[0]
    w = lib.stbl_qa128_floats(I(k))
    q = torch.zeros(m, w, device=dev)
    x32 = x16.float().contiguous()
    lib.stbl_act_quant_b128(p(q), Z(w), p(x32), Z(k), I(k), I(m), None)
    y = torch.zeros(m, rows, device=dev)
    lib.stbl_gemv_fp8b_n(p(y), Z(rows), p(codes), p(s), p(q), Z(w), I(rows), I(k), I(round_out), I(m), I(dot), None)
    torch.cuda.synchronize()
    return y, q


SHAPES = [(1536, 4096), (16384, 1536), (2048, 4096), (4096, 2048), (4096, 16384)]  # q_a, q_b, expert gate, down, o_proj
torch.manual_seed(0)
for rows, k in SHAPES:
    codes, s = weights(rows, k)
    for m in (1, 8, 64):
        for spread in (0.0, 1.0, 2.5):
            x = acts(m, k, spread)
            tag = f"{rows}x{k} M {m} spread {spread}"
            yq = torch.empty(m, k, dtype=FP8, device=dev)
            ys = torch.empty(m, k // 128, dtype=torch.float32, device=dev)
            _quant[(m, k // 128)](x, yq, ys, K=k)
            y32, q = engine(x, codes, s, 0, 1)
            w = lib.stbl_qa128_floats(I(k))
            report(f"{tag}: act codes", q.view(torch.uint8)[:, :k].contiguous().view(FP8).float(), yq.float())
            report(f"{tag}: act scales", q.view(torch.uint8)[:, k:k + k // 128 * 4].contiguous().view(torch.float32), ys)
            o32 = MM.matmul_2d(x, codes, s, [128, 128], torch.float32)
            o16 = MM.matmul_2d(x, codes, s, [128, 128])
            report(f"{tag}: fp32 accumulators (MMA chain) vs official", y32, o32)
            y16, _ = engine(x, codes, s, 1, 1)
            report(f"{tag}: bf16 outputs (MMA chain) vs official", y16, o16.float())
            t32, _ = engine(x, codes, s, 0, 0)
            report(f"{tag}: fp32 accumulators (adder tree) vs official", t32, o32, exact=False)

# the decode kernels (STBL_FP8B_DEC 0 / 1 / 2) give the same values, counted: every shape at M = 1 .. 8 against variant 2
for rows, k in SHAPES:
    codes, s = weights(rows, k)
    for m in (1, 2, 3, 5, 8):
        x = acts(m, k, 2.5)
        outs = []
        for v in (0, 1, 2):
            lib.stbl_fp8b_set_dec(I(v))
            outs.append(engine(x, codes, s, 0, 1)[0])
        lib.stbl_fp8b_set_dec(I(2))
        report(f"{rows}x{k} M {m}: decode kernels 0 / 1 vs 2", torch.stack(outs[:2]), torch.stack([outs[2], outs[2]]))
        report(f"{rows}x{k} M {m}: decode kernel 2 vs official", outs[2], MM.matmul_2d(x, codes, s, [128, 128], torch.float32))
# the experts' kernel (scales after the codes) with the decode kernels, against the one-column calls
rows, k = 2048, 4096
slots, ss = [], []
for j in range(6):
    c, sc = weights(rows, k)
    buf = torch.empty(rows * k + sc.numel() * 4, dtype=torch.uint8, device=dev)
    buf[:rows * k] = c.view(torch.uint8).reshape(-1)
    buf[rows * k:] = sc.reshape(-1).view(torch.uint8)
    slots.append(buf), ss.append((c, sc))
cols = [1, 8, 3, 2, 5, 4]
wq = lib.stbl_qa128_floats(I(k))
xs = [[engine(acts(1, k, 1.0), *ss[j], 0, 1)[1][0] for _ in range(8)] for j in range(6)]
for v in (0, 1, 2):
    lib.stbl_fp8b_set_dec(I(v))
    ya = [[torch.zeros(rows, device=dev) for _ in range(8)] for _ in range(6)]
    Wp = (P * 6)(*[b_.data_ptr() for b_ in slots]); NC = (I * 6)(*cols)
    X = (P * 48)(*[xs[j][c].data_ptr() for j in range(6) for c in range(8)])
    Y = (P * 48)(*[ya[j][c].data_ptr() for j in range(6) for c in range(8)])
    lib.stbl_gemv_fp8b_cols(Wp, NC, X, Y, I(6), I(rows), I(k), I(0), I(1), None)
    a_, b_ = [], []
    for j in range(6):
        for c in range(cols[j]):
            yb = torch.zeros(rows, device=dev)
            lib.stbl_gemv_fp8b_n(p(yb), Z(rows), p(ss[j][0]), p(ss[j][1]), p(xs[j][c]), Z(wq), I(rows), I(k), I(0), I(1), I(1), None)
            a_.append(ya[j][c]), b_.append(yb)
    report(f"expert cols {cols} (decode kernel {v}) = 1 col", torch.cat(a_), torch.cat(b_))
lib.stbl_fp8b_set_dec(I(2))

# bandwidth: weights read per launch / time, rotating over more bytes than L2 (M = 1, 2, 4, 8; the prefill's M = 64, 256)
ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def bench(fn, reps=20):
    for _ in range(3):
        fn(0)
    ev0.record()
    for it in range(reps):
        fn(it)
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000 / reps


for rows, k in SHAPES:
    mats = [weights(rows, k) for _ in range(max(4, 2 * 64 * 2**20 // (rows * k) + 1))]
    for m in (1, 2, 4, 8, 64, 256):
        x = acts(m, k, 1.0)
        w = lib.stbl_qa128_floats(I(k))
        q = torch.zeros(m, w, device=dev)
        x32 = x.float().contiguous()
        lib.stbl_act_quant_b128(p(q), Z(w), p(x32), Z(k), I(k), I(m), None)
        y = torch.zeros(m, rows, device=dev)
        line = f"{rows}x{k} M {m}:"
        for name, dot, dec in (("tree", 0, 2), ("mma old", 1, 0), ("mma split", 1, 1), ("mma split staged", 1, 2)):
            if m > 8 and dec != 2:
                continue
            lib.stbl_fp8b_set_dec(I(dec))
            us = bench(lambda it: lib.stbl_gemv_fp8b_n(p(y), Z(rows), p(mats[it % len(mats)][0]), p(mats[it % len(mats)][1]), p(q), Z(w),
                                                       I(rows), I(k), I(1), I(m), I(dot), None))
            line += f"  {name}: {us:.1f} us {rows * k / us / 1e3:.0f} GB/s"
        lib.stbl_fp8b_set_dec(I(2))
        print(line, flush=True)
# the experts' kernel at decode: 8 experts x 2 columns (gate) per launch, as the MoE runs it
rows, k = 2048, 4096
pool = []
for _ in range(64):
    c, sc = weights(rows, k)
    buf = torch.empty(rows * k + sc.numel() * 4, dtype=torch.uint8, device=dev)
    buf[:rows * k] = c.view(torch.uint8).reshape(-1)
    buf[rows * k:] = sc.reshape(-1).view(torch.uint8)
    pool.append(buf)
xq = engine(acts(8, k, 1.0), *weights(rows, k), 0, 1)[1]
ys_ = [torch.zeros(rows, device=dev) for _ in range(16 * 8)]
for ncol in (1, 2, 8):
    line = f"expert cols 16 matrices x {ncol} col:"
    for name, dot, dec in (("tree", 0, 2), ("mma old", 1, 0), ("mma split staged", 1, 2)):
        lib.stbl_fp8b_set_dec(I(dec))
        args = []
        for it in range(4):
            Wp = (P * 16)(*[pool[(it * 16 + j) % 64].data_ptr() for j in range(16)]); NC = (I * 16)(*([ncol] * 16))
            X = (P * 128)(*[xq[c % 8].data_ptr() for j in range(16) for c in range(8)])
            Y = (P * 128)(*[ys_[j * 8 + c].data_ptr() for j in range(16) for c in range(8)])
            args.append((Wp, NC, X, Y))

        def run(it):
            Wp, NC, X, Y = args[it % 4]
            lib.stbl_gemv_fp8b_cols(Wp, NC, X, Y, I(16), I(rows), I(k), I(1), I(dot), None)
        us = bench(run)
        line += f"  {name}: {us:.1f} us {16 * rows * k / us / 1e3:.0f} GB/s"
    lib.stbl_fp8b_set_dec(I(2))
    print(line, flush=True)
print("errors:", bad)
if bad == 0:
    print("bitwise identical: every counted check")
raise SystemExit(1 if bad else 0)
