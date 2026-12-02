"""CPU simulation of ops/gemv_fp8_b128.cu's arithmetic (no GPU), against the torch-style references, to tell a semantic error
from summation-order rounding. numpy float32 ops are IEEE round-to-nearest; the FMA by math.fma.

Kernel (per output row r, column c):
  quant: s = fp32(max|x| * fp32(1/448)); code = e4m3_rne(clamp(x / max(s, 1e-12), +-448))
  per 128-block kb: lane l = 0..7 holds values 16 l .. 16 l + 15: their 16 exact products added by the pairwise tree
  (p[i] += p[i + o], o = 8, 4, 2, 1); the 8 lane sums ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)); t = fp32(dot * a_s);
  acc = fma(t, w_s, acc) in block order; output bf16(acc).
References: R1 = the GPU test's ref_linear / glm_fp8.block_matmul (block dot as one fp32 matmul, here: exact dot rounded once
to fp32 — what any order gives when it is exact; and a sequential fp32 sum), FMA in fp64; R3 = fp64 dequantized matmul.
usage: python3.14 fp8_sim.py
"""
import math

import numpy as np

rng = np.random.default_rng(0)
f32 = np.float32


def e4m3_table():
    vals = []
    for code in range(0x7f):  # positive, without NaN (0x7f)
        e, mnt = code >> 3, code & 7
        v = (mnt / 8) * 2.0 ** -6 if e == 0 else (1 + mnt / 8) * 2.0 ** (e - 7)
        vals.append(v)
    return np.array(vals)


TAB = e4m3_table()


def e4m3(x):  # RNE to e4m3, |x| <= 448
    a = np.abs(x)
    i = np.searchsorted(TAB, a)
    i = np.clip(i, 1, len(TAB) - 1)
    lo, hi = TAB[i - 1], TAB[i]
    pick_hi = (a - lo > hi - a) | ((a - lo == hi - a) & ((i % 2) == 0))
    v = np.where(pick_hi, hi, lo)
    v = np.where(a >= TAB[-1], TAB[-1], v)
    return np.sign(x) * v


def bf16(x):
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def quant(x):  # x [k] f32 -> codes values [k] (f32), scales [k/128]
    xb = x.reshape(-1, 128)
    s = (np.abs(xb).max(1).astype(f32) * f32(1 / 448)).astype(f32)
    d = np.maximum(s, f32(1e-12))
    q = e4m3(np.clip((xb / d[:, None]).astype(f32), -448, 448)).astype(f32)
    return q.reshape(-1), s


def kernel_row(q, s, w, ws):  # one output: q [k] codes, s [k/128], w [k] codes, ws [k/128]
    acc = f32(0)
    for kb in range(len(s)):
        p = (q[kb * 128:(kb + 1) * 128] * w[kb * 128:(kb + 1) * 128]).astype(f32).reshape(8, 16)
        for o in (8, 4, 2, 1):
            p[:, :o] = (p[:, :o] + p[:, o:2 * o]).astype(f32)
        l = p[:, 0]
        d = f32(f32(f32(l[0] + l[1]) + f32(l[2] + l[3])) + f32(f32(l[4] + l[5]) + f32(l[6] + l[7])))
        t = f32(d * s[kb])
        acc = f32(math.fma(float(t), float(ws[kb]), float(acc)))
    return acc


rows, k, n = 256, 4096, 2
w = rng.standard_normal((rows, k)).astype(f32) * f32(0.05)
wb = w.reshape(rows // 128, 128, k // 128, 128)
wsc = (np.abs(wb).max(axis=(1, 3)) / 448).astype(f32)
wc = e4m3(np.clip(wb / wsc[:, None, :, None], -448, 448)).astype(f32).reshape(rows, k)
x = bf16(rng.standard_normal((n, k)).astype(f32))
stats = {"kernel==R1exact": 0, "kernel==R1seq": 0, "R1exact==R1seq": 0, "kernel~fp64 maxabs": 0.0, "R1~fp64 maxabs": 0.0}
tot = 0
for c in range(n):
    q, s = quant(x[c])
    xd = (q.reshape(-1, 128).astype(np.float64) * s[:, None]).reshape(-1)
    for r in range(rows):
        ws = wsc[r // 128]
        kv = bf16(kernel_row(q, s, wc[r], ws))
        acc1 = acc2 = 0.0
        for kb in range(k // 128):
            qq, ww = q[kb * 128:(kb + 1) * 128].astype(np.float64), wc[r, kb * 128:(kb + 1) * 128].astype(np.float64)
            d1 = f32(np.dot(qq, ww))  # exact dot (products exact, sum of 128 exact in fp64), rounded once
            d2 = f32(0)
            for v in (q[kb * 128:(kb + 1) * 128] * wc[r, kb * 128:(kb + 1) * 128]).astype(f32):
                d2 = f32(d2 + v)
            t1, t2 = f32(d1 * s[kb]), f32(d2 * s[kb])
            acc1 = float(f32(t1 * np.float64(ws[kb]) + acc1)) if kb else float(f32(t1 * ws[kb]))
            acc2 = float(f32(t2 * np.float64(ws[kb]) + acc2)) if kb else float(f32(t2 * ws[kb]))
        r1, r2 = bf16(f32(acc1)), bf16(f32(acc2))
        wd = (wc[r].reshape(-1, 128).astype(np.float64) * ws[:, None].astype(np.float64)).reshape(-1)
        y64 = float(np.dot(xd, wd))
        stats["kernel==R1exact"] += int(kv == r1)
        stats["kernel==R1seq"] += int(kv == r2)
        stats["R1exact==R1seq"] += int(r1 == r2)
        stats["kernel~fp64 maxabs"] = max(stats["kernel~fp64 maxabs"], abs(float(kv) - y64))
        stats["R1~fp64 maxabs"] = max(stats["R1~fp64 maxabs"], abs(float(r1) - y64))
        tot += 1
print(f"{tot} outputs:", {k_: (v if isinstance(v, float) else f"{v}/{tot}") for k_, v in stats.items()})
