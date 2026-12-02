"""Does the activation scale's rounding (max / 448 as an IEEE division, the first GPU run, against torch's max * fp32(1/448))
explain the first GPU run's FP8 GEMV differences? Same arithmetic as fp8_sim.py, vectorized: the kernel's order with each
scale rule, against the reference (torch's scale rule), 8 columns x 2048 rows x 4096 (the GPU test's first shape)."""
import numpy as np

import importlib.util, os, sys
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("fp8_sim_lib", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fp8_sim.py"))
# fp8_sim.py runs its comparison on import (a few seconds) and gives the helpers
lib = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
bf16, e4m3, f32, rng = lib.bf16, lib.e4m3, lib.f32, lib.rng

rows, k, n = 2048, 4096, 8
w = rng.standard_normal((rows, k)).astype(f32) * f32(0.05)
wb = w.reshape(rows // 128, 128, k // 128, 128)
wsc = (np.abs(wb).max(axis=(1, 3)) / 448).astype(f32)
wc = e4m3(np.clip(wb / wsc[:, None, :, None], -448, 448)).astype(f32).reshape(rows, k)
x = bf16(rng.standard_normal((n, k)).astype(f32))


def quant(x, div):
    xb = x.reshape(n, -1, 128)
    amax = np.abs(xb).max(-1).astype(f32)
    s = (amax / f32(448)).astype(f32) if div else (amax * f32(1 / 448)).astype(f32)
    q = e4m3(np.clip((xb / np.maximum(s, f32(1e-12))[..., None]).astype(f32), -448, 448)).astype(f32)
    return q, s


def gemv(q, s):  # exact block dots rounded to fp32 (any order gives this when the 128 products add exactly), fma in fp64
    acc = np.zeros((n, rows))
    wv = wc.reshape(rows, k // 128, 128).astype(np.float64)
    for kb in range(k // 128):
        d = (q[:, kb].astype(np.float64) @ wv[:, kb].T).astype(f32)
        t = (d * s[:, kb, None]).astype(f32)
        acc = (t.astype(np.float64) * wsc[np.arange(rows) // 128, kb][None].astype(np.float64) + acc).astype(f32).astype(np.float64)
    return bf16(acc.astype(f32))


qd, sd = quant(x, True)
qm, sm = quant(x, False)
print(f"scales differing: {(sd != sm).sum()} of {sd.size}; codes differing: {(qd != qm).sum()} of {qd.size}")
yd, ym = gemv(qd, sd), gemv(qm, sm)
print(f"outputs differing (bf16) division vs reciprocal scale: {(yd != ym).sum()} of {yd.size}")
