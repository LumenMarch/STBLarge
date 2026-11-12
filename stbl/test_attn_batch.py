"""stbl_sparse_attn_n + stbl_win_write (all positions of a forward at once) against the position-by-position sequence
(window slot copy, stbl_attn_idx, stbl_sparse_attn), bit for bit: outputs, window cache and saved slots.
Run alone on the machine (uses the GPU): python test_attn_batch.py
"""

import ctypes
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
P, I, Fl = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
dev = "cuda"
torch.manual_seed(0)
W, KTOP, HEADS, D = 128, 512, 64, 512
SCALE = D ** -0.5


def p(t):
    return P(t.data_ptr())


def bf(*shape):
    return torch.randn(*shape, device=dev).bfloat16().float()


def case(pos0, n, ratio, use_dev):
    win, kvs = bf(W, D), bf(n, D)
    rows2 = max(1, (pos0 + n) // max(ratio, 1) + 1)
    kv2 = bf(rows2, D)
    q, sink = bf(n, HEADS, D) * 0.1, torch.randn(HEADS, device=dev)
    picks = torch.full((n, KTOP), -7, device=dev, dtype=torch.int32)
    for j in range(n):
        k = min(KTOP, (pos0 + j + 1) // ratio) if ratio else 0
        comp_len = (pos0 + j + 1) // ratio if ratio else 0
        if k:
            sel = torch.randperm(comp_len, device=dev)[:k].sort().values.int() + W
            sel[torch.rand(k, device=dev) < 0.05] = -1
            picks[j, :k] = sel
    # position by position
    w1, out1 = win.clone(), torch.zeros(n, HEADS, D, device=dev)
    aidx = torch.empty(W + KTOP + 8, device=dev, dtype=torch.int32)
    old = []
    for j in range(n):
        pos = pos0 + j
        old.append(w1[pos % W].clone())
        w1[pos % W] = kvs[j]
        nwin = min(W, pos + 1)
        npick = min(KTOP, (pos + 1) // ratio) if ratio else 0
        lib.stbl_attn_idx(p(aidx), I(nwin), p(picks[j]), I(npick), None)
        lib.stbl_sparse_attn(p(out1[j]), p(q[j]), p(w1), I(W), p(kv2), p(aidx), I(nwin + npick), p(sink), I(HEADS), I(D),
                             Fl(SCALE), None)
    torch.cuda.synchronize()
    # all at once
    w2, out2 = win.clone(), torch.full((n, HEADS, D), float("nan"), device=dev)
    undo = torch.zeros(n, D, device=dev)
    pd = torch.tensor([pos0], device=dev, dtype=torch.int32)
    last = pos0 + n - 1
    nmax = W + KTOP if use_dev else min(W, last + 1) + (min(KTOP, (last + 1) // ratio) if ratio else 0)
    pdev, ph = (p(pd), -999) if use_dev else (None, pos0)
    lib.stbl_sparse_attn_n(p(out2), p(q), p(w2), I(W), p(kv2), p(kvs), p(picks), I(KTOP), I(KTOP), I(ratio), pdev, I(ph),
                           I(n), I(nmax), p(sink), I(HEADS), I(D), Fl(SCALE), None)
    lib.stbl_win_write(p(w2), I(W), p(kvs), p(undo), pdev, I(ph), I(n), I(D), None)
    torch.cuda.synchronize()
    ok = torch.equal(out1.view(torch.int32), out2.view(torch.int32)) and torch.equal(w1, w2) and \
        torch.equal(torch.stack(old), undo)
    print(f"{'ok  ' if ok else 'FAIL'} pos0 {pos0} n {n} ratio {ratio} dev {int(use_dev)}"
          + ("" if ok else f": out max diff {(out1 - out2).abs().max().item():.3e}, window {torch.equal(w1, w2)}"))
    return ok


results = []
for ratio in (0, 1, 2):
    for pos0 in (0, 5, 121, 127, 128, 300, 1500):
        for n in (1, 2, 5, 8):
            results.append(case(pos0, n, ratio, (pos0 + n) % 2 == 0))
print(f"{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
