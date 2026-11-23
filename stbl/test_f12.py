"""STBL_F12's expert kernel on the GPU (ops/expert_f12.cu): stbl_gemv_f12_cols on f12 blocks against stbl_gemv_bf16_cols on the
same matrices in BF16, bit for bit, on real Hy4-flash experts and on synthetic extremes; then (--bench) both kernels cold.

Matrices: layer 1's every expert (gate_up and down: its down matrices are the ones with many escapes), N random experts of
layers 9-41, and synthetic matrices (rows spread over all exponents, a thread whose every value escapes, zeros / subnormals /
Inf / NaN). Each is encoded by the converter's encoder (core/f12_format.h through LIBF12HOST, scripts/f12/f12host.cpp),
decoded back on the CPU (must give its bytes), and up to 16 of one shape go to a launch with column counts 1, 2, 4, 8 and a
mixed set (0 to 8), outputs rounded to BF16 (as Hy4-flash's experts) and once not. --bench: 16 matrices a launch, cold (the L2
flushed between launches), median of 21, BF16 against f12 at 1 / 2 / 4 / 8 columns for the normal gate_up, the normal down and
layer 1's down matrices with escapes above 1e-3.
The official shards are only read (each read dropped from the page cache after it).

usage: test_f12.py CKPT LIBF12HOST [--normal N] [--bench]     exit 0 when every output is the same
"""
import argparse
import ctypes
import functools
import json
import os
import random

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("libf12host")
ap.add_argument("--normal", type=int, default=64)
ap.add_argument("--bench", action="store_true")
args = ap.parse_args()

lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
host = ctypes.CDLL(os.path.abspath(args.libf12host))
P, I, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
host.f12_block_bytes.restype = U64
host.f12_block_bytes.argtypes = [I, I]
host.f12_encode.restype = ctypes.c_int64
host.f12_encode.argtypes = [P, I, I, P, P, U64, U64]
host.f12_decode.restype = I
host.f12_decode.argtypes = [P, I, I, P, U64, U64, P]
lib.stbl_gemv_f12_cols.restype = I
lib.stbl_gemv_bf16_cols.restype = I
dev = "cuda"
rng = random.Random(1123)
torch.manual_seed(1123)
bad = 0


# ---------------------------------------------------------------- the checkpoint's expert tensors (read only)
@functools.lru_cache(maxsize=None)
def tensor_at(name):
    """(shard path, data offset of the tensor, shape) from the index and the shard's header."""
    idx = json.load(open(os.path.join(args.ckpt, "model.safetensors.index.json")))["weight_map"]
    path = os.path.join(args.ckpt, idx[name])
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        h = json.loads(f.read(n))
    t = h[name]
    return path, 8 + n + t["data_offsets"][0], t["shape"]


def read_expert(name, e):
    path, off, shape = tensor_at(name)
    rows, k = shape[1], shape[2]
    nb = rows * k * 2
    fd = os.open(path, os.O_RDONLY)
    try:
        b = os.pread(fd, nb, off + e * nb)
        os.posix_fadvise(fd, off + e * nb, nb, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    assert len(b) == nb
    return np.frombuffer(b, dtype=np.uint16).reshape(rows, k).copy()


# ---------------------------------------------------------------- synthetic extremes
def bf(sign, ex, man):
    return ((sign.astype(np.uint32) << 15) | ((ex.astype(np.uint32) & 0xFF) << 7) | (man.astype(np.uint32) & 0x7F)).astype(np.uint16)


def synth(kind, rows, k):
    r = np.random.default_rng(len(kind) * 7 + rows)
    s, m = r.integers(0, 2, (rows, k)), r.integers(0, 128, (rows, k))
    if kind == "all exponents":
        return bf(s, r.integers(0, 256, (rows, k)), m)
    if kind == "one thread all escapes":
        ex = 120 + r.integers(0, 3, (rows, k))
        cols = (np.arange(k) % 32) // 4 == 3
        ex[:, cols] = 200 + r.integers(0, 50, (rows, cols.sum()))
        return bf(s, ex, m)
    w = bf(s, 120 + r.integers(0, 5, (rows, k)), m)  # zeros, -0, subnormals, Inf, NaN among them
    u = r.integers(0, 16, (rows, k))
    w[u == 0], w[u == 1], w[u == 3], w[u == 4], w[u == 6] = 0x0000, 0x8000, 0x7F80, 0xFF80, 0xFFFF
    w[u == 2] = r.integers(1, 128, (u == 2).sum()).astype(np.uint16)
    w[u == 5] = (0x7FC0 | r.integers(0, 64, (u == 5).sum())).astype(np.uint16)
    return w


# ---------------------------------------------------------------- one launch group
class Group:
    """Up to 16 matrices of one shape: BF16 on the GPU, their f12 blocks back to back, their escapes in one list."""

    def __init__(self, mats, names):
        global bad
        self.n, (self.rows, self.k) = len(mats), mats[0].shape
        rows, k = self.rows, self.k
        self.bb = host.f12_block_bytes(rows, k)
        blk = np.zeros(self.n * self.bb, dtype=np.uint8)
        escs, first = [], 0
        self.esc_rate = []
        for j, w in enumerate(mats):
            cap = rows * k
            e = np.empty(cap, dtype=np.uint16)
            got = host.f12_encode(w.ctypes.data, rows, k, blk.ctypes.data + j * self.bb, e.ctypes.data, cap, first)
            assert got >= 0, names[j]
            escs.append(e[:got])
            first += got
            self.esc_rate.append(got / (rows * k))
        esc = np.concatenate(escs) if first else np.zeros(1, dtype=np.uint16)
        dec = np.empty((rows, k), dtype=np.uint16)
        for j, w in enumerate(mats):  # the CPU decoder gives the bytes back
            ok = host.f12_decode(blk.ctypes.data + j * self.bb, rows, k, esc.ctypes.data, 0, max(first, 0), dec.ctypes.data) == 0
            if not ok or not np.array_equal(dec, w):
                print(f"  CPU decode of {names[j]} differs")
                bad += 1
        self.w = [torch.from_numpy(w.view(np.int16)).to(dev).view(torch.bfloat16) for w in mats]
        self.blk = torch.from_numpy(blk).to(dev)
        self.esc = torch.from_numpy(esc.view(np.int16)).to(dev)
        self.x = [[torch.randn(k, device=dev).bfloat16().float() for _ in range(8)] for _ in range(self.n)]
        self.ya = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(self.n)]
        self.yb = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(self.n)]
        n = self.n
        self.W = (P * n)(*[t.data_ptr() for t in self.w])
        self.B = (P * n)(*[self.blk.data_ptr() + j * self.bb for j in range(n)])
        self.X = (P * (n * 8))(*[self.x[j][c].data_ptr() for j in range(n) for c in range(8)])
        self.YA = (P * (n * 8))(*[self.ya[j][c].data_ptr() for j in range(n) for c in range(8)])
        self.YB = (P * (n * 8))(*[self.yb[j][c].data_ptr() for j in range(n) for c in range(8)])

    def bf16(self, cols, round_out=1):
        assert lib.stbl_gemv_bf16_cols(self.W, (I * self.n)(*cols), self.X, self.YA, I(self.n), I(self.rows), I(self.k), I(round_out), None) == 1

    def f12(self, cols, round_out=1):
        assert lib.stbl_gemv_f12_cols(self.B, (I * self.n)(*cols), self.X, self.YB, I(self.n), I(self.rows), I(self.k),
                                      P(self.esc.data_ptr()), I(round_out), None) == 1

    def check(self, what):
        global bad
        mixed = [rng.randrange(0, 9) for _ in range(self.n)]
        diff = []
        for cols, ro in [([1] * self.n, 1), ([2] * self.n, 1), ([4] * self.n, 1), ([8] * self.n, 1), (mixed, 1), (mixed, 0)]:
            for j in range(self.n):
                for c in range(8):
                    self.ya[j][c].fill_(1.0), self.yb[j][c].fill_(-1.0)
            self.bf16(cols, ro)
            self.f12(cols, ro)
            torch.cuda.synchronize()
            d = sum(int((self.ya[j][c].view(torch.int32) != self.yb[j][c].view(torch.int32)).sum()) for j in range(self.n) for c in range(cols[j]))
            diff.append(d)
        bad += sum(diff)
        er = self.esc_rate
        print(f"{what}: {self.n} x {self.rows} x {self.k}, escapes {min(er):.2e}..{max(er):.2e}; outputs differing at 1/2/4/8/mixed/"
              f"mixed unrounded columns: {'/'.join(map(str, diff))}")


def groups_of(name_fmt, layer, experts, what):
    for g0 in range(0, len(experts), 16):
        es = experts[g0:g0 + 16]
        nm = name_fmt.format(L=layer)
        mats = [read_expert(nm, e) for e in es]
        Group(mats, [f"{nm}[{e}]" for e in es]).check(f"{what} layer {layer} experts {es[0]}..{es[-1]}")


gu, dn = "model.layers.{L}.mlp.experts.gate_up_proj", "model.layers.{L}.mlp.experts.down_proj"
print(f"test_f12: STBL_PDL={os.environ.get('STBL_PDL', '(default on)')}")
for kind in ("all exponents", "one thread all escapes", "zeros, subnormals, Inf, NaN"):
    for rows, k in ((3072, 1536), (1536, 1536)):
        Group([synth(kind, rows, k) for _ in range(4)], [kind] * 4).check(f"synthetic {kind}")
for nm, what in ((gu, "gate_up"), (dn, "down")):
    groups_of(nm, 1, list(range(512)), what)
for nm, what in ((gu, "gate_up"), (dn, "down")):
    picks = sorted((rng.randrange(9, 42), rng.randrange(512)) for _ in range(args.normal))
    by = {}
    for L, e in picks:
        by.setdefault(L, []).append(e)
    for L, es in by.items():
        groups_of(nm, L, sorted(set(es)), what)


if args.bench:
    flush = torch.ones(24 << 20, device=dev)  # 96 MiB: more than the L2

    def cold(fn):
        ts = []
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(21):
            flush.sum()
            a.record()
            fn()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))
        return sorted(ts)[10]

    def bench(g, what):
        print(f"bench {what}: {g.n} x {g.rows} x {g.k}, escapes {np.mean(g.esc_rate):.2e}; ms BF16 / f12, f12 speed vs BF16")
        for nc in (1, 2, 4, 8):
            cols = [nc] * g.n
            tb, tf = cold(lambda: g.bf16(cols)), cold(lambda: g.f12(cols))
            print(f"  {nc} column(s): {tb:.4f} / {tf:.4f}  {tb / tf:.3f}x")

    bench(Group([read_expert(gu.format(L=L), e) for L, e in [(rng.randrange(9, 42), rng.randrange(512)) for _ in range(16)]], ["gu"] * 16),
          "gate_up, layers 9-41")
    bench(Group([read_expert(dn.format(L=L), e) for L, e in [(rng.randrange(9, 42), rng.randrange(512)) for _ in range(16)]], ["dn"] * 16),
          "down, layers 9-41")
    high = []
    for e in range(512):
        if len(high) == 16:
            break
        w = read_expert(dn.format(L=1), e)
        ex = ((w >> 7) & 0xFF).astype(np.int64)
        h = np.apply_along_axis(lambda r: np.bincount(r, minlength=256), 1, ex)
        cs = np.cumsum(np.pad(h, ((0, 0), (1, 0))), axis=1)
        cover = (cs[:, 15:] - cs[:, :-15]).max(axis=1).sum()
        if 1 - cover / w.size > 1e-3:
            high.append(w)
    bench(Group(high, ["dn1"] * len(high)), "down, layer 1, escapes > 1e-3")

print(f"test_f12: {'all outputs the same (bit for bit)' if bad == 0 else f'{bad} DIFFER'}")
raise SystemExit(1 if bad else 0)
