"""Qwen3.8-Flash-Next's official BF16 checkpoint: the routed experts' kernels on the GPU (models/qwen4_exp/kq_bf16.h), bit for bit.

  1. BF16 against the one-column reference: stbl_qw_expert_bf16_gemv (gate_up [1280][2560] through the core's stbl_gemv_bf16_cols,
     down [2560][640] through kernels_bf16x.cu's tail kernel) against the core's stbl_gemv_bf16 on each column alone;
  2. f12 against BF16: stbl_qw_expert_f12_gemv on f12 format-2 blocks (core/f12_format.h, encoded here by the converter's encoder)
     against stbl_qw_expert_bf16_gemv on the same matrices;
each on launches of up to 16 matrices with 1, 2, 4, 8 columns and a mixed set (0 to 8), outputs rounded to BF16 (as the experts)
and once not. Matrices: synthetic (Gaussian like the weights, all exponents, a thread with many escapes, zeros / -0 / subnormals /
Inf / NaN; at k = 2560 thread 6 with exactly 255 escapes a row (its count byte's top) and thread 7, whose count is not stored, with
300; at k % 512 = 128 every value of the 128-value tail escaped; one group with its escape list starting at 123,456,789) at the real
shapes and at small ones (rows 4, 12, 20: a block's rows past the end; k 640, 1152, 2560, 4224); the real
experts of layer 0 (all 512, both matrices), N random experts of the other main layers and of the MTP layer (each also decoded
back on the CPU). A real matrix the encoder refuses (a row's thread over 255 escapes) is counted as a failure: the converter would
refuse the model. 3. the experts' SwiGLU (the core's stbl_swiglu2_bf16, limit 0) against torch's silu(gate) * up on BF16 tensors.
4. the routed sum (experts_bf16.cu qw_bf16_sum: the core's stbl_moe_sum_wx, 4 accumulators, flags 3, terms in rank order) against
Transformers' grouped_mm sum, (rows * weights.bfloat16().unsqueeze(-1)).sum(dim=1).to(bf16) + shared, at 10 experts and 1 / 5 / 8 / 300 tokens;
then on terms that cancel (each output: +X and -X at two random ranks, X 2^0 .. 2^5, the other eight 2^-24 .. 2^-14, weights 1),
where the order of the fp32 additions shows: 1, 2, 4 and 8 accumulators (term t into t % lanes, then in order) give pairwise
different sums on the CPU first (else the input could not tell them apart), then each on the GPU against torch: exactly one count
may equal torch's sum, and it must be the experts' 4 (experts_bf16.cu kQwSumLanes).
--bench: 16 matrices a launch, the weights cold (evict-first reads of another buffer between launches), median of 21, BF16 against
f12 at 1 / 2 / 4 / 8 columns for gate_up and down.
The official shards are only read (each read dropped from the page cache after it). The encoder: a small shared library built from
core/f12_format.h into --work (default: a new temporary directory) with the host compiler.

usage: test_qwen_bf16.py CKPT [--normal N] [--bench] [--work DIR]     exit 0 when every output is the same
(the library: STBL_QWBF_LIB, default libstbl.so next to this file; a library of kernels_bf16x.cu, kernels_f12q.cu and the core's
ops/expert_bf16.cu, gemv_bf16.cu, swiglu_bf16.cu, moe_sum_w.cu does)
"""
import argparse
import ctypes
import functools
import json
import os
import random
import subprocess
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--normal", type=int, default=64)
ap.add_argument("--bench", action="store_true")
ap.add_argument("--work")
args = ap.parse_args()

HOST_SRC = r"""
#include <stdint.h>
#include <string.h>
#include <vector>
#include "core/f12_format.h"
extern "C" {
uint64_t f12_block_bytes2(int rows, int k) { return f12::version_of(rows, k) ? f12::block_bytes(rows, k) : 0; }
int64_t f12_encode(const uint16_t *w, int rows, int k, uint8_t *blk, uint16_t *esc, uint64_t cap, uint64_t esc_first) {
    std::vector<uint16_t> e;
    if (!f12::encode(w, rows, k, blk, e, esc_first) || e.size() > cap) return -1;
    memcpy(esc, e.data(), e.size() * 2);
    return (int64_t)e.size();
}
int f12_decode(const uint8_t *blk, int rows, int k, const uint16_t *esc, uint64_t esc_first, uint64_t esc_n, uint16_t *out) {
    return f12::decode(blk, rows, k, esc, esc_first, esc_n, out) ? 0 : -1;
}
}
"""
work = args.work or tempfile.mkdtemp(prefix="qwen-bf16-test-")
os.makedirs(work, exist_ok=True)
with open(os.path.join(work, "f12host2.cpp"), "w") as f:
    f.write(HOST_SRC)
hostlib = os.path.join(work, "libf12host2.so")
subprocess.run(["c++", "-O2", "-std=c++17", "-shared", "-fPIC", "-I", HERE, os.path.join(work, "f12host2.cpp"), "-o", hostlib], check=True)

lib = ctypes.CDLL(os.environ.get("STBL_QWBF_LIB") or os.path.join(HERE, "libstbl.so"))
host = ctypes.CDLL(hostlib)
P, I, U64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
host.f12_block_bytes2.restype = U64
host.f12_block_bytes2.argtypes = [I, I]
host.f12_encode.restype = ctypes.c_int64
host.f12_encode.argtypes = [P, I, I, P, P, U64, U64]
host.f12_decode.restype = I
host.f12_decode.argtypes = [P, I, I, P, U64, U64, P]
lib.stbl_qw_expert_bf16_gemv.restype = I
lib.stbl_qw_expert_f12_gemv.restype = I
dev = "cuda"
rng = random.Random(1202)
torch.manual_seed(1202)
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


# ---------------------------------------------------------------- synthetic matrices
def bf(sign, ex, man):
    return ((sign.astype(np.uint32) << 15) | ((ex.astype(np.uint32) & 0xFF) << 7) | (man.astype(np.uint32) & 0x7F)).astype(np.uint16)


def synth(kind, rows, k, seed):
    r = np.random.default_rng(seed)
    s, m = r.integers(0, 2, (rows, k)), r.integers(0, 128, (rows, k))
    if kind == "gauss":
        return (torch.from_numpy(r.normal(0, 0.02, (rows, k)).astype(np.float32)).bfloat16().view(torch.int16).numpy().view(np.uint16))
    if kind == "all exponents":  # a thread of a row then has about k / 8 escapes: only shapes whose k / 8 <= 255
        return bf(s, r.integers(0, 256, (rows, k)), m)
    if kind == "255 and 300 escapes":  # thread 6 exactly 255 escapes a row (the count byte's top), thread 7 (no count) 300; k 2560
        ex = 120 + r.integers(0, 3, (rows, k))
        thr = (np.arange(k) % 32) // 4
        for j, n in ((6, 255), (7, 300)):
            cols = np.nonzero(thr == j)[0]
            for i in range(rows):
                pick = r.choice(cols, n, replace=False)
                ex[i, pick] = 200 + r.integers(0, 50, n)
        return bf(s, ex, m)
    if kind == "tail escapes":  # every value of the 128-value tail (k % 512 = 128) escaped
        ex = 120 + r.integers(0, 3, (rows, k))
        t0 = k // 512 * 512
        ex[:, t0:] = 200 + r.integers(0, 50, (rows, k - t0))
        return bf(s, ex, m)
    if kind == "many escapes":  # thread 3 escapes in every other block of 32 (k / 16 a row: 160 at k = 2560)
        ex = 120 + r.integers(0, 3, (rows, k))
        c = np.arange(k)
        cols = ((c % 32) // 4 == 3) & ((c // 32) % 2 == 0)
        ex[:, cols] = 200 + r.integers(0, 50, (rows, int(cols.sum())))
        return bf(s, ex, m)
    w = bf(s, 120 + r.integers(0, 5, (rows, k)), m)  # zeros, -0, subnormals, Inf, NaN among them (an eighth: within 255 a thread)
    u = r.integers(0, 64, (rows, k))
    w[u == 0], w[u == 1], w[u == 3], w[u == 4], w[u == 6] = 0x0000, 0x8000, 0x7F80, 0xFF80, 0xFFFF
    w[u == 2] = r.integers(1, 128, int((u == 2).sum())).astype(np.uint16)
    w[u == 5] = (0x7FC0 | r.integers(0, 64, int((u == 5).sum()))).astype(np.uint16)
    return w


# ---------------------------------------------------------------- one launch group
class Group:
    """Up to 16 matrices of one shape: BF16 on the GPU, their f12 blocks back to back, their escapes in one list."""

    def __init__(self, mats, names, first0=0):
        """first0: the escape list's first index (the row records count from it; the device list holds first0 unused entries)."""
        global bad
        self.n, (self.rows, self.k) = len(mats), mats[0].shape
        rows, k = self.rows, self.k
        self.bb = host.f12_block_bytes2(rows, k)
        assert self.bb, (rows, k)
        blk = np.zeros(self.n * self.bb, dtype=np.uint8)
        escs, first = [], 0
        self.esc_rate, self.refused = [], 0
        for j, w in enumerate(mats):
            cap = rows * k
            e = np.empty(cap, dtype=np.uint16)
            got = host.f12_encode(w.ctypes.data, rows, k, blk.ctypes.data + j * self.bb, e.ctypes.data, cap, first0 + first)
            if got < 0:  # a row's thread over 255 escapes: the converter would refuse this matrix
                print(f"  the encoder refuses {names[j]}")
                self.refused += 1
                bad += 1
                got = 0
            escs.append(e[:got])
            first += got
            self.esc_rate.append(got / (rows * k))
        esc = np.concatenate(escs) if first else np.zeros(1, dtype=np.uint16)
        dec = np.empty((rows, k), dtype=np.uint16)
        for j, w in enumerate(mats):  # the CPU decoder gives the bytes back
            ok = host.f12_decode(blk.ctypes.data + j * self.bb, rows, k, esc.ctypes.data, first0, max(first, 0), dec.ctypes.data) == 0
            if not self.refused and (not ok or not np.array_equal(dec, w)):
                print(f"  CPU decode of {names[j]} differs")
                bad += 1
        self.w = [torch.from_numpy(w.view(np.int16)).to(dev).view(torch.bfloat16) for w in mats]
        self.blk = torch.from_numpy(blk).to(dev)
        self.esc = torch.zeros(first0 + len(esc), dtype=torch.int16, device=dev)
        self.esc[first0:] = torch.from_numpy(esc.view(np.int16)).to(dev)
        self.x = [[torch.randn(k, device=dev).bfloat16().float() for _ in range(8)] for _ in range(self.n)]
        self.yr = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(self.n)]  # the one-column reference
        self.ya = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(self.n)]
        self.yb = [[torch.empty(rows, device=dev) for _ in range(8)] for _ in range(self.n)]
        n = self.n
        self.W = (P * n)(*[t.data_ptr() for t in self.w])
        self.B = (P * n)(*[self.blk.data_ptr() + j * self.bb for j in range(n)])
        self.X = (P * (n * 8))(*[self.x[j][c].data_ptr() for j in range(n) for c in range(8)])
        self.YA = (P * (n * 8))(*[self.ya[j][c].data_ptr() for j in range(n) for c in range(8)])
        self.YB = (P * (n * 8))(*[self.yb[j][c].data_ptr() for j in range(n) for c in range(8)])

    def bf16(self, cols, ro=1):
        assert lib.stbl_qw_expert_bf16_gemv(self.W, (I * self.n)(*cols), self.X, self.YA, I(self.n), I(self.rows), I(self.k), I(ro), None) == 1

    def f12(self, cols, ro=1):
        assert lib.stbl_qw_expert_f12_gemv(self.B, (I * self.n)(*cols), self.X, self.YB, I(self.n), I(self.rows), I(self.k),
                                           P(self.esc.data_ptr()), I(ro), None) == 1

    def ref(self, cols, ro):
        for j in range(self.n):
            for c in range(cols[j]):
                lib.stbl_gemv_bf16(P(self.yr[j][c].data_ptr()), P(self.w[j].data_ptr()), P(self.x[j][c].data_ptr()), I(self.rows), I(self.k),
                                   I(ro), I(0), None)

    def check(self, what):
        global bad
        mixed = [rng.randrange(0, 9) for _ in range(self.n)]
        d_ref, d_f12 = [], []
        for cols, ro in [([1] * self.n, 1), ([2] * self.n, 1), ([4] * self.n, 1), ([8] * self.n, 1), (mixed, 1), (mixed, 0)]:
            for j in range(self.n):
                for c in range(8):
                    self.yr[j][c].fill_(2.0), self.ya[j][c].fill_(1.0), self.yb[j][c].fill_(-1.0)
            self.ref(cols, ro)
            self.bf16(cols, ro)
            self.f12(cols, ro)
            torch.cuda.synchronize()
            iv = lambda t: t.view(torch.int32)
            d_ref.append(sum(int((iv(self.yr[j][c]) != iv(self.ya[j][c])).sum()) for j in range(self.n) for c in range(cols[j])))
            d_f12.append(sum(int((iv(self.ya[j][c]) != iv(self.yb[j][c])).sum()) for j in range(self.n) for c in range(cols[j])))
        bad += sum(d_ref) + (0 if self.refused else sum(d_f12))
        er = self.esc_rate
        print(f"{what}: {self.n} x {self.rows} x {self.k}, escapes {min(er):.2e}..{max(er):.2e}; differing at 1/2/4/8/mixed/mixed "
              f"unrounded columns: BF16 vs one column {'/'.join(map(str, d_ref))}; f12 vs BF16 "
              f"{'/'.join(map(str, d_f12)) if not self.refused else '(refused, not compared)'}")


gu = "model.language_model.layers.{L}.mlp.experts.gate_up_proj"
dn = "model.language_model.layers.{L}.mlp.experts.down_proj"
mgu, mdn = "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"


def groups_of(name, experts, what):
    for g0 in range(0, len(experts), 16):
        es = experts[g0:g0 + 16]
        Group([read_expert(name, e) for e in es], [f"{name}[{e}]" for e in es]).check(f"{what} experts {es[0]}..{es[-1]}")


print(f"test_qwen_bf16: STBL_PDL={os.environ.get('STBL_PDL', '(default on)')}")
seed = 0
for kind in ("gauss", "many escapes", "specials", "all exponents", "255 and 300 escapes", "tail escapes"):
    for rows, k in ((1280, 2560), (2560, 640), (4, 640), (12, 1152), (20, 2560), (12, 4224), (20, 640)):
        if (kind == "all exponents" and k // 8 > 255) or (kind == "many escapes" and k // 16 > 255):
            continue  # a row's thread would have over 255 escapes: refused, by design (f12v2_check covers the refusal)
        if (kind == "255 and 300 escapes" and k != 2560) or (kind == "tail escapes" and k % 512 != 128):
            continue
        seed += 1
        Group([synth(kind, rows, k, seed * 16 + i) for i in range(4)], [f"{kind} {rows} x {k}"] * 4).check(f"synthetic {kind}")
seed += 1  # the escape list from a large index (the converter's lists of a whole model reach tens of millions)
Group([synth("many escapes", 1280, 2560, seed * 16 + i) for i in range(4)], ["many escapes, list from 123456789"] * 4,
      first0=123456789).check("synthetic many escapes, the escape list from 123,456,789")
for nm, what in ((gu.format(L=0), "gate_up layer 0"), (dn.format(L=0), "down layer 0")):
    groups_of(nm, list(range(512)), what)
for nm, what in ((gu, "gate_up"), (dn, "down")):
    by = {}
    for L, e in sorted((rng.randrange(1, 48), rng.randrange(512)) for _ in range(args.normal)):
        by.setdefault(L, []).append(e)
    for L, es in by.items():
        groups_of(nm.format(L=L), sorted(set(es)), f"{what} layer {L}")
for nm, what in ((mgu, "gate_up MTP"), (mdn, "down MTP")):
    groups_of(nm, sorted(rng.sample(range(512), 32)), what)

# the experts' SwiGLU against torch on BF16 tensors (silu(gate) * up: modeling_qwen4_exp.py Qwen4ExpTextExperts.forward)
cnt, inter = 300, 640
gu_t = (torch.randn(cnt, 2 * inter, device=dev) * 4).bfloat16()
gu_t[0, :16] = torch.tensor([0.0, -0.0, 88.0, -88.0, 100.0, -100.0, 1e-30, -1e-30, 3e38, -3e38, 0.5, -0.5, 20.0, -20.0, 90.0, -90.0]).bfloat16()
mid, gu_f = torch.empty(cnt, inter, device=dev), gu_t.float().contiguous()
lib.stbl_swiglu2_bf16(P(mid.data_ptr()), P(gu_f.data_ptr()), I(cnt), I(inter), ctypes.c_float(0.0), None)
g_t, u_t = gu_t.chunk(2, dim=-1)
want = (torch.nn.functional.silu(g_t) * u_t).float()
torch.cuda.synchronize()
d_act = int((mid.view(torch.int32) != want.view(torch.int32)).sum())
bad += d_act
print(f"SwiGLU: {cnt} x {inter} against torch silu(gate) * up in BF16: {d_act} differ")

# the routed sum against Transformers' grouped_mm _weighted_sum (integrations/moe.py:122-148) and the MoE block's add (:1107)
for ntok in (1, 5, 8, 300):
    K, D = 10, 2560
    rows = (torch.randn(ntok, K, D, device=dev) * 0.05).bfloat16()
    w32 = torch.softmax(torch.randn(ntok, K) * 2, dim=-1).float().contiguous()
    shared = (torch.randn(ntok, D, device=dev) * 0.05).bfloat16()
    want = ((rows * w32.to(dev).bfloat16().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16) + shared).float()
    eo, sh, out = rows.float().contiguous(), shared.float().contiguous(), torch.empty(ntok, D, device=dev)
    rk = np.tile(np.arange(K, dtype=np.int32), ntok)
    w_h = w32.numpy().astype(np.float32)
    lib.stbl_moe_sum_wx(P(out.data_ptr()), P(eo.data_ptr()), None, P(sh.data_ptr()), P(w_h.ctypes.data), P(rk.ctypes.data), I(ntok), I(K), I(D),
                        I(4), I(3), None)
    torch.cuda.synchronize()
    d_sum = int((out.view(torch.int32) != want.view(torch.int32)).sum())
    bad += d_sum
    print(f"routed sum: {ntok} tokens x {K} experts against Transformers' grouped_mm sum: {d_sum} differ")

# terms that cancel: the fp32 additions' order shows (see the file's head, 4.)
def bfr(a):  # fp32 -> fp32 holding the BF16 value (round to nearest even; finite values)
    u = a.astype(np.float32).view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def lanes_sum(terms, lanes):  # terms [n][K][D] fp32: term t into accumulator t % lanes, then the accumulators in order
    acc = [np.zeros(terms.shape[::2], np.float32) for _ in range(lanes)]
    for t in range(terms.shape[1]):
        acc[t % lanes] = acc[t % lanes] + terms[:, t]
    v = acc[0]
    for x in acc[1:]:
        v = v + x
    return v


rc_ = np.random.default_rng(1203)
ntok, K, D = 300, 10, 2560
mag = lambda lo, hi, shape: np.ldexp(1.0 + rc_.integers(0, 128, shape) / 128.0, rc_.integers(lo, hi + 1, shape)).astype(np.float32)
terms = mag(-24, -14, (ntok, K, D)) * np.where(rc_.integers(0, 2, (ntok, K, D)) == 1, -1, 1).astype(np.float32)
a_r = rc_.integers(0, K, (ntok, D))
b_r = (a_r + rc_.integers(1, K, (ntok, D))) % K
big = mag(0, 5, (ntok, D))
ti, di = np.meshgrid(np.arange(ntok), np.arange(D), indexing="ij")
terms[ti, a_r, di], terms[ti, b_r, di] = big, -big
model = {L: bfr(lanes_sum(terms, L)) for L in (1, 2, 4, 8)}
pair_min = min(int((model[x].view(np.uint32) != model[y].view(np.uint32)).sum()) for x in model for y in model if x < y)
rows = torch.from_numpy(terms).to(dev).bfloat16()
shared = torch.zeros(ntok, D, device=dev).bfloat16()
want = ((rows * torch.ones(ntok, K, device=dev).bfloat16().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16) + shared).float()
eo, sh = rows.float().contiguous(), shared.float().contiguous()
rk = np.tile(np.arange(K, dtype=np.int32), ntok)
w_h = np.ones((ntok, K), np.float32)
d_torch, d_model = {}, {}
for L in (1, 2, 4, 8):
    out = torch.empty(ntok, D, device=dev)
    lib.stbl_moe_sum_wx(P(out.data_ptr()), P(eo.data_ptr()), None, P(sh.data_ptr()), P(w_h.ctypes.data), P(rk.ctypes.data), I(ntok), I(K), I(D),
                        I(L), I(3), None)
    torch.cuda.synchronize()
    d_torch[L] = int((out.view(torch.int32) != want.view(torch.int32)).sum())
    d_model[L] = int((out.cpu().numpy().view(np.uint32) != model[L].view(np.uint32)).sum())
match = [L for L in d_torch if d_torch[L] == 0]
lanes_ok = pair_min > 0 and match == [4] and set(d_model.values()) == {0}
bad += not lanes_ok
print(f"routed sum lanes: {ntok} x {K} x {D} cancelling terms; the CPU models of 1/2/4/8 accumulators differ pairwise at >= {pair_min} "
      f"(inputs discriminate: {'yes' if pair_min > 0 else 'NO'}); GPU vs CPU model {'/'.join(str(d_model[L]) for L in d_model)}; "
      f"GPU vs torch {'/'.join(str(d_torch[L]) for L in d_torch)}; torch matches {','.join(map(str, match)) or 'none'} "
      f"(the experts use 4): {'ok' if lanes_ok else 'FAIL'}")


if args.bench:
    flush = torch.ones(24 << 20, device=dev)  # 96 MiB: more than the L2

    def cold(fn):
        ts = []
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(21):
            flush.add_(0.0)  # rewrites only its own buffer (the activations stay as the kernels left them)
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

    for nm, what in ((gu, "gate_up"), (dn, "down")):
        picks = [(rng.randrange(1, 48), rng.randrange(512)) for _ in range(16)]
        bench(Group([read_expert(nm.format(L=L), e) for L, e in picks], [nm] * 16), f"{what}, layers 1-47")

print(f"test_qwen_bf16: {'all outputs the same (bit for bit)' if bad == 0 else f'{bad} DIFFER'}")
raise SystemExit(1 if bad else 0)
