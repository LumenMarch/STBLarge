"""Qwen3.8-Flash-Next's routing on the GPU (models/qwen4_exp/kernels_route.cu, stbl_qw_route_topk) against the routing the
forward does now: ops/router_softmax.cu's softmax (stbl_rs_take on a stream set by stbl_router_softmax_set), the scores to the
host, the host's top k, sum and weights and the (position, expert) list (test_qwen_route_ref.cpp: core/moe_sched.cu top_k,
core/router.h route_sum / route_weight, moe()'s routed_all and run_set order). Counted, bit for bit: the scores, the ids, the
weights and the list (U, the experts, their first pairs, the pairs), for the vLLM build's two softmax variants (<= 128 rows:
Triton; more: the CUDA topk_softmax; the list only up to 8 rows) and Transformers' torch softmax, on random rows (100,000 rows in
calls of 8, 20,000 in calls of 1 .. 8), ties (equal logits, a few distinct values, scores underflowing to 0, +0 / -0), extremes,
a selection bias and another scale. Reported, not counted: each call's GPU time (CUDA events, 1 .. 8 rows).
usage: test_qwen_route.py   (STBL_QW_ROUTE_LIB: the library with kernels_route.cu, ops/router_softmax.cu and
       test_qwen_route_ref.cpp; seconds to a minute, under 1 GB)
"""
import contextlib
import ctypes
import os
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.environ.get("STBL_QW_ROUTE_LIB") or os.path.join(HERE, "libqwroute.so"))
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
E, K = 512, 10
EPL = lambda l: l + 1
EXP = lambda e: e << 4
NORM = lambda k: k << 6
GROUPED = 256
TORCH, TRITON, CUDA = EPL(0), EPL(2) | EXP(2) | NORM(3) | GROUPED, EPL(3) | NORM(1)  # kernels.h STBL_RS_*
ROWS, KMAX = 8, 16  # kq_route.h kQwRtRows, kQwRtK
UE, OFF = 1, 1 + ROWS * KMAX
PAIRS = OFF + ROWS * KMAX + 1
LIST = PAIRS + ROWS * KMAX
lib.stbl_qw_route_topk.argtypes = [P, P, P, I, I, I, F, I, P, P, P, P]
lib.stbl_qw_route_ref.argtypes = [P, P, I, I, I, F, P, P, P]
lib.stbl_router_softmax_set.argtypes = [P, I, I]
lib.stbl_rs_take.argtypes = [P, P, I, P]
torch.manual_seed(0)
gen = np.random.default_rng(0)
tot = {"scores": [0, 0], "ids": [0, 0], "weights": [0, 0], "list": [0, 0]}
fails = []
SECTION_ERRORS = []


@contextlib.contextmanager
def section(name):  # one section raising prints its traceback and "SECTION <name> ERROR"; the sections after it still run
    try:
        yield
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print(f"SECTION {name} ERROR", flush=True)
        SECTION_ERRORS.append(name)


def ptr(t):
    return None if t is None else P(t.data_ptr())


def nptr(a):
    return None if a is None else a.ctypes.data_as(P)


def case(name, logits, variant, bias=None, scale=1.0):
    rows = logits.shape[0]
    logits = logits.float().contiguous().cuda()
    # the forward's path now: the softmax hook, then the host
    lib.stbl_router_softmax_set(None, E, variant)
    h_ref = torch.empty_like(logits)
    if lib.stbl_rs_take(ptr(h_ref), ptr(logits), rows * E, None) != 1:
        raise RuntimeError(f"{name}: stbl_rs_take did not take the stream")
    torch.cuda.synchronize()
    sc = np.ascontiguousarray(h_ref.cpu().numpy())
    bias_h = None if bias is None else np.ascontiguousarray(bias.cpu().numpy().astype(np.float32))
    ids_r, w_r, l_r = np.zeros((rows, K), np.int32), np.zeros((rows, K), np.float32), np.full(LIST, -7, np.int32)
    lib.stbl_qw_route_ref(nptr(sc), nptr(bias_h), rows, E, K, F(scale), nptr(ids_r), nptr(w_r), nptr(l_r))
    # the new kernel
    h = torch.empty_like(logits)
    ids = torch.full((rows, K), -7, dtype=torch.int32, device="cuda")
    w = torch.full((rows, K), -7.0, device="cuda")
    lst = torch.full((LIST,), -7, dtype=torch.int32, device="cuda")
    bd = None if bias is None else bias.float().contiguous().cuda()
    if lib.stbl_qw_route_topk(ptr(logits), ptr(h), ptr(bd), rows, E, K, F(scale), variant, ptr(ids), ptr(w), ptr(lst), None) != 0:
        raise RuntimeError(f"{name}: stbl_qw_route_topk refused its arguments")
    torch.cuda.synchronize()
    d = {}
    d["scores"] = (int((h.cpu().numpy().view(np.int32) != sc.view(np.int32)).sum()), sc.size)
    d["ids"] = (int((ids.cpu().numpy() != ids_r).sum()), ids_r.size)
    d["weights"] = (int((w.cpu().numpy().view(np.int32) != w_r.view(np.int32)).sum()), w_r.size)
    lg = lst.cpu().numpy()
    if l_r[0] < 0:
        d["list"] = (int(lg[0] != -1), 1)
    else:
        U, Pn = int(l_r[0]), rows * K
        sl = np.r_[0, UE + np.arange(U), OFF + np.arange(U + 1), PAIRS + np.arange(Pn)]
        d["list"] = (int((lg[sl] != l_r[sl]).sum()), sl.size)
    for k, (bad, n) in d.items():
        tot[k][0] += bad
        tot[k][1] += n
        if bad:
            fails.append(f"{name}: {k} {bad} of {n} differ")
    return d


def report(label, before):
    print(f"{label}: " + ", ".join(f"{k} {tot[k][0] - before[k][0]} of {tot[k][1] - before[k][1]} differ" for k in tot))


def snap():
    return {k: list(v) for k, v in tot.items()}


vname = {TRITON: "Triton", CUDA: "CUDA", TORCH: "torch"}
# random rows: every row count, the three variants (the list up to 8 rows)
with section("random rows"):
    s0 = snap()
    for v in (TRITON, TORCH):
        for r in list(range(1, 9)) + [9, 64, 128]:
            case(f"random {vname[v]} rows {r}", torch.randn(r, E) * 3, v)
    for r in (129, 300):
        case(f"random CUDA rows {r}", torch.randn(r, E) * 3, CUDA)
    report("random rows (1 .. 8, 9, 64, 128; CUDA 129, 300)", s0)
# ties and extremes
with section("ties and extremes"):
    s0 = snap()
    for v in (TRITON, CUDA, TORCH):
        for r in (1, 5, 8):
            case(f"equal logits {vname[v]} {r}", torch.full((r, E), 0.75), v)
            case(f"few values {vname[v]} {r}", torch.randint(-3, 4, (r, E)).float(), v)
            big = torch.full((r, E), -100.0)
            big[torch.arange(r), torch.randint(0, E, (r,))] = 100.0  # one score 1, the rest 0 (ties at 0)
            case(f"underflow {vname[v]} {r}", big, v)
            z = torch.zeros(r, E)
            z[torch.rand(r, E) < 0.5] = -0.0
            case(f"+0 / -0 {vname[v]} {r}", z, v)
            x = torch.randn(r, E)
            x[torch.rand(r, E) < 0.1] = 65504.0
            x[torch.rand(r, E) < 0.1] = -1e30
            case(f"extremes {vname[v]} {r}", x, v)
    report("ties and extremes", s0)
# a selection bias (zeros as the checkpoint's layers keep it; small values), another scale
with section("bias and scale"):
    s0 = snap()
    for r in (1, 3, 8):
        case(f"zero bias {r}", torch.randn(r, E) * 3, TRITON, bias=torch.zeros(E))
        case(f"bias {r}", torch.randn(r, E) * 3, TRITON, bias=torch.randn(E) * 1e-3)
        case(f"scale 2.5 {r}", torch.randn(r, E) * 3, TRITON, scale=2.5)
    report("bias and scale", s0)
# many rows
with section("bulk"):
    s0 = snap()
    t0 = time.time()
    x = torch.randn(100000, E) * 4
    for i in range(0, 100000, 8):
        case(f"bulk 8 rows at {i}", x[i:i + 8], TRITON)
    done = 0
    while done < 20000:
        r = int(gen.integers(1, 9))
        case(f"bulk {r} rows at {done}", torch.randn(r, E) * float(gen.choice([0.5, 2.0, 8.0])), TRITON)
        done += r
    report(f"bulk: 100,000 rows in calls of 8, 20,000 in calls of 1 .. 8 ({time.time() - t0:.0f} s)", s0)
# timing (reported only)
with section("timing"):
    lib.stbl_router_softmax_set(None, E, TRITON)
    for r in (1, 4, 8):
        lg = torch.randn(r, E, device="cuda")
        h, ids, w = torch.empty_like(lg), torch.empty((r, K), dtype=torch.int32, device="cuda"), torch.empty((r, K), device="cuda")
        lst = torch.empty(LIST, dtype=torch.int32, device="cuda")
        out = []
        for f in ("route", "softmax"):
            for _ in range(20):
                lib.stbl_qw_route_topk(ptr(lg), ptr(h), None, r, E, K, F(1.0), TRITON, ptr(ids), ptr(w), ptr(lst), None)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(200):
                if f == "route":
                    lib.stbl_qw_route_topk(ptr(lg), ptr(h), None, r, E, K, F(1.0), TRITON, ptr(ids), ptr(w), ptr(lst), None)
                else:
                    lib.stbl_rs_take(ptr(h), ptr(lg), r * E, None)
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) / 200 * 1000)
        print(f"time (reported only): {r} rows: stbl_qw_route_topk {out[0]:.1f} us a call, the softmax alone {out[1]:.1f} us (back to back, 200 calls)")
    lib.stbl_router_softmax_set(None, E, 0)
print("total: " + ", ".join(f"{k} {v[0]} of {v[1]} differ" for k, v in tot.items()))
for f in fails[:20]:
    print("  " + f)
print("sections that raised:", ", ".join(SECTION_ERRORS) or "none")
sys.exit(1 if fails or SECTION_ERRORS else 0)
