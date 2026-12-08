"""Qwen3.8-Flash-Next's 4-bit checkpoint, the routed experts' launch forms (models/qwen4_exp/kernels_nvfp4.cu, kernels_w4a16.cu) on the
GPU, no model loaded: every new form against the form it replaces, byte for byte (counted):
- kQwXPre (STBL_QW_X_PREREAD): stbl_qw_nvfp4_gemv_x / stbl_qw_w4a16_gemv_x with the first weight lines prefetched = without (FC1, FC2;
  16 matrices of 1 .. 8 columns, and all-1 / all-8 columns);
- kQwXSwiglu (STBL_QW_X_FUSE): FC2 on the FC1 rows with the SwiGLU in the kernel = stbl_qw_nvfp4_act2 then FC2 on its rows (with and
  without kQwXPre), on FC1 rows with zeros, negative zeros, large and tiny magnitudes and values whose exp overflows;
- the layer schedule (STBL_QW_X_SCHED): a layer's experts as the core launches them (8 experts a batch: FC1, act2 by 16 pairs, FC2)
  = every FC1 then every FC2 with the SwiGLU, 16 matrices a launch, each batch's FC1 rows moved to rows of their own: the outputs of
  every (position, rank) pair, for the routings of n = 1, 3, 5, 8 positions (10 experts a position);
reported, not counted: each form's time for those layers (CUDA events, the median of alternating runs) and its kernel launches.
usage: test_qwen_xeng.py [--json OUT] [--no-speed]   (the library: STBL_QWNV_LIB, default libstbl.so next to this file)
"""
import argparse
import ctypes
import json
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_qwen_nvfp4 as T  # noqa: E402  the library, the slots and the report

lib, P, I, dev = T.lib, T.P, T.I, T.dev
PRE, SW = 1, 2  # kq_nvfp4.h kQwXPre, kQwXSwiglu
for f in (lib.stbl_qw_nvfp4_gemv_x, lib.stbl_qw_w4a16_gemv_x):
    f.restype = None
SECTION_ERRORS = []


def gemv_x(fn, flags, slots, cols, xs, fc2, ys=None):
    """As T.gemv with the flags entry: slots[j] with cols[j] columns xs[j][c]; 16 matrices a launch. Returns ys[j][c]."""
    rows, k = (2560, 640) if fc2 else (1280, 2560)
    if ys is None:
        ys = [[torch.full((rows,), float("nan"), device=dev) for _ in range(cols[j])] for j in range(len(slots))]
    launches = 0
    for j0 in range(0, len(slots), 16):
        js = range(j0, min(len(slots), j0 + 16))
        w = [P(slots[j].data_ptr() + (T.FC2 if fc2 else 0)) for j in js]
        xa, ya = [], []
        for j in js:
            for c in range(8):
                xa.append(xs[j][min(c, cols[j] - 1)]), ya.append(ys[j][min(c, cols[j] - 1)])
        fn((P * len(w))(*w), (I * len(w))(*[cols[j] for j in js]), T.ptrs(xa), T.ptrs(ya), I(len(w)), I(rows), I(k), I(flags), None)
        launches += 1
    return ys, launches


def edge_rows(n, k, gu=False):
    """n input rows of k: BF16 values (fp32 FC1 values when gu), with zero blocks, negative zeros, large and tiny magnitudes."""
    x = torch.randn(n, k, device=dev) * torch.exp(torch.randn(n, k // 16, 1, device=dev) * 2).repeat_interleave(16, -1).reshape(n, k)
    x[0, :16] = 0
    x[0, 16:32] = -0.0
    if n > 1:
        x[1, :16] = 3e4
        x[1, 16:32] = -1e-30
    if n > 2:
        x[2, :16] = -200.0  # gate: exp(200) overflows to inf in exp_fast, rcp(inf) = 0
        x[2, 16:20] = 88.0
    return x if gu else T.bf(x)


def section_pre():
    for name, fn, w4 in (("nvfp4", lib.stbl_qw_nvfp4_gemv_x, False), ("w4a16", lib.stbl_qw_w4a16_gemv_x, True)):
        slots = [T.random_slot(w4) for _ in range(16)]
        for pattern, cols in (("1..8", [1 + j % 8 for j in range(16)]), ("all 1", [1] * 16), ("all 8", [8] * 16)):
            for fc2, k in ((False, 2560), (True, 640)):
                xr = edge_rows(8, k)
                xs = [[xr[(j + c) % 8] for c in range(cols[j])] for j in range(16)]
                a, _ = gemv_x(fn, 0, slots, cols, xs, fc2)
                b, _ = gemv_x(fn, PRE, slots, cols, xs, fc2)
                T.report(f"{name} {'FC2' if fc2 else 'FC1'} {pattern} columns: kQwXPre = without", torch.stack([y for r in b for y in r]),
                         torch.stack([y for r in a for y in r]))


def section_swiglu():
    slots = [T.random_slot() for _ in range(16)]
    for pattern, cols in (("1..8", [1 + j % 8 for j in range(16)]), ("all 1", [1] * 16), ("all 8", [8] * 16)):
        gu = [edge_rows(cols[j], 1280, gu=True) * 4 for j in range(16)]
        mids = []
        for j in range(16):
            mid = torch.full((cols[j], 640), float("nan"), device=dev)
            lib.stbl_qw_nvfp4_act2(T.p(mid), T.p(gu[j]), I(cols[j]), I(640), None)
            mids.append([mid[c] for c in range(cols[j])])
        ref, _ = gemv_x(lib.stbl_qw_nvfp4_gemv_x, 0, slots, cols, mids, True)
        ref = torch.stack([y for r in ref for y in r])
        for flags, tag in ((SW, "kQwXSwiglu"), (SW | PRE, "kQwXSwiglu | kQwXPre")):
            new, _ = gemv_x(lib.stbl_qw_nvfp4_gemv_x, flags, slots, cols, [[gu[j][c] for c in range(cols[j])] for j in range(16)], True)
            T.report(f"FC2 {pattern} columns: {tag} on FC1 rows = act2 then FC2", torch.stack([y for r in new for y in r]), ref)


def routing(n, rng):
    """n positions' top 10 of 512 experts, positions overlapping as decode verification does (each position keeps about 4 of the
    previous one's experts); returns order[j][i] and the distinct experts in first-seen order."""
    order, prev = [], []
    for _ in range(n):
        keep = [e for e in prev if rng.random() < 0.4][:10]
        rest = [int(e) for e in rng.permutation(512) if int(e) not in keep][:10 - len(keep)]
        cur = keep + rest
        rng.shuffle(cur)
        order.append(cur)
        prev = cur
    us = []
    for o in order:
        for e in o:
            if e not in us:
                us.append(e)
    return order, us


class Layer:
    """One layer's experts on the core's buffers: x [n][2560], g [n K][1280], mid [n K][640], eo [n K][2560] (pair j K + i)."""

    def __init__(self, n, rng, slot_of):
        self.n, self.order, self.us = n, *routing(n, rng)
        self.slots = [slot_of(e) for e in self.us]
        self.x = edge_rows(n, 2560)
        self.cols = [[(j, i) for j in range(n) for i in range(10) if self.order[j][i] == e] for e in self.us]

    def bufs(self):
        nk = self.n * 10
        return (torch.full((nk, 1280), float("nan"), device=dev), torch.full((nk, 640), float("nan"), device=dev),
                torch.full((nk, 2560), float("nan"), device=dev))

    def core(self):
        """As core/moe_sched.cu run_set: 8 experts a batch, its pairs from row 0: FC1, act2 by 16 pairs, FC2."""
        g, mid, eo = self.bufs()
        launches = 0
        for u0 in range(0, len(self.us), 8):
            ue = range(u0, min(len(self.us), u0 + 8))
            xs, ys1, xs2, ys2, q = [], [], [], [], 0
            for u in ue:
                xs.append([self.x[j] for j, i in self.cols[u]])
                ys1.append([g[q + c] for c in range(len(self.cols[u]))])
                xs2.append([mid[q + c] for c in range(len(self.cols[u]))])
                ys2.append([eo[j * 10 + i] for j, i in self.cols[u]])
                q += len(self.cols[u])
            cols = [len(self.cols[u]) for u in ue]
            sl = [self.slots[u] for u in ue]
            launches += gemv_x(lib.stbl_qw_nvfp4_gemv_x, 0, sl, cols, xs, False, ys1)[1]
            for a in range(0, q, 16):
                lib.stbl_qw_nvfp4_act2(T.p(mid[a:]), T.p(g[a:]), I(min(16, q - a)), I(640), None)
                launches += 1
            launches += gemv_x(lib.stbl_qw_nvfp4_gemv_x, 0, sl, cols, xs2, True, ys2)[1]
        return eo, launches

    def sched(self, pre=0):
        """STBL_QW_X_SCHED as experts_nvfp4.cu qw_x_hold / qw_x_flush lay it out: every FC1 (each 8-expert batch's rows moved past
        the rows of the batches before), then every FC2 with the SwiGLU on those rows, 16 matrices a launch."""
        g, mid, eo = self.bufs()
        xs, ys1, xs2, ys2, base = [], [], [], [], 0
        for u0 in range(0, len(self.us), 8):
            q = 0
            for u in range(u0, min(len(self.us), u0 + 8)):
                xs.append([self.x[j] for j, i in self.cols[u]])
                ys1.append([g[base + q + c] for c in range(len(self.cols[u]))])
                xs2.append([g[base + q + c] for c in range(len(self.cols[u]))])
                ys2.append([eo[j * 10 + i] for j, i in self.cols[u]])
                q += len(self.cols[u])
            base += q
        cols = [len(c) for c in self.cols]
        l1 = gemv_x(lib.stbl_qw_nvfp4_gemv_x, pre, self.slots, cols, xs, False, ys1)[1]
        l2 = gemv_x(lib.stbl_qw_nvfp4_gemv_x, pre | SW, self.slots, cols, xs2, True, ys2)[1]
        return eo, l1 + l2


def section_sched(speed):
    rng = np.random.default_rng(1202)
    cache = {}
    slot_of = lambda e: cache.setdefault(e, T.random_slot())  # noqa: E731
    rows = {}
    for n in (1, 3, 5, 8):
        L = Layer(n, rng, slot_of)
        a, la = L.core()
        b, lb = L.sched()
        c, _ = L.sched(PRE)
        T.report(f"layer schedule n {n} ({len(L.us)} experts): every FC1 then FC2 with the SwiGLU = the core's batches", b, a)
        T.report(f"layer schedule n {n}: with kQwXPre = the core's batches", c, a)
        row = {"experts": len(L.us), "launches_core": la, "launches_sched": lb}
        if speed:
            ts = {"core": [], "sched": [], "sched_pre": []}
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for rep in range(31):
                for key, f in (("core", L.core), ("sched", L.sched), ("sched_pre", lambda: L.sched(PRE)))[::1 if rep % 2 else -1]:
                    torch.cuda.synchronize()
                    ev[0].record()
                    f()
                    ev[1].record()
                    torch.cuda.synchronize()
                    if rep:
                        ts[key].append(ev[0].elapsed_time(ev[1]) * 1e3)
            for key, v in ts.items():
                row[f"us_{key}"] = round(float(np.median(v)), 1)
        rows[n] = row
        print(f"layer n {n}: {row}", flush=True)
    T.res["reported"]["layer_schedule"] = rows


def run_section(name, fn, *args):
    """One section raising prints its traceback and "SECTION <name> ERROR"; the sections after it still run."""
    try:
        fn(*args)
    except Exception:
        traceback.print_exc(file=sys.stdout)
        print(f"SECTION {name} ERROR", flush=True)
        SECTION_ERRORS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--no-speed", action="store_true")
    a = ap.parse_args()
    np.random.seed(1202)
    run_section("preread", section_pre)
    run_section("swiglu", section_swiglu)
    run_section("schedule", section_sched, not a.no_speed)
    T.res["bad"] = T.bad
    T.res["section_errors"] = SECTION_ERRORS
    if a.json:
        with open(a.json, "w") as f:
            json.dump(T.res, f, indent=1)
    print(f"total counted differences: {T.bad}")
    print("sections that raised:", ", ".join(SECTION_ERRORS) or "none")
    sys.exit(1 if T.bad or SECTION_ERRORS else 0)


if __name__ == "__main__":
    main()
