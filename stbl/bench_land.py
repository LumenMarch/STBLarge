"""GPU cost of expert reads landing while the expert kernels run: the decode's expert GEMVs (8 experts x gate, up, down,
one column, as moe() launches them) run back to back on a high-priority stream while L experts land from a pinned stage
on copy streams, as the engine lands them: repacked into 17-byte blocks (stbl_mxfp4_pack, STBL_MX_PACK=1) or copied as
read (cudaMemcpyAsync, the checkpoint's layout). Prints the GEMVs' time alone and with the landings, the extra GPU time
per landed expert, and how long the landings themselves took.

usage: bench_land.py LIB.so   (uses the GPU: run alone on the machine)
"""
import ctypes, sys
import torch

lib = ctypes.CDLL(sys.argv[1])
P, I, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
dev = "cuda"
lib.stbl_mxfp4_pack.argtypes = [P, P, P, Z, P]
torch.manual_seed(0)
DIM, INTER = 5120, 2304
SHAPES = [(INTER, DIM), (INTER, DIM), (DIM, INTER)]  # gate, up, down
REG = [r * k // 32 * 17 for r, k in SHAPES]
SLOT = sum(REG)
PIECE = 2 << 20  # FP4 code bytes per piece


def mk_slot():
    s = torch.empty(SLOT, device=dev, dtype=torch.uint8)
    at = 0
    for (r, k), n in zip(SHAPES, REG):
        nb = r * k // 32
        s[at: at + nb * 16] = torch.randint(0, 256, (nb * 16,), device=dev, dtype=torch.uint8)
        s[at + nb * 16: at + n] = torch.randint(118, 131, (nb,), device=dev, dtype=torch.uint8)
        at += n
    return s


NE = 8
split = [mk_slot() for _ in range(NE)]
packed = [torch.empty(SLOT, device=dev, dtype=torch.uint8) for _ in range(NE)]
for a, b in zip(split, packed):  # the same experts as 17-byte blocks
    at = 0
    for (r, k), n in zip(SHAPES, REG):
        nb = r * k // 32
        assert lib.stbl_mxfp4_pack(P(b.data_ptr() + at), P(a.data_ptr() + at), P(a.data_ptr() + at + nb * 16), Z(nb), None) == 0
        at += n
xs = torch.randn(8, DIM, device=dev)
mids = torch.randn(8, INTER, device=dev)
ys = torch.empty(16, 8, max(DIM, INTER), device=dev)


def gemv_args(slots, layout):
    out = []
    for p, ((r, k), off) in enumerate(zip(SHAPES, [0, REG[0], REG[0] + REG[1]])):
        nm = NE
        W = (P * nm)(*[s.data_ptr() + off for s in slots])
        S = (P * nm)(*[s.data_ptr() + off + r * k // 2 for s in slots])
        X = (P * (nm * 8))(*[(xs if p < 2 else mids)[j].data_ptr() for j in range(nm) for c in range(8)])
        Y = (P * (nm * 8))(*[ys[p * 4 + j % 4][c].data_ptr() for j in range(nm) for c in range(8)])
        out.append((W, S, (I * nm)(*[1] * nm), X, Y, I(nm), I(r), I(k)))
    return out


def run_gemvs(args, layout, stream):
    for W, S, NC, X, Y, N, R, K in args:
        if layout == "pack":
            lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, N, R, K, P(stream.cuda_stream))
        else:
            lib.stbl_gemv_mxfp4_cols_split(W, S, NC, X, Y, N, R, K, P(stream.cuda_stream))


# the landing side: a pinned stage per copy stream (as the io_uring buffers), destination slots in device memory
NST = 8
stages = [torch.empty(PIECE + PIECE // 16, dtype=torch.uint8).pin_memory() for _ in range(NST)]
for s in stages:
    s.random_(0, 256)
cstreams = [torch.cuda.Stream(priority=0) for _ in range(NST)]
LAND = 64
dst = torch.empty(LAND, SLOT, device=dev, dtype=torch.uint8)


def land(layout, n):
    q = 0
    for e in range(n):
        at = 0
        for (r, k), reg in zip(SHAPES, REG):
            nb = r * k // 32
            for b0 in range(0, nb, PIECE // 16):
                cnt = min(PIECE // 16, nb - b0)
                st, cs = stages[q % NST], cstreams[q % NST]
                q += 1
                base = dst[e].data_ptr() + at
                if layout == "pack":
                    lib.stbl_mxfp4_pack(P(base + b0 * 17), P(st.data_ptr()), P(st.data_ptr() + PIECE), Z(cnt), P(cs.cuda_stream))
                else:
                    with torch.cuda.stream(cs):
                        dst[e, at + b0 * 16: at + (b0 + cnt) * 16].copy_(st[: cnt * 16], non_blocking=True)
                        dst[e, at + nb * 16 + b0: at + nb * 16 + b0 + cnt].copy_(st[PIECE: PIECE + cnt], non_blocking=True)
            at += reg


hi = torch.cuda.Stream(priority=-1)
REPS = 400  # GEMV rounds (each 8 experts x 3 matrices)
for layout in ("pack", "split"):
    args = gemv_args(packed if layout == "pack" else split, layout)
    for _ in range(20):
        run_gemvs(args, layout, hi)
    torch.cuda.synchronize()
    res = []
    for n_land in (0, 16, 32, 64, 0):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        la, lb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record(hi)
        for _ in range(REPS):
            run_gemvs(args, layout, hi)
        b.record(hi)
        if n_land:
            la.record(cstreams[0])
            for cs in cstreams[1:]:
                cs.wait_event(la)
            land(layout, n_land)
            for cs in cstreams[1:]:
                ev = torch.cuda.Event()
                ev.record(cs)
                cstreams[0].wait_event(ev)
            lb.record(cstreams[0])
        torch.cuda.synchronize()
        t = a.elapsed_time(b)
        tl = la.elapsed_time(lb) if n_land else 0.0
        res.append((n_land, t, tl))
    base = (res[0][1] + res[-1][1]) / 2
    print(f"{layout}: GEMVs alone {res[0][1]:.1f} / {res[-1][1]:.1f} ms ({REPS} rounds of 8 experts x 3 matrices, "
          f"{REPS * NE * SLOT / 1e9 / (base / 1e3):.0f} GB/s)", flush=True)
    for n_land, t, tl in res[1:-1]:
        print(f"{layout}: {n_land} experts landing: GEMVs {t:.1f} ms (+{t - base:.1f} ms, {(t - base) / n_land:.3f} ms per expert); "
              f"landing took {tl:.1f} ms ({n_land * SLOT / 1e9 / (tl / 1e3):.0f} GB/s)", flush=True)
    # the landings alone
    torch.cuda.synchronize()
    la, lb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    la.record(cstreams[0])
    for cs in cstreams[1:]:
        cs.wait_event(la)
    land(layout, 64)
    for cs in cstreams[1:]:
        ev = torch.cuda.Event()
        ev.record(cs)
        cstreams[0].wait_event(ev)
    lb.record(cstreams[0])
    torch.cuda.synchronize()
    print(f"{layout}: 64 experts landing alone {la.elapsed_time(lb):.1f} ms ({64 * SLOT / 1e9 / (la.elapsed_time(lb) / 1e3):.0f} GB/s)",
          flush=True)
