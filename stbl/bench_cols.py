"""stbl_gemv_mxfp4_cols as moe() calls it: 8 experts per call (gate+up 16 matrices, then down 8),
rotating over 64 experts (1.2 GB, far beyond L2).

usage: bench_cols.py [LIBSTBL.so] [--host | --malloc | --managed]   (seconds, no model: may run outside an stb task)
--host puts the expert weights in pinned host memory that the kernels read directly (zero copy); --malloc in
pageable memory from malloc (read through ATS); --huge in anonymous mmap memory advised to transparent huge
pages; --managed in cudaMallocManaged memory.
"""
import ctypes, os, sys
import torch
MODE = next((a for a in sys.argv[1:] if a in ("--host", "--malloc", "--huge", "--managed")), "")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
lib = ctypes.CDLL(args[0] if args else os.path.join(os.path.dirname(os.path.abspath(__file__)), "libstbl.so"))
P, I = ctypes.c_void_p, ctypes.c_int
DIM, INTER, NE, POOL = 5120, 2304, 8, 64
dev = "cuda"
def mk(rows, k):
    w = torch.randint(0, 256, (rows, k // 32 * 17), device=dev, dtype=torch.uint8)
    w[:, ::17] = torch.randint(110, 130, (rows, k // 32), device=dev, dtype=torch.uint8)
    if MODE == "--host":
        return w.cpu().pin_memory()
    if MODE == "--malloc":
        return w.cpu()
    if MODE == "--huge":
        import mmap
        mm = mmap.mmap(-1, (w.numel() + (2 << 20) - 1) // (2 << 20) * (2 << 20))
        mm.madvise(mmap.MADV_HUGEPAGE)
        t = torch.frombuffer(mm, dtype=torch.uint8, count=w.numel()).view(w.shape)
        t.copy_(w.cpu())
        t._mm = mm
        return t
    if MODE == "--managed":
        rt = ctypes.CDLL("libcudart.so")
        ptr = ctypes.c_void_p()
        assert rt.cudaMallocManaged(ctypes.byref(ptr), ctypes.c_size_t(w.numel()), 1) == 0
        assert rt.cudaMemcpy(ptr, ctypes.c_void_p(w.data_ptr()), ctypes.c_size_t(w.numel()), 4) == 0
        return type("Managed", (), {"data_ptr": lambda self, v=ptr.value: v})()
    return w
gate = [mk(INTER, DIM) for _ in range(POOL)]; up = [mk(INTER, DIM) for _ in range(POOL)]; down = [mk(DIM, INTER) for _ in range(POOL)]
x = torch.randn(8, DIM, device=dev); mid = torch.randn(8, INTER, device=dev)
yg = torch.empty(NE, 8, INTER, device=dev); yu = torch.empty(NE, 8, INTER, device=dev); yd = torch.empty(NE, 8, DIM, device=dev)
for name, cols in (("1 col", [1] * NE), ("mix 1.6", [1, 2, 1, 3, 1, 2, 1, 2]), ("mix 2.5", [2, 3, 1, 4, 2, 3, 2, 3]), ("6 col", [6] * NE)):
    calls = []
    for s in range(0, POOL, NE):
        ids = list(range(s, s + NE))
        W = (P * (2 * NE))(*[gate[i].data_ptr() for i in ids], *[up[i].data_ptr() for i in ids])
        NC = (I * (2 * NE))(*cols, *cols)
        X = (P * (2 * NE * 8))(*[x[c].data_ptr() for _ in range(2 * NE) for c in range(8)])
        Y = (P * (2 * NE * 8))(*[yg[g][c].data_ptr() for g in range(NE) for c in range(8)], *[yu[g][c].data_ptr() for g in range(NE) for c in range(8)])
        Wd = (P * NE)(*[down[i].data_ptr() for i in ids]); NCd = (I * NE)(*cols)
        Xd = (P * (NE * 8))(*[mid[c].data_ptr() for _ in range(NE) for c in range(8)])
        Yd = (P * (NE * 8))(*[yd[g][c].data_ptr() for g in range(NE) for c in range(8)])
        calls.append((W, NC, X, Y, Wd, NCd, Xd, Yd))
    def run():
        for W, NC, X, Y, Wd, NCd, Xd, Yd in calls:
            lib.stbl_gemv_mxfp4_cols(W, NC, X, Y, I(2 * NE), I(INTER), I(DIM), None)
            lib.stbl_gemv_mxfp4_cols(Wd, NCd, Xd, Yd, I(NE), I(DIM), I(INTER), None)
    run(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(10): run()
    b.record(); torch.cuda.synchronize()
    ms = a.elapsed_time(b) / 10
    gb = POOL * 3 * INTER * DIM * 17 / 32 / 1e9
    print(f"{name}: {ms / POOL * 1000:.0f} us/expert, {gb / ms * 1000:.0f} GB/s, {sum(cols) / NE:.1f} cols avg")
