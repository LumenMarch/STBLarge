"""Where the layer-wise prefill first departs from the decode path: feeds the first N prompt tokens one position per
stbl_step with STBL_DUMP (residual stream after every layer), STBL_DUMP_ATTN (attention inputs) and STBL_DUMP_MOE (routes,
router inputs), then the same tokens through stbl_prefill with STBL_PF_DUMP and the same dumps, and compares them.

usage: test_prefill_dump.py LIB.so IDS.json N OUTDIR   (uses the GPU: run alone on the machine)
"""
import ctypes, json, os, sys
import numpy as np

lib_path, ids_path, N, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
os.makedirs(out, exist_ok=True)
os.environ.update(STBL_PREFILL_LAYERWISE="1", STBL_DUMP=f"{out}/dec.h", STBL_DUMP_ATTN=f"{out}/attn.bin",
                  STBL_DUMP_MOE=f"{out}/moe.bin", STBL_PF_DUMP=f"{out}/pf.h", STBL_GRAPH="0")
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))
toks = json.load(open(ids_path))["turns"][0]["ids"][:N]
lib = ctypes.CDLL(lib_path)
P, I = ctypes.c_void_p, ctypes.c_int
lib.stbl_open.restype = P
lib.stbl_open.argtypes = [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
lib.stbl_error.restype = ctypes.c_char_p
lib.stbl_error.argtypes = [P]
lib.stbl_step.argtypes = [P, I, P]
lib.stbl_prefill.argtypes = [P, P, I, P]
lib.stbl_reset.argtypes = [P]
lib.stbl_close.argtypes = [P]
err = ctypes.create_string_buffer(512)
m = lib.stbl_open(CKPT.encode(), 1024, 0, err, 512)
if not m:
    sys.exit(err.value.decode())
for t in toks:
    if lib.stbl_step(m, t, None) < 0:
        sys.exit(lib.stbl_error(m).decode())
lib.stbl_reset(m)
arr = (ctypes.c_int * N)(*toks)
if lib.stbl_prefill(m, arr, N, None) < 0:
    sys.exit(lib.stbl_error(m).decode())
lib.stbl_close(m)
L, H, D, K = 40, 4 * 5120, 5120, 6
dec = np.fromfile(f"{out}/dec.h", dtype=np.float32).reshape(N, L, H)
pf = np.fromfile(f"{out}/pf.h", dtype=np.float32).reshape(L, N, H)


def records(path, with_routes):
    raw, at, recs = np.fromfile(path, dtype=np.uint8), 0, []
    while at + 12 <= raw.size:
        il, n, pos = np.frombuffer(raw[at:at + 12], dtype=np.int32)
        at += 12
        r = None
        if with_routes:
            r = np.frombuffer(raw[at:at + n * K * 4], dtype=np.int32).reshape(n, K)
            at += n * K * 4
        x = np.frombuffer(raw[at:at + n * D * 2], dtype=np.uint16).reshape(n, D)
        at += n * D * 2
        recs.append((int(il), int(n), int(pos), r, x))
    return recs


def split(recs):  # decode records (n == 1) and prefill ones, as [layer][position] -> (routes, x)
    d, p = {}, {}
    for il, n, pos, r, x in recs:
        tgt = d if n == 1 and len(d) < L * N else p
        for j in range(n):
            tgt[(il, pos + j)] = (None if r is None else r[j], x[j])
    return d, p


for name, path, wr in (("attention input", f"{out}/attn.bin", False), ("router input / routes", f"{out}/moe.bin", True)):
    d, p = split(records(path, wr))
    first = None
    for il in range(L):
        bad = [j for j in range(N) if (il, j) in d and (il, j) in p and not np.array_equal(d[(il, j)][1], p[(il, j)][1])]
        badr = [j for j in range(N) if wr and (il, j) in d and (il, j) in p and not np.array_equal(d[(il, j)][0], p[(il, j)][0])]
        if bad or badr:
            print(f"dump: {name} layer {il}: values differ at {len(bad)} positions (first {bad[:8]}), routes at {len(badr)} {badr[:8]}")
            if first is None:
                first = il
            if il > (first or 0) + 1:
                break
    print(f"dump: {name}: first differing layer {first}")
for il in range(L):
    diff = np.nonzero(~(dec[:, il].view(np.int32) == pf[il].view(np.int32)).all(1))[0]
    if len(diff):
        j = diff[0]
        print(f"dump: residual after layer {il}: {len(diff)} positions differ (first {diff[:8].tolist()}), max |diff| "
              f"{np.abs(dec[j, il] - pf[il, j]).max():.3e}")
        break
else:
    print("dump: residual stream bit for bit after every layer")
