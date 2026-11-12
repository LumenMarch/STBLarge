"""Layer-wise prefill (stbl_prefill) against the decode path (stbl_step_n, 8 positions per forward) in one process: the
logits of the prompt's last position and of the steps after it, and the DSpark drafts after it, compared bit for bit.

usage: test_prefill.py LIB.so IDS.json [--ctx N] [--steps N]   (uses the GPU: run alone on the machine)
IDS.json: a bench_suite.py input (turns[0].ids is the prompt; with --segments the first turns are fed as segments with a
few decode steps between them). Opens the engine with STBL_PREFILL_LAYERWISE=1 and STBL_DSPARK=1 (the caller's other
STBL_PF_* settings apply).
"""
import argparse, ctypes, json, os, sys, time
import torch

ap = argparse.ArgumentParser()
ap.add_argument("lib")
ap.add_argument("ids")
ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--segments", type=int, default=1)
ap.add_argument("--max", type=int, default=0, help="only the first N tokens of each segment")
a = ap.parse_args()
os.environ.setdefault("STBL_PREFILL_LAYERWISE", "1")
os.environ.setdefault("STBL_DSPARK", "1")
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))
spec = json.load(open(a.ids))
segs = [t["ids"] for t in spec["turns"][:a.segments]]
if a.max:
    segs = [s[:a.max] for s in segs]
lib = ctypes.CDLL(a.lib)
P, I = ctypes.c_void_p, ctypes.c_int
lib.stbl_open.restype = P
lib.stbl_open.argtypes = [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
lib.stbl_vocab.argtypes = [P]
lib.stbl_error.restype = ctypes.c_char_p
lib.stbl_error.argtypes = [P]
lib.stbl_step.argtypes = [P, I, P]
lib.stbl_step_n.argtypes = [P, P, I, P, P]
lib.stbl_prefill.argtypes = [P, P, I, P]
lib.stbl_reset.argtypes = [P]
lib.stbl_draft.argtypes = [P, I, P, P]
lib.stbl_stats.argtypes = [P, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
err = ctypes.create_string_buffer(512)
t0 = time.time()
m = lib.stbl_open(CKPT.encode(), a.ctx, 0, err, 512)
if not m:
    sys.exit(f"open: {err.value.decode()}")
V = lib.stbl_vocab(m)
print(f"test: loaded in {time.time() - t0:.0f}s; segments {[len(s) for s in segs]}", flush=True)


def chk(r):
    if r < 0:
        sys.exit(f"stbl: {lib.stbl_error(m).decode()}")
    return r


def misses():
    h, mi = ctypes.c_uint64(), ctypes.c_uint64()
    lib.stbl_stats(m, ctypes.byref(h), ctypes.byref(mi))
    return mi.value


def run(layerwise):
    """Feeds the segments (each followed by --steps greedy steps; the last step's token starts the next segment's feed);
    returns the logits rows, the generated tokens, the drafts after each segment and the prefill seconds."""
    lib.stbl_reset(m)
    rows, toks, drafts, secs = [], [], [], []
    pending = []
    for s in segs:
        feed = pending + s
        lg = torch.empty(V, dtype=torch.float32)
        t1 = time.time()
        if layerwise:
            arr = (ctypes.c_int * len(feed))(*feed)
            nxt = chk(lib.stbl_prefill(m, arr, len(feed), P(lg.data_ptr())))
        else:
            for q in range(0, len(feed), 8):
                part = feed[q:q + 8]
                arr, nx = (ctypes.c_int * len(part))(*part), (ctypes.c_int * len(part))()
                buf = torch.empty(len(part), V, dtype=torch.float32)
                chk(lib.stbl_step_n(m, arr, len(part), P(buf.data_ptr()), nx))
            lg, nxt = buf[-1].clone(), nx[-1]
        secs.append(time.time() - t1)
        rows.append(lg)
        d, conf = (ctypes.c_int * 5)(), (ctypes.c_float * 5)()
        chk(lib.stbl_draft(m, nxt, d, conf))
        drafts.append((list(d), [float(x) for x in conf]))
        for _ in range(a.steps):
            toks.append(nxt)
            lg = torch.empty(V, dtype=torch.float32)
            nxt = chk(lib.stbl_step(m, nxt, P(lg.data_ptr())))
            rows.append(lg)
        pending = [nxt]
    return torch.stack(rows), toks, drafts, secs


m0 = misses()
ref = run(False)
m1 = misses()
got = run(True)
m2 = misses()
print(f"test: decode path prefill {[round(x, 1) for x in ref[3]]} s ({m1 - m0} expert misses); layer-wise "
      f"{[round(x, 1) for x in got[3]]} s ({m2 - m1} misses)", flush=True)
same_rows = (ref[0].view(torch.int32) == got[0].view(torch.int32)).all(1).tolist()
print(f"test: logits rows bit for bit: {sum(same_rows)}/{len(same_rows)} {same_rows}", flush=True)
if not all(same_rows):
    i = same_rows.index(False)
    d = (ref[0][i] - got[0][i]).abs()
    print(f"test: first differing row {i}: max |diff| {d.max().item():.3e}, {int((d > 0).sum())} values differ, argmax "
          f"{int(ref[0][i].argmax())} vs {int(got[0][i].argmax())}", flush=True)
print(f"test: tokens same: {ref[1] == got[1]}; drafts same: {ref[2] == got[2]}", flush=True)
print("test: RESULT", "PASS" if all(same_rows) and ref[1] == got[1] and ref[2] == got[2] else "FAIL", flush=True)
