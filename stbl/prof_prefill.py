"""One layer-wise prefill of a bench input's first turn (first N tokens), timed; for profiling (nsys) and quick timings.

usage: prof_prefill.py LIB.so IDS.json [N [LOGITS.f32]]   (uses the GPU: run alone on the machine; LOGITS: the last position's logits)
"""
import ctypes, json, os, sys, time

os.environ.setdefault("STBL_PREFILL_LAYERWISE", "1")
CKPT = os.path.expanduser(os.environ.get("STBL_OFFICIAL", "~/models/DeepSeek-V4.1-Flash-1017"))
ids = json.load(open(sys.argv[2]))["turns"][0]["ids"]
if len(sys.argv) > 3:
    ids = ids[:int(sys.argv[3])]
lib = ctypes.CDLL(sys.argv[1])
P, I = ctypes.c_void_p, ctypes.c_int
lib.stbl_open.restype = P
lib.stbl_open.argtypes = [ctypes.c_char_p, I, I, ctypes.c_char_p, I]
lib.stbl_error.restype = ctypes.c_char_p
lib.stbl_error.argtypes = [P]
lib.stbl_prefill.argtypes = [P, P, I, P]
lib.stbl_close.argtypes = [P]
err = ctypes.create_string_buffer(512)
m = lib.stbl_open(CKPT.encode(), (len(ids) + 300) // 256 * 256 + 256, 0, err, 512)
if not m:
    sys.exit(err.value.decode())
t0 = time.time()
lib.stbl_vocab.argtypes = [P]
lg = (ctypes.c_float * lib.stbl_vocab(m))()
r = lib.stbl_prefill(m, (ctypes.c_int * len(ids))(*ids), len(ids), lg)
if r < 0:
    sys.exit(lib.stbl_error(m).decode())
print(f"prof: prefill {len(ids)} tokens {time.time() - t0:.1f}s ({len(ids) / (time.time() - t0):.1f} tok/s)", flush=True)
if len(sys.argv) > 4:
    open(sys.argv[4], "wb").write(bytes(lg))
lib.stbl_close(m)
