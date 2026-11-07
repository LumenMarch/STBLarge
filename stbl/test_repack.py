"""stbl_mxfp4_pack against tools/convert_official.py encode_expert: the cache-slot bytes the engine builds from the
checkpoint's FP4 codes and E8M0 scales must equal the converted GGUF's MXFP4 blocks, byte for byte. Codes and scales
come from device memory, from pinned host memory (the expert readers' stages), and in pieces of 131072 blocks
(kPiece / 16) at their offsets, as the readers land them.

usage: test_repack.py [N]   (N random layer / expert / projection picks, default 12, plus 3 of the draft head)
"""

import ctypes
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.environ.get("STBL_OFFICIAL", "/home/joyzhang14/models/DeepSeek-V4.1-Flash-1017")
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import convert_official as C  # noqa: E402
import stbl_gguf as G  # noqa: E402


def pack(lib, w, s, pinned, piece=None):
    blocks = len(s)
    tw, ts = torch.from_numpy(w.copy()), torch.from_numpy(s.copy())
    tw, ts = (tw.pin_memory(), ts.pin_memory()) if pinned else (tw.cuda(), ts.cuda())
    out = torch.zeros(blocks * 17, dtype=torch.uint8, device="cuda")
    step = piece or blocks
    for b in range(0, blocks, step):
        c = min(step, blocks - b)
        assert lib.stbl_mxfp4_pack(out.data_ptr() + b * 17, tw.data_ptr() + b * 16, ts.data_ptr() + b, c, None) == 0
    torch.cuda.synchronize()
    return out.cpu().numpy()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    lib = ctypes.CDLL(os.path.join(HERE, "libstbl.so"))
    lib.stbl_mxfp4_pack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t, ctypes.c_void_p]
    db = G.SourceDB(CKPT)
    random.seed(1)
    picks = [(f"layers.{random.randrange(40)}", random.randrange(384)) for _ in range(n)]
    picks += [(f"mtp.{random.randrange(3)}", random.randrange(128)) for _ in range(3)]
    bad = 0
    for i, (pre, e) in enumerate(picks):
        name = f"{pre}.ffn.experts.{e}.{('w1', 'w3', 'w2')[i % 3]}.weight"
        want = np.frombuffer(C.encode_expert(db, name), np.uint8)
        w = np.frombuffer(db.read(name), np.uint8)
        s = np.frombuffer(db.read(C.scale_name(name)), np.uint8)
        got = [pack(lib, w, s, False), pack(lib, w, s, True), pack(lib, w, s, True, 131072)]
        ok = all(np.array_equal(g, want) for g in got)
        bad += not ok
        print(f"{name}: {len(s)} blocks, {'identical' if ok else 'MISMATCH'}", flush=True)
    print(f"{len(picks)} experts, {bad} mismatches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
