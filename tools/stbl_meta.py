#!/usr/bin/env python3
"""Write the engine metadata for the official checkpoint: the deepseek41.* records the converted GGUF carried
(model config, and the Engram hash layout, which needs the official tokenizer), as a GGUF without tensors.
stbl_open reads the weights from the checkpoint directory itself and these records from this file.

usage: stbl_meta.py --hf DIR [--out FILE]   (default FILE: <parent of DIR>/stbl/<DIR name>-meta.gguf, where
stbl_open looks unless STBL_META names another file)
"""

import argparse
import os
import struct
import sys

from ds41_metadata import metadata
from stbl_gguf import GGUF_VERSION


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hf", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    hf = os.path.abspath(a.hf)
    out = a.out or os.path.join(os.path.dirname(hf), "stbl", os.path.basename(hf) + "-meta.gguf")
    _, records = metadata(hf, "local")
    keep = [r for r in records if r[8:8 + struct.unpack("<Q", r[:8])[0]].decode().startswith("deepseek41.")]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".partial", "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", GGUF_VERSION, 0, len(keep)) + b"".join(keep))
    os.replace(out + ".partial", out)
    print(f"{out}: {len(keep)} records")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"stbl_meta: {error}")
