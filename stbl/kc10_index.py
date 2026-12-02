"""Build kc10 landing metadata for an existing x64 store (no format change to x64)."""
import argparse
import ctypes as C
import os
from pathlib import Path
import struct
import uuid


def valid(crc, target, mid, name):
    """The index file matches: its magic, the x64 manifest's CRC32C, the layer file name's and the payload's (what the engine
    checks when it loads it). Nothing here tells which version of the index computation made it: a change to that computation
    must change the magic (KC10IDX1), or --check / --keep-valid take the old indexes as current."""
    try:
        data = target.read_bytes()
    except OSError:  # missing, unreadable, or not a file
        return False
    namebytes = name.encode()
    return (len(data) >= 20 and data[:8] == b"KC10IDX1" and
            struct.unpack_from("<III", data, 8) == (mid, crc(namebytes, len(namebytes)), crc(data[20:], len(data) - 20)))


def check(a, out):
    """0 when every layer of the x64 manifest has a matching index, else 1 (the missing ones printed)."""
    lib = C.CDLL(str(a.lib.resolve()))
    crc = lib.stbl_entx_crc32c
    crc.argtypes, crc.restype = [C.c_void_p, C.c_uint64], C.c_uint32
    man = (a.x64/"entx.manifest").read_bytes()
    mid = crc(man, len(man))
    names = [line.split()[2] for line in man.decode().splitlines() if line.split()[:1] == ["layer"]]
    bad = [n for n in names if not valid(crc, out/(n+".kc10"), mid, n)]
    for n in bad:
        print(f"kc10_index: {out/(n+'.kc10')} missing or not of this x64 store", flush=True)
    return 1 if bad or not names else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x64", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--lib", type=Path, default=Path(__file__).with_name("libstbl.so"))
    ap.add_argument("--index-dir", type=Path, help="index output directory (default: x64 directory)")
    ap.add_argument("--layer", type=int, help="convert just this manifest layer")
    ap.add_argument("--check", action="store_true", help="write nothing: exit 0 when every layer's index matches this x64 store "
                    "(the header the engine checks: identity and CRC32C), 1 otherwise")
    ap.add_argument("--keep-valid", action="store_true", help="leave each layer whose index already matches this x64 store as it is")
    a = ap.parse_args()
    out = a.index_dir or a.x64
    if a.check:
        try:
            raise SystemExit(check(a, out))
        except (OSError, ValueError, IndexError) as e:
            raise SystemExit(f"kc10_index: {e}")
    out.mkdir(parents=True, exist_ok=True)
    lib = C.CDLL(str(a.lib.resolve()))
    crc = lib.stbl_entx_crc32c
    crc.argtypes, crc.restype = [C.c_void_p, C.c_uint64], C.c_uint32
    index = lib.stbl_kc11_index
    index.argtypes, index.restype = [C.c_void_p, C.c_int, C.c_int, C.c_void_p], C.c_uint64
    man = (a.x64/"entx.manifest").read_bytes()
    lines = [line.split() for line in man.decode().splitlines() if line.strip()]
    def entries(key):
        return [row[1:] for row in lines if row[0] == key]
    if entries("stbl-entx") != [["1"]] or entries("layout") != [["x64"]]:
        raise ValueError("requires entx x64 v1")
    idx = (a.x64/"index.bin").read_bytes()
    if crc(idx,len(idx)) != int(entries("index_crc32c")[0][0],16):
        raise ValueError("index.bin CRC32C")
    mid = crc(man,len(man))
    experts = int(entries("experts")[0][0])
    pe = int(entries("pieces")[0][0])
    piece = 2 << 20
    src = {(int(l),int(p),int(e)): (sh,int(off)) for l,p,e,sh,off in entries("src")}
    layers = [entry for entry in entries("layer") if a.layer is None or int(entry[0]) == a.layer]
    if not layers:
        raise ValueError(f"no matching manifest layer: {a.layer}")
    for layer,name,order in layers:
        if Path(name).name != name:
            raise ValueError(name)
        if a.keep_valid and valid(crc, out/(name+".kc10"), mid, name):
            print(f"{out/(name+'.kc10')} kept", flush=True)
            continue
        result = bytearray()
        for p,_,nb,rows,k,start in entries("seg"):
            p,nb,rows,k,start = map(int,(p,nb,rows,k,start))
            size = index(None,rows,k,None)
            if not size or nb != rows*k or nb%piece or start%piece:
                raise ValueError("segment shape")
            rec = C.create_string_buffer(size)
            for e in range(experts):
                shard,off = src[int(layer),p,e]
                if Path(shard).name != shard:
                    raise ValueError(shard)
                with (a.ckpt/shard).open("rb") as f:
                    f.seek(off)
                    w = f.read(nb)
                if len(w) != nb:
                    raise IOError(shard)
                for j in range(nb//piece):
                    i = (int(order)*experts+e)*pe+start//piece+j
                    want, = struct.unpack_from("<I",idx,16*i+12)
                    if crc(w[j*piece:(j+1)*piece],piece) != want:
                        raise ValueError(f"official FP8 CRC: {layer=} {p=} {e=} {j=}")
                index(w,rows,k,rec)
                result.extend(rec.raw)
        payload = bytes(result)
        namebytes = name.encode()
        header = struct.pack("<8sIII",b"KC10IDX1",mid,crc(namebytes,len(namebytes)),crc(payload,len(payload)))
        target = out/(name+".kc10")
        tmp = out/(target.name+"."+uuid.uuid4().hex)
        # Exclusive creation with mode 0666 inherits the directory group, ACL and umask.
        with tmp.open("xb") as f:
            try:
                f.write(header)
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
                os.replace(tmp,target)
                fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                tmp.unlink(missing_ok=True)
        print(f"{target} {len(payload)+20} B",flush=True)


if __name__ == "__main__":
    main()
