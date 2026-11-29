"""Run only as a child process. A trap permanently invalidates this CUDA context."""
import ctypes as C
import sys


def main():
    lib, kh = map(C.CDLL, sys.argv[1:])
    ptr, u = C.c_void_p, C.c_uint32
    kh.kh_dev.argtypes, kh.kh_dev.restype = [C.c_uint64], C.c_uint64
    kh.kh_h2d.argtypes = [C.c_uint64, ptr, C.c_uint64]
    kh.kh11_sync_error.restype = C.c_int
    lib.stbl_kc11_pack.argtypes = [ptr, ptr, ptr, C.c_int, C.c_int, u, u, u, C.c_int, ptr]

    def upload(data):
        device = kh.kh_dev(len(data))
        if not device or not kh.kh_h2d(device, data, len(data)):
            raise RuntimeError("fixture upload failed")
        return device

    # 128 x 128 zeros, base=0, two groups with empty correction streams.
    # Corrupt only their shared boundary; keep monotonicity and cap plausible.
    import struct
    meta = upload(bytes(128) + struct.pack("<III", 0, 1, 1))
    src = upload(bytes(16384))
    dst = kh.kh_dev(20000)
    if not dst or lib.stbl_kc11_pack(src, dst, meta, 128, 128, 0, 16384, 1, 2, None):
        raise RuntimeError("trap kernel did not launch")
    if kh.kh11_sync_error() != 1:
        raise RuntimeError("expected cudaErrorIllegalInstruction or cudaErrorLaunchFailure")
    print("kc10: inconsistent prefix trapped on device", flush=True)
    return 73


if __name__ == "__main__":
    sys.exit(main())
