"""stbl/vision_mem.py on stand-ins (no GPU, no weights, the standard library only): the room for one image against a stand-in
MemAvailable, the caches given up before the expert cache is asked, the lending through a stand-in library's stbl_mem_* entries and
its lease given back whatever happens, the caches' admission, the margin, the refusal's words.
Checks (PASS / FAIL) and counter-examples (caught / NOT CAUGHT; each turns one rule off and must make a check fail). Exit status 0
only when every check passes and every counter-example is caught.
usage: test_vision_mem.py"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vision_mem as VM  # noqa: E402

RES = {"fail": 0, "uncaught": 0}
GIB, MIB = VM.GIB, 1 << 20


def say(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}: {str(detail)[:300]}", flush=True)
    RES["fail"] += not ok


def caught(name, ok, detail=""):
    print(f"{'caught' if ok else 'NOT CAUGHT'} {name}: {str(detail)[:300]}", flush=True)
    RES["uncaught"] += not ok


class Blob:
    def __init__(self, n):
        self.nbytes = n


class FakeLib:
    """stbl_mem_lendable / _borrow / _return as the dynamic context's interface gives them (§3e)"""

    def __init__(self, lend):
        self.lend, self.leases, self.back = lend, {}, []

    class _F:
        def __init__(self, f):
            self.f, self.argtypes, self.restype = f, None, None

        def __call__(self, *a):
            return self.f(*a)

    def __getattr__(self, name):
        fs = {"stbl_mem_lendable": lambda m: self.lend, "stbl_mem_borrow": self._borrow, "stbl_mem_return": self._return,
              "stbl_error": lambda m: b"can lend %d of %d bytes: the cache is at its floor" % (self.lend, self.last)}
        if name not in fs:
            raise AttributeError(name)
        f = FakeLib._F(fs[name])
        object.__setattr__(self, name, f)
        return f

    def _borrow(self, m, n):
        self.last = n
        if n > self.lend:
            return -1
        k = len(self.leases) + 1
        self.leases[k] = n
        self.lend -= n
        return k

    def _return(self, m, k):
        if k not in self.leases:
            return -1
        self.lend += self.leases.pop(k)
        self.back.append(k)
        return 0


def run(f):
    try:
        return f()
    except Exception as x:  # noqa: BLE001
        return x


def main():
    keep = VM.AVAILABLE
    try:
        free_of = {"v": 0}
        VM.AVAILABLE = lambda: free_of["v"]
        ctx = 1000
        p = VM.Pool(ctx=ctx, pos=lambda: 200)
        m = VM.GUARD + 800 * VM.HOST_PER_POS
        say("margin: 1.5 GiB and 4 KiB a position of the context still unused", p.margin() == m, p.margin())

        def need_at(free):
            free_of["v"] = m + free
        need_at(100 * MIB)
        ok = run(lambda: p.room("x", 100 * MIB).__enter__())
        say("room: exactly the free memory fits", not isinstance(ok, Exception), repr(ok)[:80])
        r = run(lambda: p.room("decoding and resizing this 9000 x 9000 image", 100 * MIB + 1).__enter__())
        say("room: one byte over, nothing to lend: a 400", isinstance(r, VM.NoRoom), repr(r)[:120])
        txt = str(r)
        say("room: the refusal's words", txt.startswith("image: decoding and resizing this 9000 x 9000 image takes about 0.10 GiB of host memory; 0.10 GiB is free now")
            and "--reserve" in txt and "can lend 0.00 GiB" in txt, txt)
        # the caches first
        a, b = VM.Cache(10 * GIB), VM.Cache(10 * GIB)
        p2 = VM.Pool(ctx=ctx, pos=lambda: 200)
        p2.add(a), p2.add(b)
        a.put("a1", Blob(30 * MIB)), b.put("b1", Blob(30 * MIB)), a.put("a2", Blob(30 * MIB))
        need_at(50 * MIB)
        lib = FakeLib(10 * GIB)
        p2.lender = VM.Lender(lib, 7)
        with p2.room("x", 100 * MIB):
            pass
        say("room: the caches' oldest entries given up first (a1, b1), nothing borrowed", "a1" not in a and "b1" not in b and "a2" in a
            and not lib.back and lib.lend == 10 * GIB, (list(a.d), list(b.d), lib.back))
        a.put("a1", Blob(30 * MIB))
        with p2.room("x", 100 * MIB, keep={"a1", "a2"}):
            pass
        say("room: the request's own entries are not given up (kept), the rest borrowed and given back", "a1" in a and "a2" in a
            and lib.back == [1] and lib.lend == 10 * GIB, (list(a.d), lib.back))
        # borrowed, given back whatever happens
        need_at(0)
        lib2 = FakeLib(GIB)
        p3 = VM.Pool(ctx=ctx, pos=lambda: 200, lender=VM.Lender(lib2, 7))

        def boom():
            with p3.room("x", 512 * MIB):
                raise RuntimeError("the decode failed")
        r = run(boom)
        say("room: borrowed, the block raised: the lease given back", isinstance(r, RuntimeError) and lib2.back == [1] and lib2.lend == GIB, (r, lib2.back))
        r = run(lambda: p3.room("x", 2 * GIB).__enter__())
        say("room: more than the cache can lend: a 400 with the library's words and what it can lend", isinstance(r, VM.NoRoom)
            and "can lend 1.00 GiB" in str(r) and "at its floor" in str(r), str(r)[:240])
        real = VM.Pool.room

        def leaky(self, what, need, keep=()):  # counter-example: the lease not given back when the block raises
            import contextlib

            @contextlib.contextmanager
            def cm():
                lease = self.lender.borrow(need)
                yield
                self.lender.give_back(lease)
            return cm()
        VM.Pool.room = leaky
        lib3 = FakeLib(GIB)
        p4 = VM.Pool(ctx=ctx, pos=lambda: 200, lender=VM.Lender(lib3, 7))

        def boom2():
            with p4.room("x", 512 * MIB):
                raise RuntimeError("x")
        run(boom2)
        VM.Pool.room = real
        caught("room counter-example: no finally (the lease kept after the block raised)", lib3.back == [], lib3.back)
        # a library without the entries lends nothing
        class Bare:
            pass
        lb = VM.Lender(Bare(), 7)
        say("lender: a library without stbl_mem_* lends nothing", not lb.ok and lb.borrow(GIB) is None and lb.lendable() == 0, lb.why)
        # admission: a cache never borrows; over its bound it gives up its own oldest
        c = VM.Cache(70 * MIB)
        p5 = VM.Pool(ctx=ctx, pos=lambda: 200, lender=VM.Lender(FakeLib(10 * GIB), 7))
        p5.add(c)
        need_at(10 * GIB)
        c.put("1", Blob(30 * MIB)), c.put("2", Blob(30 * MIB))
        ok = p5.admit(c, 30 * MIB)
        say("admit: over the cache's bound, its oldest given up", ok and "1" not in c and c.bytes == 30 * MIB, (ok, list(c.d), c.bytes))
        need_at(10 * MIB)
        ok = p5.admit(c, 50 * MIB)
        say("admit: not enough free memory and nothing else to give up: not kept, nothing borrowed", ok is False and p5.lender.lib.leases == {},
            (ok, p5.lender.lib.leases))
        VM.AVAILABLE = lambda: None
        ok = run(lambda: VM.Pool(ctx=ctx).room("x", 100 * GIB).__enter__())
        say("no /proc/meminfo (the Mac): free memory unknown, taken as unlimited", not isinstance(ok, Exception), repr(ok)[:80])
        say("bound: a context's worth", VM.bound_bytes(65536, 3072 * 2) == 65536 * 6144 and VM.bound_bytes(None, 2) == 65536 * 2)
        tv_big, tv_small = VM.peak_bytes("torchvision", 67108864, 16777216), VM.peak_bytes("torchvision", 67108864, 1048576)
        pl_big, pl_small = VM.peak_bytes("pil", 178944129, 4194304), VM.peak_bytes("pil", 4194304, 4194304)
        say("peak: the measured runs within the table (at or above each, at most 1.35 x)", 621363200 <= tv_big <= 621363200 * 1.35
            and 306724864 <= tv_small <= 306724864 * 1.35 and 1974644736 <= pl_big <= 1974644736 * 1.2
            and 229679104 <= pl_small <= 229679104 * 1.2, (tv_big, tv_small, pl_big, pl_small))
    finally:
        VM.AVAILABLE = keep
    print(f"test_vision_mem: {RES['fail']} failed, {RES['uncaught']} counter-examples not caught")
    return 1 if RES["fail"] or RES["uncaught"] else 0


if __name__ == "__main__":
    sys.exit(main())
