"""The cluster links' pre-shared key (core/cluster_key.h): SHA-256 and HMAC-SHA-256 against published vectors and against
Python's hashlib / hmac, the handshake's proofs (the right key, another key, a proof sent back, a recorded proof), and how
the key is read from the environment. No GPU, no weights, no network and no RDMA: a small C++ program that includes the
header is compiled with the system's C++ compiler (python3 stbl/test_cluster_key.py). Without a compiler it says so and
passes nothing."""

import hashlib
import hmac
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.realpath(tempfile.mkdtemp(prefix="stbl-key-"))  # left in place
FAILED = []
LABEL = b"STBLarge cluster link v1\0"

SRC = r"""
#include "core/cluster_key.h"
#include <stdio.h>
static void hex(const uint8_t *p, size_t n) { for (size_t i = 0; i < n; i++) printf("%02x", p[i]); printf("\n"); }
static std::vector<uint8_t> unhex(const char *s) {
    std::vector<uint8_t> v;
    for (size_t i = 0; s[i] && s[i + 1]; i += 2) { unsigned x; sscanf(s + i, "%2x", &x); v.push_back((uint8_t)x); }
    return v;
}
int main(int argc, char **argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    uint8_t out[32];
    if (cmd == "sha") {  // sha HEX [PIECE]: the digest, the data added PIECE bytes at a time
        const std::vector<uint8_t> d = unhex(argv[2]);
        const size_t piece = argc > 3 ? (size_t)atoi(argv[3]) : d.size() + 1;
        stblkey::Sha256 s;
        for (size_t at = 0; at < d.size(); at += piece) s.add(d.data() + at, d.size() - at < piece ? d.size() - at : piece);
        s.finish(out), hex(out, 32);
    } else if (cmd == "hmac") {  // hmac KEYHEX DATAHEX
        const std::vector<uint8_t> k = unhex(argv[2]), d = unhex(argv[3]);
        const stblkey::Part p[2] = {{d.data(), d.size() / 2}, {d.data() + d.size() / 2, d.size() - d.size() / 2}};
        stblkey::hmac(k, p, 2, out), hex(out, 32);
    } else if (cmd == "proof") {  // proof KEYHEX ROLE CCHEX CSHEX
        const std::vector<uint8_t> k = unhex(argv[2]), cc = unhex(argv[4]), cs = unhex(argv[5]);
        stblkey::proof(k, (stblkey::Role)atoi(argv[3]), cc.data(), cs.data(), out), hex(out, 32);
    } else if (cmd == "same") {  // same AHEX BHEX
        const std::vector<uint8_t> a = unhex(argv[2]), b = unhex(argv[3]);
        printf("%d\n", a.size() == b.size() && stblkey::same(a.data(), b.data(), a.size()) ? 1 : 0);
    } else if (cmd == "random") {  // two draws of 32 bytes
        uint8_t a[32], b[32];
        if (!stblkey::random_bytes(a, 32) || !stblkey::random_bytes(b, 32)) return 3;
        hex(a, 32), hex(b, 32);
    } else if (cmd == "load") {  // the key of the environment: "none", "key HEX" or "error TEXT"
        std::vector<uint8_t> k;
        const std::string e = stblkey::load(k);
        if (!e.empty()) printf("error %s\n", e.c_str());
        else if (k.empty()) printf("none\n");
        else printf("key "), hex(k.data(), k.size());
    }
    return 0;
}
"""


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if not ok else ""))
    if not ok:
        FAILED.append(name)


cxx = next((c for c in (os.environ.get("CXX"), "c++", "g++", "clang++") if c and shutil.which(c)), None)
if not cxx:
    print("test_cluster_key: no C++ compiler (c++, g++, clang++ or $CXX): nothing tested")
    sys.exit(0)
exe = os.path.join(TMP, "keytest")
with open(os.path.join(TMP, "keytest.cpp"), "w") as f:
    f.write(SRC)
built = subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", HERE, os.path.join(TMP, "keytest.cpp"), "-o", exe],
                       capture_output=True, text=True)
check("core/cluster_key.h compiles alone, without warnings", built.returncode == 0, built.stderr[:600])
if built.returncode:
    print(f"test_cluster_key: {len(FAILED)} failed")
    sys.exit(1)


def run(*args, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("STBL_CLUSTER_KEY")}
    e.update(env or {})
    return subprocess.run([exe, *args], capture_output=True, text=True, env=e).stdout.strip()


# SHA-256: FIPS 180-4's examples, then lengths around the block and padding boundaries against hashlib, whole and in pieces
check("SHA-256 of 'abc' (FIPS 180-4)", run("sha", b"abc".hex()) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
check("SHA-256 of the empty message", run("sha", "") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
two = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
check("SHA-256 of the two-block message (FIPS 180-4)", run("sha", two.hex()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1")
bad = [n for n in (1, 55, 56, 57, 63, 64, 65, 119, 120, 128, 1000) for piece in (0, 1, 7, 64)
       if run("sha", bytes(range(256)).hex() * 4 if n == 1000 else (bytes(i % 251 for i in range(n))).hex(), *(str(piece),) if piece else ())
       != hashlib.sha256(bytes(range(256)) * 4 if n == 1000 else bytes(i % 251 for i in range(n))).hexdigest()]
check("SHA-256 at the block and padding boundaries, whole and in pieces, as hashlib", not bad, str(bad))

# HMAC-SHA-256: RFC 4231's test cases 1, 2, 3 and 6 (a key longer than a block)
RFC = [("0b" * 20, b"Hi There".hex(), "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"),
       (b"Jefe".hex(), b"what do ya want for nothing?".hex(), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"),
       ("aa" * 20, "dd" * 50, "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"),
       ("aa" * 131, b"Test Using Larger Than Block-Size Key - Hash Key First".hex(), "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54")]
for i, (k, d, want) in enumerate(RFC):
    check(f"HMAC-SHA-256, RFC 4231 case {(1, 2, 3, 6)[i]}", run("hmac", k, d) == want)

# the handshake's proofs
key, other = os.urandom(32), os.urandom(32)
cc, cs = os.urandom(32), os.urandom(32)


def proof(k, role, a, b):
    return run("proof", k.hex(), str(role), a.hex(), b.hex())


def ref(k, role, a, b):
    return hmac.new(k, LABEL + bytes([role]) + a + b, hashlib.sha256).hexdigest()


check("a proof is HMAC-SHA-256(key, label || role || both challenges), as Python's hmac", all(proof(key, r, cc, cs) == ref(key, r, cc, cs) for r in (1, 2, 3, 4)))
check("another key gives another proof", proof(other, 1, cc, cs) != proof(key, 1, cc, cs))
check("each of the four roles gives another proof (one side's proof is not the other's, nor the other link's)",
      len({proof(key, r, cc, cs) for r in (1, 2, 3, 4)}) == 4)
check("a recorded proof does not fit a new challenge from either side",
      proof(key, 1, cc, cs) not in (proof(key, 1, cc, os.urandom(32)), proof(key, 1, os.urandom(32), cs)))
check("the two challenges are not interchangeable", proof(key, 1, cc, cs) != proof(key, 1, cs, cc))
p = proof(key, 1, cc, cs)
check("the comparison: equal, and different in the first, a middle and the last byte",
      run("same", p, p) == "1" and all(run("same", p, p[:i] + ("0" if p[i] != "0" else "1") + p[i + 1:]) == "0" for i in (0, 31, 63)))
r = run("random").split()
check("two draws of random bytes differ, 32 bytes each", len(r) == 2 and r[0] != r[1] and all(len(x) == 64 for x in r))

# the key of the environment
check("no variable: no key", run("load") == "none")
check("STBL_CLUSTER_KEY: the key is its bytes", run("load", env={"STBL_CLUSTER_KEY": "0123456789abcdef-key"}) == "key " + b"0123456789abcdef-key".hex())
check("a key under 16 bytes is an error that says so", run("load", env={"STBL_CLUSTER_KEY": "short"}).startswith("error STBL_CLUSTER_KEY: the key has 5 bytes"))
kf = os.path.join(TMP, "key")
with open(kf, "w") as f:
    f.write("file-key-0123456789abcdef\n")
os.chmod(kf, 0o600)
check("STBL_CLUSTER_KEY_FILE: the file's bytes without the trailing newline",
      run("load", env={"STBL_CLUSTER_KEY_FILE": kf}) == "key " + b"file-key-0123456789abcdef".hex())
os.chmod(kf, 0o640)
check("a key file its group can read is an error that says so", "only its owner can read" in run("load", env={"STBL_CLUSTER_KEY_FILE": kf}))
os.chmod(kf, 0o600)
check("a key file that is not there is an error that names it", run("load", env={"STBL_CLUSTER_KEY_FILE": kf + ".none"}) == f"error STBL_CLUSTER_KEY_FILE: cannot read {kf}.none")
check("both variables set is an error", run("load", env={"STBL_CLUSTER_KEY": "0123456789abcdef", "STBL_CLUSTER_KEY_FILE": kf}).startswith("error STBL_CLUSTER_KEY and"))
with open(kf, "w") as f:
    f.write("\n")
check("an empty key file is an error", run("load", env={"STBL_CLUSTER_KEY_FILE": kf}).startswith("error STBL_CLUSTER_KEY_FILE: the key has 0 bytes"))

print(f"test_cluster_key: {len(FAILED)} failed")
sys.exit(1 if FAILED else 0)
