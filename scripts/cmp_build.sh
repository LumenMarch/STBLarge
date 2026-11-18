#!/usr/bin/env bash
# V0 of the generic-engine migration (S1, S10): build the engine from two trees and compare stbl/libstbl.so,
# the host .text section byte for byte and every kernel's SASS, without a GPU.
#
#   scripts/cmp_build.sh build SRC DEST     export SRC into DEST/stbl and run make there (DEST must not exist)
#   scripts/cmp_build.sh cmp DEST_A DEST_B  compare two builds: prints the report, exit 0 when the host .text and
#                                           every kernel's SASS are the same, 1 when not
#   scripts/cmp_build.sh SRC_A SRC_B OUT    both builds (OUT/A, OUT/B), then the comparison into OUT/report.txt
#
# SRC: a revision of this repository (git archive of its stbl/), or a directory holding a stbl/ tree (for example one
# split with scripts/split_engine.py --line-directives). STBL_REPO: the repository (default: the one this script is in).
# Where they differ, the report lists the host functions whose code differs (addresses taken out, so that a function
# that only moved counts as the same) and the kernels whose SASS differs, raw and with the anonymous namespace's
# per-compile-unit id taken out of the names.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${STBL_REPO:-$(dirname "$HERE")}
CUDA=${CUDA_HOME:-/usr/local/cuda}
CUOBJDUMP=$(command -v cuobjdump || echo "$CUDA/bin/cuobjdump")

build() {  # SRC DEST
    local src=$1 dest=$2
    if [ -e "$dest" ]; then echo "cmp_build: $dest exists" >&2; return 2; fi
    mkdir -p "$dest"
    if [ -d "$src/stbl" ]; then
        cp -r "$src/stbl" "$dest/"
        rm -f "$dest/stbl/libstbl.so"
        echo "source: directory $src" > "$dest/source.txt"
    else
        git -c safe.directory='*' -C "$REPO" archive "$src" stbl | tar x -C "$dest" || return 2
        echo "source: $(git -c safe.directory='*' -C "$REPO" log -1 --format='%h %s' "$src")" > "$dest/source.txt"
    fi
    local t0=$SECONDS
    make -C "$dest/stbl" > "$dest/build.log" 2>&1
    local rc=$?
    echo "make rc $rc, $((SECONDS - t0)) s" >> "$dest/source.txt"
    cat "$dest/source.txt"
    [ $rc -eq 0 ] || { tail -30 "$dest/build.log"; return 2; }
}

dump() {  # DEST: the pieces the comparison reads
    local d=$1 so=$1/stbl/libstbl.so
    sha256sum "$so" | cut -d' ' -f1 > "$d/sha256"
    readelf -S -W "$so" > "$d/sections.txt"
    objcopy -O binary --only-section=.text "$so" "$d/text.bin"
    objdump -d --no-show-raw-insn -C "$so" --section=.text > "$d/text.asm"
    "$CUOBJDUMP" -sass "$so" > "$d/sass.txt" 2> "$d/sass.err"
}

cmp_builds() {  # DEST_A DEST_B
    local a=$1 b=$2
    for d in "$a" "$b"; do [ -f "$d/text.bin" ] || dump "$d"; done
    python3 - "$a" "$b" <<'EOF'
import re, sys
a, b = sys.argv[1:3]
rd = lambda d, f: open(f"{d}/{f}", errors="replace").read()
out, bad = [], False
out.append(f"A: {rd(a, 'source.txt').strip()} | B: {rd(b, 'source.txt').strip()}".replace("\n", ", "))
same_so = rd(a, "sha256") == rd(b, "sha256")
out.append(f"libstbl.so: {'identical file' if same_so else 'files differ'}")

def sections(d):
    s = {}
    for ln in rd(d, "sections.txt").splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+[0-9a-f]+\s+([0-9a-f]+)", ln)
        if m:
            s[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
    return s
sa, sb = sections(a), sections(b)
diff_sec = [f"{n} {sa.get(n)} / {sb.get(n)}" for n in sorted(set(sa) | set(sb)) if sa.get(n) != sb.get(n)]
out.append("sections (address, size): " + ("all the same" if not diff_sec else "differ: " + "; ".join(diff_sec)))

ta, tb = open(f"{a}/text.bin", "rb").read(), open(f"{b}/text.bin", "rb").read()
nd = sum(x != y for x, y in zip(ta, tb)) + abs(len(ta) - len(tb))
out.append(f"host .text: {len(ta)} / {len(tb)} bytes, {'byte for byte the same' if ta == tb else f'{nd} bytes differ'}")
if ta != tb:
    bad = True
    def funcs(d):  # function -> its instructions, addresses and address-derived operands taken out
        f, cur = {}, None
        for ln in rd(d, "text.asm").splitlines():
            m = re.match(r"[0-9a-f]+ <(.+)>:$", ln)
            if m:
                cur = m.group(1); f[cur] = []; continue
            if cur and "\t" in ln:
                ins = ln.split("\t", 1)[1]
                ins = re.sub(r"-?0x[0-9a-f]+\(%rip\)", "RIP", ins)
                ins = re.sub(r"\b[0-9a-f]{4,}\b", "ADDR", ins)
                ins = re.sub(r"<[^>]*>", "<SYM>", ins) if "rip" in ins else re.sub(r"\+0x[0-9a-f]+>", ">", ins)
                f[cur].append(ins)
        return f
    fa, fb = funcs(a), funcs(b)
    only = sorted(set(fa) ^ set(fb))
    chg = sorted(n for n in set(fa) & set(fb) if fa[n] != fb[n])
    out.append(f"  functions only on one side: {len(only)}" + "".join(f"\n    {n}" for n in only[:40]))
    out.append(f"  functions whose code differs (addresses taken out): {len(chg)}" + "".join(f"\n    {n}" for n in chg[:60]))

def kernels(d, norm):
    k, cur = {}, None
    for ln in rd(d, "sass.txt").splitlines():
        if norm:
            ln = re.sub(r"_GLOBAL__N__[0-9A-Za-z]+_\d+_\w+?_[0-9a-f]{8}", "_GLOBAL__N__", ln)
        m = re.match(r"\s*Function : (\S+)", ln)
        if m:
            cur = m.group(1); k[cur] = []; continue
        if cur and ln.strip() and not ln.lstrip().startswith(("Fatbin", "code for", "arch =", "identifier", "producer",
                                                               "host =", "compile_size", ".section", "...")):
            k[cur].append(ln.strip())
    return k
if rd(a, "sass.err").strip() or rd(b, "sass.err").strip():
    out.append("cuobjdump: " + (rd(a, "sass.err") + rd(b, "sass.err")).strip()[:500])
for norm in (False, True):
    ka, kb = kernels(a, norm), kernels(b, norm)
    only = sorted(set(ka) ^ set(kb))
    chg = sorted(n for n in set(ka) & set(kb) if ka[n] != kb[n])
    tag = "names with the anonymous-namespace id taken out" if norm else "raw names"
    out.append(f"SASS ({tag}): {len(ka)} / {len(kb)} kernels, {len(only)} only on one side, {len(chg)} differ"
               + "".join(f"\n    only: {n}" for n in only[:20]) + "".join(f"\n    differs: {n}" for n in chg[:40]))
    if norm and (only or chg):
        bad = True
out.append("V0 PASS" if not bad else "V0 DIFFER")
print("\n".join(out))
sys.exit(1 if bad else 0)
EOF
}

case "${1:-}" in
    build) [ $# -eq 3 ] || exit 2; build "$2" "$3" ;;
    cmp) [ $# -eq 3 ] || exit 2; cmp_builds "$2" "$3" ;;
    "" | -h | --help) sed -n '2,17p' "$0"; exit 2 ;;
    *) [ $# -eq 3 ] || { sed -n '2,17p' "$0"; exit 2; }
       build "$1" "$3/A" || exit 2
       build "$2" "$3/B" || exit 2
       cmp_builds "$3/A" "$3/B" | tee "$3/report.txt"
       exit "${PIPESTATUS[0]}" ;;
esac
