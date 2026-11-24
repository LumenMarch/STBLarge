#!/bin/bash
# STBL_F12 checks without a GPU (macOS or Linux; CPU only, a few minutes and about 16 GB of scratch disk; not on the GPU machine while a
# measurement runs):
#   1. roundtrip: core/f12_format.h on synthetic matrices and on REAL_DIR/*.bf16 (raw matrices cut from the official shards), each
#      decoded back bit for bit and its layout compared with the one the GPU kernel was checked on;
#   2. convert: a 32-expert stand-in checkpoint (fake_small.py: 2 x topk, the fewest the engine takes; layers 1 and 41 random, the rest zeros) through f12conv: every
#      layer read back and compared; a rerun stops at the manifest;
#   3. load: f12load with STBL_F12=1 (the slot and every MoE layer's segment table on the f12 blocks) and without (the checkpoint's);
#   4. refusals: a manifest of another config.json, a changed escape list (the load's sample check), a directory without manifest,
#      manifests with a line after end, no shard line, a shard / layer / block twice, no or a wrong total, overlapping blocks,
#      escapes out of order;
#   5. smoke: scripts/hy4_v1/smoke.cpp with STBL_F12=1 (every host step of forwards, rollbacks, both prefills, drafts; the kernels
#      stubbed, the f12 kernel as covering its shapes).
#   run.sh HEADERS_JSON CKPT_FILES [REAL_DIR] [OUT]
# HEADERS_JSON, CKPT_FILES: as scripts/hy4_v1/run.sh. OUT (else $F12_V1_OUT, else ${TMPDIR:-/tmp}/stbl-f12-v1, one fixed directory
# a rerun writes over): builds, the stand-in and its f12 directory, logs; throwaway, keep it out of any repository. Disk: the
# stand-in is sparse (about 0.9 GB on disk), its f12 directory is not (about 13 GB: every layer's blocks carry row records every
# few MB, and APFS leaves no hole that small; ext4 would not either without the converter skipping zero pages). So the first run
# into an OUT writes about 14 GB; a rerun with the same stand-in (F12_V1_FAKE, recorded in fake32.args) keeps the f12 directory
# (the converter stops at its manifest) and writes only small files over the old ones. An f12 directory of another stand-in in OUT
# is refused, never removed: remove it, or give another OUT. Refuses to start with less than 10 GB free where OUT is (exit 3);
# a first run (no f12 directory yet) also needs 20 GB. PYTHON: an interpreter with numpy. Exit 0 when all pass.
set -u
hp="$(cd "$(dirname "${1:?HEADERS_JSON}")" && pwd)/$(basename "$1")"; files="$(cd "${2:?CKPT_FILES}" && pwd)"; real="${3:-}"
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."; hc="$here/../hostcheck"; rec="$here/../generic_v1/inc-rec"
out="${4:-${F12_V1_OUT:-${TMPDIR:-/tmp}/stbl-f12-v1}}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
free_gb=$(df -k "$out" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
[ "$free_gb" -ge 10 ] || { echo "f12 v1: only $free_gb GB free where $out is (needs 10 GB to start): not run"; exit 3; }
[ -f "$out/fake32.f12/f12.manifest" ] || [ "$free_gb" -ge 20 ] ||
    { echo "f12 v1: no f12 directory in $out yet (a first run writes about 14 GB) and only $free_gb GB free (needs 20 GB): not run"; exit 3; }
py="${PYTHON:-python3}"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
export PYTHONDONTWRITEBYTECODE=1
[ "$(uname)" = Darwin ] && export STBL_ENGRAM_URING=0  # no io_uring here: the Engram rows by plain reads (as scripts/hy4_v1)
fail=0
pats=('model.layers.{L}.mlp.experts.gate_up_proj' 'model.layers.{L}.mlp.experts.down_proj')

# as scripts/hy4_v1/run.sh's build: stbl/model.cu host-only, every kernel entry point a stub returning 0, but the f12 kernel's
# returning 1 (it covers the checkpoint's shapes; returning 0 is the recipe's error)
build() {
    local name=$1 src=$2; shift 2
    sh "$root/stbl/gen_models.sh" || exit 2
    "$cxx" -O1 -std=c++17 -w "$@" -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ "$src" -o "$out/$name.o" ||
        { echo "$name: build failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors.o" || exit 2
    { echo '#include <stdlib.h>'; nm -u "$out/$name.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' | grep '^stbl_' | sort -u |
        awk '{ print "extern \"C\" long " $0 " () { return " ($0 == "stbl_gemv_f12_cols" ? 1 : 0) "; }" }'; } > "$out/stubs_$name.cpp"
    "$cxx" -c "$out/stubs_$name.cpp" -o "$out/stubs_$name.o" &&
        "$cxx" "$out/$name.o" "$out/safetensors.o" "$out/stubs_$name.o" -ldl -lpthread -o "$out/$name" || { echo "$name: link failed"; exit 2; }
}
expect() {  # expect WHAT PATTERN FILE: FILE has PATTERN
    if grep -q -- "$2" "$3"; then echo "$1: ok"; else echo "$1: FAIL (no \"$2\" in $3)"; fail=1; fi
}

echo "== 1. roundtrip"
"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/roundtrip.cpp" -o "$out/roundtrip" || exit 2
"$out/roundtrip" ${real:+"$real"/*.bf16} || fail=1

echo "== 2. convert"
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$root/stbl/f12conv.cpp" "$root/stbl/safetensors.cpp" -o "$out/f12conv" || exit 2
ck="$out/fake32"
fake_args="${F12_V1_FAKE:-32 --fill 7 1,41}"  # fake_small.py arguments after OUT (--fill-experts N: a smaller stand-in)
if [ -e "$ck.f12" ] && [ "$(cat "$ck.args" 2>/dev/null)" != "$fake_args" ]; then
    echo "convert: $ck.f12 is another stand-in's f12 directory (made with: $(cat "$ck.args" 2>/dev/null || echo unknown)); remove it, or give another OUT"
    exit 2
fi
"$py" "$here/fake_small.py" "$hp" "$files" "$ck" $fake_args || exit 2
echo "$fake_args" > "$ck.args"
[ -f "$ck.f12/f12.manifest" ] || "$out/f12conv" --threads 2 --min-free-gb 1 --tag v1 --model-type hy_v4_flash "$ck" "$ck.f12" "${pats[@]}" > "$out/convert.log" 2>&1 || {
    echo "convert: FAIL"; tail -5 "$out/convert.log"; exit 1; }
tail -2 "$out/convert.log"
"$out/f12conv" "$ck" "$ck.f12" "${pats[@]}" > "$out/convert2.log" 2>&1
expect "convert: a rerun stops at the manifest" "already converted" "$out/convert2.log"

echo "== 3. load"
build f12load "$here/f12load.cpp" -I"$rec"
STBL_F12=1 "$out/f12load" "$ck" > "$out/load-f12.txt" 2> "$out/load-f12.err" || fail=1
tail -1 "$out/load-f12.txt"; head -1 "$out/load-f12.txt"
expect "load: the sample check ran" "sample check 4 blocks decoded identical" "$out/load-f12.err"
"$out/f12load" "$ck" > "$out/load-raw.txt" 2> "$out/load-raw.err" || fail=1
tail -1 "$out/load-raw.txt"; head -1 "$out/load-raw.txt"

echo "== 4. refusals"
for d in bad-config bad-esc; do
    mkdir -p "$out/$d"
    for f in "$ck.f12"/L*.f12 "$ck.f12/index.bin"; do ln -sf "$f" "$out/$d/"; done
done
sed 's/^config_crc32c .*/config_crc32c 00000000/' "$ck.f12/f12.manifest" > "$out/bad-config/f12.manifest"
ln -sf "$ck.f12/exc.bin" "$out/bad-config/"
cp "$ck.f12/f12.manifest" "$out/bad-esc/"
"$py" -c "import sys; b = bytearray(open(sys.argv[1], 'rb').read()); b = bytes(x ^ 1 for x in b); open(sys.argv[2], 'wb').write(b)" \
    "$ck.f12/exc.bin" "$out/bad-esc/exc.bin"
STBL_F12="$out/bad-config" "$out/f12load" "$ck" > "$out/refuse1.txt" 2>&1
expect "refuse: another config.json" "made from another config.json" "$out/refuse1.txt"
STBL_F12="$out/bad-esc" STBL_F12_SAMPLE=400 "$out/f12load" "$ck" > "$out/refuse2.txt" 2>&1
expect "refuse: a changed escape list (sample check)" "decoded, not the checkpoint's bytes" "$out/refuse2.txt"
STBL_F12="$out/none" "$out/f12load" "$ck" > "$out/refuse3.txt" 2>&1
expect "refuse: no manifest" "no f12.manifest" "$out/refuse3.txt"
# manifests edited one way each (the directory's other files linked): every one refused, with its reason
mf() {  # NAME PYTHON-EXPRESSION over the manifest's lines L (a list), giving the new list
    mkdir -p "$out/m-$1"
    for f in "$ck.f12"/L*.f12 "$ck.f12/index.bin" "$ck.f12/exc.bin"; do ln -sf "$f" "$out/m-$1/"; done
    "$py" -c "import sys; L = open(sys.argv[1]).read().splitlines(); L = $2; open(sys.argv[2], 'w').write(chr(10).join(L) + chr(10))" \
        "$ck.f12/f12.manifest" "$out/m-$1/f12.manifest"
    STBL_F12="$out/m-$1" "$out/f12load" "$ck" > "$out/m-$1.txt" 2>&1
}
first() { echo "next(i for i, l in enumerate(L) if l.startswith('$1'))"; }
mf after-end "L + ['experts 512']"; expect "refuse: a line after end" "lines after its end line" "$out/m-after-end.txt"
mf no-shard "[l for l in L if not l.startswith('shard ')]"; expect "refuse: no shard line" "names no source shard" "$out/m-no-shard.txt"
mf dup-shard "L[:$(first 'shard ')] + [L[$(first 'shard ')]] + L[$(first 'shard '):]"; expect "refuse: a shard twice" "twice in f12.manifest" "$out/m-dup-shard.txt"
mf dup-layer "L[:$(first 'layer ')] + [L[$(first 'layer ')]] + L[$(first 'layer '):]"; expect "refuse: a layer twice" "twice:" "$out/m-dup-layer.txt"
mf dup-src "L[:$(first 'src ')] + [L[$(first 'src ')]] + L[$(first 'src '):]"; expect "refuse: a block twice" "twice:" "$out/m-dup-src.txt"
mf no-total "[l for l in L if not l.startswith('total ')]"; expect "refuse: no total line" "lacks its total line" "$out/m-no-total.txt"
mf bad-total "[('total %d %d %s %s' % (int(l.split()[1]), int(l.split()[2]) + 4096, l.split()[3], l.split()[4]) if l.startswith('total ') else l) for l in L]"
expect "refuse: a total that is not the layers'" "the total line" "$out/m-bad-total.txt"
mf overlap "[(' '.join(l.split()[:8] + ['0'] + l.split()[9:]) if l.startswith('src ') and l.split()[2] == '1' else l) for l in L]"
expect "refuse: overlapping blocks" "is not the manifest's" "$out/m-overlap.txt"
mf esc-order "[(' '.join(l.split()[:3] + [str(int(l.split()[3]) + 1)] + l.split()[4:]) if l.startswith('layer ') and l.split()[1] != '1' and int(l.split()[3]) else l) for l in L]"
expect "refuse: escapes out of order" "do not follow" "$out/m-esc-order.txt"

echo "== 5. smoke"
build smoke "$here/../hy4_v1/smoke.cpp" -I"$rec"
STBL_F12=1 "$out/smoke" "$ck" > "$out/smoke-f12.txt" 2> "$out/smoke-f12.err" || fail=1
cat "$out/smoke-f12.txt"
expect "smoke: the load took the f12 form" "STBL_F12: $ck.f12" "$out/smoke-f12.err"
expect "smoke: every step ran" "smoke: every step ran" "$out/smoke-f12.txt"
echo "f12 v1: $out takes $(du -sk "$out" | awk '{ printf "%.2f GB", $1 / 1048576 }') on disk"
echo "f12 v1: $([ $fail = 0 ] && echo "all checks passed" || echo FAILED)"
exit $fail
