#!/bin/bash
# STBL_ENT checks without a GPU (macOS or Linux; CPU seconds, about 0.6 GB of disk in OUT):
#   1. roundtrip: core/ent_format.h on synthetic FP8 of every kind (and on the FILEs given: real expert matrices);
#   2. the converter on a small stand-in checkpoint (fake_small.py: GLM names and shapes, layers 3 and 45, 4 experts): a whole
#      run, entcheck over every piece; a run stopped after one layer, refused while a layer .part is left, then resumed: the
#      same bytes as the whole run; a rerun of a finished directory does nothing; a changed source byte is caught by entcheck.
#   3. the io_uring reader with the decode (uring_loop_ent) is uring_loop line for line outside its ENT hooks.
#   4. with ENT_LOAD (a scripts/glm_v1/run.sh OUT of this tree): the load checks against its whole stand-in checkpoint:
#      fake_ent.py's directory loads with the sample check (it passes ent_open and stops at "needs STBL_URING", the smoke's
#      setting); manifests with a line after end, a layer / src / single line twice, an unknown line, no or a wrong total, no
#      index CRC, a changed index.bin / tables.bin, an index entry that is no piece, overlapping or reordered segments, two layers
#      at one place, a layer file outside the directory, a src missing or before its layer: each refused with its reason.
#   5. the decode-thread rule (core/ent_rule.h) on stand-in sysfs trees: one kind, two (a DGX Spark's), three, files missing, few CPUs.
#   [ENT_LOAD=GLM_V1_OUT] run.sh CONFIG_JSON OUT [FILE...]   (OUT: an empty directory; about 0.7 GB on disk. An OUT that holds a
#   previous run is refused, never cleared: remove it, or give another. Refuses to start with less than 10 GB free where OUT is, exit 3.)
set -u
cfg="$(cd "$(dirname "${1:?CONFIG_JSON}")" && pwd)/$(basename "$1")"; out="${2:?OUT}"; shift 2
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."
py="${PYTHON:-python3}"; cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mkdir -p "$out"; out="$(cd "$out" && pwd)"
free_gb=$(df -k "$out" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
[ "$free_gb" -ge 10 ] || { echo "ent checks: only $free_gb GB free where $out is (needs 10 GB): not run"; exit 3; }
[ -z "$(ls -A "$out")" ] || { echo "ent checks: $out holds a previous run (about 0.7 GB): remove it, or give another OUT; not run"; exit 2; }
fail=0
pats=(model.language_model.layers.{L}.mlp.experts.{E}.gate_proj.weight model.language_model.layers.{L}.mlp.experts.{E}.up_proj.weight
      model.language_model.layers.{L}.mlp.experts.{E}.down_proj.weight)
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$here/roundtrip.cpp" -o "$out/roundtrip" || exit 2
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$here/entcheck.cpp" -o "$out/entcheck" || exit 2
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$root/stbl/entconv.cpp" "$root/stbl/safetensors.cpp" -o "$out/entconv" || exit 2
"$out/roundtrip" "$@" > "$out/roundtrip.txt" || fail=1
echo "1 roundtrip: $(tail -1 "$out/roundtrip.txt")"
"$py" "$here/fake_small.py" "$cfg" "$out/ckpt" 4 || exit 2
conv() { "$out/entconv" --threads 4 --group 3 --min-free-gb 0 --tag test --model-type glm5_next "$out/ckpt" "$1" "${pats[@]}"; }
conv "$out/a" > "$out/a.log" 2>&1; rc=$?
"$out/entcheck" "$out/a" "$out/ckpt" --threads 4 > "$out/a-check.txt"; rc2=$?
[ $rc = 0 ] && [ $rc2 = 0 ] && echo "2a whole run: ok ($(grep '^entconv: .*GB as is' "$out/a.log" | tail -1 | sed 's/entconv: //'); $(head -1 "$out/a-check.txt"))" ||
    { echo "2a whole run: FAIL (entconv rc $rc, entcheck rc $rc2)"; fail=1; }
ENTCONV_STOP_AFTER=1 conv "$out/b" > "$out/b1.log" 2>&1; rc=$?
mkdir -p "$out/b-stray"; cp -R "$out/b/." "$out/b-stray/"; : > "$out/b-stray/L045.ent.part"
conv "$out/b-stray" > "$out/b-stray.log" 2>&1; rcs=$?
conv "$out/b" > "$out/b2.log" 2>&1; rc3=$?
same=1; for f in L003.ent L045.ent index.bin tables.bin stats.tsv; do cmp -s "$out/a/$f" "$out/b/$f" || same=0; done
diff <(grep -v '^tag' "$out/a/ent.manifest") <(grep -v '^tag' "$out/b/ent.manifest") > /dev/null || same=0
[ $rc = 6 ] && [ $rcs = 5 ] && [ $rc3 = 0 ] && [ $same = 1 ] && grep -q "resuming after layer 3" "$out/b2.log" &&
    echo "2b stopped, refused with a stray .part, resumed: ok (the same bytes as the whole run)" ||
    { echo "2b stop / refuse / resume: FAIL (rc $rc / $rcs / $rc3, same $same)"; fail=1; }
conv "$out/a" > "$out/a2.log" 2>&1 && grep -q "already converted" "$out/a2.log" && echo "2c rerun of a finished directory: ok (nothing done)" ||
    { echo "2c rerun: FAIL"; fail=1; }
"$py" - "$out/ckpt" <<'PY'
import json, struct, sys
d = sys.argv[1]; fn = d + "/model-00001-of-00002.safetensors"
with open(fn, "r+b") as f:
    n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
    t = h["model.language_model.layers.3.mlp.experts.2.down_proj.weight"]
    f.seek(8 + n + t["data_offsets"][0] + 12345); b = f.read(1); f.seek(8 + n + t["data_offsets"][0] + 12345); f.write(bytes([b[0] ^ 0x40]))
PY
"$out/entcheck" "$out/a" "$out/ckpt" --threads 2 > "$out/a-check2.txt"; rc=$?
[ $rc != 0 ] && grep -q "DIFFERS: layer 3 expert 2" "$out/a-check2.txt" && echo "2d a changed source byte: caught ($(grep '^checked' "$out/a-check2.txt"))" ||
    { echo "2d changed source byte: NOT CAUGHT"; fail=1; }
"$py" -B "$here/check_loop_copy.py" "$root" > "$out/loop.txt" && echo "3 $(cat "$out/loop.txt")" || { echo "3 $(cat "$out/loop.txt")"; fail=1; }
# 4. the load's manifest checks (ENT_LOAD = a scripts/glm_v1/run.sh OUT of this tree: its smoke and fake-ckpt): fake_ent.py's
#    directory loads (sample check on); each manifest / index / tables edited one way is refused with its reason (the files not
#    edited linked: a few MB a case)
if [ -n "${ENT_LOAD:-}" ]; then
    ck="$ENT_LOAD/fake-ckpt"; fe="$out/fent"
    "$py" -B "$here/fake_ent.py" "$ck" "$fe" > /dev/null || exit 2
    load() { STBL_ENT="$1" STBL_ENT_SAMPLE="${2:-0}" "$ENT_LOAD/smoke" "$ck" > "$1.txt" 2>&1; }
    expect() {  # WHAT TEXT FILE
        grep -q "$2" "$3" && echo "4 $1: ok" || { echo "4 $1: FAIL ($(grep -m1 'STBL_ENT' "$3"))"; fail=1; }
    }
    load "$fe" 4; expect "the stand-in directory loads (sample check of 4 experts)" "STBL_ENT: needs STBL_URING" "$fe.txt"
    mf() {  # NAME PYTHON over the manifest's lines L (a list) giving the new list; I / T: index / tables bytes (None: as is)
        local d="$out/m-$1"; mkdir -p "$d"
        for f in "$fe"/L*.ent; do ln -sf "$f" "$d/"; done
        "$py" -c "
import sys, struct
L = open(sys.argv[1] + '/ent.manifest').read().splitlines(); I = T = None
I0 = open(sys.argv[1] + '/index.bin', 'rb').read(); T0 = open(sys.argv[1] + '/tables.bin', 'rb').read()
$2
open(sys.argv[2] + '/ent.manifest', 'w').write(chr(10).join(L) + chr(10))
import os
for n, b in (('index.bin', I), ('tables.bin', T)):
    q = sys.argv[2] + '/' + n
    if b is None:
        os.path.lexists(q) or os.symlink(sys.argv[1] + '/' + n, q)
    elif os.path.islink(q):
        sys.exit('m-dir reused with another edit: ' + q)
    else:
        open(q, 'wb').write(b)
" "$fe" "$d" || exit 2
        load "$d"
    }
    at() { echo "next(i for i, l in enumerate(L) if l.startswith('$1'))"; }
    crc='
def crc(b):
    t = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8): c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        t[i] = c
    c = 0xFFFFFFFF
    for x in b: c = t[(c ^ x) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF'
    mf after-end "L = L + ['experts 4']"; expect "refuse: a line after end" "lines after its end line" "$out/m-after-end.txt"
    mf dup-layer "i = $(at 'layer '); L = L[:i + 1] + [L[i]] + L[i + 1:]"; expect "refuse: a layer twice" "twice: layer" "$out/m-dup-layer.txt"
    mf dup-src "i = $(at 'src '); L = L[:i + 1] + [L[i]] + L[i + 1:]"; expect "refuse: a src twice" "src twice" "$out/m-dup-src.txt"
    mf dup-experts "i = $(at 'experts '); L = L[:i + 1] + [L[i]] + L[i + 1:]"; expect "refuse: experts twice" "experts twice" "$out/m-dup-experts.txt"
    mf unknown "L = L[:-1] + ['scales 1'] + L[-1:]"; expect "refuse: an unknown line" "an unknown line" "$out/m-unknown.txt"
    mf no-total "L = [l for l in L if not l.startswith('total ')]"; expect "refuse: no total line" "incomplete" "$out/m-no-total.txt"
    mf bad-total "L = [('total %s %d %s %s %s' % (l.split()[1], int(l.split()[2]) + 4096, *l.split()[3:])) if l.startswith('total ') else l for l in L]"
    expect "refuse: a total that is not the index's" "the total line" "$out/m-bad-total.txt"
    mf no-index-crc "L = [l for l in L if not l.startswith('index_crc32c ')]"; expect "refuse: no index_crc32c" "incomplete" "$out/m-no-index-crc.txt"
    mf index-changed "I = bytearray(I0); I[9] ^= 1; I = bytes(I)"; expect "refuse: index.bin changed" "index.bin is not the one" "$out/m-index-changed.txt"
    mf tables-changed "T = bytearray(T0); T[0] = 3; T = bytes(T)"; expect "refuse: tables.bin changed" "tables.bin is not the one" "$out/m-tables-changed.txt"
    mf bad-entry "$crc
I = bytearray(I0); I[0:8] = struct.pack('<2I', 100, 0); I = bytes(I); L = [('index_crc32c %08x' % crc(I)) if l.startswith('index_crc32c ') else l for l in L]"
    expect "refuse: an index entry that is no piece (its CRC32C in the manifest)" "is neither a piece as is" "$out/m-bad-entry.txt"
    mf seg-overlap "L = [(' '.join(l.split()[:6] + ['0'])) if l.startswith('seg 1 ') else l for l in L]"
    expect "refuse: overlapping segments" "does not follow the previous one" "$out/m-seg-overlap.txt"
    mf seg-order "i = $(at 'seg 0 '); L[i], L[i + 1] = L[i + 1], L[i]"; expect "refuse: seg lines out of order" "out of order or twice" "$out/m-seg-order.txt"
    mf layer-place "ls = [i for i, l in enumerate(L) if l.startswith('layer ')]; L[ls[1]] = ' '.join(L[ls[1]].split()[:3] + ['0'])"
    expect "refuse: two layers at one place" "place or file is another layer's" "$out/m-layer-place.txt"
    mf layer-path "i = $(at 'layer '); L[i] = ' '.join(L[i].split()[:2] + ['../' + L[i].split()[2]] + L[i].split()[3:])"
    expect "refuse: a layer file outside the directory" "outside the directory" "$out/m-layer-path.txt"
    mf no-src "i = $(at 'src '); L = L[:i] + L[i + 1:]"; expect "refuse: a src missing" "src lines, not one for each" "$out/m-no-src.txt"
    mf src-first "i = $(at 'src '); j = $(at 'layer '); L = L[:j] + [L[i]] + L[j:i] + L[i + 1:]"; expect "refuse: a src before its layer" "src before its layer" "$out/m-src-first.txt"
fi
"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/rule_test.cpp" -o "$out/rule_test" || exit 2
"$out/rule_test" "$out/sysfs" > "$out/rule.txt" && echo "5 $(tail -1 "$out/rule.txt")" || { echo "5 $(tail -1 "$out/rule.txt")"; fail=1; }
echo "ent checks: $out takes $(du -sk "$out" | awk '{ printf "%.2f GB", $1 / 1048576 }') on disk"
exit $fail
