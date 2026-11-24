#!/bin/bash
# STBL_ENT checks without a GPU (macOS or Linux; CPU seconds, about 0.6 GB of disk in OUT):
#   1. roundtrip: core/ent_format.h on synthetic FP8 of every kind (and on the FILEs given: real expert matrices);
#   2. the converter on a small stand-in checkpoint (fake_small.py: GLM names and shapes, layers 3 and 45, 4 experts): a whole
#      run, entcheck over every piece; a run stopped after one layer, refused while a layer .part is left, then resumed: the
#      same bytes as the whole run; a rerun of a finished directory does nothing; a changed source byte is caught by entcheck.
#   3. the io_uring reader with the decode (uring_loop_ent) is uring_loop line for line outside its ENT hooks.
# The load checks against a whole stand-in checkpoint: scripts/glm_v1/run.sh, then fake_ent.py on its fake-ckpt and the smoke with
# STBL_ENT=<that> STBL_ENT_SAMPLE=0 (the load passes ent_open and stops at "needs STBL_URING", the smoke's setting).
#   run.sh CONFIG_JSON OUT [FILE...]   (OUT: an empty directory; about 0.7 GB on disk. An OUT that holds a previous run is refused,
#   never cleared: remove it, or give another. Refuses to start with less than 10 GB free where OUT is, exit 3.)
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
echo "ent checks: $out takes $(du -sk "$out" | awk '{ printf "%.2f GB", $1 / 1048576 }') on disk"
exit $fail
