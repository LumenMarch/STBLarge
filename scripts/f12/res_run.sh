#!/bin/bash
# STBL_F12_RES checks without a GPU (macOS or Linux; CPU only; the stand-in is sparse and its resident matrices zeros, so little
# disk is used; not on a machine while it measures speed):
#   0. copies: scripts/f12/check_res_copy.py (HyResRecipe's attention line for line against the originals);
#   1. format: core/wv12_format.h on synthetic matrices (normal, every exponent, Inf / NaN / subnormals, a lane over 255
#      escapes), each block decoded back bit for bit (scripts/f12/wv12rt.cpp);
#   2. convert: a stand-in checkpoint (fake_small.py) through f12resconv: every block read back and compared; a rerun stops at
#      the manifest;
#   3. load: resload with STBL_F12_RES=1 (linear_gate / q_b / o_proj of every layer in their wv12 form, the rest as before) and
#      without (all BF16);
#   3b. scope: a second conversion with --skip-shape 8192x1024 (the 32-head layers' q_b_proj left BF16, named on skip lines):
#      the load takes the other matrices in wv12 form and exactly those as BF16; refused when a skip line is missing or names
#      another offset;
#   4. refusals: another config.json; in a matrix the sample check does not pick, a changed byte (the block's CRC32C) and a
#      broken row record; a matrix named twice; a total line that does not add up; a changed byte with its CRC32C made to fit
#      (the sample check); no manifest; STBL_HY_SCOUT_Q4 with it;
#   5. smoke: scripts/hy4_v1/smoke.cpp with STBL_F12_RES=1 (every host step; the kernels stubbed, the wv12 kernel as covering
#      and saying that it ran: the forwards took HyResRecipe's copies).
#   res_run.sh HEADERS_JSON CKPT_FILES [OUT]
# HEADERS_JSON, CKPT_FILES: as scripts/hy4_v1/run.sh. OUT (else $F12RES_V1_OUT, else ${TMPDIR:-/tmp}/stbl-f12res-v1): one fixed
# directory a rerun writes over (builds, the stand-in and its directory, logs; keep it out of any repository). A rerun with the same stand-in (fake32.args) reuses it and its
# converted directory; another stand-in, or a directory of another manifest format, is refused, not removed. Refuses to start
# with less than 10 GB free where OUT is (the stand-in is sparse, about 0.9 GB; the converted directory of its zero matrices
# and the refusal tests' clones take little). PYTHON: an interpreter with numpy. Exit 0 when all pass.
set -u
hp="$(cd "$(dirname "${1:?HEADERS_JSON}")" && pwd)/$(basename "$1")"; files="$(cd "${2:?CKPT_FILES}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."; hc="$here/../hostcheck"; rec="$here/../generic_v1/inc-rec"
out="${3:-${F12RES_V1_OUT:-${TMPDIR:-/tmp}/stbl-f12res-v1}}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
free_gb=$(df -Pk "$out" | awk 'NR == 2 {print int($4 / 1048576)}')
[ "$free_gb" -ge 10 ] || { echo "res_run: $free_gb GB free where $out is, under 10: not started"; exit 3; }
py="${PYTHON:-python3}"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
export PYTHONDONTWRITEBYTECODE=1
[ "$(uname)" = Darwin ] && export STBL_ENGRAM_URING=0
fail=0
pats=('model.layers.{L}.self_attn.linear_gate.weight' 'model.layers.{L}.self_attn.q_b_proj.weight' 'model.layers.{L}.self_attn.o_proj.weight')

build() {  # as scripts/f12/run.sh's: the wv12 kernel's stub returns 1 (it covers the checkpoint's shapes)
    local name=$1 src=$2; shift 2
    sh "$root/stbl/gen_models.sh" || exit 2
    "$cxx" -O1 -std=c++17 -w "$@" -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ "$src" -o "$out/$name.o" ||
        { echo "$name: build failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors.o" || exit 2
    local host=()  # the recipes' host-only compile units (stbl/Makefile's RECIPE_HOST)
    for u in "$root"/stbl/models/*/*.cpp; do
        [ -f "$u" ] || continue
        "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c "$u" -o "$out/host_$(basename "$u" .cpp).o" || exit 2
        host+=("$out/host_$(basename "$u" .cpp).o")
    done
    # the wv12 kernel's stub also says once that it ran (smoke: the forwards took HyResRecipe's copies)
    { echo '#include <stdio.h>'; nm -u "$out/$name.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' | grep '^stbl_' | sort -u |
        awk '{ print "extern \"C\" long " $0 " () { " ($0 == "stbl_gemv_wv_f12" ? "static int c; if (!c++) fputs(\"stub: stbl_gemv_wv_f12 ran\\n\", stderr); " : "") "return " (($0 == "stbl_gemv_f12_cols" || $0 == "stbl_gemv_wv_f12") ? 1 : 0) "; }" }'; } > "$out/stubs_$name.cpp"
    "$cxx" -c "$out/stubs_$name.cpp" -o "$out/stubs_$name.o" &&
        "$cxx" "$out/$name.o" "$out/safetensors.o" ${host[@]+"${host[@]}"} "$out/stubs_$name.o" -ldl -lpthread -o "$out/$name" || { echo "$name: link failed"; exit 2; }
}
expect() {
    if grep -q -- "$2" "$3"; then echo "$1: ok"; else echo "$1: FAIL (no \"$2\" in $3)"; fail=1; fi
}

echo "== 0. copies (HyResRecipe's attention against the originals)"
"$py" -B "$here/check_res_copy.py" "$root" || fail=1

echo "== 1. format"
"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/wv12rt.cpp" -o "$out/wv12rt" || exit 2
"$out/wv12rt" || fail=1

echo "== 2. convert"
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$root/stbl/f12resconv.cpp" "$root/stbl/safetensors.cpp" -o "$out/f12resconv" || exit 2
ck="$out/fake32"
fargs="$hp $files 32 --fill 7 1,41"
if [ -f "$ck/config.json" ]; then
    [ "$(cat "$ck.args" 2>/dev/null)" = "$fargs" ] || { echo "res_run: $ck was made with other arguments ($ck.args): not reused, not removed"; exit 2; }
else
    "$py" "$here/fake_small.py" "$hp" "$files" "$ck" 32 --fill 7 1,41 || exit 2
    echo "$fargs" > "$ck.args"
fi
for dd in "$ck.f12res" "$ck.f12res-skip"; do
    if [ -f "$dd/res.manifest" ] && [ "$(head -1 "$dd/res.manifest")" != "stbl-f12res 2" ]; then
        echo "res_run: $dd holds another manifest format ($(head -1 "$dd/res.manifest")): not reused, not removed"; exit 2
    fi
done
[ -f "$ck.f12res/res.manifest" ] || "$out/f12resconv" --min-free-gb 1 --tag v1 --model-type hy_v4_flash "$ck" "$ck.f12res" "${pats[@]}" > "$out/convert.log" 2>&1 || {
    echo "convert: FAIL"; tail -5 "$out/convert.log"; exit 1; }
tail -1 "$out/convert.log"
"$out/f12resconv" "$ck" "$ck.f12res" "${pats[@]}" > "$out/convert2.log" 2>&1
expect "convert: a rerun stops at the manifest" "already converted" "$out/convert2.log"
expect "convert: every matrix read back and compared" "verified" "$out/convert.log"

echo "== 3. load"
build resload "$here/resload.cpp" -I"$rec"
STBL_F12_RES=1 "$out/resload" "$ck" > "$out/load-res.txt" 2> "$out/load-res.err" || fail=1
tail -1 "$out/load-res.txt"
expect "load: the switch took every matrix" "126 matrices in wv12 form" "$out/load-res.txt"
expect "load: the sample check ran" "sample check 4 matrices decoded identical" "$out/load-res.err"
"$out/resload" "$ck" > "$out/load-raw.txt" 2> "$out/load-raw.err" || fail=1
tail -1 "$out/load-raw.txt"
expect "load: off leaves BF16" "0 matrices in wv12 form (switch off), all as expected" "$out/load-raw.txt"

echo "== 3b. scope"
ks="$ck.f12res-skip"
[ -f "$ks/res.manifest" ] || "$out/f12resconv" --min-free-gb 1 --tag v1 --model-type hy_v4_flash --skip-shape 8192x1024 "$ck" "$ks" "${pats[@]}" > "$out/convert-skip.log" 2>&1 || {
    echo "convert --skip-shape: FAIL"; tail -5 "$out/convert-skip.log"; exit 1; }
tail -1 "$out/convert-skip.log"
nsk=$(grep -c '^skip ' "$ks/res.manifest"); nmat=$(grep -c '^mat ' "$ck.f12res/res.manifest")
expect "scope: the converter left the 8192 x 1024 matrices BF16 ($nsk)" "($nsk of skipped shapes left BF16)" "$out/convert-skip.log"
STBL_F12_RES="$ks" RESLOAD_SKIP_SHAPE=8192x1024 "$out/resload" "$ck" > "$out/load-skip.txt" 2> "$out/load-skip.err" || fail=1
tail -1 "$out/load-skip.txt"
expect "scope: the load took $((nmat - nsk)) in wv12 form, the skipped ones BF16" "$((nmat - nsk)) matrices in wv12 form (switch on), all as expected" "$out/load-skip.txt"
expect "scope: the load names the scope" "$nsk left BF16 (scope skip-shape 8192x1024)" "$out/load-skip.err"
for d in skip-missing skip-moved; do mkdir -p "$out/$d"; ln -sf "$ks/res.bin" "$out/$d/"; done
awk '/^skip / && !d {d = 1; next} {print}' "$ks/res.manifest" > "$out/skip-missing/res.manifest"
awk '/^skip / && !d {$4 = $4 + 2; d = 1} {print}' "$ks/res.manifest" > "$out/skip-moved/res.manifest"
STBL_F12_RES="$out/skip-missing" "$out/resload" "$ck" > "$out/refuse9.txt" 2>&1
expect "refuse: a skipped matrix not named" "not in res.manifest" "$out/refuse9.txt"
STBL_F12_RES="$out/skip-moved" "$out/resload" "$ck" > "$out/refuse10.txt" 2>&1
expect "refuse: a skip line of another offset" "not the manifest's skipped tensor" "$out/refuse10.txt"

echo "== 4. refusals"
for d in bad-config bad-byte bad-rec twice bad-total fit-crc; do mkdir -p "$out/$d"; done
man="$ck.f12res/res.manifest"
sed 's/^config_crc32c .*/config_crc32c 00000000/' "$man" > "$out/bad-config/res.manifest"
for d in bad-config twice bad-total; do ln -sf "$ck.f12res/res.bin" "$out/$d/"; done
clone() {  # a copy of res.bin that keeps the stand-in's holes (an APFS clone on macOS)
    [ -f "$1/res.bin" ] && return 0
    if [ "$(uname)" = Darwin ]; then cp -c "$ck.f12res/res.bin" "$1/res.bin"; else cp --sparse=always "$ck.f12res/res.bin" "$1/res.bin"; fi
}
poke() { "$py" -c "import sys; f = open(sys.argv[1], 'r+b'); f.seek(int(sys.argv[2])); f.write(bytes([int(sys.argv[3])])); f.close()" "$@"; }
# the matrix the byte tests change: the 60th of the manifest (fields: tensor shard offset rows k at bytes escapes crc)
read -r _ mt _ _ mr mk mat mby _ mcrc <<< "$(grep '^mat ' "$man" | sed -n 60p)"
dense=$((mr * mk * 3 / 2))
for d in bad-byte bad-rec fit-crc; do cp "$man" "$out/$d/"; clone "$out/$d" || exit 2; done
poke "$out/bad-byte/res.bin" $((mat + 100)) 1
poke "$out/bad-rec/res.bin" $((mat + dense + 16)) 1   # row 0, lane 0: one escape that is not there
poke "$out/fit-crc/res.bin" $((mat + 100)) 1
fit=$("$out/wv12rt" crc "$out/fit-crc/res.bin" "$mat" "$mby") || exit 2
sed "s|^mat $mt \(.*\) $mcrc\$|mat $mt \1 $fit|" "$man" > "$out/fit-crc/res.manifest"
awk '/^mat / && !d {print; d = 1} {print}' "$man" > "$out/twice/res.manifest"
awk '/^total / {$2 = $2 + 1} {print}' "$man" > "$out/bad-total/res.manifest"
STBL_F12_RES="$out/bad-config" "$out/resload" "$ck" > "$out/refuse1.txt" 2>&1
expect "refuse: another config.json" "made from another config.json" "$out/refuse1.txt"
STBL_F12_RES="$out/bad-byte" STBL_F12_RES_SAMPLE=0 "$out/resload" "$ck" > "$out/refuse2.txt" 2>&1
expect "refuse: a changed byte, not sampled (CRC32C)" "$mt: its block is not the manifest's CRC32C" "$out/refuse2.txt"
STBL_F12_RES="$out/bad-rec" STBL_F12_RES_SAMPLE=0 "$out/resload" "$ck" > "$out/refuse5.txt" 2>&1
expect "refuse: a broken row record, not sampled" "$mt: its row records do not fit" "$out/refuse5.txt"
STBL_F12_RES="$out/twice" "$out/resload" "$ck" > "$out/refuse6.txt" 2>&1
expect "refuse: a matrix named twice" "names .* twice" "$out/refuse6.txt"
STBL_F12_RES="$out/bad-total" "$out/resload" "$ck" > "$out/refuse7.txt" 2>&1
expect "refuse: a total line that does not add up" "total line is not" "$out/refuse7.txt"
STBL_F12_RES="$out/fit-crc" STBL_F12_RES_SAMPLE=2000 "$out/resload" "$ck" > "$out/refuse8.txt" 2>&1
expect "refuse: a changed byte whose CRC32C fits (sample check)" "$mt: decoded, not the checkpoint's bytes" "$out/refuse8.txt"
STBL_F12_RES="$out/none" "$out/resload" "$ck" > "$out/refuse3.txt" 2>&1
expect "refuse: no manifest" "no res.manifest" "$out/refuse3.txt"
STBL_F12_RES=1 STBL_HY_SCOUT_Q4=1 "$out/resload" "$ck" > "$out/refuse4.txt" 2>&1
expect "refuse: with STBL_HY_SCOUT_Q4" "not with STBL_F12_RES" "$out/refuse4.txt"

echo "== 5. smoke"
build smoke "$here/../hy4_v1/smoke.cpp" -I"$rec"
STBL_F12_RES=1 "$out/smoke" "$ck" > "$out/smoke-res.txt" 2> "$out/smoke-res.err" || fail=1
tail -3 "$out/smoke-res.txt"
expect "smoke: the load took the wv12 form" "STBL_F12_RES: $ck.f12res" "$out/smoke-res.err"
expect "smoke: every step ran" "smoke: every step ran" "$out/smoke-res.txt"
expect "smoke: the attention took the wv12 kernel (HyResRecipe)" "stub: stbl_gemv_wv_f12 ran" "$out/smoke-res.err"
echo "res_run: $out takes $(du -sh "$out" | cut -f1) (APFS clones counted in full); $(df -h "$out" | awk 'NR == 2 {print $4}') free"
echo "f12res v1: $([ $fail = 0 ] && echo "all checks passed" || echo FAILED)"
exit $fail
