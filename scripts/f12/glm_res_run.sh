#!/bin/bash
# STBL_F12_RES on GLM-5.3-Flash, checks without a GPU (macOS or Linux; CPU only; the stand-in is sparse and its matrices zeros,
# so little disk is used; not on a machine while it measures speed):
#   0. copies: scripts/f12/check_glm_res_copy.py (GlmResRecipe's copies line for line against the originals);
#   1. decode: the prefill decode's per-thread routine against the wv12 encoder (scripts/f12/glm_res_dec_test.cpp);
#   2. convert: the stand-in checkpoint (scripts/glm_v1/fake_ckpt.py) through f12resconv with the four KDA patterns: without
#      --not-bf16 pass it stops at the MLA layers' FP8 o_proj; with it, 136 matrices, each read back and compared, the FP8 ones
#      counted; a rerun stops at the manifest;
#   3. load: glm_resload with STBL_F12_RES=1 (the KDA layers' q / k / v / o in their wv12 form, GlmResRecipe) and without (all
#      BF16, GlmRecipe);
#   4. refusals: another config.json; in a matrix the sample check does not pick, a changed byte (the block's CRC32C) and a broken
#      row record; a matrix named twice; a total line that does not add up; a changed byte with its CRC32C made to fit (the
#      sample check); no manifest;
#   5. smoke: scripts/glm_v1/smoke.cpp with STBL_F12_RES=1 (every host step; the kernels stubbed, the wv12 GEMV and the
#      prefill decode as covering and counting their calls: the forwards took GlmResRecipe's copies, and the layer-wise prefill
#      decoded each KDA matrix once a pass: 300 tokens in two sub-chunks and 100 in one, 2 x 136 decodes).
#   glm_res_run.sh HEADERS_JSON CKPT_FILES [OUT]
# HEADERS_JSON, CKPT_FILES: as scripts/glm_v1/run.sh. OUT (else $GLMRES_V1_OUT, else ${TMPDIR:-/tmp}/stbl-glm-res-v1): one fixed
# directory a rerun writes over (keep it out of any repository); a rerun reuses its stand-in and converted directory, a directory
# of another manifest format is refused, not removed. Refuses to start with less than 10 GB free where OUT is. Exit 0: all pass.
set -u
hp="$(cd "$(dirname "${1:?HEADERS_JSON}")" && pwd)/$(basename "$1")"; files="$(cd "${2:?CKPT_FILES}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."; hc="$here/../hostcheck"; rec="$here/../generic_v1/inc-rec"
out="${3:-${GLMRES_V1_OUT:-${TMPDIR:-/tmp}/stbl-glm-res-v1}}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
free_gb=$(df -Pk "$out" | awk 'NR == 2 {print int($4 / 1048576)}')
[ "$free_gb" -ge 10 ] || { echo "glm_res_run: $free_gb GB free where $out is, under 10: not started"; exit 3; }
py="${PYTHON:-python3}"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
export PYTHONDONTWRITEBYTECODE=1
fail=0
P='model.language_model.layers.{L}.self_attn.'
pats=("${P}q_proj.weight" "${P}k_proj.weight" "${P}v_proj.weight" "${P}o_proj.weight")

build() {  # as scripts/glm_v1/run.sh's smoke, with the recipes' host units; the wv12 GEMV and the decode stubs cover and count
    local name=$1 src=$2; shift 2
    sh "$root/stbl/gen_models.sh" || exit 2
    "$cxx" -O1 -std=c++17 -w "$@" -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ "$src" -o "$out/$name.o" ||
        { echo "$name: build failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors.o" || exit 2
    local host=()
    for u in "$root"/stbl/models/*/*.cpp; do
        [ -f "$u" ] || continue
        "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c "$u" -o "$out/host_$(basename "$u" .cpp).o" || exit 2
        host+=("$out/host_$(basename "$u" .cpp).o")
    done
    { echo '#include <stdio.h>'; nm -u "$out/$name.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' | grep '^stbl_' | sort -u |
        awk '{ c = ($0 == "stbl_gemv_wv_f12" || $0 == "stbl_glm_wv12_decode");
               print "extern \"C\" long " $0 " () { " (c ? "static int n; fprintf(stderr, \"stub: " $0 " call %d\\n\", ++n); return 1; }" : "return 0; }") }'; } > "$out/stubs_$name.cpp"
    "$cxx" -c "$out/stubs_$name.cpp" -o "$out/stubs_$name.o" &&
        "$cxx" "$out/$name.o" "$out/safetensors.o" ${host[@]+"${host[@]}"} "$out/stubs_$name.o" -ldl -lpthread -o "$out/$name" || { echo "$name: link failed"; exit 2; }
}
expect() {
    if grep -q -- "$2" "$3"; then echo "$1: ok"; else echo "$1: FAIL (no \"$2\" in $3)"; fail=1; fi
}

echo "== 0. copies (GlmResRecipe's against the originals)"
"$py" -B "$here/check_glm_res_copy.py" "$root" || fail=1

echo "== 1. decode"
"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/glm_res_dec_test.cpp" -o "$out/glm_res_dec_test" || exit 2
"$out/glm_res_dec_test" | tail -1 || fail=1
"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/wv12rt.cpp" -o "$out/wv12rt" || exit 2

echo "== 2. convert"
"$cxx" -O2 -std=c++17 -pthread -I"$root/stbl" "$root/stbl/f12resconv.cpp" "$root/stbl/safetensors.cpp" -o "$out/f12resconv" || exit 2
ck="$out/fake-ckpt"
[ -f "$ck/config.json" ] || "$py" "$root/scripts/glm_v1/fake_ckpt.py" "$hp" "$files" "$ck" || exit 2
if [ -f "$ck.f12res/res.manifest" ] && [ "$(head -1 "$ck.f12res/res.manifest")" != "stbl-f12res 2" ]; then
    echo "glm_res_run: $ck.f12res holds another manifest format: not reused, not removed"; exit 2
fi
"$out/f12resconv" --min-free-gb 1 --tag v1 --model-type glm5_next "$ck" "$out/stop.f12res" "${pats[@]}" > "$out/convert-stop.log" 2>&1
echo "convert without --not-bf16 pass: rc $?"
expect "convert: stops at an FP8 match by default" "o_proj.weight: not a 2-D BF16 tensor" "$out/convert-stop.log"
[ -f "$ck.f12res/res.manifest" ] || "$out/f12resconv" --min-free-gb 1 --tag v1 --model-type glm5_next --not-bf16 pass "$ck" "$ck.f12res" "${pats[@]}" > "$out/convert.log" 2>&1 || {
    echo "convert: FAIL"; tail -5 "$out/convert.log"; exit 1; }
tail -1 "$out/convert.log"
expect "convert: 136 matrices, the FP8 o_proj passed over" "f12resconv: 136 matrices (0 of skipped shapes left BF16, 12 not BF16 passed over)" "$out/convert.log"
expect "convert: every matrix read back and compared" "verified" "$out/convert.log"
expect "convert: the scope line says so" "^scope not-bf16 pass" "$ck.f12res/res.manifest"
"$out/f12resconv" "$ck" "$ck.f12res" "${pats[@]}" > "$out/convert2.log" 2>&1
expect "convert: a rerun stops at the manifest" "already converted" "$out/convert2.log"

echo "== 3. load"
build glm_resload "$here/glm_resload.cpp" -I"$rec"
STBL_F12_RES=1 "$out/glm_resload" "$ck" > "$out/load-res.txt" 2> "$out/load-res.err" || fail=1
tail -1 "$out/load-res.txt"
expect "load: the switch took every KDA matrix (GlmResRecipe)" "136 matrices in wv12 form (switch on, recipe GlmResRecipe), all as expected" "$out/load-res.txt"
expect "load: the log line" "136 matrices resident in their wv12 form" "$out/load-res.err"
expect "load: the sample check ran" "sample check 4 matrices decoded identical" "$out/load-res.err"
"$out/glm_resload" "$ck" > "$out/load-raw.txt" 2> "$out/load-raw.err" || fail=1
tail -1 "$out/load-raw.txt"
expect "load: off leaves BF16 (GlmRecipe)" "0 matrices in wv12 form (switch off, recipe GlmRecipe), all as expected" "$out/load-raw.txt"
STBL_F12_RES=0 "$out/glm_resload" "$ck" > "$out/load-zero.txt" 2>&1 || fail=1
expect "load: STBL_F12_RES=0 is off" "switch off, recipe GlmRecipe), all as expected" "$out/load-zero.txt"

echo "== 4. refusals"
for d in bad-config bad-byte bad-rec twice bad-total fit-crc; do mkdir -p "$out/$d"; done
man="$ck.f12res/res.manifest"
sed 's/^config_crc32c .*/config_crc32c 00000000/' "$man" > "$out/bad-config/res.manifest"
for d in bad-config twice bad-total; do ln -sf "$ck.f12res/res.bin" "$out/$d/"; done
clone() {
    [ -f "$1/res.bin" ] && return 0
    if [ "$(uname)" = Darwin ]; then cp -c "$ck.f12res/res.bin" "$1/res.bin"; else cp --sparse=always "$ck.f12res/res.bin" "$1/res.bin"; fi
}
poke() { "$py" -c "import sys; f = open(sys.argv[1], 'r+b'); f.seek(int(sys.argv[2])); f.write(bytes([int(sys.argv[3])])); f.close()" "$@"; }
read -r _ mt _ _ mr mk mat mby _ mcrc <<< "$(grep '^mat ' "$man" | sed -n 60p)"
dense=$((mr * mk * 3 / 2))
for d in bad-byte bad-rec fit-crc; do cp "$man" "$out/$d/"; clone "$out/$d" || exit 2; done
poke "$out/bad-byte/res.bin" $((mat + 100)) 1
poke "$out/bad-rec/res.bin" $((mat + dense + 16)) 1
poke "$out/fit-crc/res.bin" $((mat + 100)) 1
fit=$("$out/wv12rt" crc "$out/fit-crc/res.bin" "$mat" "$mby") || exit 2
sed "s|^mat $mt \(.*\) $mcrc\$|mat $mt \1 $fit|" "$man" > "$out/fit-crc/res.manifest"
awk '/^mat / && !d {print; d = 1} {print}' "$man" > "$out/twice/res.manifest"
awk '/^total / {$2 = $2 + 1} {print}' "$man" > "$out/bad-total/res.manifest"
STBL_F12_RES="$out/bad-config" "$out/glm_resload" "$ck" > "$out/refuse1.txt" 2>&1
expect "refuse: another config.json" "made from another config.json" "$out/refuse1.txt"
STBL_F12_RES="$out/bad-byte" STBL_F12_RES_SAMPLE=0 "$out/glm_resload" "$ck" > "$out/refuse2.txt" 2>&1
expect "refuse: a changed byte, not sampled (CRC32C)" "$mt: its block is not the manifest's CRC32C" "$out/refuse2.txt"
STBL_F12_RES="$out/bad-rec" STBL_F12_RES_SAMPLE=0 "$out/glm_resload" "$ck" > "$out/refuse5.txt" 2>&1
expect "refuse: a broken row record, not sampled" "$mt: its row records do not fit" "$out/refuse5.txt"
STBL_F12_RES="$out/twice" "$out/glm_resload" "$ck" > "$out/refuse6.txt" 2>&1
expect "refuse: a matrix named twice" "names .* twice" "$out/refuse6.txt"
STBL_F12_RES="$out/bad-total" "$out/glm_resload" "$ck" > "$out/refuse7.txt" 2>&1
expect "refuse: a total line that does not add up" "total line is not" "$out/refuse7.txt"
STBL_F12_RES="$out/fit-crc" STBL_F12_RES_SAMPLE=2000 "$out/glm_resload" "$ck" > "$out/refuse8.txt" 2>&1
expect "refuse: a changed byte whose CRC32C fits (sample check)" "$mt: decoded, not the checkpoint's bytes" "$out/refuse8.txt"
STBL_F12_RES="$out/none" "$out/glm_resload" "$ck" > "$out/refuse3.txt" 2>&1
expect "refuse: no manifest" "no res.manifest" "$out/refuse3.txt"

echo "== 5. smoke"
build smoke "$root/scripts/glm_v1/smoke.cpp" -I"$rec"
STBL_F12_RES=1 "$out/smoke" "$ck" > "$out/smoke-res.txt" 2> "$out/smoke-res.err" || fail=1
tail -2 "$out/smoke-res.txt"
expect "smoke: the load took the wv12 form" "STBL_F12_RES: $ck.f12res" "$out/smoke-res.err"
expect "smoke: every step ran" "smoke: every step ran" "$out/smoke-res.txt"
expect "smoke: the forwards took the wv12 kernel (GlmResRecipe)" "stub: stbl_gemv_wv_f12 call 1$" "$out/smoke-res.err"
nd=$(grep -c "stub: stbl_glm_wv12_decode call" "$out/smoke-res.err")
if [ "$nd" = 272 ]; then echo "smoke: the layer-wise prefill decoded each KDA matrix once a pass (272 = 2 x 136): ok"
else echo "smoke: prefill decodes $nd, want 272 (2 passes x 136): FAIL"; fail=1; fi
"$out/smoke" "$ck" > "$out/smoke-raw.txt" 2> "$out/smoke-raw.err" || fail=1
expect "smoke off: every step ran" "smoke: every step ran" "$out/smoke-raw.txt"
if grep -q "stub: stbl_gemv_wv_f12\|stub: stbl_glm_wv12_decode\|STBL_F12_RES" "$out/smoke-raw.err"; then echo "smoke off: took the switch's code: FAIL"; fail=1
else echo "smoke off: no wv12 kernel, no decode, no STBL_F12_RES line: ok"; fi
echo "glm_res_run: $out takes $(du -sh "$out" | cut -f1) (APFS clones counted in full); $(df -h "$out" | awk 'NR == 2 {print $4}') free"
echo "glm f12res v1: $([ $fail = 0 ] && echo "all checks passed" || echo FAILED)"
exit $fail
