#!/bin/bash
# GLM-5.3-Flash checks without a GPU or the weights (macOS or Linux; CPU seconds):
#   1. layout: check_layout.py (the segment table, the cross-shard expert, the resident bytes from the shard headers);
#   2. smoke: the recipe's host side through forwards, rollbacks, MTP drafts, the layer-wise prefill and the session on a stand-in
#      of the checkpoint (real headers, the data a sparse hole), the kernels stubbed;
#   3. chat: stbl/test_glm_chat.py (needs jinja2; skipped without it).
#   run.sh HEADERS_JSON CKPT_FILES [OUT]
# OUT (fake-ckpt, objects, binaries, logs; rebuilt each run): the third argument, else $GLM_V1_OUT, else $TMPDIR/glm-v1-out.
# CKPT_FILES: a directory with config.json, model.safetensors.index.json, generation_config.json and chat_template.jinja.
set -u
hp="$(cd "$(dirname "${1:?HEADERS_JSON}")" && pwd)/$(basename "$1")"; files="$(cd "${2:?CKPT_FILES}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."; hc="$here/../hostcheck"; rec="$here/../generic_v1/inc-rec"
out="${3:-${GLM_V1_OUT:-${TMPDIR:-/tmp}/glm-v1-out}}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
py="${PYTHON:-python3}"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
fail=0
[ -f "$root/stbl/gen_models.sh" ] && { sh "$root/stbl/gen_models.sh" || exit 2; }  # build/models.gen.cuh (core/parts.h)
"$py" "$here/check_layout.py" "$hp" "$files/config.json" | tail -4 || fail=1
"$py" "$here/fake_ckpt.py" "$hp" "$files" "$out/fake-ckpt" || exit 2
"$cxx" -O1 -std=c++17 -w -I"$rec" -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ "$here/smoke.cpp" -o "$out/smoke.o" ||
    { echo "smoke: build failed"; exit 2; }
"$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors.o" || exit 2
host=()  # the recipes' host-only compile units (stbl/Makefile's RECIPE_HOST)
for u in "$root"/stbl/models/*/*.cpp; do
    [ -f "$u" ] || continue
    "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c "$u" -o "$out/host_$(basename "$u" .cpp).o" || exit 2
    host+=("$out/host_$(basename "$u" .cpp).o")
done
{ echo '#include <stdlib.h>'; nm -u "$out/smoke.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' | grep '^stbl_' | sort -u |
    sed 's/.*/extern "C" long & () { return 0; }/'; } > "$out/stubs.cpp"
"$cxx" -c "$out/stubs.cpp" -o "$out/stubs.o" && "$cxx" "$out/smoke.o" "$out/safetensors.o" ${host[@]+"${host[@]}"} "$out/stubs.o" -ldl -lpthread -o "$out/smoke" ||
    { echo "smoke: link failed"; exit 2; }
"$out/smoke" "$out/fake-ckpt" > "$out/smoke.txt" 2> "$out/smoke.err" || fail=1
cat "$out/smoke.txt"
"$out/smoke" "$out/fake-ckpt" lens > "$out/smoke-lens.txt" 2> "$out/smoke-lens.err" || fail=1
echo "with the look-ahead lens and the prefetch: $(tail -1 "$out/smoke-lens.txt")"
if "$py" -c "import jinja2" 2>/dev/null; then "$py" "$root/stbl/test_glm_chat.py" "$files/chat_template.jinja" | tail -3 || fail=1
else echo "chat: skipped (no jinja2)"; fi
exit $fail
