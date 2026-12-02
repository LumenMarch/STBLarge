#!/bin/bash
# Hy4-flash checks without a GPU or the weights (macOS or Linux; a few CPU-seconds, so not on Sparky while a measurement runs):
#   1. segments: every routed expert's two segments (hy_expert_srcs) at the positions the real shard headers give;
#   2. engram: the Engram rows (engram_hash.h) value for value against the reference hash, and the hash multipliers;
#   3. resident: the bytes stbl_open's load uploads on a stand-in of the checkpoint (real headers, the data a sparse hole), by
#      kind against the tensors meant to be resident (the design's 12.53 GB, the head, DFly);
#   4. smoke: the recipe's host side through forwards, rollbacks, the prefill and DFly drafts on that stand-in (kernels stubbed);
#   5. chat: stbl/test_hy4_chat.py (the chat encoder against chat_template.jinja; needs jinja2).
#   run.sh HEADERS_JSON CKPT_FILES [OUT]   (OUT, else $HY4_V1_OUT, else a new temporary directory: the builds, the stand-in
#   checkpoint and the logs are throwaway; keep them out of any repository)
# HEADERS_JSON: scripts/hy4/read_headers.py's headers-d88c9df.json; CKPT_FILES: a directory with the checkpoint's config.json,
# model.safetensors.index.json and chat_template.jinja (the real checkpoint directory will do). PYTHON: an interpreter with numpy
# (and jinja2 for 4). The stand-in checkpoint goes to OUT/fake-ckpt (sparse files, no disk). Exit 0 when every check passes.
set -u
hp="$(cd "$(dirname "${1:?HEADERS_JSON}")" && pwd)/$(basename "$1")"; files="$(cd "${2:?CKPT_FILES}" && pwd)"
here="$(cd "$(dirname "$0")" && pwd)"; root="$here/../.."; hc="$here/../hostcheck"; rec="$here/../generic_v1/inc-rec"
out="${3:-${HY4_V1_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/hy4-v1-out.XXXXXX")}}"; mkdir -p "$out"; out="$(cd "$out" && pwd)"
py="${PYTHON:-python3}"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
fail=0
[ "$(uname)" = Darwin ] && export STBL_ENGRAM_URING=0  # no io_uring here: the Engram rows by plain reads (the host-only checks)

# A test built from stbl/model.cu host-only (inc: the stub headers first), the kernels' C entry points no-op stubs returning 0.
build() {
    local name=$1; shift
    sh "$root/stbl/gen_models.sh" || exit 2  # build/models.gen.cuh: every models/*/model.cuh (core/parts.h)
    "$cxx" -O1 -std=c++17 -w "$@" -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ "$here/$name.cpp" \
        -o "$out/$name.o" || { echo "$name: build failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors.o" || exit 2
    local host=()  # the recipes' host-only compile units (stbl/Makefile's RECIPE_HOST)
    for u in "$root"/stbl/models/*/*.cpp; do
        [ -f "$u" ] || continue
        "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c "$u" -o "$out/host_$(basename "$u" .cpp).o" || exit 2
        host+=("$out/host_$(basename "$u" .cpp).o")
    done
    { echo '#include <stdlib.h>'; nm -u "$out/$name.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' | grep '^stbl_' | sort -u |
        sed 's/.*/extern "C" long & () { return 0; }/'; } > "$out/stubs_$name.cpp"
    "$cxx" -c "$out/stubs_$name.cpp" -o "$out/stubs_$name.o" &&
        "$cxx" "$out/$name.o" "$out/safetensors.o" ${host[@]+"${host[@]}"} "$out/stubs_$name.o" -ldl -lpthread -o "$out/$name" || { echo "$name: link failed"; exit 2; }
}

"$py" "$here/check.py" fake "$hp" "$files" "$out/fake-ckpt" || exit 2

build segments
"$py" - "$hp" > "$out/tensors.txt" <<'EOF'
import json, sys
h = json.load(open(sys.argv[1]))
shards = sorted(h)
for f in shards:
    v = h[f]
    for n, t in v["tensors"].items():
        if n == "__metadata__":
            continue
        a, b = t["data_offsets"]
        print(n, t["dtype"], shards.index(f), 8 + v["header_len"] + a, b - a, *reversed(t["shape"]))
EOF
"$out/segments" "$out/tensors.txt" > "$out/segments.txt" || { echo "segments: run failed"; exit 2; }
"$py" "$here/check.py" segments "$hp" "$out/segments.txt" || fail=1

"$cxx" -O2 -std=c++17 -I"$root/stbl" "$here/engram_rows.cpp" -o "$out/engram_rows" || { echo "engram_rows: build failed"; exit 2; }
"$py" "$here/check.py" engram "$files/config.json" "$out/engram_rows" || fail=1

build resident -I"$rec"
"$out/resident" "$out/fake-ckpt" "${HY4_CTX:-4096}" > "$out/resident.txt" 2> "$out/resident.err" ||
    { echo "resident: run failed"; tail -5 "$out/resident.err"; exit 2; }
"$py" "$here/check.py" resident "$hp" "$out/resident.txt" || fail=1

build smoke -I"$rec"
"$out/smoke" "$out/fake-ckpt" > "$out/smoke.txt" 2> "$out/smoke.err" || fail=1
cat "$out/smoke.txt"

"$py" "$root/stbl/test_hy4_chat.py" "$files/chat_template.jinja" || fail=1
exit $fail
