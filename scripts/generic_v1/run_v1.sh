#!/bin/bash
# V1 of the generic-engine migration (design 6): CPU-only checks, old tree against new. No GPU, no CUDA headers needed
# (scripts/hostcheck stubs); a few CPU-seconds per build, so not while a measurement runs on the same machine.
#   run_v1.sh OLD_ROOT NEW_ROOT [GUESS_LOG]
# OLD_ROOT / NEW_ROOT: repository checkouts (e.g. the main build's worktree and the generic head). GUESS_LOG: a
# STBL_GUESS_LOG file recorded on any build (GPU) for route_weights; without it, synthetic rows. V1_CKPT: a checkpoint
# directory for expert_pieces (only its shard headers are read); without it, a synthetic DeepSeek-V4.1-shaped one.
# Output and the built programs go to $V1_OUT (default: ./v1-out). Exit 0 when every check passes.
set -u
old="$(cd "${1:?OLD_ROOT}" && pwd)"; new="$(cd "${2:?NEW_ROOT}" && pwd)"; log="${3:-}"
here="$(cd "$(dirname "$0")" && pwd)"
hc="$here/../hostcheck"
out="${V1_OUT:-$PWD/v1-out}"; mkdir -p "$out"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
fail=0

# A unit test (NAME.cpp next to this script) built against each tree, its outputs compared; PATTERN counts the cases.
# unit_inc: include directories searched before the hostcheck stubs (load_order: the recording ones).
#   unit NAME PATTERN NOUN [args]
unit_inc=()
# the tree's build/models.gen.cuh (core/parts.h; trees before it have no stbl/gen_models.sh)
gen() { [ ! -f "$1/stbl/gen_models.sh" ] || sh "$1/stbl/gen_models.sh" || { echo "gen_models: failed in $1"; exit 2; }; }
unit() {
    local name=$1 pat=$2 noun=$3 side root; shift 3
    for side in old new; do
        root=$([ $side = old ] && echo "$old" || echo "$new")
        gen "$root"
        # the kernels' C API (ops/*.cu, device code) is not built: every stbl_* function the unit uses gets an aborting stub
        "$cxx" -O1 -std=c++17 -w ${unit_inc[@]+"${unit_inc[@]}"} -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c \
            -x c++ "$here/$name.cpp" -o "$out/${name}_$side.o" || { echo "$name: build against $side failed"; exit 2; }
        "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors_$side.o" || exit 2
        { echo '#include <stdlib.h>'; nm -u "$out/${name}_$side.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' |
            grep '^stbl_' | sort -u | sed 's/.*/extern "C" void &() { abort(); }/'; } > "$out/kernel_stubs_${name}_$side.cpp"
        "$cxx" -c "$out/kernel_stubs_${name}_$side.cpp" -o "$out/kernel_stubs_${name}_$side.o" &&
            "$cxx" "$out/${name}_$side.o" "$out/safetensors_$side.o" "$out/kernel_stubs_${name}_$side.o" -ldl -lpthread \
            -o "$out/${name}_$side" || { echo "$name: link against $side failed"; exit 2; }
        "$out/${name}_$side" "$@" > "$out/${name}_$side.txt" 2> "$out/${name}_$side.err" ||
            { echo "$name: run on $side failed"; cat "$out/${name}_$side.err"; exit 2; }
    done
    if cmp -s "$out/${name}_old.txt" "$out/${name}_new.txt"; then
        echo "$name: same ($(grep -c "$pat" "$out/${name}_new.txt") $noun)"
    else
        echo "$name: DIFFER"; diff "$out/${name}_old.txt" "$out/${name}_new.txt" | head -20; fail=1
    fi
}

# 1. the session state's block list and header (state_blocks.cpp)
unit state_blocks '^pos \|^guess \|^undo ' 'cases (positions, guesses, undo logs)'
grep -h '^format:' "$out/state_blocks_new.err" | sed 's/^/state_blocks: /'  # the new tree's own format check (S6 on)
# 2. every routed expert's read pieces (expert_pieces.cpp; V1_CKPT: the real checkpoint directory, else a synthetic one)
unit expert_pieces '^x ' 'expert piece lists' ${V1_CKPT:+"$V1_CKPT"}

# 3. what stbl_open allocates, in order and size, on tiny_ckpt.py's checkpoint (load_order.cpp; recording stubs in inc-rec/)
python3 "$here/tiny_ckpt.py" "$out/tiny-ckpt" || { echo "tiny_ckpt: failed"; exit 2; }
unit_inc=(-I"$here/inc-rec")
unit load_order '^alloc ' 'allocations, two switch sets' "$out/tiny-ckpt"
unit_inc=()

# A unit test of the new tree alone (NAME.cpp next to this script), its own checks deciding: newonly NAME [args]
newonly() {
    local name=$1; shift
    gen "$new"
    "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$new/stbl" -c -x c++ "$here/$name.cpp" \
        -o "$out/$name.o" || { echo "$name: build failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$new/stbl" -c "$new/stbl/safetensors.cpp" -o "$out/safetensors_newonly.o" || exit 2
    { echo '#include <stdlib.h>'; nm -u "$out/$name.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' |
        grep '^stbl_' | sort -u | sed 's/.*/extern "C" void &() { abort(); }/'; } > "$out/kernel_stubs_$name.cpp"
    "$cxx" -c "$out/kernel_stubs_$name.cpp" -o "$out/kernel_stubs_$name.o" &&
        "$cxx" "$out/$name.o" "$out/safetensors_newonly.o" "$out/kernel_stubs_$name.o" -ldl -lpthread -o "$out/$name" ||
        { echo "$name: link failed"; exit 2; }
    if "$out/$name" "$@" > "$out/$name.txt" 2> "$out/$name.err"; then
        echo "$name: pass ($(wc -l < "$out/$name.txt" | tr -d ' ') checks)"
    else
        echo "$name: FAIL"; cat "$out/$name.txt" "$out/$name.err" | head -20; fail=1
    fi
}

# config.json's text_config as ckpt_meta.py's records (numbers and number lists; no Engram layout): the new tree's tests
cfg="${V1_CKPT:+$V1_CKPT/config.json}"; cfg="${cfg:-$here/fixtures/deepseek_v41_config.json}"
python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))["text_config"]
r = dict(c); r.update({"rope_scaling." + k: v for k, v in c["rope_scaling"].items()})
for k, v in r.items():
    vs = v if isinstance(v, list) else [v]
    if vs and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in vs): print(k, *map(repr, vs))' "$cfg" > "$out/meta.txt" ||
    { echo "config records: failed"; exit 2; }

# 4. the routing weights, bit for bit (built as the engine's host code: -O2, ISO C++17)
# the new tree's route_weight (core/router.h, S4 on) against the old expressions; without it the two old forms
spec=(); [ -f "$new/stbl/core/router.h" ] && spec=(-DROUTER_SPEC="\"$new/stbl/core/router.h\"")
"$cxx" -O2 -std=c++17 "${spec[@]}" "$here/route_weights.cpp" -o "$out/route_weights" || { echo "route_weights: build failed"; exit 2; }
"$out/route_weights" $log || fail=1

# 5. (S8 on) the draft head's shape from config.json equals the constants before
[ -f "$new/stbl/models/deepseek_v41/dspark_load.cu" ] && grep -q ds_draft_cfg "$new/stbl/models/deepseek_v41/dspark_load.cu" &&
    newonly draft_cfg "$out/meta.txt"
# 6. (S9 on) the derived switches = the defaults before, the environment wins, calib.json
[ -f "$new/stbl/core/knobs.cu" ] && newonly knobs "$out/meta.txt" "$out"
# 7. (ablprep on) the reader's order with STBL_PF_NOPRIO, a routed queued prefetch with STBL_PF_NOTAKE, stbl_io_bytes' counts
grep -q STBL_PF_NOPRIO "$new/stbl/core/io_uring.cu" && newonly io_sched
# 8. (memguard) STBL_MEMGUARD's policy and the cache's bookkeeping through its shrinks and growths
[ -f "$new/stbl/core/memguard.h" ] && newonly memguard

# 7. (core/parts.h on) a model directory alone adds a model: a fake one, made in the output directory only
if [ -f "$new/stbl/gen_models.sh" ]; then bash "$here/autoreg.sh" "$new" "$out" || fail=1; fi

exit $fail
