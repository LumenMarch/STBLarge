#!/bin/bash
# V1 of the generic-engine migration (design 6): CPU-only checks, old tree against new. No GPU, no CUDA headers needed
# (scripts/hostcheck stubs); a few CPU-seconds per build, so not while a measurement runs on the same machine.
#   run_v1.sh OLD_ROOT NEW_ROOT [GUESS_LOG]
# OLD_ROOT / NEW_ROOT: repository checkouts (e.g. the main build's worktree and the generic head). GUESS_LOG: a
# STBL_GUESS_LOG file recorded on any build (GPU) for route_weights; without it, synthetic rows.
# Output and the built programs go to $V1_OUT (default: ./v1-out). Exit 0 when every check passes.
set -u
old="$(cd "${1:?OLD_ROOT}" && pwd)"; new="$(cd "${2:?NEW_ROOT}" && pwd)"; log="${3:-}"
here="$(cd "$(dirname "$0")" && pwd)"
hc="$here/../hostcheck"
out="${V1_OUT:-$PWD/v1-out}"; mkdir -p "$out"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
fail=0

# 1. the session state's block list and header (state_blocks.cpp against each tree)
for side in old new; do
    root=$([ $side = old ] && echo "$old" || echo "$new")
    # the kernels' C API (kernels.cu, device code) is not built: every stbl_* function the unit uses gets an aborting stub
    "$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$root/stbl" -c -x c++ \
        "$here/state_blocks.cpp" -o "$out/state_blocks_$side.o" || { echo "state_blocks: build against $side failed"; exit 2; }
    "$cxx" -O1 -std=c++17 -w -I"$root/stbl" -c "$root/stbl/safetensors.cpp" -o "$out/safetensors_$side.o" || exit 2
    { echo '#include <stdlib.h>'; nm -u "$out/state_blocks_$side.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' |
        grep '^stbl_' | sort -u | sed 's/.*/extern "C" void &() { abort(); }/'; } > "$out/kernel_stubs_$side.cpp"
    "$cxx" -c "$out/kernel_stubs_$side.cpp" -o "$out/kernel_stubs_$side.o" &&
        "$cxx" "$out/state_blocks_$side.o" "$out/safetensors_$side.o" "$out/kernel_stubs_$side.o" -ldl -lpthread \
        -o "$out/state_blocks_$side" || { echo "state_blocks: link against $side failed"; exit 2; }
    "$out/state_blocks_$side" > "$out/state_blocks_$side.txt" || { echo "state_blocks: run on $side failed"; exit 2; }
done
if cmp -s "$out/state_blocks_old.txt" "$out/state_blocks_new.txt"; then
    echo "state_blocks: same ($(grep -c '^pos' "$out/state_blocks_new.txt") cases)"
else
    echo "state_blocks: DIFFER"; diff "$out/state_blocks_old.txt" "$out/state_blocks_new.txt" | head -20; fail=1
fi

# 2. the routing weights, bit for bit (built as the engine's host code: -O2, ISO C++17)
# the new tree's route_weight (core/router.h, S4 on) against the old expressions; without it the two old forms
spec=(); [ -f "$new/stbl/core/router.h" ] && spec=(-DROUTER_SPEC="\"$new/stbl/core/router.h\"")
"$cxx" -O2 -std=c++17 "${spec[@]}" "$here/route_weights.cpp" -o "$out/route_weights" || { echo "route_weights: build failed"; exit 2; }
"$out/route_weights" $log || fail=1

exit $fail
