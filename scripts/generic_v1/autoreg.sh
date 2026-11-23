#!/bin/bash
# V1: a model is added by its directory alone (core/parts.h). Copies NEW_ROOT's stbl/ into OUT/autoreg-tree, adds a fake model
# directory models/zz_fake/ there (made here only, never in the repository), regenerates build/models.gen.cuh and checks that
# the generated file collects it after deepseek_v41, that the engine's recipe table has its line (autoreg.cpp: make_recipe
# and stbl_open find it by model_type and by architectures[0], an unknown type lists both) and that model_registry.py finds
# its model.json.
#   autoreg.sh NEW_ROOT OUT      exit 0 when every check passes
set -u
new="$(cd "${1:?NEW_ROOT}" && pwd)"; out="${2:?OUT}"
here="$(cd "$(dirname "$0")" && pwd)"
hc="$here/../hostcheck"
cxx="${CXX:-$(command -v g++ || command -v clang++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$hc/inc-mac")
tree="$out/autoreg-tree"
mkdir -p "$tree" && cp -R "$new/stbl" "$tree/" || { echo "autoreg: copy failed"; exit 2; }
fake="$tree/stbl/models/zz_fake"
mkdir -p "$fake"
cat > "$fake/model.cuh" <<'CUH'
#if STBL_MODEL_PART == STBL_PART_TYPES
struct ZzFakeState : RecipeState {};
#elif STBL_MODEL_PART == STBL_PART_RECIPE
#include "recipe.cu"
#elif STBL_MODEL_PART == STBL_PART_REGISTRY
{"zz_fake", "ZzFakeForCausalLM", zz_fake_recipe},
#endif
CUH
cat > "$fake/recipe.cu" <<'CU'
std::unique_ptr<Recipe> zz_fake_recipe() { throw std::runtime_error("zz_fake: recipe made"); }
CU
echo '{"architecture": "ZzFakeForCausalLM", "dir": "~/models/zz-fake", "repo": "nobody/zz-fake", "download": "0 GB"}' > "$fake/model.json"
sh "$tree/stbl/gen_models.sh" || { echo "autoreg: gen_models failed"; exit 2; }
fail=0
got=$(grep '^#include' "$tree/stbl/build/models.gen.cuh" | tr '\n' ' ')
types=$(cd "$tree/stbl/models" && LC_ALL=C; for d in */; do [ -f "$d/model.cuh" ] && printf '%s,' "${d%/}"; done)
types=${types%,}  # every model directory of the tree (deepseek_v41 and any recipe branch's), zz_fake among them
want=$(for t in $(echo "$types" | tr ',' ' '); do printf '#include "../models/%s/model.cuh" ' "$t"; done)
if [ "$got" = "$want" ]; then echo "autoreg: models.gen.cuh collects $types"; else echo "autoreg: models.gen.cuh: $got"; fail=1; fi
for t in zz_fake nobody; do mkdir -p "$out/ckpt-$t" && echo "{\"model_type\": \"$t\"}" > "$out/ckpt-$t/config.json"; done
mkdir -p "$out/ckpt-arch" && echo '{"architectures": ["ZzFakeForCausalLM"]}' > "$out/ckpt-arch/config.json"
mkdir -p "$out/ckpt-ds" && echo '{"model_type": "deepseek_v41"}' > "$out/ckpt-ds/config.json"
# built as run_v1.sh's units: the kernels' C API gets aborting stubs
"$cxx" -O1 -std=c++17 -w -I"$hc/inc" "${mac[@]}" -include "$hc/prelude.h" -I"$tree/stbl" -c -x c++ "$here/autoreg.cpp" \
    -o "$out/autoreg.o" || { echo "autoreg: build failed"; exit 2; }
"$cxx" -O1 -std=c++17 -w -I"$tree/stbl" -c "$tree/stbl/safetensors.cpp" -o "$out/safetensors_autoreg.o" || exit 2
{ echo '#include <stdlib.h>'; nm -u "$out/autoreg.o" | awk '{print $NF}' | sed 's/^_stbl_/stbl_/' |
    grep '^stbl_' | sort -u | sed 's/.*/extern "C" void &() { abort(); }/'; } > "$out/kernel_stubs_autoreg.cpp"
"$cxx" -c "$out/kernel_stubs_autoreg.cpp" -o "$out/kernel_stubs_autoreg.o" &&
    "$cxx" "$out/autoreg.o" "$out/safetensors_autoreg.o" "$out/kernel_stubs_autoreg.o" -ldl -lpthread -o "$out/autoreg" ||
    { echo "autoreg: link failed"; exit 2; }
"$out/autoreg" "$out" "$types" || fail=1
py=$(python3 - "$tree/stbl" "$out/ckpt-zz_fake" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import model_registry as r
print(",".join(r.MODELS), r.DEFAULT, r.model_type(sys.argv[2]))
PY
)
if [ "$py" = "$types deepseek_v41 zz_fake" ]; then echo "autoreg: model_registry finds zz_fake (default still deepseek_v41)"
else echo "autoreg: model_registry: $py"; fail=1; fi
exit $fail
