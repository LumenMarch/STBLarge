#!/bin/bash
# Host-only syntax check of stbl/model.cu and the separate kc10 host object without CUDA (macOS, or Sparky while a measurement runs
# is not the place: it takes a CPU core for ~10 s): clang++ / g++ -fsyntax-only with the stub CUDA headers in inc/ (and on
# macOS the Linux stand-ins of prelude.h and inc-mac/). Catches renamed or moved fields, missing declarations and type
# errors in host code; says nothing about device code (ops/*.cu, models/*/kernels_*.cu) or code generation.
# Usage: scripts/hostcheck/check.sh [repo root] [extra compiler flags]
here="$(cd "$(dirname "$0")" && pwd)"
root="${1:-$here/../..}"; shift
cxx="${CXX:-$(command -v clang++ || command -v g++)}"
mac=(); [ "$(uname)" = Darwin ] && mac=(-I"$here/inc-mac")
cd "$root/stbl" || exit 2
[ -f gen_models.sh ] && { sh gen_models.sh || exit 2; }  # build/models.gen.cuh (core/parts.h)
units=(model.cu)
[ ! -f kc10_engine.cu ] || units+=(kc10_engine.cu)
exec "$cxx" -fsyntax-only -std=c++17 -w -I"$here/inc" "${mac[@]}" -include "$here/prelude.h" -x c++ "$@" "${units[@]}"
