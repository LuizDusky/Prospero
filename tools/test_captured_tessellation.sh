#!/bin/bash
# Local diagnostic, only for the first captured GT7 1->4 quad triplet.
# Requires local capture binaries, built shader_cfg_tests and Metal toolchain.
# No game-derived data is copied into the source tree.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <shader_cfg_tests> <ls.bin> <hs.bin> <tes.bin>" >&2
    exit 2
fi
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/prospero-captured-tess.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
for stage in 0 1 2; do
    case "$stage" in 0) users=4;; 1) users=12;; 2) users=6;; esac
    "$1" --tess-msl "$2" "$3" 1 4 "$4" 2 2 3 "$stage" "$users" 64 "$test_dir/stage-$stage.metal"
done
xcrun clang++ -std=c++20 -fobjc-arc -I "$repo_dir/src" -framework Foundation -framework Metal \
    "$repo_dir/tests/metalCapturedTessellationTests.mm" -o "$test_dir/metalCapturedTessellationTests"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    "$test_dir/metalCapturedTessellationTests" "$test_dir/stage-0.metal" "$test_dir/stage-1.metal" "$test_dir/stage-2.metal"
