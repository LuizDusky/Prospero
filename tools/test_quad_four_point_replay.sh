#!/bin/bash
# Replay the captured third quad variant with bounded modeled descriptors.
# Captured game shader binaries are supplied locally, never shipped.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <shader_cfg_tests> <ls.bin> <hs.bin> <tes.bin>" >&2
    exit 2
fi
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/prospero-quad4.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc -I "$repo_dir/src" -framework Foundation -framework Metal \
    "$repo_dir/tests/metalQuadFourPointReplay.mm" -o "$test_dir/replay"
for mode in --tess-msl --tess-msl-pull; do
    mkdir -p "$test_dir/$mode"
    for stage in 0 1 2; do
        case "$stage" in 0) users=4;; 1) users=12;; 2) users=6;; esac
        "$1" "$mode" "$2" "$3" 4 4 "$4" 2 2 2 "$stage" "$users" 64 "$test_dir/$mode/stage-$stage.metal"
    done
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
        "$test_dir/replay" "$test_dir/$mode/stage-0.metal" "$test_dir/$mode/stage-1.metal" "$test_dir/$mode/stage-2.metal"
done
