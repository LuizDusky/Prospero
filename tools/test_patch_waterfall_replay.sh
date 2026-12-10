#!/bin/bash
# Offline execution of the second captured quad patch variant using modeled
# resources. The captured shader binaries remain outside the source tree.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: $0 <shader_cfg_tests> <ls.bin> <hs.bin> <tes.bin>" >&2
    exit 2
fi
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/prospero-patch-waterfall.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
for stage in 0 1 2; do
    case "$stage" in 0) users=6;; 1) users=14;; 2) users=2;; esac
    "$1" --tess-msl-shape "$2" "$3" 1 4 "$4" 2 2 3 "$stage" "$users" 64 "$test_dir/stage-$stage.metal"
done
xcrun clang++ -std=c++20 -fobjc-arc -I "$repo_dir/src" -framework Foundation -framework Metal \
    "$repo_dir/tests/metalPatchWaterfallReplay.mm" -o "$test_dir/replay"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    "$test_dir/replay" "$test_dir/stage-0.metal" "$test_dir/stage-1.metal"
