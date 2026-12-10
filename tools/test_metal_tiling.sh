#!/bin/bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=$(cd "${1:-$repo_dir/_Build/macos-arm64}" && pwd)
test_dir=$(mktemp -d "$build_dir/.metal-tiling-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc -I"$repo_dir/tools/test_shims" -I"$repo_dir/src" -I"$build_dir" \
    -I"$repo_dir/3rdparty/fmt/include" \
    "$repo_dir/tests/metalTilingTests.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalTiling.mm" \
    "$repo_dir/src/graphics/guest_gpu/tile.cpp" "$repo_dir/src/graphics/guest_gpu/gpu_format.cpp" \
    "$repo_dir/tools/test_shims/dbg_stubs.cpp" \
    "$build_dir/3rdparty/fmt/libfmt.a" \
    -framework Metal -framework Foundation -o "$test_dir/metalTilingTests"
"$test_dir/metalTilingTests"
