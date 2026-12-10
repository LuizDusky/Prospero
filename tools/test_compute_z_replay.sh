#!/bin/bash
# Offline reproduction using the user's local capture. No game data is shipped.
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <shader_cfg_tests> <captured-CS.bin>" >&2
    exit 2
fi
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/prospero-compute-z.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
"$1" --compute-z-replay "$2" "$test_dir/stage"
xcrun clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal \
    "$repo_dir/tests/metalComputeZReplay.mm" -o "$test_dir/replay"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/replay" "$test_dir/stage"
