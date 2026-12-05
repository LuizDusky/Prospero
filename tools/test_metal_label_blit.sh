#!/bin/bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
build=$(cd "$1" && pwd)
tmp=$(mktemp -d "$build/.metal-label-blit-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc -I"$repo/src" "$repo/tests/metalLabelBlitTests.mm" \
    -framework Metal -framework Foundation -o "$tmp/test"
"$tmp/test"
