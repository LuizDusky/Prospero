#!/bin/bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=$(cd "$1" && pwd)
test_dir=$(mktemp -d "$build_dir/.metal-coherence-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc "$repo_dir/tests/metalCoherenceTests.mm" \
    -framework Metal -framework Foundation -o "$test_dir/metalCoherenceTests"
"$test_dir/metalCoherenceTests"
