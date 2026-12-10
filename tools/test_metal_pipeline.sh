#!/bin/bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${1:-"$repo_dir/_Build/macos-arm64"}
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/kytx-pipeline-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc -Wl,-dead_strip \
    -I"$repo_dir/tools/test_shims" -I"$repo_dir/src" -I"$build_dir" -I"$repo_dir/3rdparty/xxHash" \
    -I"$repo_dir/3rdparty/fmt/include" -I"$repo_dir/3rdparty/magic_enum/include/magic_enum" \
    -I"$repo_dir/3rdparty/SPIRV-Headers/include" -I"$repo_dir/3rdparty/Vulkan-Headers/include" -I/opt/homebrew/include \
    "$repo_dir/tests/metalPipelineTests.mm" "$repo_dir/src/graphics/host_gpu/metal/metalPipeline.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalPassTimer.mm" "$repo_dir/src/graphics/host_gpu/metal/metalBuffer.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalDraw.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalIndirect.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalShaderCache.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalShader.mm" \
    "$build_dir/3rdparty/fmt/libfmt.a" "$build_dir/3rdparty/xxHash/build/cmake/libxxhash.a" \
    -framework Metal -framework Foundation -o "$test_dir/metalPipelineTests"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --sized-compute
"$test_dir/metalPipelineTests" --sized-compute
KYTY_METAL_PARALLEL_PATCH_PIPELINES=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests"
KYTY_MTL_SPLIT_DRAWS=1 KYTY_MTL_SYNC_EACH_FROM=0 \
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --multi-draw

# Validate persistence across processes, with an incomplete tail simulating
# an emulator termination between journal writes. Keep fixture data isolated.
cache_dir="$test_dir/pipeline-cache"
mkdir -p "$cache_dir"
export KYTY_METAL_PIPELINE_JOURNAL=1 KYTY_MSL_ONLY=1
export KYTY_METAL_NATIVE_CACHE_DIR="$cache_dir" KYTY_METAL_PIPELINE_JOURNAL_TAG=fixture
export KYTY_METAL_COMPILE_THREADS=4
KYTY_METAL_NATIVE_CACHE_BUILD=1 KYTY_METAL_NATIVE_COMPILER="$(xcrun -sdk macosx -f metal)" KYTY_METAL_NATIVE_SDK="$(xcrun -sdk macosx --show-sdk-path)" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --journal-record "$cache_dir"
journal=$(find "$cache_dir" -name pipelines-v2-fixture.journal -type f -print)
test -f "$journal"
old_size=$(stat -f %z "$journal")
printf '\002\001\002' >> "$journal"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --journal-warm "$cache_dir"
test "$(stat -f %z "$journal")" = "$old_size"
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --journal-ahead "$cache_dir"
"$test_dir/metalPipelineTests" --forecast-window
KYTY_TEST_FORECAST_PREVIOUS=0 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --journal-forecast "$cache_dir"
trace="$journal.demand-v1.current"
test "$(stat -f %z "$trace")" = 296
printf '\002\001\002' >> "$trace"
KYTY_TEST_FORECAST_PREVIOUS=18 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --journal-forecast "$cache_dir"
test "$(stat -f %z "$trace")" = 296


KYTY_METAL_COMPUTE_BATCH_LIMIT=8 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --bounded-compute

KYTY_METAL_RENDER_BATCH_LIMIT=8 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --bounded-render
KYTY_METAL_PARALLEL_RENDER=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --prepared-render
KYTY_METAL_PARALLEL_RENDER=1 KYTY_METAL_PARALLEL_RENDER_ADAPTIVE=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --prepared-render
KYTY_METAL_COMPUTE_DEPENDENCIES=1 KYTY_METAL_PARALLEL_RESOURCES=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --compute-dependencies
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --native-packet-graph
KYTY_METAL_TEXTURE_VIEW_BARRIER=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 "$test_dir/metalPipelineTests" --native-packet-graph

KYTY_GPU_PASS_TIME=1 KYTY_GPU_PASS_TIME_FROM=2 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --profile-attribution > "$test_dir/profile.log" 2>&1
cat "$test_dir/profile.log"
grep -q 'items=2 .*C mixed' "$test_dir/profile.log"
grep -q 'items=1 .*C fixture-C' "$test_dir/profile.log"

# Cold first-use AIR generation using the same safe math and SDK as the
# offline cache builder, with concurrent independent stage jobs.
KYTY_METAL_NATIVE_CACHE_BUILD=1 KYTY_METAL_NATIVE_COMPILER="$(xcrun -sdk macosx -f metal)" KYTY_METAL_NATIVE_SDK="$(xcrun -sdk macosx --show-sdk-path)" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --native-compile-batch

# All native stage roles, source identity aliases and complete descriptor keys.
content_dir="$test_dir/content-cache"
mkdir -p "$content_dir"
for mode in record warm; do
    KYTY_METAL_CONTENT_DEDUP=1 KYTY_METAL_NO_BINARY_ARCHIVE=1 KYTY_METAL_NATIVE_CACHE_DIR="$content_dir" KYTY_METAL_PIPELINE_JOURNAL_TAG=content KYTY_METAL_NATIVE_CACHE_BUILD=1 KYTY_METAL_NATIVE_COMPILER="$(xcrun -sdk macosx -f metal)" KYTY_METAL_NATIVE_SDK="$(xcrun -sdk macosx --show-sdk-path)" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --content-"$mode" "$content_dir"
done

# Optional exact captured phase library check; no game resource execution.
if [[ -n "${KYTY_TEST_PHASE_MANIFEST:-}" && -n "${KYTY_TEST_PHASE_NATIVE_CACHE_DIR:-}" ]]; then
    KYTY_METAL_TESS_FUSE_LS_HS=1 KYTY_METAL_NATIVE_CACHE_DIR="$KYTY_TEST_PHASE_NATIVE_CACHE_DIR" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --phase-library-check "$KYTY_TEST_PHASE_MANIFEST"
    KYTY_METAL_TESS_FUSION_AHEAD=1 KYTY_METAL_TESS_FUSE_LS_HS=1 KYTY_METAL_NATIVE_CACHE_DIR="$KYTY_TEST_PHASE_NATIVE_CACHE_DIR" MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$test_dir/metalPipelineTests" --phase-library-check "$KYTY_TEST_PHASE_MANIFEST"
fi
