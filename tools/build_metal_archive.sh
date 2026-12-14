#!/bin/bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${1:-"$repo_dir/_Build/macos-arm64"}
out="$build_dir/metal_archive"
xcrun clang++ -DPROSPERO_OFFLINE_ARCHIVE -std=c++20 -fobjc-arc -Wl,-dead_strip \
    -I"$repo_dir/tools/test_shims" -I"$repo_dir/src" -I"$build_dir" -I"$repo_dir/3rdparty/xxHash" \
    -I"$repo_dir/3rdparty/fmt/include" -I"$repo_dir/3rdparty/magic_enum/include/magic_enum" \
    -I"$repo_dir/3rdparty/SPIRV-Headers/include" -I"$repo_dir/3rdparty/Vulkan-Headers/include" -I/opt/homebrew/include \
    "$repo_dir/tools/metal_archive.mm" "$repo_dir/src/graphics/host_gpu/metal/metalShader.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalShaderCache.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalPipeline.mm" \
    "$build_dir/3rdparty/fmt/libfmt.a" "$build_dir/3rdparty/xxHash/build/cmake/libxxhash.a" \
    /opt/homebrew/lib/libspirv-cross-msl.a /opt/homebrew/lib/libspirv-cross-glsl.a /opt/homebrew/lib/libspirv-cross-core.a \
    -framework Metal -framework Foundation -o "$out"
