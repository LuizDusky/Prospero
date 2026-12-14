#!/bin/bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${1:-"$repo_dir/_Build/macos-arm64"}
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/kytx-shader-cache-test.XXXXXX")
trap 'rm -rf "$test_dir"' EXIT
xcrun clang++ -std=c++20 -fobjc-arc -Wl,-dead_strip \
    -I"$repo_dir/tools/test_shims" -I"$repo_dir/src" -I"$build_dir" -I"$repo_dir/3rdparty/xxHash" \
    -I"$repo_dir/3rdparty/fmt/include" -I"$repo_dir/3rdparty/magic_enum/include/magic_enum" \
    -I"$repo_dir/3rdparty/SPIRV-Headers/include" -I"$repo_dir/3rdparty/Vulkan-Headers/include" -I/opt/homebrew/include \
    "$repo_dir/tests/metalShaderCacheTests.mm" "$repo_dir/src/graphics/host_gpu/metal/metalShader.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalShaderCache.mm" \
    "$repo_dir/src/graphics/host_gpu/metal/metalPipeline.mm" \
    "$build_dir/3rdparty/fmt/libfmt.a" "$build_dir/3rdparty/xxHash/build/cmake/libxxhash.a" \
    /opt/homebrew/lib/libspirv-cross-msl.a /opt/homebrew/lib/libspirv-cross-glsl.a /opt/homebrew/lib/libspirv-cross-core.a \
    -framework Metal -framework Foundation -o "$test_dir/metalShaderCacheTests"
# Isolate diagnostics from the caller. KYTY_ENV caches each variable for a
# process lifetime, so every cache/language phase below starts a new process.
while IFS= read -r kyty_name; do unset "$kyty_name"; done < <(compgen -v KYTY_)
smoke_bin="$test_dir/metalShaderCacheTests"
compiler=$(xcrun -sdk macosx -f metal)
sdk=$(xcrun --sdk macosx --show-sdk-path)
os_build=$(sysctl -n kern.osversion)

run_case() {
    local case_name=$1
    shift
    if "$@" >"$test_dir/$case_name.log" 2>&1; then
        cat "$test_dir/$case_name.log"
    else
        cat "$test_dir/$case_name.log" >&2
        return 1
    fi
}

verify_cache() {
    python3 - "$1" "$2" "$os_build" <<'VERIFY'
import hashlib,pathlib,sys
root=pathlib.Path(sys.argv[1])
expected_binaries=int(sys.argv[2])
marker=b"// KYTY_MSL_DEVICE_COHERENCE_3_2"
binary_count=0
for profile,marked in (("native-metal3-safe-v1",False),("native-metal32-safe-v1",True)):
    directory=root/profile/sys.argv[3]
    sources=list(directory.glob("*.metal"))
    assert len(sources)==1,(profile,"source count",len(sources))
    source=sources[0]
    data=source.read_bytes()
    assert hashlib.sha256(data).hexdigest()==source.stem,(profile,"source identity")
    assert (marker in data)==marked,(profile,"language marker")
    libraries=list(directory.glob("*.metallib"))
    assert len(libraries)<=1,(profile,"library count")
    for library in libraries:
        assert library.stem==source.stem and library.stat().st_size>0,(profile,"library identity")
    binary_count+=len(libraries)
assert binary_count==expected_binaries,("aggregate library count",binary_count,expected_binaries)
print(f"PASS: isolated cache profiles, exact source hashes, {binary_count} aggregate libraries")
VERIFY
}

verify_log() {
    python3 - "$test_dir/$1.log" "$2" <<'VERIFY'
import pathlib,sys
text=pathlib.Path(sys.argv[1]).read_text()
mode=sys.argv[2]
expected={"api":("source",2),"warm":("hit",2),"offline":("built",2)}
if mode=="legacy":
    assert text.count("Loaded MSL for ")==2,("legacy reload count",text)
else:
    category,count=expected[mode]
    for kind in ("source","hit","built"):
        actual=text.count("[NativeLibraryCache] "+kind+"=")
        assert actual==(count if kind==category else 0),(mode,kind,actual)
assert "PASS: MSL 3.0/3.2 profile identity" in text
if mode=="api":assert "PASS: unmarked coherent source rejected" in text
print("PASS: production compile/cache path",mode)
VERIFY
}

# Preserve the original specialization/failed-emission regression.
run_case original env KYTY_MSL_ONLY=1 "$smoke_bin"

# API compilation records exact sources without offline compilation.
run_case api env KYTY_MSL_ONLY=1 \
    KYTY_METAL_NATIVE_CACHE_DIR="$test_dir/api" KYTY_METAL_NATIVE_CACHE_BUILD=0 \
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    "$smoke_bin" --profile-smoke --negative
verify_log api api
verify_cache "$test_dir/api" 0

# The limit is global across both language profiles.
run_case precompile-one python3 "$repo_dir/tools/precompile_native_cache.py" "$test_dir/api" --jobs 1 --limit 1
verify_cache "$test_dir/api" 1
run_case precompile-rest python3 "$repo_dir/tools/precompile_native_cache.py" "$test_dir/api" --jobs 1
verify_cache "$test_dir/api" 2

# A fresh process must load both libraries, including the unchanged 3.0 path.
run_case warm env KYTY_MSL_ONLY=1 \
    KYTY_METAL_NATIVE_CACHE_DIR="$test_dir/api" KYTY_METAL_NATIVE_CACHE_BUILD=0 \
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    "$smoke_bin" --profile-smoke
verify_log warm warm

# The external compiler waits for GPU results from the in-memory path.
cat > "$test_dir/hold-compiler" <<'HOLD'
#!/bin/bash
for ((i=0;i<200;i++)); do
    if [[ -d "$PROSPERO_TEST_RELEASE" ]]; then exec "$PROSPERO_TEST_COMPILER" "$@"; fi
    sleep 0.05
done
exit 1
HOLD
chmod +x "$test_dir/hold-compiler"
run_case async env KYTY_MSL_ONLY=1 KYTY_METAL_NATIVE_CACHE_DIR="$test_dir/async" \
    KYTY_METAL_NATIVE_CACHE_BUILD=async KYTY_METAL_NATIVE_COMPILER="$test_dir/hold-compiler" \
    KYTY_METAL_NATIVE_SDK="$sdk" PROSPERO_TEST_RELEASE="$test_dir/release" PROSPERO_TEST_COMPILER="$compiler" \
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$smoke_bin" --profile-smoke
verify_cache "$test_dir/async" 2
run_case async_warm env KYTY_MSL_ONLY=1 KYTY_METAL_NATIVE_CACHE_DIR="$test_dir/async" \
    PROSPERO_TEST_WARM=1 KYTY_METAL_NATIVE_CACHE_BUILD=async "$smoke_bin" --profile-smoke
verify_log async_warm warm

# Exercise runtime's offline-builder standard selection in a separate cache.
run_case offline env KYTY_MSL_ONLY=1 \
    KYTY_METAL_NATIVE_CACHE_DIR="$test_dir/offline" KYTY_METAL_NATIVE_CACHE_BUILD=1 \
    KYTY_METAL_NATIVE_COMPILER="$compiler" KYTY_METAL_NATIVE_SDK="$sdk" \
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
    "$smoke_bin" --profile-smoke
verify_log offline offline
verify_cache "$test_dir/offline" 2

# Import synthetic sources by marker, independently of their source directory.
run_case import python3 "$repo_dir/tools/precompile_native_cache.py" "$test_dir/import" \
    --import-dir "$test_dir/api/native-metal3-safe-v1/$os_build" \
    --import-dir "$test_dir/api/native-metal32-safe-v1/$os_build" --import-only
verify_cache "$test_dir/import" 0

# Legacy source cache is relative to cwd; isolate it and keep MSL_ONLY unset.
# The fixture deliberately never initializes MetalBinaryCache/MTLBinaryArchive.
mkdir -p "$test_dir/legacy"
(
    cd "$test_dir/legacy"
    run_case legacy env MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 \
        "$smoke_bin" --profile-smoke --legacy-reload
)
verify_log legacy legacy
printf '%s\n' 'PASS: native cache API/offline/warm/import/legacy language-profile smoke'
