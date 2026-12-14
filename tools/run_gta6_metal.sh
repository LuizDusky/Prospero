#!/bin/bash
# Launch the version-checked PPSA38500 profile without altering the normal MP117 launcher.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=${PROSPERO_BUILD:-"$root/../build/kytx"}
if [[ $# != 1 || ! -f "$1" ]]; then
    echo "Usage: $0 /path/to/PPSA38500.pkg" >&2
    exit 2
fi
game=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$build"
profile=$PWD/PPSA38500-01.002.001-arm64.json
if [[ ! -r "$profile" || ! -x ./kyty_emulator-ppsa38500 ]]; then
    echo "Missing local 01.002.001 address profile or PPSA38500 build in $PWD" >&2
    exit 1
fi
if ps -ax -o comm= | grep -E '/(kyty|kytx)_emulator[^/]*$' >/dev/null; then
    echo "An emulator is already running. Leaving that session untouched." >&2
    exit 1
fi
ulimit -c 0
export KYTY_BACKEND=metal KYTY_MSL_ONLY=1 KYTY_MSL_GDS=1 KYTY_VIDEO_OUT_1080P=1
export KYTY_METAL_DISABLE_RAYTRACING=1 KYTY_GPU_WATCHDOG_S=4 KYTY_MAX_INFLIGHT_CBS=4
export KYTY_PRT_HOST_RESIDENCY=1 KYTY_FEX_TRACE=0
export KYTY_METAL_NATIVE_CACHE_DIR="$PWD/ppsa38500-cache" KYTY_METAL_NATIVE_CACHE_BUILD=async
export KYTY_METAL_NATIVE_COMPILER="$(xcrun --find metal)"
export KYTY_METAL_NATIVE_SDK="$(xcrun --sdk macosx --show-sdk-path)"
export KYTY_METAL_CACHE_DIR="$KYTY_METAL_NATIVE_CACHE_DIR" KYTY_METAL_PIPELINE_JOURNAL=1
export KYTY_METAL_PIPELINE_JOURNAL_TAG=ppsa38500
unset KYTY_FPKG_READER KYTY_AUTO_INPUT_FILE KYTY_AUTO_INPUT
exec ./kyty_emulator-ppsa38500 --game "$game" --game-patch "$profile" \
    --screen-width 1920 --screen-height 1080 --vblank-frequency 60 --tessellation
