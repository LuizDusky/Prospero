#!/bin/bash
# Reproduce the manual GT7 1.71 Metal session documented in gt7-metal-handoff.md.
set -euo pipefail
history=0
wait_elide=0
fast_misses=0
srt_mode=off
operation_submode=0
gpu_pass_time=0
fault_snapshots=0
device_coherence=0
label_wake=0
label_blit=0
label_prefix=0
inflight=4
compile_threads=0
parallel_patches=0
pm4_prepare=0
pm4_wait_profile=0
state_control=0
pm4_graphics=0
empty_round=0
local_hash=
state_mask=
srt_verify=512
watchdog_ops=0
strict_tso=0
early_label_retry=0
tess_pool=0
tess_batch=0
tess_binding_pool=0
tess_bind_once=0
fast_bind=0
fast_residency=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --write-history) history=1; shift ;;
        --wait-retry-elide) wait_elide=1; shift ;;
        --fast-cache-misses) fast_misses=1; shift ;;
        --compiled-srt-shadow) srt_mode=shadow; shift ;;
        --compiled-srt-on) srt_mode=on; shift ;;
        --operation-submode-1) operation_submode=1; shift ;;
        --gpu-pass-time) gpu_pass_time=1; shift ;;
        --fault-snapshots) fault_snapshots=1; shift ;;
        --label-wake) label_wake=1; shift ;;
        --label-blit) label_blit=1; shift ;;
        --label-prefix) label_prefix=1; shift ;;
        --inflight) inflight="${2:?missing limit}"; shift 2 ;;
        --compile-threads) compile_threads="${2:?missing workers}"; shift 2 ;;
        --parallel-patches) parallel_patches=1; shift ;;
        --parallel-pm4) pm4_prepare=1; shift ;;
        --parallel-graphics-pm4) pm4_prepare=1; pm4_graphics=1; shift ;;
        --elide-empty-round) empty_round=1; shift ;;
        --msl-dispatch-local) local_hash="${2:?missing guest shader hash}"; shift 2 ;;
        --state-cache-mask) state_control=1; state_mask="${2:?missing mask}"; shift 2 ;;
        --srt-verify-every) srt_verify="${2:?missing interval}"; shift 2 ;;
        --watchdog-ops) watchdog_ops=1; shift ;;
        --strict-fex-tso) strict_tso=1; shift ;;
        --early-label-retry) early_label_retry=1; shift ;;
        --tess-scratch-pool) tess_pool=1; shift ;;
        --tess-batch-phases) tess_batch=1; shift ;;
        --tess-binding-pool) tess_binding_pool=1; shift ;;
        --tess-bind-once) tess_bind_once=1; shift ;;
        --fast-bind) fast_bind=1; shift ;;
        --fast-residency) fast_residency=1; shift ;;
        --pm4-wait-profile) pm4_wait_profile=1; shift ;;
        --state-cache-control) state_control=1; shift ;;
        --device-coherence) device_coherence=1; shift ;;
        *) break ;;
    esac
done
if [[ $# != 3 ]]; then
    echo "Usage: $0 [--write-history] [--wait-retry-elide] [--fast-cache-misses] [--compiled-srt-shadow | --compiled-srt-on] [--operation-submode-1] [--gpu-pass-time] [--fault-snapshots] [--device-coherence] [--label-wake] [--label-blit | --label-prefix] [--inflight N] [--compile-threads N] [--parallel-patches] [--parallel-pm4] [--pm4-wait-profile] [--state-cache-control | --state-cache-mask N] [--parallel-graphics-pm4] [--elide-empty-round] [--msl-dispatch-local HASH] [--srt-verify-every N] [--watchdog-ops] [--strict-fex-tso] [--early-label-retry] [--tess-scratch-pool] [--tess-batch-phases] [--tess-binding-pool] [--tess-bind-once] [--fast-bind] [--fast-residency] BUILD_DIR GAME.pkg ARM64_PATCH.json" >&2
    exit 2
fi
[[ $inflight =~ ^[1-9][0-9]?$ ]] && ((inflight <= 64)) || { echo "Invalid in-flight limit (1-64)" >&2; exit 2; }
[[ $compile_threads =~ ^(0|[1-9][0-9]?)$ ]] && ((compile_threads <= 64)) || { echo "Invalid compile worker count (0-64)" >&2; exit 2; }
[[ -z $local_hash || $local_hash =~ ^[0-9a-fA-F]{16}$ ]] || { echo "Invalid guest shader hash" >&2; exit 2; }
[[ -z $state_mask || $state_mask =~ ^(0|[1-9][0-9]{0,2})$ ]] && [[ -z $state_mask || $state_mask -le 255 ]] || { echo "Invalid render-state mask" >&2; exit 2; }
[[ $srt_verify =~ ^(1|2|4|8|16|32|64|128|256|512)$ ]] || { echo "Invalid SRT verification interval" >&2; exit 2; }
if ((label_blit && label_prefix)); then echo "Select only one label experiment" >&2; exit 2; fi
build=$(cd "$1" && pwd -P)
game="$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")"
patch="$(cd "$(dirname "$3")" && pwd -P)/$(basename "$3")"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$build"
[[ -x ./kyty_emulator && -r $game && -r $patch ]] || { echo "Missing emulator, game or patch" >&2; exit 1; }
if pgrep -x kyty_emulator >/dev/null; then
    echo "An emulator is already running" >&2
    exit 1
fi
# Inherited debug overrides can silently change lighting, sync or input.
for name in ${!KYTY_@}; do unset "$name"; done
compiler=$(xcrun -sdk macosx -f metal)
sdk=$(xcrun -sdk macosx --show-sdk-path)
d=$(mktemp -d "$build/gt7-handoff-$(date +%Y%m%d-%H%M%S).XXXXXX")
mkdir -p "$d/failures" "$d/tess" _TempData/shaders
export KYTY_BACKEND=metal KYTY_MSL_ONLY=1 KYTY_MSL_GDS=1
export KYTY_VIDEO_OUT_1080P=1 KYTY_MAX_INFLIGHT_CBS="$inflight" KYTY_GPU_WATCHDOG_S=4
if ((operation_submode)); then export KYTY_KERNEL_OPERATION_SUBMODE=1; fi
export KYTY_GPU_BUSY=1
printf '%s\n' "$inflight" > "$d/inflight.mode"
export KYTY_METAL_INFLIGHT_CONTROL="$d/inflight.mode" KYTY_METAL_INFLIGHT_STATS=1
if ((compile_threads)); then export KYTY_METAL_COMPILE_THREADS="$compile_threads"; fi
if ((parallel_patches)); then export KYTY_METAL_PARALLEL_PATCH_PIPELINES=1; fi
if ((pm4_prepare)); then export KYTY_PM4_PARALLEL_PREPARE=1; fi
if ((pm4_graphics)); then export KYTY_PM4_PREPARE_GRAPHICS=1; fi
if ((empty_round)); then export KYTY_METAL_ELIDE_EMPTY_ROUND=1; fi
if ((watchdog_ops)); then export KYTY_MTL_WATCHDOG_OPS=1; fi
if ((strict_tso)); then export KYTY_FEX_STRICT_TSO=1; fi
if ((early_label_retry)); then export KYTY_PM4_EARLY_LABEL_RETRY=1; fi
if ((tess_pool)); then export KYTY_METAL_TESS_SCRATCH_POOL=1; fi
if ((tess_batch)); then export KYTY_METAL_TESS_BATCH_PHASES=1; fi
if ((tess_binding_pool)); then export KYTY_METAL_TESS_BINDING_POOL=1; fi
if ((tess_bind_once)); then export KYTY_METAL_TESS_BIND_ONCE=1; fi
if ((fast_bind)); then export KYTY_METAL_FAST_BIND=1; fi
if ((fast_residency)); then export KYTY_METAL_FAST_RESIDENCY=1; fi
if [[ -n $local_hash ]]; then
    export KYTY_MSL_DISPATCH_LOCAL=1 KYTY_MSL_DISPATCH_LOCAL_HASH="$local_hash"
    export KYTY_MSL_DISPATCH_FALLTHROUGH=1 KYTY_MSL_DISPATCH_FALLTHROUGH_HASH="$local_hash"
fi
if ((pm4_wait_profile)); then export KYTY_PM4_WAIT_PROFILE=1; fi
if ((state_control)); then
    # Existing state-cache bypass is presence-based; start with proven baseline.
    if [[ -n $state_mask ]]; then
        printf '%s\n' "$state_mask" > "$d/state-cache.mask"
        export KYTY_RENDER_STATE_MASK_CONTROL="$d/state-cache.mask"
    else touch "$d/state-cache.bypass"; fi
    export KYTY_RENDER_STATE_CACHE_CONTROL="$d/state-cache.bypass"
else export KYTY_NO_RENDER_STATE_CACHE=1; fi
export KYTY_RESOURCE_FAILURE_TRACE="$d/failures" KYTY_VIDEO_RES_TRACE=1
export KYTY_COMPILED_SRT=0 KYTY_METAL_PARALLEL_COMPILE=1 KYTY_DUMP_SHADERS=1
export KYTY_PM4_PROVENANCE=1 KYTY_STRICT_COMPUTE=1 KYTY_PM4_SNAPSHOT_COMPUTE_ROOT=1
export KYTY_METAL_ORDERED_COMPLETION=1 KYTY_METAL_PREFIX_COMPLETION=1
export KYTY_METAL_DISABLE_RAYTRACING=1 KYTY_FEX_FAULT_RIP=1
export KYTY_TESS_CAPTURE_DIR="$d/tess" KYTY_METAL_TESS_PREPARE=1 KYTY_METAL_TESS_EXECUTE=1
export KYTY_METAL_GROUP_Z_SPECIALIZE=1 KYTY_METAL_CACHE_DIR="$build/gt7-m4-bincache"
export KYTY_METAL_NATIVE_CACHE_DIR="$KYTY_METAL_CACHE_DIR" KYTY_METAL_NATIVE_CACHE_BUILD=1
if ((fast_misses)); then export KYTY_METAL_NATIVE_CACHE_BUILD=0; fi
export KYTY_METAL_NATIVE_COMPILER="$compiler" KYTY_METAL_NATIVE_SDK="$sdk"
export KYTY_DUMP_TRIGGER="$d/shot" KYTY_DUMP_PATH="$d/frame.ppm"
if ((history)); then export KYTY_PM4_WRITE_HISTORY=1; fi
if ((gpu_pass_time)); then export KYTY_GPU_PASS_TIME=1; fi
if ((fault_snapshots)); then export KYTY_FEX_FAULT_SNAPSHOTS=1; fi
if ((label_wake)); then
    printf 'on\n' > "$d/label-wake.mode"
    export KYTY_METAL_LABEL_WAKE=1 KYTY_METAL_LABEL_WAKE_CONTROL="$d/label-wake.mode"
fi
if ((label_blit)); then
    printf 'on\n' > "$d/label-blit.mode"
    export KYTY_METAL_LABEL_BLIT=1 KYTY_METAL_LABEL_BLIT_CONTROL="$d/label-blit.mode"
fi
if ((label_prefix)); then
    printf 'on\n' > "$d/label-prefix.mode"
    export KYTY_METAL_LABEL_PREFIX=1 KYTY_METAL_LABEL_PREFIX_CONTROL="$d/label-prefix.mode"
fi
if ((device_coherence)); then export KYTY_MSL_DEVICE_COHERENCE=1; fi
if ((wait_elide)); then export KYTY_WAIT_RETRY_ELIDE=1; fi
if [[ $srt_mode != off ]]; then
    printf '%s\n' "$srt_mode" > "$d/compiled-srt.mode"
    export KYTY_SRT_VERIFY_EVERY="$srt_verify"
    export KYTY_COMPILED_SRT_CONTROL_FILE="$d/compiled-srt.mode" KYTY_COMPILED_SRT_CSV="$d/compiled-srt.csv"
fi
args=(--game "$game" --game-patch "$patch" --tessellation --screen-width 1920 --screen-height 1080 --vblank-frequency 60)
{
    git -C "$repo" describe --always --dirty
    shasum -a 256 ./kyty_emulator "$patch"
    sw_vers
    printf 'argv: '; printf '%q ' "${args[@]}"; printf '\n'
} > "$d/identity.txt"
for name in ${!KYTY_@}; do printf '%s=%s\n' "$name" "${!name}"; done | LC_ALL=C sort > "$d/effective-flags.txt"
echo "GT7 manual session: $d"
exec ./kyty_emulator "${args[@]}" > "$d/run.log" 2>&1
