# PPSA38500 on Apple Silicon

## First video, 2026-12-14

Prospero base 37a3d5c (MP117) with the existing local Metal changes and FEXCore
e8e8d62 on the integration branch. Local test on Mac mini M4, 16 GB, macOS
27.2.1. The existing kyty_emulator-mp117 SHA-256 remained
`732b5779671ffa6e0dba130a5d4ea53b8aa8cdd53030f2804f0669a1774d01cf`.
The new binary reuses the same build tree and the async native library path.
Its pipeline journal and native cache are specific to PPSA38500.

### Compatibility boundary

* Version 01.002.001 asks for 0x4ae00000 bytes at 0x1000000000. The fixed
  address conflicts with the Darwin guest layout. The local loader profile
  changes the initial arena base to 0x9000000000 in memory. It uses a
  16-byte data anchor at RVA 0x0aaf1c00 and verifies title, version and
  executable. The package stays unchanged. This relocation is title-specific.
* KernelHasTrinityMode returns false for the base console profile.
* AMM MapAsPrt records a sparse reservation. AllocatePaForPrt uses donated
  backing for requested pages. The initial reservation of 0x617000000 bytes
  starts at 0x80000000000. The first allocation is 400 MiB at 0x80400000000.
  Repeating 64 KiB at 0x80616020000 inside an existing 128 KiB allocation
  previously returned EINVAL and left a black frame. Matching tiles now retain
  their data. Type or protection conflicts and unreserved spans fail.
* FEXCore uses its 64-byte guest CLZERO implementation on Darwin arm64.
  MONITORX/MWAITX allow immediate wake and yield. This models guest polling
  and does not implement hardware address monitoring.

### Local replay and checks

In the existing checkout, rebuild FEXCore in ../build/fex and reuse
../build/kytx. Local helper ppsa38500-build.py links the production
objects as kyty_emulator-ppsa38500 and signs it separately.
Keep the local PPSA38500-01.002.001-arm64.json beside that executable.
The helper and profile remain local. With no emulator running, invoke
`tools/run_gta6_metal.sh /absolute/path/to/package.pkg`.
The launcher uses 1920x1080, 60 Hz vblank, Metal, RT off, four in-flight
buffers and the four-second watchdog. It sends no game input.

Run the following in ../build/kytx for the integration fixture linked with
the production objects and for the regression subset. The local test helper
substitutes tests/AprMemoryTransferTests.cpp for main.cpp at link time.

```sh
python3 -B ppsa38500-test.py
TMPDIR="$PWD" KYTY_FEX_TRACE=0 KYTY_PRT_HOST_RESIDENCY=1 ./ppsa38500-aprtest
ctest -R '^(shader_cfg|guest_queue_wake|pm4_root_snapshot|pm4_prepare_pool|resource_materialization|resource_tracking)$' --output-on-failure
```

All six regressions and the integration fixture passed. The fixture checks
CLZERO in both halves of a 128-byte host line, monitor/wait reload, deferred
AMM execution, overlap, exhaustion rollback, holes, bounds and release.

### Observations and remaining work

Local run r8 showed the Screen Narration prompt, legal notices and a loading
indicator. Only the upper-left quarter of the captured frame was populated.
Some text was very dark. Gameplay and full-screen rendering remain unverified.
The diagnostic build also included a temporary trap logger omitted from source.

The log reported an APR destination fault at 0x8041ba62000 (4448 bytes,
line 6068) before the successful AMM map at 0x8041ba60000 (6079). A second
fault at 0x8041c800000 (12288 bytes, 6083) preceded its map (6089).
The loading indicator persisted. Record actual counter operations and
dependencies between the independent APR and AMM workers before assigning
causality. WaitOnCounter and WriteCounter currently append no-ops. Identify
Ampr import 3A2X6OCHtnA as well. Preserve destination checks and fence
ordering. Investigate the viewport and source extent separately.

## AMPR counter ordering, 2026-12-14

In r9 the game recorded a 32-bit store of the next sequence value and a
greater-than wait on the previous value, with masking disabled. Before
the fix a 2880-byte read at package offset 159533408 failed before the
destination was mapped. This run failed earlier than r8.

Both workers now use the same counter bank. Writes execute in the queue,
and an unsatisfied wait leaves its cursor in place while other priorities
can run. A mutex covers pair and subword updates. The existing scheduler
rechecks pending waits at its 100 microsecond polling interval. The workers
execute each read and map synchronously, so no additional overlap is
modeled for the at-start and flush flags. The older unversioned completion
export takes a word value. The pair-to-address exports remain unsupported.

Verified the ABI and counter modes against the public AnyPS5
[exports](https://github.com/boykopovar/AnyPS5/blob/main/core/libs/prx/libSceAmpr/Export.cpp)
and [APR model](https://github.com/boykopovar/AnyPS5/blob/main/core/libs/prx/libkernel/Apr/src/Apr.cpp).
The integration fixture submits APR first, verifies another priority can
run, then maps and signals from AMM. It checks the actual file contents
and completion, plus counter masks, comparisons and field operations.

In r10 all three failing file offsets completed at their full lengths.
There were 30394 logged reads and zero APR destination faults. The process
then exited during pixel resource tracking at PC 0x318 in 955bd92d784aa7e2.
A moving loading indicator alone is insufficient to verify the next scene.
The outstanding Ampr import 3A2X6OCHtnA matches sceAmprAmmCommandBufferUnmapToPrt.

## Returning tiles to sparse reservations

Implemented the deferred UnmapToPrt command for extended AMM reservations.
It rejects ranges crossing unrelated memory before changing any tile,
preserves existing holes, unmaps resident spans and restores the virtual
reservation under the memory operation lock. The integration check verifies
that release is deferred, both neighbors survive a middle-tile release, the
freed tile rejects APR writes and all donated backing can be committed again.
The six regression tests passed. This fixture covers host memory semantics.
It does not test concurrent rendering from resources still in flight.
