# GT7 menu on Apple M4

## Checkpoint 58 - First-entry World Map atmosphere (2026-12-13)

- Scope is the title poster and first World Map only. Local evidence under build/kytx/gt7-layered-cube-depth-20261213-041807. The initial map had visible terrain but a black sky in atmos58-map.jpg. In lights58.log at flip 1353, pixel (960,100) had depth and cutoff both zero. The normal branch sampled the integrated volume at z=1. Forcing the far branch made the sky brown (far58-map.jpg). Temporary shader overrides and shader probes were removed.
- The packed volume writer for guest 236519f8bbc0e8ba writes two 160x64x80 volumes. Metal RG11B10 places the 10-bit channel in blue. The sampling view accounted for this but the write mapping did not. Commit 21fc451 remaps X/Z selectors on direct write-only, non-atomic k10_11_11Float 3D storage in native MSL before permutation lookup, including cache hits. It preserves constants and the guest depth comparison. Default on with KYTY_MSL_ONLY=1, diagnostic opt-out KYTY_METAL_PACKED_VOLUME_STORES=0.
- Writer sample id 6 at 926ab76000 in atmos58.log versus packed58.log changed nonzero RGB means from 1.30936/1.69688/2.47531 to 2.48538/1.69688/1.30457, 195 nonzero and 30 zero in both. Integrated slots 3 and 4 in packed58.log at flip 1500 were .09853/.16850/.22794 and .83651/.74031/.60396. Compare checkpoint 57 flip 1450. These are sparse observations across launches with different timing.
- M4, 1080p60, tessellation on, RT off, watchdog 4s, inflight 4, reflection arrays enabled. Sky visible at first entry in packed58-first.jpg, packed58-stable.jpg and again menu58-first.jpg with no overrides. No diagonal in menu58-poster.jpg or clean58-poster.jpg. Return shows amber light in clean58-return.jpg. No claim of matching PS5 exposure, stable car reflections or all times of day. Signed test candidate SHA256 6f1a2e9808c627a38e379bee1a5610c2a53507f8bd91ba66f8cfb2e60d52167b. Four focused CTests passed. Metal tiling with validation passed 58 cases and eight chains, including packed selector and GPU round-trip checks.
- menu58.log reported a 9s watchdog wait on draw 123787 during external CPU sampling. Avoid sampling in timed runs. clean58.log ran through the menu without that failure. A brief blocked-retry experiment crossed an idle transition and was discarded, original 100 us restored. After leaving the idle menu and loading different content, clean58.log ended after flip 4900 at Tessellation.cpp:425 (!write). Preserve tess/17ce9b3880b66cb1-d1934094a70426f4-30c5f0b0fc0ad0d8-cp18-4-d2-p2-t2 for local diagnosis. No attribution to a specific stage yet. No change to tessellation or watchdog.

## Checkpoint 59 - Menu texture snapshot cost (2026-12-13)

Commit fa922a2 compares complete unchanged snapshots against mapped backing under the same mapping lock, range validation and GPU ownership checks as a read. This avoids staging unchanged streamed cubes, reflection arrays and large zero-refresh textures. A failed comparison never proves a texture is empty. Arrays still require a checked read before replacement and retain the previous snapshot on failure.

The M4 candidate ran with the same command and flags as clean58, including KYTY_METAL_REFLECTION_ARRAYS=1 and KYTY_METAL_EXACT_ZERO_REFRESH=1. Local menu59-identity.json records the full launch, SHA256 a67f2d396f754342565114f42f9480833c0b35592ae3ff46bea3a3a7827a8a77. Both builds include existing local work. The default executable was preserved. No injected shader or fixed exposure. Signed build, shader_cfg, resource_materialization, resource_tracking and pm4_root_snapshot passed. Run MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 bash tools/test_metal_tiling.sh ../build/kytx from the checkout for the GPU and snapshot regressions. These cover unchanged data without a staging read, unavailable data, late last-face writes, clearing, retry and size changes.

### Real game observations

Let the poster settle, select World Map once and leave the cursor on Café. For the second map workload hover the Garage icon without entering. Menu59-poster, first, return, navigation and stable are local JPEGs with the lowercase menu59- prefix. The poster diagonal was absent. The sky was visible before any other scene and again on return. The sky looks more teal than the PS5 reference. The stills cannot establish flicker-free animation or matching exposure.

Pair each rate line with the preceding DrawStats flip. Use the inclusive ranges below, weighting FPS by window_s. All windows have zero reported VS/PS/pipeline drops, foreground requests and active shader or pipeline compilation. The 52 to 60 FPS idle transition was excluded. Local menu59-results.json has the window data.

| Scene | Log | Flips | Windows | Seconds | Mean FPS | Range |
| --- | --- | --- | --- | --- | --- | --- |
| Poster | menu59 | 1250–1300 | 5 | 10.00 | 8.50 | 8.5–8.5 |
| First map | menu59 | 1375–1900 | 28 | 56.02 | 10.00 | 8.5–10.5 |
| Map before | clean58 | 1950–2350 | 23 | 46.06 | 9.19 | 7.5–10.0 |
| Map after | menu59 | 3325–3750 | 23 | 46.02 | 9.87 | 9.0–10.5 |

The last two runs submitted roughly 42520 and executed 8861 draws per 25 flips. ExactZeroRefresh elapsed time per successful comparison dropped from 0.622 to 0.295 ms (counter differences over hits 800–1550 and 2350–3200). The runs were separate launches, so the overall FPS change cannot be assigned entirely to that saving. The first-map unrounded mean was 9.9966. The target of at least 10 FPS throughout the menu remains open.

Brief same-process tail-poll trials at 1000 (native wait) and 64 microseconds showed no clear gain. Restored 256, confirmed in the log, with blocked retry unchanged at 100. At 40 flips one interval logged 9705 command buffers and 9261 cp_wait_regmem flushes. Investigate actual wait dependencies before changing submission boundaries. No guest work or ordering checks were disabled. The test was stopped on the map after flip 4125. No race, car scene or idle-demo fix was evaluated here.
