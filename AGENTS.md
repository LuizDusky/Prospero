# Agent instructions for Prospero

## GT7 Metal bring-up continuity

Before editing, building, running or reverting code related to GT7 / native Metal, read [the GT7 handoff](docs/bringup/gt7-metal-handoff.md), [the detailed issue history](docs/bringup/gt7-metal-issues.md), and relevant sections of [the visual bring-up notes](docs/bringup/gt7-metal.md). The handoff records the last ChatGPT/Desktop Commander checkpoint and later observed Codex activity; it is not a rollback instruction.

- Coordinate one agent at a time in the shared working tree/build. Inspect current git diff and preserve unrelated or newer user/agent changes; never reset/restore/clean the shared work wholesale.
- Preserve real GPU completion, queue-prefix ordering, PM4 provenance/root ownership, descriptor/memory bounds checks, native shader/tessellation functionality, persistent library cache and the existing visual fixes. Changes are allowed, but demonstrate targeted correctness/regression tests before replacing these mechanisms.
- Keep the user's diagnostic preferences: ray tracing off temporarily, no automatic game input, watchdog 4s, max in-flight 4, no duplicate emulator. Use the handoff launch configuration as the comparison baseline, log any deviations. Do not hide shader/PM4 failures with dummy work or skipped commands.
- The latest observed Codex run ended on an invalid PM4 header; investigate provenance/lifetime and verify the real launch flags before treating it as a missing opcode. Do not revert newer fractional-even/GPU-factor work merely because the handoff describes an earlier baseline.
- Maintain docs and incremental reviewed checkpoints. Do not commit game packages, captured shaders, generated MSL, cache, screenshots or logs. Report actual game validation separately from modeled GPU tests; do not claim 30 FPS or correct lighting without evidence.
