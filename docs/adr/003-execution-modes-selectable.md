# ADR 003: execution modes are supported options chosen by measured profile

Status: accepted by the owner (2026-12-24). Evidence: design 4.2.1, `docs/review_p0_p3.md` section 5,
`docs/experiments/cuda_lab.md`.

## Context

Local tests on one GTX 1650 under WSL2 showed no stream overlap, no stream-priority protection, and better critical
isolation from separate processes. The design was built from research, and its default (streams) is a reasonable choice
on other hardware: concurrent kernels need leftover SMs, which a larger GPU provides, and stream priority is a block
scheduler preference whose value depends on block length against SM count. Treating one laptop's result as a
verdict would hard-code a hardware accident.

## Decision

1. `serial`, `streams`, `contexts` (ADR 002) and optional `mps_contexts` all stay supported and configurable.
2. `streams` gains a configurable stream priority per traffic class, so its priority behavior can be measured on every
   device instead of assumed.
3. The mode is chosen per device and workload by a selection step that compares measured profiles (on-time rate and
   background throughput at matched conditions), with an explicit config override. P4 builds that step; until then the
   config states the mode.
4. A finding that contradicts the research-based design is researched and documented as a conditional (when each mode
   should win), not used to delete an option.

## Consequences

Controller, ledger, policies and accounting stay independent of the mode. Workers differ in shape only (slots in one
process, or one process per model). Every profile key includes the mode. The rented-host campaign (P6) repeats the
mode comparison on a larger GPU. Work items: P3.7 (contexts serving mode, stream priority option) and P4 (selection).
