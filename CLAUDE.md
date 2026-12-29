# CLAUDE.md

Project guide for `adaptive_inference_serving` (repository `adaptive-inference-serving`). Read this first, then `docs/design.md` (what and why) and
`docs/implementation_plan.md` (phases and acceptance). This file is the short, binding summary: when it conflicts with
an older doc, fix one of them in the same change. General working rules (communication, commits, permissions) live in
the user's global `~/.claude/CLAUDE.md` and still apply.

## 1. What this project is

A single-host system that serves several real models on one or more NVIDIA GPUs and answers one research question:
**can measured interference profiles and an SLO controller beat strong, simpler scheduling policies on
deadline-compliant throughput while keeping useful background progress?** An honest negative result is a valid
outcome. Never manufacture a win, move a denominator, or tune on evaluation seeds.

Three layers, all required:
1. **Inference lab:** model registry, workers, residency, batching, execution modes, benchmarks, CUDA experiments.
2. **Interference-aware scheduler:** directional solo and pair profiles drive co-run admission and routing.
3. **SLO-aware controller:** bounded, logged control of background admission, batch size and wait, routing.

Non-goals (v1): LLM decoding or KV cache, tensor or pipeline parallelism, multi-node, training, kernel preemption,
arbitrary model upload, Kubernetes, HA or multi-tenant isolation, public serving. Do not add them.

Models: ResNet-50 (batch 8, FP32), MobileNetV3-Large (batch 16, FP32), 6-layer transformer encoder (512 hidden, 8 heads,
length 128, batch 8, FP16). Random seeded weights (performance only, never an accuracy claim).

Phases: P0 doctor and prior evidence, P1 contracts and accounting, P2 real models and workers, P3 baseline runtime and
HTTP, P4 profiles and interference policy, P5 adaptive control, P6 two-GPU work on a rented host (owner approves rental
and spend), P7 final campaign. Hardware: develop on the local GTX 1650 (4 GB, WSL2); rented native Linux for P6/P7.

## 2. Authority and change control

- **Fixed** items (requirements F-01 to F-15, externally visible contracts, accounting semantics, acceptance criteria):
  ask the owner before changing. **Recommended** items (module layout, algorithms, thresholds, libraries): change
  when evidence supports it, record an ADR in `docs/adr/`, and update both design docs.
- Plans are guidance, not scripture. If implementation reveals a flaw, report it with evidence and the proposed fix.
- Evidence beats assumption. Cite the measurement, doc or code that supports a decision. Label unknowns as unknown.
- Prior laptop experiments live outside the repo in `~/archives/gpu-interference`. Originals are immutable; never edit.
- `videduce` supplies the borrowed torch install (read only). Never modify it.

## 3. Architecture (decided)

One host, one CPU-only **controller process** and one **CUDA worker process per physical GPU** (`spawn`, never `fork`).

- **Controller owns everything stateful:** request ledger, bounded queues, batching, policy, credits, adaptive state,
  correlation. A single **scheduler actor** is the only writer of that state. I/O adapters (HTTP, producer, worker
  readers) only enqueue messages to it. No shared mutable state, no locks around domain state.
- **Workers only execute.** They own the CUDA context, resident models, stream slots, buffers and events. A worker has
  no queue and no policy: one command per free slot. No hidden per-GPU backlog; accepted work waits in the controller.
  One bounded exception (ADR 007, optional `[staging]`): the controller can send a per-device `HOLD` flag that only delays the
  next stage of a staged background batch, and the batch releases itself after `hold_max_ms`.
- **Execution modes are supported, configurable options** (`mode` in config), none of them eliminated by a local
  result: `serial` (1 credit per device), `streams` (non-default stream slots in one context, event-based completion, no
  device-wide sync in the hot path), `contexts` (one worker process per model per device, ADR 002, accepted). Optional
  `mps_contexts` (native Linux) and `green_contexts` (SM reservation, unverified). Which mode fits a device, model set and workload is decided by measured profiles
  (P4 onward), not by this laptop's result. A mode may need a slightly different worker shape; the controller, ledger,
  policies and accounting never depend on which mode is active.
- **One resident instance per model runs one batch at a time** unless slot resources are duplicated and verified.
- **IPC:** bounded typed messages over a pipe, tagged with worker generation and batch id. Stale or duplicate
  completions are ignored for accounting and journaled. Tensors never cross processes; send descriptors or bounded bytes.
- **Ingress is shared:** the benchmark calls the same `InferenceService` directly; HTTP is a thin FastAPI boundary
  over it (single uvicorn worker, loopback only). No separate scheduling semantics for API vs benchmark.
- **Evidence:** append-only JSONL journal plus immutable manifest per run. Everything reported is recomputable from raw
  files (`adaptive-inference-serving validate`). Reports never read live state.
- **Time:** one monotonic clock, integer nanoseconds everywhere. Public deadlines and reports use milliseconds.
  Never use wall clock for durations. Run-relative `ns` in the ledger and journal.

Request lifecycle: `OFFERED -> REJECTED`, or `QUEUED -> DISPATCHED -> SUCCEEDED | FAILED`, or `QUEUED -> EXPIRED |
CANCELED`. "Late" is a property of a success. `UNFINISHED` is a cutoff reporting state. A dispatched request whose
client left stays reserved until the worker confirms; credits are released exactly once.

Policies (`serving/policies.py`): `fifo_serial`, `round_robin`, `least_work`, `uncontrolled`, `static_gate`, `paced`
(built); `interference` (P4) and `adaptive` (P5, modes BALANCED, PROTECT, RECOVER) come next. Every policy runs through
the same scheduler, queues, workers and trace so comparisons are like with like.

## 4. Repository layout and dependency rules

```text
src/adaptive_inference_serving/
  types.py config.py clocks.py errors.py   # CPU-only contracts; no torch, no HTTP
  cli.py doctor.py
  runtime/    # workers and backends (stages.py: stage planner for staged execution). torch is imported only in torch_backend.py, fixtures.py and doctor.py
  serving/    # ledger, queueing, batching, policies, scheduler, service, api, api_schemas, controller, placement, gc_guard
  bench/      # trace, producer, clients, run (fake), live, matrix, accounting, report
  observe/    # journal, manifest, derive, validate, telemetry, package (pack and unpack result archives)
  profile/    # (P4) keys, runner, aggregate, store, select (mode ranking), evaluate (prediction error)
configs/      # models.toml, local.toml, fake.toml, scenarios/, suites/, policies/
docs/         # design.md, implementation_plan.md, environment.md, adr/, experiments/
experiments/  # prior/ (pointers only), cuda/ (learning scripts and results), contexts/ (separate-process runner)
scripts/      # campaigns/ (P0 reproduction and comparison launchers), reports/ (per-experiment summaries of raw runs), http_overhead.py
tests/        # unit/ (CPU, fast), integration/ (fake workers, IPC, API), gpu/ (real CUDA)
runs/         # ignored; every run directory is new and immutable
```

Dependency direction: `types/clocks/config/errors` <- `serving` and `observe` pure logic <- `bench` and `cli`.
`serving/` imports no torch and no FastAPI except `api*.py`. `observe/` never influences scheduling. Profiles are read
from raw artifacts, never the other way. The CLI composes lifetimes; libraries do not start processes on import.

Keep modules cohesive. Do not split a file under about 1000 lines just for size; propose structural splits first.

## 5. Commands

```bash
.venv/bin/adaptive-inference-serving doctor --config configs/local.toml              # environment probe, real forward of all models
.venv/bin/adaptive-inference-serving run --config configs/local.toml --scenario configs/scenarios/smoke_mixed.toml --policy static_gate --out runs/x
.venv/bin/adaptive-inference-serving matrix --suite configs/suites/screen_local.toml --out runs/screen
.venv/bin/adaptive-inference-serving serve --config configs/local.toml --out runs/serve1
.venv/bin/adaptive-inference-serving validate runs/x ; .venv/bin/adaptive-inference-serving report runs/screen
.venv/bin/python -m unittest discover -s tests/unit          # also tests/integration, tests/gpu
```

Use `discover -s <dir>` without `-t` (tests are not a package). `tests/gpu` needs the real GPU; run it only when GPU
work changed, and never while a timed benchmark is running (contention corrupts both).

## 6. Design rules (non-negotiable)

1. **Single writer.** Only the scheduler actor mutates ledger, queues, credits and policy state.
2. **No silent anything.** No silent drops, retries, downgrades, batch-size changes, fallbacks or clamping. Every
   rejection, failure, expiry and control action has an explicit code and a journal record.
3. **Closed accounting.** Offered = rejected + unfinished + terminal outcomes. A policy that rejects work still counts
   those offers in the SLO denominator. Never double count; never free a credit twice.
4. **Bounded everything.** Queues, outbox, journal queue, payloads, retention, heartbeats. Overflow fails the run or
   returns a typed overload; it never grows without limit. (Serve mode drops finished ledger rows and rotates the journal; the journal keeps every segment unless `server.journal_max_segments` is set.)
5. **Open-loop arrivals.** The schedule is materialized from a seed before the run, independent of responses, and is
   identical across policies in a block. Intended time, not actual ingress, anchors deadlines.
6. **Like with like.** Policy comparisons share models, mode, batch bounds, trace, deadlines and overhead. Change one
   variable at a time. Do not call an architecture change a policy win.
7. **Real work only.** Results come from actual forwards. `execution_kind` is `real_cuda`, `cpu_fake` or `simulation`;
   fake runs never feed performance claims.
8. **Correctness before speed.** Same-model batched and concurrent outputs are checked against a reference with
   precision-specific tolerances (normwise for random-weight logits) before any timing conclusion.
9. **Loud validation at the edge.** Strict config (unknown keys rejected, path in the error), allowlisted models and
   fixtures, size caps before decode, NaN or Inf rejected, loopback bind only, no pickle or arbitrary paths.
10. **Profiles are evidence, not facts.** Unknown or stale profile means unknown cost: degrade to the conservative
    policy and log why. No interpolation across unmeasured cells.
11. **Mechanisms over patches.** Fix a class of failure in the shared path rather than one case in one policy.
12. **Generalize, do not eliminate.** This project must work across GPUs, drivers, VMs and model sets. A local result
    (this GTX 1650 under WSL2, these three models) is evidence about that setup only. Never drop or demote a mode,
    policy or technique because it lost here. Keep it supported and configurable, record when it should win, and let
    selection use measured device and workload characteristics. Hardware or workload constants belong in config.
13. **Contrary evidence is researched, not obeyed.** The design documents rest on research. When an experiment
    contradicts a design claim, research online why it failed in this environment, then document both the finding and
    the conditions under which the original claim should hold (design section, ADR, `docs/experiments/`). Keep the
    original option.

## 7. Coding conventions

- Python 3.12, standard library first. Core has zero third-party dependencies; torch is the optional `gpu` extra and
  FastAPI, pydantic and uvicorn are confined to the API boundary. Do not add a dependency without a reason recorded in
  `docs/environment.md`.
- Frozen `slots` dataclasses for messages, configs and values. Mutable records (ledger rows, scheduler slots, derived
  rows) exist only inside the one component that owns and mutates them. Explicit types on every function signature;
  enums for closed sets. Validate at boundaries (config, API, IPC), trust inside.
- Names state the unit and meaning: `deadline_ns`, `wait_ms`, `samples`, `request_id`. No abbreviations that need a
  glossary. One concept, one name across code, journal, config and docs.
- Errors: raise typed errors from `errors.py` with actionable messages (what, where, allowed values). Catch narrowly;
  never `except Exception: pass`. A broad catch is allowed only at a process or run boundary and must journal the cause.
- Comments explain non-obvious current behavior or a constraint, never history. No commented-out code, TODO without an
  issue, or docstring that restates the signature. No em dashes anywhere in code, comments, docs or commit messages.
- Prefer pure functions for policy, batching, estimates and accounting so they are testable with a fake clock.
  Side effects (threads, processes, files, sockets) live in a few named places: supervisor, service, journal, api.
- Concurrency: threads are adapters that hand messages to the actor. Use `Event`/`Queue` with bounded size and
  timeouts; every thread has an owner that joins it on shutdown. Subprocesses are always `spawn`.
- Config is data (`configs/*.toml`), parsed once into frozen types, fingerprinted into the manifest. Hardware or
  workload constants belong in config, not in code.
- Hot paths allocate nothing avoidable: preallocated slot buffers, pooled fixtures, no `torch.cuda.synchronize()` between
  batches in `streams` mode, no `empty_cache`, no device-wide sync.

## 8. Testing rules

- Unit tests are CPU, deterministic, and use `FakeClock`/`FakeWorker`. Each ledger transition, policy rule, batching
  rule and accounting identity has a test, including negative and boundary cases.
- Integration tests cover fake serving, IPC (stale generation, crash, timeout, shutdown), live service on the fake
  backend, and the API (every status code and validation failure).
- GPU tests cover output equivalence, slot lifetime, memory plan, worker CUDA smoke. Assert correctness, never speed.
- Never weaken a test to make it pass. Fix the code or explain the invalid test. A green run is not enough: read the
  produced run directory (`validate`, summary, journal counts) before believing it.
- Run focused tests while working. Run broad suites at milestones. Say which suites were not run.

## 9. Evidence and experiment rules

- Every run writes `manifest.json` (config, scenario, policy and code identity, versions, device UUIDs, status),
  `workload.jsonl`, `events.jsonl`, `summary.json`, optional `telemetry.jsonl`. A run is `complete`, `partial` or
  `invalid`, with a reason. Never overwrite a run; reruns get a new directory.
- Quality gates mark a run invalid, not silently wrong: generator lag over threshold, producer error, scheduler crash,
  journal overflow, worker failure.
- Report per-seed results and medians with min to max range; do not pool seeds into one distribution. No p99 claims from
  a handful of requests. Compare at matched background progress, not by starving background.
- GPU timing hygiene: burn-in before the window, one timed run on the GPU at a time, record clocks and temperature,
  shuffle policy order within a seed block, keep screening, tuning and final seeds disjoint.
- The machine is shared with three other Claude sessions (PolicyDelta, Agent Integrity, ML Release Forensics) that
  also run heavy CPU and GPU jobs. Before any GPU workload (timed runs, smoke runs, profiling, `tests/gpu`) or heavy
  CPU work, run `rlock status` and do the work through `rlock run gpu --owner coserve --why ... --eta-min N
  [--timing] [--wait MIN] -- COMMAND` (rules: `~/.local/share/rlock/PROTOCOL.md`). Benchmarks use `--timing`. Never start GPU
  work while another owner's claim exists; a campaign that overlapped outside load is re-run, not averaged: pre-pause
  profile runs on 2026-12-25 were inflated up to 6 times and were redone.
- Calibration and tuning use separate scenarios from held-out evaluation. Choose the model and batch grid and the SLO
  definition before looking at final data.
- Reusable probes and long-run outputs go to a persistent archive outside the repo (`~/archives/`), not `/tmp`.
  Throwaway scratch goes in the session scratchpad.

## 10. Documentation and decisions

- `docs/design.md` and `docs/implementation_plan.md` are the baseline. Update them (and add `docs/adr/NNN-title.md`)
  when a Recommended decision changes. Keep docs self-contained and concise; no status logs or old-version narration.
- `README.md` holds quickstart and current status. `docs/environment.md` records installed versions and why.
- Match the style of an existing document before editing it.
- Commits only after a substantial, verified chunk of work, in the user's format (see global file). Never push; there is
  no remote until the owner provides one. Check `git status`, `git log` and `git diff --stat` first, every time.

## 11. Status

P0 to P2 done and tested. P3 is functionally complete and tested: queues, batching, scheduler actor, six baseline
policies, live service, HTTP API and client, suite runner, bounded serve retention, closed-loop background, resident
input, the contexts runner, the P0.4 reproduction, and P3.7 (contexts serving mode and stream priority option, ADR 002
and 003) and the P3 leftovers: signal shutdown (partial manifest, exit 130), HTTP runs through the benchmark pipeline
(`adaptive-inference-serving run --ingress http`), CSV views (`adaptive-inference-serving export`, `report.csv`) and pace calibration (`adaptive-inference-serving calibrate-pace`).
Pace calibration is implemented and checked on the real GPU with closed-loop background: paced delivered 1.04 of the
gated rate (0.99 to 1.06), within 5% in 2 of 3 seed blocks, so the strict per-block rule is not yet met (the gated
rate itself varies about 7% across seeds). P4 is built and unit and integration tested: profile runner and store (66 records, 3 repeats per cell, repeat spread
1.1% median on a quiet machine), `serving/estimates.py`, the `interference` policy with a background batch quantum,
`select-mode` and `profile-check`. The held-out GPU comparison ran (40 runs, 5 seeds, `docs/experiments/p4_evaluation.md`): the profile predicts service time well (p50 error 1 to 7%), but the first interference rule misses about 25% of critical deadlines against 8% for a static gate with background batch 4, because it ignores critical queueing. The queue-aware rule (`docs/experiments/p4_evaluation_v2.md`, held-out seeds 13000 to 13004) cut misses to about 8% in streams and 20% in contexts, but a gate with background batch 2 comes within about a point of the critical-only floor (about 4%) at matched background work, so the strict small-cap gate is the P5 baseline and co-run admission an explicit control (ADR 005).
P5.0 (scenario calibration: the critical stream alone misses under 1% only at light load with an 80 to 120 ms deadline) and P5.1 (window measurements, `controlled_gate`, drift gate and bounded re-runs) are built and tested. P5.2 (the `adaptive` control loop, `docs/experiments/p5_2_control_loop.md`) is built and checked on the real GPU: it made no change where the top cap is safe and protected and restored on the tight scenario. P5.3 ran (held-out seeds 15000+, streams mode, `docs/experiments/p5_3_results.md`, ADR 006): adaptive did not beat the best fixed cap on this device, giving up 9 to 21% of the background work with no fewer misses, so the strict gate with a calibration-chosen cap stays the default and adaptive stays a supported option. P5.4 (staged background batches with a controller hold, ADR 007, and the rate-scheduled `scheduled_gate`, `docs/experiments/p5_4_results.md`) is built, tested and measured on the laptop: on a shifting load staged cap 4 beat the best fixed cap by about 10% more background at no more misses and the scheduled cap came close, on steady and phased loads staging was mixed; both stay options. Worker restart after a crash is built (off by default, `worker_restart_max`) and checked on a real CUDA worker. P6 groundwork (placement planner, device identity check, result archives, rental runbook) is built. P6 ran on a rented host with two RTX 3090 (`docs/experiments/p6_host_profiles.md`, `p6_e4_e5_results.md`): on this hardware the loads that fit the cards rarely cost deadlines, so only a ResNet-50 critical scenario separated the policies, and there the strict gate with a calibration-chosen cap tied the adaptive controller and beat round robin, least work and an ungated background; stream priority (-3) and MPS under contexts mode each cut misses with an ungated background and change nothing under a gate. A controller-process garbage-collection stall that invalidated generator timing was found and fixed in `run_live`, and `adaptive-inference-serving serve` now freezes after startup and sweeps while idle (`serving/gc_guard.py`). All findings are collected in `docs/experiments/results_summary.md`. Open on the host: placement comparison, the interference policy on two real cards (per-card profiles are built and tested on fake workers), Nsight Compute, CUDA graphs; P7 not started, but its one-card session script and plan are ready (`scripts/campaigns/a100_session.py`, `docs/experiments/p7_a100_plan.md`).
Open items: CUDA graph and nsys work (native Linux only).
