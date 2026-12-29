# Adaptive Inference Serving: Implementation Plan

**Version:** 1.0 · 24 December 2026  
**Read first:** `design.md` (especially F-01–F-15, §§4–12).  
**Status:** build specification only. No platform implementation has begun. Prior experiments and two-GPU host are not accessible from this design workspace.

## 0. How to use the plan

**Fixed:** the design's requirements F-01–F-15, externally observable interfaces, scientific controls, outcome accounting, and the acceptance criteria in each phase. Ask the owner before changing anything marked Fixed. **Recommended:** task split, repository paths, class/function names, pseudocode, version candidates, defaults and internal mechanics. Agents are free to explore any better approach. Research, test the alternative, record the evidence, rationale, consequences and migration in `docs/adr/`, and update this document and the design. Do not keep a flawed mechanism just to conform to these sketches. Do not ask for approval for ordinary recommended implementation refinements. Obtain owner decision for Fixed changes, rental/spend, destructive environment changes or unavoidable access blockers. An honest null/negative result satisfies scientific acceptance; no improvement threshold should be manufactured.

The owner wants to **develop and run everything reasonably possible on their own GTX 1650**. Only provision dual GPUs when CPU mocks and the one-GPU engine work and hardware genuinely becomes the constraint. Use the rented host not just for validation, but for remaining implementation, optimization, debugging, profiling, benchmarks, experiments and final runs. All required phases are planned; some GPU-dependent tasks move to that host by capability. Preserve one-host architecture. No permanent serving cost.

## 1. Roadmap, dependencies and checkpoints

| Phase | Work | Prerequisites | Hardware | Exit |
|---|---|---|---|---|
| P0 | Inspect prior experiment, dependency lock, compatibility/doctor | Access to laptop repo | laptop | manifest + compatibility smoke + historical evidence archived |
| P1 | Contracts, config, fixtures, event ledger and deterministic workload runner | P0 | CPU | complete accounting with fake backend |
| P2 | Real model engine, spawn workers, stream slots, residency/memory, CUDA exercises | P1 | laptop GPU | one GPU real outputs, safe serial/stream modes |
| P3 | Controller, bounded queues, batching, baselines, HTTP | P1/P2 | laptop GPU | end-to-end single GPU serving + reliable open-loop comparison |
| P4 | Profile builder + interference predictor and scheduling | P2/P3 | laptop GPU | directional profiles + policy audit and held-out tests |
| P5 | Adaptive control and SLO study | P3/P4 | laptop GPU | measurable static/adaptive and paced comparisons |
| P6 | Two-device development, placement/replication, native profiling and engine optimizations | P2–P5, CPU fake 2-device tests | temporarily rented 2 GPUs | full multi-GPU implementation and external baseline usable |
| P7 | Final benchmark campaign, reproducibility, documentation | P0–P6 | laptop + rented | all Fixed requirements and final artifacts verified |

Dependencies are logical, not rigid dates. P4 profile harness and P3 controller tests can develop independently once contracts/workers work. For practical timeboxing: first finish the smallest working Python runtime and baseline on laptop; then profile and implement mixed-load decisions. Avoid expanding feature scope just to learn every GPU technique. Proposed part-time effort: 1–2 weeks P0–P2, 1–2 P3, 1–2 P4–P5, 1–2 P6–P7 plus hardware booking/iteration. This is an estimate, not a deadline. Rent after a dry-run matrix and scripts work. Run only tests needed for acceptance, then improve evidence as findings require.

## 2. Repository and dependency organization (Recommended)

Use an independently owned working directory; audit existing experiment repo before choosing whether to bring selected modules over. Keep old artifacts separate from new results. Suggested structure:

```text
gpu-inference-lab/
  README.md
  pyproject.toml
  .gitignore
  requirements/
    core.in                # Python and API top-level candidates
    gpu-local.lock         # exact tested torch/vision builds + indexes
    local.lock             # resolved/hashes incl. transitives
    linux-dual.lock
    baseline-image.txt     # runtime tag + digest, driver tested
  configs/
    models.toml
    local.toml
    dual.toml
    policies/{fifo_serial,round_robin,least_work,uncontrolled,static_gate,paced,interference,adaptive}.toml
    scenarios/{historical,mixed_moderate,mixed_peak,burst,dual_mixed,dual_restricted}.toml
    suites/{screen,final}.toml
  docs/{design.md,implementation_plan.md,adr/,experiments/,environment.md}
  src/adaptive_inference_serving/
    __init__.py
    cli.py
    config.py
    types.py               # domain and message contracts, no torch import
    clocks.py
    errors.py
    runtime/
      models.py            # model spec registry + allowlisted factory references
      fixtures.py          # deterministic input generation and validation
      backend.py           # backend interface
      torch_backend.py     # all CUDA dependencies loaded only in worker
      assets.py            # verified weight metadata and path guard
      memory.py            # reservation estimates and measured peaks
      worker.py            # process entry + stream slots + lifecycle
      transport.py         # bounded send/receive bridge; generation protocol
      supervisor.py        # spawn, handshake, heartbeats, failure
      fake_worker.py       # deterministic testing only
      placement.py         # enumerate valid warm assignments
    serving/
      ledger.py            # request lifecycle/terminal outcome
      ingress.py           # request validation + enqueue + handle
      queueing.py          # class/model queue and expiration
      batching.py          # compatible prefix plan
      scheduler.py        # single-owner dispatch loop
      policies.py         # strategy interface and implementations
      estimates.py        # completion/peer risk estimates
      controller.py       # event gate state and adaptive control
      service.py          # lifecycle façade; in-process client
      api.py              # FastAPI boundary only
      api_schemas.py
    profile/
      keys.py              # profile identity and feature schema
      runner.py            # solo/pair/offset experiment driver
      aggregate.py         # directional statistics and validation
      store.py             # frozen profile + supported lookup
      online.py            # bounded residual updates
    bench/
      trace.py             # scheduled arrival materialization
      producer.py          # independent load generator
      clients.py           # direct/API/Triton client adapters
      run.py               # orchestration, warm-up/cutoff/drain
      matrix.py            # block shuffle, repetitions, resource timebox
      accounting.py        # derive all outcomes
      metrics.py           # quantiles, goodput, paired comparisons
      report.py            # report markdown + CSV/plot data
    observe/
      journal.py           # single-writer immutable event stream
      telemetry.py         # bounded sampler, null capabilities
      manifest.py          # versions, config, hashes, status
      derive.py            # canonical event log -> views
      trace_import.py      # version-specific Nsight export parser
      validate.py          # data and invariants from disk
  experiments/
    prior/README.md        # links/hashes to immutable existing experiments
    cuda/{streams.py,transfers.py,launch_overhead.py,compute_memory.py,vector_add.cu,tiled_matmul.cu}
    contexts/runner.py     # separate-process reference; optional MPS
    triton/{export.py,repository.py,client.py,README.md}
  scripts/{doctor.py,run_screen.sh,run_final.sh,collect_artifacts.sh}
  tests/
    unit/{test_config.py,test_ledger.py,test_queueing.py,test_batching.py,test_policy.py,test_controller.py,test_profile.py,test_accounting.py,test_matrix.py}
    integration/{test_fake_serving.py,test_ipc.py,test_api.py,test_crash.py,test_replay.py}
    gpu/{test_models.py,test_streams.py,test_memory.py,test_dual.py,test_backend_equivalence.py}
    fixtures/{tiny_trace.jsonl,profile_fake.json,expected_summary.json}
  runs/                     # ignored; run IDs immutable, artifacts archived separately
```

Not every module needs to be separate initially. Split only when responsibilities justify it. Dependency rules: `types`, `clocks`, `config` and `errors` CPU-importable; policy/ledger/profile computations use pure data, no CUDA or HTTP; controller owns mutable domain state; implementation of worker backend and runtime models import torch inside worker or GPU tests only. HTTP and direct client use identical service façade. Profiles depend on raw artifacts, not reverse. `bench` depends on public service, not hidden mutating worker internals. CLI composition owns lifetimes. `observe` accepts immutable event objects, never modifies scheduling decisions. A test may use fake workers and clocks, but `execution_kind=cpu_fake` must prohibit real performance reporting.

### Dependencies and installation

Python 3.12; core torch family pinned to reported local working versions `torch==2.14.1+cu130`, `torchvision==0.29.1` (confirm exact local versions, wheel variants, package index). API candidate releases `fastapi==0.168.4`, `pydantic==2.14.4`, `uvicorn==0.58.0` verified to exist upstream (see Design R13/R14). Start with stdlib unittest, argparse, tomllib, statistics, CSV/JSON. Use plain Uvicorn with `--workers 1 --loop asyncio --http h11`, no extra event loop dependency. No automatic dependency installs in existing video application venv. CPU tests in isolated venv can run without torch if import boundaries respected. Pin transitive versions and hashes after resolution, record `pip freeze`/`pip inspect`, `pip check`, `torch.__version__`, `torchvision.__version__`, `torch.version.cuda`, cuDNN, driver/GPU arch. Do not assume that a wheel label guarantees supported kernel on the target. `requirements/core.in` use those candidates and Python constraint `>=3.12,<3.13`, exact final locks only after resolver and smoke. Version choices verified at documentation level; we have not run a new integrated lock on user's machine. Confirm actual dependency compatibility at P0, not by claiming the proposed lock exists already. No need for Redis, RabbitMQ, PostgreSQL, Ray, Kubernetes, pandas, Prometheus server or scikit-learn in core. Optional plotting with matplotlib or static HTML after core; if added pin and verify separately. Nsight/TensorRT/Triton are separate capability-gated tools; see P6.

## 3. Contract and configuration sketches

These are recommended code-level interfaces; semantics fixed in design. Use optional fields explicitly where values are unknown/not applicable; no arbitrary sentinel zero for missing times. Payloads and output size bounded; model code trusted only. Version messages even within one host.

```python
# adaptive_inference_serving/types.py (pure Python)
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

class TrafficClass(StrEnum):
    CRITICAL = 'critical'
    BACKGROUND = 'background'

class RequestState(StrEnum):
    OFFERED = 'offered'
    REJECTED = 'rejected'
    QUEUED = 'queued'
    DISPATCHED = 'dispatched'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    EXPIRED = 'expired'
    CANCELED = 'canceled'

@dataclass(frozen=True, slots=True)
class ModelKey:
    model_id: str
    revision: str
    precision: str
    backend: str

@dataclass(frozen=True, slots=True)
class InputSpec:
    kind: Literal['fixture', 'tensor']
    shape: tuple[int, ...]            # includes logical samples
    dtype: str
    fixture_id: str | None = None
    seed: int | None = None
    data: bytes | None = None         # validated CPU bytes, bounded

@dataclass(frozen=True, slots=True)
class Request:
    run_id: str
    request_id: str
    model: ModelKey
    traffic_class: TrafficClass
    input: InputSpec
    samples: int
    intended_ns: int | None
    ingress_ns: int
    deadline_ns: int | None
    # mutable admission/terminal state lives in LedgerEntry

@dataclass(frozen=True, slots=True)
class SlotKey:
    device_uuid: str
    generation: int
    slot_id: int

@dataclass(frozen=True, slots=True)
class Batch:
    batch_id: str
    decision_id: str
    model: ModelKey
    bucket: tuple[int, ...]
    requests: tuple[Request, ...]
    slices: tuple[tuple[int, int], ...]
    total_samples: int
    slot: SlotKey
    min_deadline_ns: int | None
    dispatch_ns: int

@dataclass(frozen=True, slots=True)
class Result:
    request_id: str
    status: Literal['succeeded','failed']
    dtype: str | None
    shape: tuple[int, ...] | None
    output: bytes | None
    digest: str | None
    error_code: str | None

@dataclass(frozen=True, slots=True)
class Completion:
    batch_id: str
    slot: SlotKey
    results: tuple[Result, ...]
    worker_received_ns: int
    launch_start_ns: int
    launch_end_ns: int
    gpu_done_observed_ns: int | None
    result_ready_ns: int
    cuda_forward_ms: float | None
    cuda_h2d_ms: float | None
    cuda_d2h_ms: float | None
```

`DeviceDescriptor(uuid, ordinal, name, compute_capability, total_bytes, driver, fingerprint, capabilities)`; `ModelSpec(key, factory_id, input_buckets, supported_batch_sizes, precision, output_spec, weight_hash, memory_guard)`; `LedgerEntry(request, state, admitted_ns, reservation, terminal_ns, error_code, client_abandoned, deadline_met)`; `WorkerSnapshot(device, generation, mode, health, ready_models, slots, reserved_bytes, heartbeat_ns)` with `SlotState(FREE|RESERVED|SUBMITTED, batch_id, predicted_finish_ns, host_launch_ns, model, total_samples)`. Controller-owned mutable structs are never exposed to policies except immutable snapshots. A timeout or cutoff is not a fabricated completion, and same request_id never counts twice. Internal IDs use deterministic run-local generator (UUID or monotonic counter for batch/decisions) and full validation. For HTTP request_id absent generate UUID. Input shape and `samples` must agree exactly. Critical deadline objective `int(ms * 1e6)` added to intended time for replay or server ingress for live, not wall time. For model-level transformer output use `[batch, seq,hidden]` or explicit pooled `[batch,hidden]` fixed model contract; check real prior implementation before choosing, preserve historical test shape separately. For public tensor conversion use little-endian floats, strict finite input as appropriate, no `torch.load` from client.

### Configuration (example, not measured defaults)

```toml
# configs/local.toml
schema_version = 1
execution_kind = "real_cuda"
mode = "streams"
model_registry = "configs/models.toml"
worker_slots = 2
same_instance_overlap = false
fixture_mode = "host"  # host transfer + result; resident variant separately
memory_reserve_fraction = 0.15
memory_reserve_min_bytes = 268435456
worker_heartbeat_ms = 2000
worker_timeout_ms = 10000
max_outstanding = 512
max_queue_per_key = 256
max_request_bytes = 16777216
queue_max_residence_ms = 30000
expiry_policy = "serve_late"
[server]
host = "127.0.0.1"
port = 8000
response_timeout_ms = 30000
[[devices]]
visible_index = 0
models = ["mobilenet_v3_large", "resnet50", "encoder6"]
[batching.critical]
max_samples = 4
wait_ms = 2
[batching.background]
max_samples = 8
wait_ms = 5
[adaptive]
target_on_time = 0.95
interval_ms = 500
window_ms = 5000
min_deadline_observations = 30
enter_high_ticks = 2
exit_low_ticks = 4
cooldown_ms = 2000
background_credits_max = 1
```

`configs/models.toml`: `[[model]] id, factory_id, precision, weights_kind, seed, revision, input_dtype, supported_shapes, allowed_batches, max_samples_per_request, output_kind`, optional verified local asset/hash. `scenario` has `duration_s`, `drain_timeout_s`, `warmup_s`, `repetitions`, `seed_base`, `[[traffic]] model_id,class,distribution,rate_per_s,request_samples,deadline_ms,phase_start_s,phase_end_s,fixture_seed`; background `closed_loop=true` only for explicit saturated tests. Resolved config embeds all default values, exact placement/profile/config/policy hashes. `policy.toml` holds name, allowed knobs, pacing rates by scenario from independent pilot, `peer_weight`, safety margin, expiry mode; no policy mutates immutable config dict. Validate profile grid memory/allowed batches before allocation. If historical MobileNet uses batch16 per request, set request_samples=16, cap >=16 and no dynamic batching; compare distinct from sample-level dynamic batch run. For background microbatch-size sweep preserve total logical tasks via sample counts and rate, not just iterations.

### Event/manifest and IPC schema

Canonical `events.jsonl` (schema v1) line shape:
```json
{"schema_version":1,"run_id":"run-id","seq":17,"kind":"dispatch","t_ns":429053000,"request_ids":["r-4"],"batch_id":"b-2","decision_id":"d-9","worker":{"device_uuid":"GPU-...","generation":1,"slot_id":0},"data":{"total_samples":4,"policy":"interference","profile_id":"prof-...","candidate_cost_ns":8200000}}
```
`t_ns` is relative to run monotonic origin, retain event's observed source offset separately if arrival later in writer; `seq` writer order, not physical execution order. `manifest.json`: schema_version, run_id, `execution_kind`, `status` (`running|complete|invalid|partial`), UTC start, monotonic origin, commit + dirty diff hash, host/WSL/native OS, CPU/RAM, package/driver/toolkit/engine metadata, device UUIDs/capabilities/mapping/topology, all model/config/profile/trace hashes, workload seeds, timing mode, warm/measure/cutoff boundaries, artifact checksums, limitations, invalidation reason. `workload.jsonl` offered planned offsets and logical samples; actual offers/ingress from journal. Terminal and timing rows generated by `derive` from canonical journal; never write invalid JSON float NaN or duplicate records. `summary.json` includes counts, p50/p95/p99 with n, throughput+goodput denominators, per-class background progress, policy/residency config, invalid warnings. `profile.json` keys/data planned in P4; traces versioned with extractor output.

IPC recommended: Python `multiprocessing.get_context('spawn')`; duplex `Pipe`/two one-way `Connection`s per worker with controller bridge threads (one reader, one sender, bounded `queue.Queue`); use `asyncio.loop.call_soon_threadsafe` to post to controller when capacity reserved, not unbounded event scheduling. Alternatively `multiprocessing.Queue(maxsize=...)` with reliable bounded adapter; do not rely on `qsize()` (approx/not supported) as truth. Each message envelope `{schema_version, kind, command_id, worker_generation, batch_id?, payload}`, validated type/limits, trusted internal serialization; no network pickle. Commands `INIT` (spec, device), `EXECUTE`, `LOAD`, `UNLOAD`, `STOP`, `PING`; events `READY`, `ACK`, `LAUNCH`, `COMPLETE`, `ERROR`, `HEARTBEAT`, `DRAINED`, `STOPPED`. Bounded actual credits map to commands; worker doesn't accept EXECUTE when slot busy/generation mismatch. Bridge backpressure must not block scheduler hot loop; fail explicit on unexpected inability to reserve transport. Worker event writer likewise bounded, crash run on lost completion. Shutdown uses `poll/close`, bounded join/terminate; one reader per connection. Fake backend uses same protocol. Controller thread owns event loop, no CUDA; state change happens atomically inside actor before external I/O; transport delivers completion later.

## 4. Phase P0 — environment and prior-evidence audit

Objective: confirm actual machine and executable dependency set before new project changes. **Fixed P0 acceptance:** complete preflight report, actual single-GPU model forward, isolated environment, exact baseline provenance, limitations recorded. None of this requires rebuilding platform.

| Task | Dependencies | Implementation steps and outputs | Tests/acceptance |
|---|---|---|---|
| P0.1 inspect | access laptop | Read AGENTS/README/experiment files and raw reports; identify model factories/shapes/seeds, synchronization code, arrival publisher, processes, input host/device residency, timing and drain semantics; copy hashes/metadata into `experiments/prior/README.md`, retain originals. | Confirm results can be matched to code/settings; note unknowns, no invented data. |
| P0.2 inventory | P0.1 | `nvidia-smi -L`, `nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.free,temperature.gpu,power.limit --format=csv`, `python -V`, `pip freeze`, `nvcc --version` if available, `uname`, WSL/host version; check `torch.cuda.is_available`, device count/name/capability, arch list, `torch.version.cuda`, cuDNN, fixture forward; test NVML query support individually and Nsight availability. | Device ID mapping + required features documented; null unavailable telemetry. Do not install Linux display drivers in WSL. |
| P0.3 lock | P0.2 | New venv; use official distribution/index for reported torch + vision, retain exact local builds where practical; resolve API candidates with Python 3.12; verify with `pip check`, import, uvicorn startup and model endpoint test; capture exact wheels/hashes/index, locks. Do not install large optional tools without owner budget. | CPU imports and real tensor forward, API smoke, spawn child uses GPU; compatibility matrix stored. Resolve incompatibilities via upstream notes and ADR. |
| P0.4 historical reproduction | P0.1–3 | Run small reference subset with original code/config and compare direction; reproduce timestamp reporting lag by recording independent intended/producer/consumer arrivals and counters. Preserve unchanged original baseline and separate corrected runner. | Explain discrepancies; measure if producer was blocked by GPU sync, no unsupported mechanism claim. |

`adaptive-inference-serving doctor` should return structured device/feature summary. `probe_device()` and `probe_feature(name, fn)` catch known unsupported errors only; fail if required CUDA unavailable. For each feature return `supported`, `unsupported` or `unknown`, method and error. `validate_environment(config)` refuses selected unsupported precision, device index, required GPU/torch mismatch. No pretend GPU in fallback; CPU fake explicitly requested.

## 5. Phase P1 — domain, workload and reproducible evidence foundation

Objective: implement correctness before CUDA complexity. **Fixed P1 acceptance:** deterministic schedule, every offer represented, lifecycle/accounting works with CPU fake worker, reproducible summaries, bounded queues and invalid run detected. Depends P0.

### P1.1 Configuration, registry metadata and clock

Files: `types.py`, `config.py`, `errors.py`, `clocks.py`, `runtime/models.py` (metadata only). Implement `load_config(path: Path) -> RunConfig`, `resolve_config(base, scenario, policy, overrides) -> ResolvedConfig`, `validate_config(cfg) -> None`, `fingerprint(obj) -> str` using canonical sorted JSON, strict typed validation, error locations; paths relative to config or repo explicitly. `Clock` protocol `now_ns() -> int`, `RealClock`, `FakeClock.advance_to(ns)` monotonic; use `time.monotonic_ns()` for host. Model registry `get_spec(model_id)`, `key_for(spec)`, `supported_batch(spec,n,bucket)`, `validate_input(spec,input)` with CPU shape/bytes only. Config defaults and allowed ranges; no silently ignored keys. Test valid and invalid TOML, model version mismatch, duplicate devices, policy knob incompatible; FP precision constraints before run; `FakeClock` rejects backward advance. Acceptance: CPU import without torch, schema serialization round trip, every resolved field and config hash recorded.

### P1.2 Independent trace generation

Files `bench/trace.py`, `bench/producer.py`, `bench/clients.py`. Define `Arrival(offset_ns, request_id, model_id, samples, class_, deadline_ms, fixture_seed, phase)`; `generate_trace(scenario, seed) -> tuple[Arrival,...]` uses independent RNG per stream/generator, deterministic `random.Random(seed).expovariate(rate)`, uniform/step phases; merge sorted by (offset, ID); stop before window end; store JSONL + hash. For constant rate use absolute offsets; no drift. `ArrivalProducer.run(trace, start_ns, sink, stop_event)` independent OS thread or process (choose process if CPU-bound scheduler delays producer); CPU timing only, waits until absolute schedule, when late emits immediately, records intended/actual lag; never blocks waiting for response. Sink nonblocking bounded mailbox with explicit `producer_overflow` offered/rejected entry journal so overload not invisible. Command thread sends arrivals with ready signal; controller event handling separate. Saturated background has token/credit replenishment on completion; paced control from calibration fixed target samples/s; no infinite queue. For Poisson benchmark, seed identical per matched policy/repeat; assigned model/input and request ids same across conditions. Tests: deterministic byte-for-byte trace, phase boundaries, seeded input, multiple simultaneous arrivals, artificial slow worker no arrival loss, ingress mailbox overload counted, producer lag check. Run CPU no-op throughput above planned load to establish headroom; acceptance actual generated count matches plan except explicitly recorded overflow; p99 producer lag measured, no coordinated omission. If generator lag > configurable threshold (initial max(2 ms, 5% SLO) p99, or >1% late submissions), label run invalid for latency comparison, investigate rate/IPC before rerun, adjust threshold only with evidence and pre-registration.

### P1.3 Ledger, terminal accounting and journal

Files `serving/ledger.py`, `observe/journal.py`, `observe/manifest.py`, `observe/derive.py`, `bench/accounting.py`, `bench/metrics.py`. `Ledger.offer(req, source)`; `admit(id, now)`, `reject(id, reason)`, `reserve(id,batch_id,slot,now)`, `complete(result,batch,now)`, `expire(id,now)`, `cancel(id,now)`, `mark_abandoned(id)`, `cutoff(now)`. Transition guard and outstanding counters (controller single writer). Request status fields as design. `Journal.append(event) -> None` enqueues bounded event; allocate seq in single writer, serialization validation; `close()` flush/fsync, propagate I/O error to controller. If queue full, benchmark invalid; no dropping. For producer failure events, use supervisor's arrival manifest/records merge once; unique ID detects duplicates. `ManifestWriter.start()`, `finalize(status,artifacts)` write temporary file then atomic replace; preserve partial evidence on abnormal exit. `derive_run(path) -> DerivedRun` replay ledger from events, stage times nullable; reconstruct per-request rows and batches/decisions; `validate_run` checks exact IDs, actor/worker generation, completion vs dispatch, nonnegative clock intervals, credits, no fake output. `summarize` compute nearest-rank or explicit linear interpolation quantiles, state sample counts, count only successes for latency; use no clipping/censoring as success. Denominator:

```python
# Pseudocode: closed accounting at reporting cutoff
assert total_offered == rejected + expired + canceled + failed + succeeded + unfinished
assert on_time + late == succeeded_with_deadline
misses = offered_with_deadline - on_time
miss_rate = misses / offered_with_deadline if offered_with_deadline else None
critical_goodput = on_time / measurement_seconds
# measured-window completions and drain completions separate
```

`tests/unit/test_ledger.py`: duplicate ID, complete before dispatch, double completion, cancel after submit marks client-abandoned only, cutoff with queued/dispatch, reject/failed/late accounted, out-of-order writer events and `seq`, dropped event invalid; verify `bench` reconstructs from disk independent of controller. Artificial latency fixture with manually expected quantiles and missed count, including 2 unfinished/rejected. Acceptance: raw → summary deterministic, `validate` fails inconsistent records, no lost queue/credit on cutoff.

### P1.4 Fake worker and fake 2-device harness

Files `runtime/fake_worker.py`, `bench/run.py` skeleton, test harness. Example `FakeWorker.submit(batch, now_ns) -> ScheduledCompletion` uses deterministic per-model durations and synthetic directional penalty (document fake truth), queue event heap. Support two logical device IDs, different model residency/capacity, delayed/reordered completions, injected failed/crashed worker. Fake clock advances to next arrival/completion/timer, never real sleep. `FakeTransport` implements same typed commands/events; test require no GPU and label fake. `tests/integration/test_replay.py` deterministic run across identical seeds, trace validation, policy stubs FIFO. Acceptance: complete CPU end-to-end scenario and fixture summary; reject using fake run for final benchmark (`report --real-only` enforces). Do not spend time on a realistic GPU simulator; fake for logic correctness only.

## 6. Phase P2 — actual model execution, streams and memory on laptop

Objective: build GPU worker execution primitive and meaningful low-level experiments. **Fixed P2 acceptance:** actual models run with correct outputs on one GPU; serial and bounded stream mode exercise separate slots, safe ownership, explicit profiling limitations, memory and lifecycle controls. Depends P1. Keep speed comparisons for later phases.

### P2.1 Model asset factories and inputs

Files `runtime/models.py`, `runtime/fixtures.py`, `runtime/assets.py`, `runtime/backend.py`, `runtime/torch_backend.py`. Define `ModelFactory.create(spec, seed) -> nn.Module`, `FixtureProvider.materialize(InputSpec) -> Tensor`, `load_weights_verified(path,digest)` locally only. CPU seed reproducibility: local generator for sample data, initialize model with explicit seed in controlled scope (store weight hash via state dict tensors in deterministic order). Builders `resnet50(weights=None)`, `mobilenet_v3_large(weights=None)`, inspect encoder settings from prior source (activation, norm, layout, layers, dtype), fix `batch_first=True` if prior matches; if not, record change; `.eval().to(device,dtype)`; `torch.inference_mode()` per launcher thread. Use FP32/FP16 based on model config; FP16 on GTX isn't assumed faster; disable TF32 unless explicitly comparing, record matmul backend/precision toggles/cudnn flags; fixed input dtype and shape. `FixtureProvider` cache deterministic CPU tensors by seed/bucket; resident mode explicitly preloads GPU assets after warm-up, memory guard; bounded number of repeated fixtures to avoid unbounded cache. Input placement is a config choice, `host` (copied per batch, the service boundary) or `resident` (preloaded on device, compute only, reproduces the historical boundary); every run records which. Batch loader combines logical tensors along batch dimension using ordered slices; unbatch outputs preserving order. Actual outputs may be returned as CPU bytes/digest; output copy separate stage. `tests/gpu/test_models`: each architecture solo output shape/finite, repeat deterministic within expected numerical tolerance, different inputs produce correct actual outputs; compare batched vs individual model reference across sizes; check FP16 against consistent dtype reference and FP32 separately, record accuracy differences. License/provenance when pretrained weights added. Acceptance: no external download for synthetic run, verified actual weights and outputs; shape/byte validation on malformed data; support real inline tensor input eventually.

### P2.2 Backend interface and stream slot manager

Recommended interface:
```python
class ExecutionBackend(Protocol):
    def prepare(self, device, specs, slot_count: int) -> None: ...
    def warm(self, model_key, buckets, sizes) -> None: ...
    def submit(self, batch: Batch, slot_id: int) -> LaunchHandle: ...
    def poll(self, handle: LaunchHandle) -> Completion | None: ...
    def load(self, spec) -> ResidencyInfo: ...
    def unload(self, model_key) -> None: ...
    def memory_snapshot(self) -> MemorySnapshot: ...
    def close(self) -> None: ...
```

`LaunchHandle` worker-local, keeps input/output tensors, event objects, CPU output buffers, start/finish timestamps, stream/slot generation and metadata. One `torch.cuda.Stream(device=...)` per slot. Create/warm on default/init stream; ensure stream waits on init event before use. Do not call tensor `.cpu()`, `.item()`, `torch.cuda.synchronize()` on hot path in a way that stalls other streams. Use explicit stream context, H2D copy if needed, forward and D2H into private pinned host output when supported; events before/after stages and final event. Worker polls `handle.done.query()`; after true, read output and compute digest outside device timed region, `elapsed_time` only when completed; if pageable/WSL pinned allocation unavailable, use documented safe synchronous copy path and label mode, not assume overlap. If output serialization heavy, shift CPU extraction to bounded helper after event and hold credit until result ownership safe. Suggested pseudocode, not standalone CUDA code:

```python
def submit(batch, slot):
    assert slot.free and batch.slot.generation == generation
    slot.claim(batch)
    with torch.cuda.device(device), torch.cuda.stream(slot.stream), torch.inference_mode():
        input_tensor = assemble_inputs(batch, slot.buffers)  # device or host staging
        slot.events.h2d_begin.record(slot.stream)
        x = staged_copy(input_tensor, slot, non_blocking=slot.pinned_ok)
        slot.events.h2d_end.record(slot.stream)
        slot.events.forward_begin.record(slot.stream)
        y = models[batch.model](x)
        slot.events.forward_end.record(slot.stream)
        stage_output_to_host(y, slot.output_buffer)
        slot.events.done.record(slot.stream)
    # retain all references, not just output, until done event
    return slot.handle(batch, input_tensor, x, y)

def poll(handle):
    if not handle.events.done.query():
        return None
    # GPU operations for this handle complete; inspect CPU output safely
    return collect_results_and_elapsed_times(handle)
```

Actually place H2D markers around transfer, include `assemble_inputs` host or device work in appropriate stage. If device input materialization launches a CUDA op, record its separate event and ensure dependency; avoid mixing CPU prep with H2D measure. Do not read elapsed timing from an incomplete event. `serial` uses identical submit/poll code with cap 1. `streams` two slots and independent models; `same_instance_overlap=false` check active model key. No shared temporary mutable buffers across slots. GPU tests compare outputs after interleaved draws and repeated reuse across 100+ submits, verify IDs/slices and no unexpected device-wide sync (`monkeypatch` tests for forbidden call paths where practical, diagnostic trace). Verify events do not poll stale handle, initialization dependency; fault tests simulated allocation or GPU invalid configuration. Real GPU concurrency is observed, not guaranteed: record trace if possible and compare serial/stream measured service/total throughput. If CPU submission serializes launches too much, profile and try two launcher threads each owns slot stream and model resources, prove numerical safety and keep mode fingerprint. Acceptance: actual stream-context calls, credits ≤ cap, output equivalence, no lifetime corruption, accurate labeling of overlap unknown.

### P2.3 Memory accounting and warm model lifecycle

`runtime/memory.py`: `MemorySnapshot(allocated_bytes,reserved_bytes,device_free_bytes,total_bytes,peak_allocated,peak_reserved,source,validity)`, `estimate_residency(specs,slot_requirements,reserve) -> MemoryPlan`, `can_reserve(model,batch,active_slots,snapshot) -> AdmissionCheck`; per-model incremental memory footprint from difference between measured before/after load under controlled state; after warm-up record maximum alloc/reserved and observed free memory; reset peak only in isolated calibration, not with other live workloads; distinguish allocator reservation/free and global device. Check no new allocations above measured envelope for configuration, allow conservative slack; do not treat sums of global peaks as per-model. Worker preallocate per-slot CPU/GPU staging where beneficial; allocate model parameters once per resident model; lazy warm variant only at explicit quiescent point, no hidden first-run costs. `load(spec)` validates model identity, loads trusted weights, warm supported batches/buckets, publishes ready; `unload` requires no batch for model active, stop new admission via supervisor, release all references, measure actual memory released; allocator may keep cached memory; no `empty_cache()` each iteration. `tests/gpu/test_memory`: constrained config fail startup before run when impossible, observe alloc/reserved around models, unload/reload and correctness, OOM failure marked, memory guard and capacity fallback. Acceptance: startup refuses infeasible configuration, no unsafe eviction, memory manifest truthful, ability to preload third model if fits or document adjusted config.

### P2.4 Spawn worker and transport supervisor

`runtime/transport.py`, `worker.py`, `supervisor.py` implement message contract P3. `WorkerProcessSpec(device_uuid, visible_index, models, mode, slots, generation, queue_cap)`; `worker_main(config, command_endpoint, event_endpoint)` top-level spawn target imports CUDA only inside function. `Supervisor.start_all()`, `WorkerHandle.send(cmd)`, `poll_events()`, `stop_worker()`, `restart(device_uuid)`; `Worker` startup maps ordinal UUID, prepares models, warms, sends READY with resources; `ACK` means command accepted and slot reserved, LAUNCH contains host times, COMPLETE includes results/events. Loop polls ready handles and incoming commands with bounded waits (e.g. 0.2–1 ms configurable and measured; event driven where possible), emits heartbeat, processes STOP/LOAD/UNLOAD only when allowed; no backend GPU access in controller. Bounded writer/reader queues and proper shutdown. Heartbeat includes outstanding slots, worker generation; process liveness separate. Controller uses timeout configured relative to longest measured forward, not falsely healthy stale heartbeat. `tests/integration/test_ipc`: fake process spawn, handshake, duplicate/stale generation, full mailbox, worker crash while reserved vs submitted, stop and join, long batch no false timeout. GPU smoke spawn child CUDA forward, inspect actual device UUID and result. Acceptance: clean child exit, no CUDA fork hazard, actual one-GPU worker, independent event loop, no unbounded queued commands.

### P2.5 CUDA learning lab (small, reusable scripts)

Each script reports measured configuration, runs warm-up, repeats, GPU properties, timestamps/events and correctness. `experiments/cuda/streams.py` serial vs separate stream pairs with independent buffers; `transfers.py` pageable/pinned and same vs separate stream H2D+compute, verify proper event dependencies; `compute_memory.py` pointwise bandwidth/copy vs matrix multiply at size sweep, report bytes or FLOPs per second with formula and hardware caveat, no claim about DRAM bandwidth unless measured appropriately; `launch_overhead.py` repeated small operations vs batched graph if safe, isolate CPU launch and GPU duration. `vector_add.cu`/`tiled_matmul.cu` optional minimal kernel code with nvcc verified, compare naive vs shared-memory tiles, block sizes, validate numerical outputs and Nsight counters where supported; no need to compile in WSL if unavailable, perform on native rented machine. Tests: output correctness and timing units, no invalid event durations, no assumed overlap. Deliver small notes about SMs/warps/memory/registers, occupancy vs utilization, streams/events and context behavior from measured examples. Acceptance: at least stream, transfer and batch/launch comparison recorded locally or on supported rented GPU; optional low-level C++ resources not a blocker for core.

## 7. Phase P3 — complete baseline runtime and serving

Objective: make scheduling policy replaceable while keeping shared run paths real. **Fixed P3 acceptance:** single-GPU requests return correct outputs through direct and HTTP path, bounded queues/credits, all baseline policies runnable on applicable hardware, benchmark results from common ledger, no hidden workload changes. Depends P1/P2.

### P3.1 Ingress and service façade

Serve mode bounds ledger and journal retention: finished request rows are dropped after their result is delivered, and the journal rotates by size with each segment checksummed. `serving/ingress.py`, `service.py`: `class InferenceService`: `start()`, `async submit(spec, *, intended_ns=None) -> RequestHandle`, `async wait(handle,budget_ms) -> InferenceResult`, `snapshot()`, `async shutdown(grace_ms)`. `RequestHandle` owns future completion and ID but scheduler/ledger independent of HTTP cancellation. Validate fields and payload before enqueue, compute deadlines, record offered even if capacity reject. Use `try_admit` single actor operation: check lifecycle, ready model/candidates, bounds per class/total, duplicate IDs, admission policy; reserve ingress capacity atomically or return typed error. If HTTP response timed out/client disconnect, notify ledger; if still queued cancel or expire according to config, if dispatched do not release slot early. Futures resolved exactly once; allocate bounded completed result retention, release after response/digest. Tests unknown model/nonresident, queue full/model-specific cap, duplicate active ID, response timeout, cancellation during execution, expired queue, size/shape validation, future cleanup. Acceptance: no pending memory leak/ghost request, exact ledger count.

### P3.2 Queue and batch planner

`serving/queueing.py`: `QueueKey(model,bucket,dtype,class_)`; `QueueSet.enqueue(req)`, `heads(now)`, `remove(ids)`, `expire(now, mode)`, `next_wake_ns()`, `depth_by_key()`. Use min-heap critical `(deadline_ns,arrival,seq)` plus FIFO deque for background, bounded indexes/tombstones with periodic compaction. Never read raw worker queue length as state. `batching.py`: `BatchPlanner.propose(queue_view, limits, now_ns, cost_fn) -> BatchProposal|None`, return ordered request IDs, samples, earliest deadline, flush reason, next wake. No mutation until scheduler commits reservation. `max_samples` cap and compatible `bucket` exact; allowed size set; if no exact prefix, choose feasible smaller prefix or wait flush; require each individual request sample count to be a supported physical batch size (or explicitly validated padding path) so it can always dispatch alone; enforce sample cap at admission. When queue oldest wait elapsed or predicted deadline slack below estimated service+H95, dispatch immediately with feasible prefix. Critical and background separate. At load cutoff, force flush pending eligible requests only according to run drain policy. Tests: mixed shape/dtype/version not batched, multi-request sample counts and slices, deadline flush, timer no spin, full vs partial batch, aging, cap changes with pending, no batching when configured, ineligible large request rejected. Acceptance: model output ordering matches unbatched reference and batch reasons logged.

### P3.3 Scheduler actor and credit state

`serving/scheduler.py`: implement `Scheduler.run()`, `on_arrival(req)`, `on_worker_event(event)`, `on_tick(now)`, `dispatch_ready(now) -> list[Dispatch]`, `on_failure(worker,generation)`; `Policy.choose(snapshot, proposals, now) -> Action | Defer`; `Action` contains decision and proposed batch IDs/slot, no side effects. Event handling priority: process due arrivals and bounded completions before dispatch; budget iterations to avoid starvation. Completion releases exactly one reservation and updates ledger, rolling metrics, response future; stale generation ignored+logged. Dispatch atomic:
```python
while healthy and event_budget > 0:
    proposals = planner.propose_heads(snapshot, now)
    action = policy.choose(snapshot, proposals, now)
    if action.is_defer:
        arm_timer(action.wake_ns); break
    validate_against_live_state(action)  # actor owns state
    reserve_slot(action.slot, action.batch_id)
    ledger.mark_dispatched(action.requests, action.batch_id, action.slot, now)
    queues.remove(action.request_ids)
    journal.append(decision_event(action))
    if not transport.try_send(action.to_command()):
        fail_batch_or_worker_explicitly(action, 'ipc_full')
    event_budget -= 1
```

No blocking GPU calls or synchronous logging in actor. Worker receives only reserved slot messages, actual pending count controller owned. `tick` accounts queue deadline expiration, worker timeout, next batch wait, controller updates. Offload CPU output conversion to appropriate boundary if measured slow. `tests/test_policy`, `test_fake_serving` verify candidate eligibility, tie-break, no free slot defer, claims and completions, failure/restart, real two-device logic via fake, bounded event pressure. Test mutated snapshot impossible, on lost ACK no duplicate reroute for unknown started, worker crash resolves all owned requests and requeues only definitely unsubmitted or fail. Acceptance: zero double-reservation, `occupancy<=credits`, decision includes alternatives and reasons.

### P3.4 Baselines and reproduced gating

`serving/policies.py` implement `FifoSerial`, `RoundRobin`, `LeastWork`, `Uncontrolled`, `StaticGate`, `Paced`; each takes snapshot and candidate list (no CUDA). `RoundRobin` index advances on committed dispatch only, skip ineligible. `LeastWork` uses measured solo service/active residuals, no pair costs; tie deterministic. `StaticGate` background blocked when compatible pending/in-flight critical exists, but already submitted background finishes; `critical only` is scenario with background absent. `Paced` token bucket with monotonic `refill(now_ns)`, `try_take(samples)` after commit; pre-calibrate background sample rates from static gate/target via separate seeds; verify observed matched throughput within e.g. 5% relative (report actual mismatch and repeat calibration if not). Closed-loop background generator issues next job after completion, finite in-flight; separate open-loop offered rate mode. Introduce historical `contexts` adapter `experiments/contexts/runner.py` preserving original two processes and timings with independent arrival source; never assume it equals stream mode. The adapter and the P0.4 reproduction complete before P4 starts: local screening gated misses were 42% against 20% historically, attributed to serving-path overhead (host copy, IPC) and not yet isolated. Pace calibration must match the gated background rate within 5% (the first local screen was 9% off). Recreate 15/25/40 only for exact historical batch size and target; for new mode solo capacity recalibrate rate. Tests gate at actual independent arrival, no gate blindness if worker blocking, already submitted not canceled, pace rate accurate under fake clock, different model residency. Acceptance: baseline policy paths CPU-tested and actual single-GPU runs usable; compare distributions and independent arrival lags, not exact old numbers. At 40 prior unfinished accounted properly.

### P3.7 Contexts serving mode and stream priority (ADR 002, ADR 003)

`mode = "contexts"`: one worker process per (device, model), one credit each, same worker protocol, supervisor and
controller; the residency planner adds each process's measured context overhead. `streams` gains `stream_priority`
per traffic class in config (default none) so priority is measured on every device. `serial`, `streams` and `contexts` run
through the same scenarios and `validate`. Tests: contexts mode on the fake backend and one GPU smoke, a priority-config
test, memory plan with per-process overhead. Acceptance: the P0.4 comparison reruns through the serving runtime in each mode.

Implemented: a scheduler slot may be bound to one model and carries its own health, so one dead worker process fails only
its slots; workers are keyed by worker id and slot ids are device-level; contexts workers start one at a time so each
memory check sees the earlier contexts; `[stream_priority]` gives each traffic class its own stream per slot (range
checked on the device at startup, refused outside it, applied values recorded in the manifest). The mode comparison
(`scripts/campaigns/run_mode_comparison.py`, `docs/review_p0_p3.md` section 6) passed with 24 valid runs.

### P3.5 HTTP and lifecycle

`serving/api_schemas.py`: Pydantic `BaseModel` with strict defensive fields and `extra='forbid'`; discriminated fixture/tensor input. Bound request body before full decode in ASGI middleware/stream limits or trusted local reverse layer, cap JSON length and base64 size before decode (`validate=True`), verify decoded length = product(shape)*dtype bytes and maximum sample; avoid arbitrary path handling. `api.py` create app with lifespan starts `InferenceService`, shuts down; `POST /v1/infer` returns typed output (base64 actual tensor or requested digest) and 200 late flag, 422/404/409/429/503/504 as design; GET health/ready/models/status, metrics optional. Strict single uvicorn worker no reload with live GPU; loopback. No admin endpoint. `bench/clients.py`: direct `ServiceClient`, optional `HttpClient` standard lib urllib/threadpool or pinned HTTP client if needed; open-loop producer not blocked by synchronous HTTP, bounded outstanding transport reports dropped/late; separate HTTP benchmark; direct still copies/produces declared bytes. `tests/integration/test_api.py`: lifespan, actual/model-fake output bytes, invalid content type/schema, payload size, overload, disconnect/timeout, health state while worker restarts, unknown model; GPU smoke actual HTTP inference on laptop. Acceptance: same ledger/policy path, true response and errors, CPU controller remains responsive during GPU work.

### P3.6 Run orchestration and artifacts

`bench/run.py: run(config, trace, policy, output_dir) -> RunResult`; `bench/matrix.py: plan_suite(suite, seed) -> list[RunSpec]`, paired block randomization; `cli.py` subcommands and typed exit codes. Start manifest before workers, READY/warm barrier, independent generator `t0=monotonic_ns()+lead_in`, reset queue/counters and record measured window, stop at T, drain grace, record cutoff unresolved, cleanup. Separate startup/warm-up, duration/CPU overhead. Background warm keepalive same for selected comparisons where needed, no measured samples during warm. Monitor clock/power every 1 s `nvidia-smi` subprocess with timeout, CSV support probe, optional NVML after version check; sample CPU and event overhead if useful; log missing fields not zero. `observe/derive.py` outputs requests/batches/decisions CSV/JSONL from journal; `report.py` simple Markdown tables and raw plotting data, no dashboard. Tests run fixture across two policies and replay exact summary, abnormal signal/failure partial manifest, seed order, repeatable data, accounting equality. Acceptance: one command run, manifest hashes, clean shutdown, no silently lost rows. If logging materially changes time, benchmark journal overhead and choose batching output at safe buffer/drain boundaries, not drop evidence. Record profiling disabled in primary runs.

## 8. Phase P4 — profiles, placement estimates and interference-aware scheduling

Objective: derive usable model-pair cost estimates from measured streams/contexts, use them in real decisions, quantify accuracy. **Fixed P4 acceptance:** real profiles for supported local pairs, device/version fingerprint, actual decisions use profiles, unknown field fallback, held-out comparisons against least-work/uncontrolled/static gate. Depends P2/P3. If actual kernel concurrency absent still measure co-running submissions and effects; don't claim hardware overlap.

Local finding to design for: streams and stream priority showed no overlap or protection on the GTX 1650, while separate processes protected critical work better (design 4.2.1, ADR 002 and 003). P4 therefore profiles every supported mode (serial, streams with and without stream priority, contexts) and builds the mode-selection step that picks the mode per device and workload from those profiles. Where a mode shows no co-run benefit the interference policy reduces to a gate with predicted residual blocking plus a background batch quantum. Scenario deadlines come from the measured serving-path solo p95, with 50 ms kept as a labelled historical reproduction.

### P4.1 Profile runner and schema

`profile/keys.py`: immutable `DeviceFingerprint` (model, UUID or validated pooling key, capability, driver/runtime, backend/config), `WorkloadKey(model_key,bucket,precision,physical_batch,slot_mode)`, `ProfileKey(device,mode,victim,partner|None,slots,priority,offset_bucket,transfer_mode)`; direction matters. `ProfileRecord` contains `schema_version,key,solo_host_p50_ns,p95_ns,pair_host_p50_ns,p95_ns,pair_cuda_forward_p50_ms,p95_ms,solo_samples_per_s,pair_samples_per_s,repeat_count,n,mem_peak_bytes,run_ids,overlap_status,confidence,provenance`. Keep solo separate records and derive pair ratios from same device/mode/batch/timing definition. `profile/runner.py`: `profile_solo(spec,batches,repeat)`, `profile_pair(a,b,offset_mode,repeat)`, `build_grid(models, device, max_configs)`. Pair use same backend slots and independent concurrent closed loop (saturated characterization), staggered launch calibration; ensure each partner's active period recorded; if model faster, measure `peer_present` at dispatch and actual completion overlap based on events (do not claim kernel). Record victim service conditional on partner at launch, service distributions across offset buckets; profile config contains explicit policy none. Separate isolated serial mode and contexts adapter. Warm each size, block shuffled order, record min observations not just duration. Avoid case explosion: 3 models × 2 size choices each, 3 pairs × 4 combos, each 3 repeats, 20–30 s or enough observations; configurable time cap. More sizes on rented host. `tests`: exact generated grid/directional ID, reject same-key duplicate, missing pair record, sample min; actual runs record per-batch timestamps and raw provenance. Acceptance: at least tested model pairs have directional records with confidence metadata and comparable solo reference, infeasible memory configs explicitly logged.

### P4.2 Aggregate, immutable store and residual calibration

`aggregate.py: compute_profile(solo_runs,pair_runs) -> ProfileTable`, filter invalid runs and matching keys; compute p50/p95 per repeated run, median of repeat metrics and variability, count observations, confidence tiers. Store JSON sorted, hash, version, `derived_at`; `store.py: ProfileStore.load(path, expected_fingerprint)`, `lookup_solo(key) -> Estimate|Missing`, `lookup_pair(victim,partner) -> Estimate|Missing`, `validate_coverage(config)`. Do not borrow profiles across GPU models/backends/modes. Optional validated pooling of identical GPU SKU only after both produce consistent solo/pair checks, still preserve UUID provenance. Unknown/stale profile returns reason and conservative fallback. `online.py` optional small bounded EWMA per existing key (`estimate_multiplier` from observed/predicted host service, `alpha≈0.1`, clip 0.75–2, min n, no update for incompatible conditions); log original/base/effective. Reset per run, compare online off/on; don't train on held-out final for frozen policy. Unit tests directional asymmetry, key mismatch, min counts, stale fingerprint, nonfinite values, wrong sample units, EWMA clamping, profile hash. Verify profile derived from raw files matches summary. Acceptance no fabricated estimate and unknown profile cannot permit risky background co-run with critical.

### P4.3 Candidate estimates and policy

`serving/estimates.py`: `estimate_service(profile,mode,model,batch,peer) -> ServiceEstimate(p50_ns,p95_ns,confidence,profile_id,reason)`, `estimate_peer_remaining(peer,now,estimate)`, `slack(deadline_ns,finish_ns)`, `estimate_candidate(snapshot,proposal,device,slot,now) -> CandidateScore`. Use H95 measured on fake/no-op and real host path, host service boundary exactly as profile; `peer_extra` estimate is heuristic, conservative full pair for new batch even if peer expected finish sooner; estimate overprediction evaluated. `policies.py: InterferencePolicy.choose(...)` rank as design §7.3, explicitly reject stale/ineligible/unknown risky configurations; serialize considered candidates including predicted costs, reasons and selected action/defer; no hidden scheduling decisions in workers. Pseudocode:
```python
for batch in ready_proposals:
    for slot in candidate_free_slots(batch.model):
        if not memory_ok(slot,batch) or not residency_ok(slot,batch):
            record_ineligible(...); continue
        peer = active_other_slot(slot.device_uuid)
        e = estimate_candidate(batch, slot, peer, now)
        if e.unknown and peer_is_critical(peer) and batch.is_background:
            record_ineligible('unknown_pair_risk'); continue
        if batch.is_background and e.predicted_critical_harm > available_margin:
            record_ineligible('critical_margin'); continue
        candidates.append(e)
# eligible score includes deadline risk/peer added lateness/completion/age
return choose_min_or_defer(candidates)
```

Integrate with queue/EDF and background flags. `interference` may admit background alongside a critical peer when predicted harm is within margin; do not apply static strict gate to this policy. `static_gate` ignores pair estimates and blocks whenever an eligible critical request is pending/in-flight on device. In adaptive BALANCED use the risk-based rule; in PROTECT apply the strict gate. This distinction is necessary for a meaningful ablation. For no deadline use `risk=0`; when every critical choice risky still execute best-effort in serve_late mode; report misses. When no candidate co-run due to unknown profile, eventually dispatch serial when free; ensure no infinite defer/deadlock. Include both selected and rejected worker candidates with bounded head scan; `least_work` uses estimated in-flight solo residual, not count alone. Tests synthetic directional pair: device A now running critical vulnerable to model B, device B free/less risky -> B selected even if queue counts opposite; symmetric pair, missing profile, no ready placements, exact tie, background aging, no free slot, profile mismatch, deadline impossible. Fake 2 devices before actual dual. Acceptance: candidate reason trace and actual prediction residual, no policy decision applied to nonresident model; per-model error and coverage reported.

### P4.4 Local experiment E1/E2 and profile validation

Run historical pair modes, compare solo vs contexts vs streams (distinct topology). Measure overlap diagnostics with NVTX IDs and PyTorch profiler where possible; Nsight native later. Calculate normalized throughput shares and note it doesn't prove no context switching. Run held-out arrival combos at calibrated moderate/near/overload; compare uncontrolled, serial, least work, gate, interference and matched pacing; model-specific timing and background samples/s. Profile lookup vs simple solo-only baseline predict errors on held-out requests with active peer at dispatch, stratify by mode/batch and `confidence`; report percentage coverage, not just error on easy subset. `observe/trace_import.py` later versioned, local profiler data explicitly unknown if unsupported. Acceptance: run matrix reproducible, actual directional effects, no fabricated measured overlap, if lookup fails explain fallback and record ADR. No requirement to outperform baseline on 4 GB laptop.

### P4 as built (local)

One store per device type (`profile/store.py`): the device fingerprint (GPU name, UUID, capability, driver, torch) is stored once and checked at load, so `ProfileKey` is `(mode, victim, victim_samples, partner, partner_samples, input_placement, stream_priority)` without a device field. A record keeps p50/p95 service and controller overhead, repeat count, observation count, overlap status and confidence (high needs 3 repeats and 100 observations). Overlap is classified per batch from the journal: a batch counts as co-run when another batch overlapped at least half its service interval and as solo below 5%; partly overlapped batches belong to neither and are counted in the evaluation report. `profile/runner.py` drives the grid through `run_live` with closed-loop background streams (saturated characterization; one run yields both directions of a pair) and is resumable; serial mode is profiled solo only. Staggered launch offsets and the online EWMA (`online.py`) are not built; both stay optional. `serving/estimates.py` holds the pure admission checks and `serving/interference.py` the policy: it admits background next to critical work only when the measured pair p95 plus overhead fits the deadline minus margin, bounds the background batch (`batch_cap`, journaled with every dispatch) to the largest profiled size that fits, and falls back to the strict gate rule with a logged reason when the profile is missing, foreign or low confidence (the run is then marked invalid). `adaptive-inference-serving select-mode` ranks the profiled modes for a workload (serial is scored as background p95 plus critical p95, since a critical arrival waits for the whole batch), `adaptive-inference-serving profile-check` reports prediction error and coverage of a profile against held-out runs, next to a solo-only prediction. Multi-device candidate ranking by slack (`estimate_candidate`) is P6 work. Held-out evaluation uses `configs/suites/p4_eval_*.toml` (seeds 11000+, disjoint from profiling at 9000+ and calibration) and `scripts/reports/p4_report.py`. Result (`docs/experiments/p4_evaluation.md`): the profile predicts batch service time within 1 to 7% at p50, but the first admission rule (pair service p95 against the deadline) misses 24.5 to 25.2% of critical deadlines against 8% for a static gate with background batch 4, because it ignores critical requests queuing behind a co-running critical batch. P4 acceptance is met as a measured comparison. A queue-aware term (`docs/experiments/p4_evaluation_v2.md`) cut misses from 24% to 8% but still lost to a static gate with a small background batch at matched background work, because starting background beside critical work costs misses for little throughput; the strict small-cap gate is the P5 baseline (ADR 005).

## 9. Phase P5 — SLO-aware adaptive execution

Objective: controller adapts meaningful submit-time controls under load. **Fixed P5 acceptance:** at least batching/wait and background/concurrency adaptation integrated, critical-aware routing, logs, compare static calibrated controller and throughput-matched policy, tests for overload, recovery and stability. Depends P3/P4.

The background batch quantum (small sample-level background batches within the profiled size set) is a first-class control alongside batch wait and background credits, evaluated in a sample-level scenario.

### P5.0 Scenario calibration

Before any controller work (research: `docs/experiments/p5_research.md`): measure the critical-only floor against critical rate and deadline and choose scenario deadlines where the floor is under 1%, so a miss ratio above the 5% target is real interference. The 50 ms scenario stays as the labelled historical reproduction, where the floor itself is reported as the limit. Phased-load scenarios (quiet, high, quiet) use the existing traffic phase fields; a Gamma arrival option (coefficient of variation 1, 2, 3 at one mean rate) is added to the trace generator for a burstiness sweep.

P5.0 as built (`docs/experiments/p5_scenario_calibration.md`, `scripts/reports/p5_floor_report.py`): the floor grows from under 1% to over 40% between 30% and 80% busy and bursty arrivals multiply it, so the steady scenario is 15 per second with an 80 ms deadline and the phased scenario is 15, 30 and 15 per second with a 120 ms deadline in streams; the burstiness sweep runs at a lower mean rate chosen with the same script. The sweep is one command and one script per device, rerun on every new device.

### P5.1 Metrics windows and gate

Harness quality gates (ADR 005): a run is invalid when the device changes speed within it, measured on critical batches that ran alone on their device (largest 5 s window median over the smallest, limit 1.25; healthy runs reached 1.12, the incident 1.47, `docs/experiments/p5_1_gate_checks.md`), and runs invalidated only by generator lag or that drift are re-run up to `max_retries` (default 2), each failed attempt kept.

`serving/controller.py`: `WindowStats(critical_offered_deadline_passed,on_time,misses,queue_depth,oldest_slack_ns,arrival_rate,p95_service,background_samples,coverage)`; update from journal/ledger bounded time window; deadlines not yet elapsed excluded from miss risk numerator/denom until eligible; if completion already on time but deadline later, choose consistent cohort (deadline passed). `ControlLimits` immutable profile-supported bounds; `ControlState(mode, critical_max_batch, critical_wait_ns, background_max_batch, background_wait_ns, background_credits, last_change_ns, high_ticks, low_ticks, version)`. `Gate.can_dispatch(batch,device,snapshot,state)`: always prefer queued eligible critical to background on a free slot; in BALANCED/RECOVER allow background alongside existing critical peer if predicted margin permits; in PROTECT strictly block new background on a candidate with eligible pending/in-flight critical. StaticGate is strict throughout; in-flight non-interruptible; avoid global blocking healthy independent device if model cannot run there; if critical eligible on both, dispatch critical first. Background single-slot serial fill when no critical and risk permits. A zero background credit is a hard limit; aged progress requires an explicit one-credit grant after risk evaluation. Aging priority among bg, no starvation guarantee if infeasible. Queue hard cap unchanged. `tests`: a critical arrives exactly as bg reserved, only new dispatch gate, immediate state applied after arrival, cannot stop submitted, one GPU vs two eligibility, aged bg when safe, no invalid negative credits. Acceptance decisions and counters recorded independent of worker publish lag.

P5.1 as built (`serving/controller.py`, `docs/experiments/p5_1_gate_checks.md`): `WindowTracker`/`WindowStats` follow the cohort rule above (a request is judged at its own deadline: on time if it succeeded by then, otherwise a miss; client cancellations are counted apart); `ControlLimits` (background cap ladder, most background credits per device) and `ControlState` (mode, background cap, background credits, change time, version, changed only through a validated `change`); `ControlledGate` (policy `controlled_gate`) is the strict gate with the cap and credits from the state and is placement-identical to `static_gate` for a fixed state. The scheduler feeds policies `on_offered` and `on_terminal` (every offer, including refused ones, and every terminal outcome). Deferred to P5.2 because the ladder research leaves them unused: critical batch size and wait as knobs, `high_ticks`/`low_ticks`, and co-run admission by mode (the `interference` policy keeps that rule, ADR 005). Review additions: P5.2 reads `window_stats` and applies the Wilson bound; native Linux runs (P6) also record clocks and throttle reasons; the drift gate is per device and reports unknown, never invalid, when too few clean batches exist.

### P5.2 Controller transition logic

Signal and knob (P5 research): act on the Wilson interval of the window miss ratio against the measured floor, not the raw ratio, and on queue depth and oldest slack for the fast path; the knob is the background cap ladder (2, 4, 8) under the strict gate, stepped one rung at a time, protective moves at once and restoring slowly with cooldown; co-run admission stays off (ADR 005). `AdaptiveController.update(now, snapshot, window) -> ControlAction|None` pure/testable; configured 500 ms ticks, rolling 5 s min 30 matured offers, high/low streak, severe oldest slack/queue pressure can trigger immediate protect. `choose_batch_cap` uses profiled size candidates and deadline predicted finish, not arbitrary increase/decrease. Prefer short background quantum based on measured residual block budget; when protect set critical wait 0 if tight and reduce background credits one at time; restore slowly after 4 lower-risk ticks, 2 s cooldown, one knob at time. Batch/wait adjustment only applies new proposals; never lower cap below largest admitted logical request size. Historical pre-batched requests are not split; adaptive batching is evaluated on sample-level workloads. Controller should calculate risk separately per significant traffic class/device, choose global policy plus per-device credits; start simple device-specific bg cap, global critical batch/wait by model. `Action` logs old/new config diff, evaluated window, reason, profile version, rejected candidates, tick. No changing requested SLO. If unknown profile fallback to safe gate/serial and annotate. Pseudocode:
```python
if severe_risk(snapshot) or high_ticks >= cfg.enter_high_ticks:
    mode = PROTECT
    limits = shrink_background_and_flush_critical(state, profiles, snapshot)
elif mode == PROTECT and low_ticks >= cfg.exit_low_ticks and cooled_down(now):
    mode = RECOVER
    limits = restore_one_safe_knob(state, profiles, snapshot)
elif mode == RECOVER and high_risk:
    mode = PROTECT
    limits = previous_safe_limits
elif mode == RECOVER and all_defaults_restored:
    mode = BALANCED
else:
    return None
return bounded_action(mode, limits, evidence=window)
```

P5.2 as built (`serving/controller.py`, `docs/experiments/p5_2_control_loop.md`): `AdaptiveController` is a pure decision function over the rolling window and the evidence judged since its last change; `AdaptiveGate` (policy `adaptive`) ticks from the scheduler through `on_tick`/`next_tick_ns` and journals one `control` record per tick. Settings are one `ControlConfig` block. Deviations: `update` always returns a `ControlTick` (with a `changed` flag) rather than an action or none, `high_ticks`/`low_ticks` live in the controller, risk is judged above `floor_miss_ratio` plus the target, and critical batch and wait knobs and co-run admission by mode stay deferred (ADR 005). A real-GPU check showed no change at a 120 ms deadline (none justified) and three protects and two restores on the tight scenario.

Keep event-driven risk/strict gate immediately responsive to arrivals when configured; controller's slow loop changes mode/limits rather than substituting for arrival notifications. Track CPU scheduler overhead for ticks. Unit tests fake clock: quiet startup, burst immediate risk, insufficient samples, high streak, no oscillations around threshold, recovery after cooldown, config clamps, impossible load, missing profile, no changes in flight, repeatable transitions, starvation counted. Acceptance at least one actual state change in burst benchmark if risk triggers; if not, scenario must be measured and demonstrate why no action was justified (e.g. enough capacity); test synthetic pressure always exercises transitions.

### P5.3 SLO experiments and causal comparison (E2/E3)

As built: the held-out comparison of `adaptive`, `adaptive-slow` and fixed caps 2, 4 and 8 ran in streams mode on two scenarios (heavy steady and phased, five seeds each, seeds 15000+) plus a critical-only floor, judged by rules and a prediction fixed before the runs (`docs/experiments/p5_3_design.md`). Result: adaptive did not beat the best fixed cap on this device (`p5_3_results.md`, ADR 006); the strict gate with a calibration-chosen cap stays the default and `adaptive` stays a supported option. Not run: contexts mode, the ablations without the predictor and without the control knob, and a phased scenario whose busy phase makes the top cap fail; they move to P7 on the rented host.

Baselines (ADR 005): the critical-only floor and the strict gate with a background cap chosen from 2, 4 and 8 on calibration seeds, reported as miss rate against background throughput per mode; co-run admission is compared as an ablation at the same cap.

Run seed-paired scenarios: critical-only, uncontrolled, static gate, calibrated paced, tuned fixed batches/credits, interference-only, adaptive; additionally adaptive minus predictor, adaptive minus control knob as ablation. Calibration: measure solo `samples/s`/request distribution, choose loads roughly 0.3,0.6,0.9 of critical solo capacity + background demand; historical rates use request units; choose target relative to solo p95 and fixed 50 ms historical; test deterministic bursts rise/peak/recovery (e.g. 15 s quiet → 25 s high → 20 s quiet), one sustained overload. Tune static and adaptive thresholds only on calibration seeds; freeze configs before final. Background compare same input samples, paced matched, and plot frontier (critical goodput vs bg samples/s), not declare improvement if workload simply dropped. Add bg batch sweep 1/2/4/8 where supported, separate gating hold-time ablation (0 and small calibrated wait) only if evidence warrants; measure in-flight residual obstruction via host intervals and trace. Log queue snapshots each interval and offered/completed rates. Run 3 repeats locally and extended run ≥2–5 min for claimed queue stability (trend, drain/backlog) at candidate load; final longer repeats later. Tests verify trace hash, control logs consistency, matched pacing tolerance and all offers. Acceptance: report each policy and actual trade-off, show SLO infeasibility when solo itself misses, clear attribution/limitations of mechanism. No performance threshold required. P5 checkpoint: one-GPU platform, API, experiments, profiles and adaptive controller functioning, CPU fake dual tests; decide rental window only now unless hardware capability already blocks necessary work.

### P5.4 Staged background execution with a hold (ADR 007)

Optional second attempt at the smart pieces, adopting the literature's hold idea at batch granularity. As built: `runtime/stages.py` (stage planner), staged forward in `torch_backend.py` and the fake backend, the `HOLD` command, per-device hold in `serving/scheduler.py`, `[staging]` in the run config, `stages`, `hold_ms` and `forced_releases` in `batch_done` and `batches.csv`. Tests: `tests/unit/test_stages.py`, `test_staging.py`, `tests/gpu/test_staged.py` (staged output equals the whole forward for every model, hold, forced release), a live fake run in `tests/integration/test_live_fake.py`. Mechanism probe: `experiments/staging/probe.py`. Comparison under rules fixed before the runs: `docs/experiments/p5_4_design.md`, report `scripts/reports/p5_4_report.py`.

Outcome: `docs/experiments/p5_4_results.md` (held-out seeds 19000 to 19004, 19100 to 19104 and 19400 to 19404; `scheduled_gate` added as a policy). Staging and the scheduled cap stay supported options; the strict gate with a calibrated cap stays the default.

## 10. Phase P6 — complete dual-GPU work and native GPU investigation

Objective: build and benchmark remaining actual hardware-dependent components on rented host. **Fixed P6 acceptance:** real two physical GPUs, stable identity, explicit residency/memory constraints, routing/replication and profile-aware scheduling, native diagnostic traces when feasible, external serving baseline per F-15. Depends P2–P5. Use owner-provisioned host and authorized budget; do not spin up permanent service.

### P6.1 Prepare on laptop before rent

`configs/dual.toml`: two visible indices/expected UUIDs (actual resolved at preflight), allow all models resident by default if measured; add restricted-placement scenario. CPU fake tests for failover/routing, full residency and asymmetric model eligibility, no duplicate dispatch, stable devices reorder. Lock code commit and repo snapshot; dry-run run matrix in fake mode (validate labels), `scripts/run_final.sh` manifest and checksums, test packing/unpacking result files and artifact validation. Preselect benchmark model/batches and scenario cut order; prepare trusted weights or reproducible seeds and fixture hash. Prepare dependency list and compatible images without costly local download. Owner selects available 2-GPU native Linux host (same SKU preferred, admin/profiling access, driver supported, enough memory/CPU/storage). Estimate total wall time from local grid and pilot plus 20–30% re-run buffer and owner's chosen cost/time limit; prioritize essential E1/E4/E3/E7 before optional engine/graph/MPS. No fixed price claim.

P6.1 as built on the laptop (no rented host needed): `serving/placement.py` holds the offline `PlacementPlanner` (the plan's `runtime/placement.py` is placed in `serving/` because it is pure CPU logic): it enumerates every placement for the models and devices, filters by the measured memory footprints (`check_residency`), and ranks on the measured solo and pair profiles by busiest-device busy fraction, then interference risk to the critical model, then fewest copies; a missing solo cell falls back to full replication and says so, a missing pair cell is assumed conservative and listed; searches beyond `max_candidates` are refused. `configs/dual.toml` and `configs/dual_restricted.toml` (two devices, full and asymmetric residency), `expected_uuid` per device (a worker on the wrong physical GPU stops with `device_mismatch`, now a typed `WorkerStartError`), and `adaptive-inference-serving pack` / `adaptive-inference-serving unpack` (`observe/package.py`: checksummed archive, new files only, no links or path escapes). Still to do: the placement command that feeds the planner real footprints and profiles, `Supervisor.reconfigure`, `scripts/run_final.sh` and `configs/suites/final.toml` once P5.3 fixes the policy set.

Worker restart (E8, built on the laptop, `worker_restart_max` and `worker_restart_backoff_ms` in the run config, default 0 so nothing restarts unless asked): a worker that dies, reports a fatal error or misses its heartbeat has its in-flight work failed with `worker_failed` and its slots taken out of routing, as before. With restarts allowed, the service starts a replacement process on the same device index and slots with the next generation, waits for READY, checks it landed on the same physical GPU, and only then routes to it again (`Scheduler.on_worker_recovered`); each slot carries its own generation, so a late message from the dead process is ignored and journaled, and in contexts mode a neighbour process is untouched. Each step is a journal record (`worker_failed`, `worker_restart`, `worker_recovered`, `worker_restart_exhausted`), restarts are bounded per worker, and a replacement that never becomes READY counts as a failed attempt. Tested with killed fake-backend processes; not yet with a real CUDA worker, where reload and warm-up take seconds and the device stays unavailable meanwhile.

### P6.2 Native preflight and dual worker integration

Commands `nvidia-smi -L`, `nvidia-smi topo -m`, check CUDA/driver/CPU/storage, UUIDs, visible device mapping, actual PyTorch wheel arch support; run `doctor --config dual.toml`. Venv resolved for Linux wheel builds and pinned APIs, `pip check`, actual forward each GPU. Verify each spawned worker only uses assigned ordinal/UUID; if CUDA_VISIBLE_DEVICES used set before child imports torch and map ordinal to physical UUID explicitly; controller may discover via `nvidia-smi` and not initialize CUDA. No model tensor cross device. `Supervisor.start_all` creates two processes, independent credits, model readiness, generation. Integrate actual routing with two workers and health; send requests forced to each eligible GPU, output check and logs prove device activity. `tests/gpu/test_dual`: two real GPU UUIDs, workers distinct, route model only on resident GPU, simultaneous launches each GPU measured, one worker terminate → pending eligible other device only if safe; submitted unknown fail, ready/restart, no cross-device metadata. Re-run CPU tests and core smoke. Acceptance actual GPU activity on both devices with measured events and manifests, no simulated device in final. If dual host unsupported fix environment before matrix, do not treat smoke as final run.

### P6.3 Model placement and replication

`runtime/placement.py` recommendation:
```python
class PlacementPlanner:
    def enumerate(self, models, devices, forecast) -> Iterable[Placement]: ...
    def feasible(self, placement, memory_profiles) -> Check: ...
    def score(self, placement, service_profiles, pair_profiles, forecast) -> Score: ...
    def choose(self, ...) -> PlacementDecision: ...
```

For each model choose nonempty subset of device IDs (`{0}`, `{1}`, `{0,1}`), enumerate Cartesian product for 3 models (27 combinations), filter memory estimate/reserve and required coverage, count copies; apply explicit copy/memory budget for comparison. Rank estimated max normalized per-device work (split forecast equally across resident alternatives initially), critical peer risk based on observed pair costs, extra idle copies/memory and deterministic tie. Offline at startup/quiescent run boundary, log candidate placements + infeasible reason; compare full replicate/static and profile-ranked with same replica budget where relevant. Forecast from calibration only; no final trace leakage. `Supervisor.reconfigure(plan)`: pause dispatch to transitioning replicas, drain, unload/load and warm, change generation for placement, publish READY snapshot; no mid-batch migration. Model copy hash same across GPUs. `tests`: static set coverage, memory budget and asymmetric GPU capacities, no available placement, fake load/unload lifecycle, actual constrained config by explicitly imposed memory budget (label software cap), real readiness and measured load time. Acceptance actual placement/replica decisions and cold/warm data; compare E5 with model availability constraints, no claimed memory pressure if software cap only. If all models tiny, use more/larger supported batches or measured constrained residency instead of unnecessary huge models; explain difference.

### P6.4 Native profiling and CUDA mechanisms

First, a short splitting check (ADR 004): record the GPU topology (`nvidia-smi topo -m`), time a GPU-to-GPU copy of a ResNet-50 stage-boundary activation at the profiled batch sizes, and compare it with the one-GPU forward time and with two independent replicas; store the raw timings under `docs/experiments/`. A result where splitting would pay opens an ADR, not a silent scope change.

Install compatible Nsight Systems/Compute with permission on rented host (record versions from `nsys --version`/`ncu --version`, check official support and counter access); no device driver changes without owner authorization. Use NVTX annotations (`torch.cuda.nvtx.range_push/pop` or supported equivalent) for run/model/batch/stream launch scopes, unique IDs; annotate controller dispatch separately; events correlation by profiler context/device/thread/kernel correlation IDs; CPU ranges are launch not actual execution. `nsys profile --trace=cuda,nvtx,osrt --sample=none -o <path> ...` syntax verify `--help` for installed version; `nsys export --type=sqlite` verify. Capture diagnostic representative solo, contexts and streams pair, gating vs uncontrolled, dual routing; run unprofiled same configuration for overhead. `observe/trace_import.py` inspect `.schema` tables dynamically, explicit known schema version adapter, record unsupported/null; join kernel event by correlation/context/thread and NVTX launch range when valid, compute union and intersections only for valid GPU timestamps; if sum durations > window due to overlap use union and validate window bounds, don't infer queued vs executing without trace semantics. Nsight Compute per-kernel resource counters on a few isolated representative operators (occupancy/SM, memory, copy) separate run because replay/collection distorts timing. Test with synthetic interval fixtures (union/intersection edge cases) and actual trace sanity; missing permissions trace unknown. Complete optional vector_add/tiled_matmul and CUDA graphs if supported; native MPS test only if docs/platform/user permission support, in separate `mps_contexts` mode with clean server shutdown and exact configs, no MIG assumption. Acceptance actual diagnostic evidence for supported environments and explicit limits; preserve raw `.nsys-rep`, SQLite/extraction version and run IDs; no claim precise resource cause unless supported. Use the profiler to settle the open stream-overlap question (design 4.2.1: kernel timeline, SM occupancy, hardware work queues) and to probe the optional `mps_contexts` SM share and `green_contexts` modes before they are profiled.

### P6.5 Optional backend optimization and external Triton baseline (F-15)

Design uses PyTorch eager primary; optional adapter for TensorRT demonstrates optimization without changing policy. For engine export use verified current PyTorch ONNX exporter or TorchScript for Triton PyTorch backend; choose **TorchScript baseline first** for CNNs/encoder wrapper if supported by actual release; serialize same weight seed and forward output, check each allowed batch in Triton executable. If unsupported shape/operator trace, use ONNX backend as documented fallback and label engine difference. No generic arbitrary model conversion. For TensorRT choose concrete `11.5.1` candidate if actual native host satisfies support matrix (CUDA 13.5 or matching CUDA 12.9 packages; official documentation), or use bundled compatible TensorRT in baseline image; use isolated env/NGC, never conflict with torch runtime. Build engine per device architecture, set min/opt/max shape profiles, explicit typed FP32/FP16, context per slot, `set_tensor_address` and `execute_async_v3(stream_handle=...)` only if confirmed API version; memory and input/output lifetime until event. Never share TensorRT execution context across active streams. Export/build outside timed inference, record build time/cold size/device, validate numerical outputs and meaningful model dtype before measuring. Compare same requests with torch eager and TensorRT FP32 where possible, FP16 separate accuracy/performance test, no claim precision free. Optional ORT disabled by default; no extra provider dependencies unless fallback for Triton documented. Cuda graph and precision optimization are distinct experiments, not silently enabled in adaptive policy. No mandatory backend speedup.

External baseline concrete starting release: NVIDIA Triton **26.11 / server 2.75**, documented CUDA 13.5.0 and SM 7.5+; verify host driver per release notes and actual NGC image `nvcr.io/nvidia/tritonserver:26.11-py3` availability/digest/platform. If target driver or image compatibility fails, choose latest compatible versioned image per NVIDIA release/support matrix and record ADR; do not modify drivers without permission. This is not a claimed tested install. Checked against NVIDIA's published release notes on 2026-12-26 (search results, not an install): 26.11 exists with Triton 2.75, CUDA 13.5.0 and TensorRT 11.5.0.61 inside the container (so the TensorRT 11.5.1 candidate above is not what the image carries), the minimum driver for CUDA 13.5 was not captured and is read from the page on the host, and the libtorch backend is still documented, with a separate `torch_aoti` backend added in 26.03, so TorchScript-first stands. `experiments/triton/export.py` export model wrapper with fixed trusted input/output named per versioned PyTorch config conventions (e.g. `INPUT__0`, `OUTPUT__0` where applicable), save checksum; `repository.py` create `<model_name>/1/model.pt` and `config.pbtxt` with max_batch_size, dtype/dims excluding batch dimension, device `instance_group`, `dynamic_batching` (preferred/max delay), explicit `rate_limiter` resource/priority when enabled. Validate config using current NVIDIA model config docs and server logs/ready endpoint, output equivalence. Example schematic:
```protobuf
name: "resnet50"
platform: "pytorch_libtorch"
max_batch_size: 8
input [{ name: "INPUT__0" data_type: TYPE_FP32 dims: [3,224,224] }]
output [{ name: "OUTPUT__0" data_type: TYPE_FP32 dims: [1000] }]
instance_group [{ kind: KIND_GPU count: 1 gpus: [0,1] }]
dynamic_batching { max_queue_delay_microseconds: 2000 }
```

Confirm naming and backend/platform field against pinned image; use actual encoder output dims. Use `instance_group` same memory/replicas where possible, compare default and tuned dynamic batching/rate limiter with calibration seeds; run only one server/config at time on selected GPUs; no public bind; ephemeral container remove after run. In `bench/clients.py` Triton HTTP client or pinned official `tritonclient` matching server, separate dependency lock; sender consumes exact same open-loop schedule, payloads and request units. Perf Analyzer request-rate mode provides reference throughput test (docs R12), but primary cross-system comparison uses same client timing boundaries, output work, arrival patterns and deadline accounting; if backend exports change performance, compare as system-level rather than label scheduler-only. `tests`: export/reference on device, shapes/outputs, `server ready`, correct GPU config/metrics, unsupported shape failures; run idle and loaded scenarios, compare tuned policy dimensions in report. Acceptance E7 real baseline and raw configs/results, or exact compatibility blocker and owner decision on Fixed F-15. No fabricated server tag/runtime/benchmark.

### P6.6 Actual multi-GPU experiments

Reprofile on each rented GPU (same device pool only if validated), run E4 with all replicated and fixed batch, same arrivals: RR, least-work, uncontrolled, static gate, interference, adaptive; use mix of 3 models, bursts and asymmetric demand, actual pair profile differences. E5 restricted placement: compare profile-ranked/static at same residency capacity and model copies; note cold load vs warm. Test one device saturated, other eligible but different peers; not manually manufacture performance advantage. Test no ready replica/worker death. Run native E1/E2/E3 again on one of two GPUs to understand hardware differences, then dual variant; do not compare to laptop as if same capacity. Capture queue/latency/power/memory, prediction residual, routing choices, trace IDs. Iterate on remaining bugs and hardware-specific optimization here before freezing final campaign; if adjusting policy/thresholds use calibration only, update revision and rerun impacted baselines. Record host costs/time and artifact size. Acceptance genuine two-device functionality and measured outcomes, not just a two-device smoke test.

Gap found on the host (P6.6), since built: the `interference` policy took one cost model and `InferenceService._bind_profile` required one profile fingerprint (which includes the card uuid), so a two-card run was refused ("one profile covers one device type") and the policy fell back to the strict gate, which marks the run invalid. A profile for each card had been recorded on the host. The policy now holds one cost model per card uuid, `ProfileStore.load_for_device` picks the matching store for each card from a file or a folder, a card with no matching profile follows the strict gate rule (state `fallback:` with each refusal), and the background cap is the smallest cap over the profiled cards. Tested with fake workers only; it has not run on two real cards, and a contexts-mode profile cell that differs between twin cards stays visible because each card keeps its own profile.

Review follow-ups (`docs/experiments/p6_review.md`): per-device profile store (built, untested on two real cards), then the interference policy (not yet run on two cards) and a per-process MPS SM cap on the ResNet scenario (built as `mps_shares` and measured, worse than the gate); choose P7 scenarios by the floor and a load that makes background work cost deadlines.

Harness finding (P6.6): full garbage collections in the controller process took 90 to 216 ms at about 500 requests per second and stalled the arrival producer and scheduler together (`docs/experiments/p6_e4_design.md`). `run_live` now defers them for the run and records the pauses. `adaptive-inference-serving serve` now freezes after startup and sweeps while idle (`serving/gc_guard.py`, `server.gc_idle_sweep_s`). Open: whether the controller needs a lower-allocation ledger; re-check P4 and P5 laptop conclusions only if a pause measurement on the laptop shows pauses large enough to matter.

## 11. Phase P7 — final benchmark campaign and delivery

Objective: verify engineering findings and reproducibility. **Fixed P7 acceptance:** completed F-01–F-15 matrix or clearly agreed changes, fair baselines, raw artifacts and code revision, no synthetic performance claim, owner can reproduce on appropriate hardware and inspect what actually happens. Depends P0–P6. Run final campaign while two GPUs provisioned; optimize, debug and rerun only when justified. CPU validation/output packaging after shutdown.

Preparation built before any P7 rental (not the campaign): per-card profiles for the `interference` policy (P6.6 gap above) and `scripts/campaigns/a100_session.py`, one scripted one-card session on a rented A100 or H100: profile the card, derive the load from the solo batch time and queueing theory, measure the critical-only floor, calibrate on their own seeds, then compare ungated, gate, adaptive and interference in streams mode and contexts mode under MPS share limits, with an optional MIG probe. It was rehearsed on fake workers and on the laptop card; design, research and limits are in `docs/experiments/p7_a100_plan.md`, the review in `docs/experiments/p7_prep_review.md`. The frozen final campaign is still not run.

### P7.1 Freeze experiment protocol

`configs/suites/final.toml` includes hardware tier, mode, model revision/shape/dtype, placement budget, policy list and configuration, duration, drain, seeds, repetitions, per-class deadline and schedule, profile/tuning artifact hashes. Pre-register calibration vs held-out seeds, order randomization per seed/device, rate/SLO rationale from solo feasibility, criterion for invalid generator lag, tool versions, policy-specific variability. Primary final repetitions ≥5, 120 s measured, 30 s drain or documented bounded policy; extended queue test ≥5 min moderate/near capacity. Ensure no CPU resource competition between test runs; record temperature/power/clocks and cooldown if thermal state diverges, interleave order. GPU tool profiling separate diagnostic run. Final matrix timebox estimate per suite and prioritize:

| Experiment | Minimum final runs/coverage |
|---|---|
| E1 interference | solo for each model/batch, all selected pair modes on at least one native GPU; pair calibration on both. |
| E2 scheduling | moderate/near/overload, critical only + uncontrolled, static gate + paced + interference; both single and relevant dual contexts, same actual work. |
| E3 adaptive | repeated burst and recovery; static tuned, interference-only, adaptive, one or more knob ablations; control logs. |
| E4 multi-GPU | full replication, three-model workload, RR/least-work/interference/adaptive; independent real devices, no simulated results. |
| E5 placement | restricted residency and warm planned placement; cold/reload timing separately. |
| E6 optimization | component timings, stream/transfer/batch proof and optional backend/graphs with correctness. |
| E7 Triton | external default/tuned settings on supported target, same client/inputs, differences recorded. |
| E8 resilience | queue saturation, malformed input, worker stops/restarts, timeout/drain, lost/duplicate message simulated. |

Do not use every cartesian cross-product if rental budget too high: screen with 3 short repeats, choose representative configurations based on calibration only and document excluded combinations before final. Keep required coverage. If time/compatibility prevents required scope, raise owner decision; do not label missing experiments completed. `matrix.py` estimates run durations and skips only previously validated manifest with identical configuration and code hash; never silently reuse stale results. Output sorted index of run IDs and invalid reasons.

### P7.2 Metrics and independent validation

`bench/accounting.py`, `metrics.py`: aggregate per-run only (not pool request data across seeds and claim independent samples), include offered/admitted/succeeded/late/on_time/expired/reject/fail/unfinished/drain; p50/p95/p99 for completed with n; goodput = on-time / offered window length, missed fraction all deadline-bearing offers; background samples/s and completed requests/s, compare matched workload and paced control; queue and stage latency; scheduling CPU overhead, profile prediction residual and coverage; device placement distribution and memory, temperature/power, trace limitations. `compare_paired(summary_a,b)` align same seed/config/hardware/model/arrival/expiry semantics, compute per-rep delta, median and min/max; bootstrap across independent runs only if enough samples with seed and interval method recorded, don't overstate p99. Pareto plot critical goodput vs bg samples/s, latency distribution and queue over time, directional pair heatmap, actual adaptation transitions. No plotting package required for raw CSV/Markdown plus optional static figures. Mark `not_comparable` for mismatched transfer/precision/model/runtime, incomplete invalid logs, missing manifest, offered trace difference. For E7 differing backend or protocol label end-to-end system comparison. `validate.py`: recompute from raw journal and workload, validate checksums and ID consistency, scenario phase counts and deadline calculation, no claims from CPU fake or simulation, verify each summary references documented data. `tests/unit/test_accounting.py` controlled fixture verifies exact metrics; generate actual results and independent cross-check sample rows manually from raw logs. Acceptance every result traceable to raw evidence.

### P7.3 Documentation and evidence package

Update README: concise problem/hypotheses, architecture, actual commands, requirements, tested single/dual hardware, scope and limits, key results with units and repeat variation; no unmeasured claims. `docs/experiments/E*.md`: setup, hypothesis, what varied/controlled, baseline, result, analysis, limitations and raw run links/IDs. Include prior reports separately marked different architecture. Publish code, pinned environment/manifest, compact sample results/trace excerpts and a downloadable result archive (exclude secrets and huge assets if not required; document how to obtain trusted weights). Provide one copy-paste command for CPU tests, one for local demo/benchmark, one for dual run, e.g. `python -m adaptive_inference_serving.cli run --scenario configs/scenarios/mixed_moderate.toml --policy configs/policies/static_gate.toml --out runs/...` exact implemented CLI. `docs/adr/ADR-nnn.md` records question, options, evidence links, decision, pros/cons, tests, impact on Fixed items, date/revision; update both docs for changes. If desired generate concise prerecorded visualization from genuine logged requests, model placement/control changes and profiler-supported GPU intervals; UI/video optional and not source of proof, clarify clock scale and measured vs inferred. No permanent GPU provision. Acceptance clean checkout + dependency lock reproduces small test, evidence validated and report honest.

### P7.4 Rental closeout

Before ending rental: export manifests/logs/profile tables, Nsight raw + SQLite/counter extracts, engine metadata rather than unsafe executable artifacts if not needed, `git` code changes/ADRs, final experiment reports and run index. Check SHA-256 locally, test opening and recomputing selected summaries. Preserve partial failed runs labeled invalid or partial. Confirm no secrets, model licensing, no paid instance running after owner-approved termination. If a real GPU defect remains, finish necessary debugging while host available within authorized budget or report exactly what remains. No permanent hosted instance; owner controls cost. Acceptance all required artifacts retrieved and confirmed, paid resources stopped by owner or explicit authorized action.

## 12. Cross-phase test matrix and fixed traceability

| Requirement | Tests / specific evidence | Phase |
|---|---|---|
| F-01 | real model forward and batch/unbatch output tests for 3 architectures, weight hashes and input/output schemas | P2/P7 |
| F-02 | fake 2-device + actual two UUIDs and placement/readiness, routing and failover evidence | P3/P6 |
| F-03 | serial vs explicit streams, context comparison, lifetime and correlation checks, overlap diagnostic limits | P2/P4/P6 |
| F-04 | batch compatibility/size/deadline flush, bounded ledger and transport, logical sample accounting | P1/P3 |
| F-05 | all baseline policy unit tests and actual applicable workload comparisons incl. pace control | P3–P7 |
| F-06 | profile grid raw solo/pair stats each direction, key compatibility and coverage checks | P4/P6 |
| F-07 | evidence-based eligibility/peer risk decisions with fallback, held-out residuals | P4/P6 |
| F-08 | change log, fake-clock transitions, actual burst/load response and ablations | P5/P7 |
| F-09 | real direct/HTTP output, open-loop generator and lag/trace hash | P1/P3 |
| F-10 | independent reconstruction of counts, on-time goodput, per-repeat latency and bg progress | P1/P7 |
| F-11 | output comparisons for batched/concurrent/backend variants and real fixtures | P2/P6 |
| F-12 | manifest hashes, journal, sample telemetry, diagnostic traces and reproductions | P1–P7 |
| F-13 | invalid input/queue full/crash/cancel/timeout/cleanup, no unsafe uploads, loopback single worker | P3/P6 |
| F-14 | local milestones and actual rented-hardware development + benchmark campaign, cleanup | P0–P7 |
| F-15 | configured Triton default/tuned native baseline or explicitly approved scope change after verified blocker | P6/P7 |

Run test suites with `python -m unittest discover -s tests/unit` and separate integration/GPU suites as implemented; GPU tests must explicitly skip missing prerequisites and report skip reason, not pass falsely. `python -m adaptive_inference_serving.cli validate runs/<id>` should fail invalid/missing consistency. CI CPU smoke independent of GPU library; GPU run manual/laptop and native. Tests should prove invariants and meaningful behavior, not merely mirror implementation. No artificial benchmark speed assertions. Create task-specific fixture logs and reproduce bugs before fixing. For correctness tolerance changes record reason and actual max error; if output differs materially, fail benchmark and do not compare speeds.

## 13. Error behavior checklist for implementers

| Condition | Expected behavior |
|---|---|
| Invalid config / unsupported device or precision | Fail startup/doctor with exact mismatch; no fallback to CPU real benchmark. |
| Unknown model / malformed input | 404/422 and recorded rejected offer when workload request; no CUDA allocation. |
| Queue or transport cap | Explicit reject/overload; if unexpected transport after reservation, mark failed worker/action and reconcile credits. |
| Deadline exceeded | `serve_late` normal benchmark but miss counted; `drop_expired` only queued mode, explicit expired; in-flight continues. |
| API timeout/disconnect | Mark abandoned; cancel if queued allowed; slot retained until worker terminal event. |
| GPU OOM | Fail batch, quarantine worker, report memory; bounded restart in serving, mark run invalid if infrastructure error in benchmark; no silent batch shrink. |
| Worker dies or heartbeat stale | Stop dispatch; fail uncertain batch outcomes, no silent duplicate; reroute eligible not-yet-submitted only with proof; old generation ignored. |
| Missing/stale profile | Safe serial/gate/free-device fallback with reason; no unsupported estimate. |
| Logging or generator failure | Explicit invalid/partial status and preserve data; no performance claim. |
| Signal/cutoff | Stop new arrivals, bounded drain, account all unfinished, worker cleanup and artifact flush. |
| Thermal/power or unsupported instrumentation | Record conditions/null; compare only matching conditions or report caveat, no unsupported physical claims. |

## 14. Reference decisions to recheck at execution

Read original design research record and actual release/version docs on implementation date. In addition to source list in design: [Triton 26.11 release](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html), [model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html), [PyTorch torchvision model builder](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_large.html), [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html). Use exact pinned docs or installed introspection (`--help`, exported signatures) for tools. Candidate versions confirmed in public documentation; installed combinations, driver compatibility, CUDA capability and GPU behavior must be proved by P0 and P6, since actual targets were not accessible when writing these documents. Build from goals and measurable evidence. Every agent may improve recommendations with research and test results, update the design and plan and log the change; owner approval is required before changing Fixed requirements.
