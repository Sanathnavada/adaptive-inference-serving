"""Live run: real worker processes, real clock, an independent arrival producer, one scheduler thread.
Used for real_cuda runs, and for cpu_fake runs with the fake backend to test the live path without a GPU."""

import json
import queue
import threading
import time
from importlib import metadata
from pathlib import Path

from gpulab.bench.accounting import NS, Window, summarize
from gpulab.bench.producer import ArrivalProducer
from gpulab.bench.run import request_from_arrival
from gpulab.bench.trace import Arrival, generate_trace, write_trace
from gpulab.config import RunConfig, ScenarioConfig, fingerprint, to_plain
from gpulab.errors import ConfigError
from gpulab.observe.derive import derive_run, load_events
from gpulab.observe.manifest import ManifestWriter
from gpulab.observe.telemetry import TelemetrySampler
from gpulab.runtime.models import ModelRegistry
from gpulab.serving.policies import PolicyConfig, SoloCosts
from gpulab.serving.service import InferenceService

CLOSED_LOOP_PREFIX = "cl-"  # ids of requests offered by closed-loop streams; they are not in workload.jsonl
LEAD_IN_NS = 1_000_000_000
BURN_IN_S = 3.0  # GPU keepalive before the window so every run starts from comparable clocks


def _versions() -> dict:
    out = {}
    for pkg in ("torch", "torchvision", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


class _ClosedLoop:
    """Keeps `in_flight` background requests outstanding per closed-loop stream: the next one is offered when a
    previous one reaches a terminal state, until the window closes. Its intended time is its offer time."""

    def __init__(self, scenario, svc, registry, run_id, t0_rel, handles):
        self._streams = [(i, t) for i, t in enumerate(scenario.traffic) if t.closed_loop]
        self._svc, self._registry, self._run_id, self._handles = svc, registry, run_id, handles
        self._start, self._end = t0_rel, t0_rel + round(scenario.duration_s * NS)
        self._done: queue.SimpleQueue = queue.SimpleQueue()
        self._stop = threading.Event()
        self._n = 0
        self.error: BaseException | None = None
        self.submitted = 0
        self._thread = threading.Thread(target=self._run, name="closed-loop", daemon=True)

    def start(self) -> None:
        if self._streams:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._streams:
            self._thread.join(10)

    def _submit(self, idx: int) -> None:
        _, t = next(s for s in self._streams if s[0] == idx)
        now = self._svc.now_ns()
        a = Arrival(now, f"{CLOSED_LOOP_PREFIX}{self._n:06d}", t.model_id, t.request_samples, t.traffic_class, None,
                    t.fixture_seed + self._n, idx)
        self._n += 1
        handle = self._svc.submit_request(request_from_arrival(self._run_id, a, self._registry, now, now))
        handle.future.add_done_callback(lambda f, i=idx: self._done.put((i, f.result().status)))
        self._handles.append(handle)
        self.submitted += 1

    def _run(self) -> None:
        try:
            while self._svc.now_ns() < self._start and not self._stop.is_set():
                time.sleep(0.001)
            for idx, t in self._streams:
                for _ in range(t.in_flight):
                    self._submit(idx)
            while not self._stop.is_set() and self._svc.now_ns() < self._end:
                try:
                    idx, status = self._done.get(timeout=0.05)
                except queue.Empty:
                    continue
                if status != "succeeded":
                    time.sleep(0.005)  # a rejected or failed offer must not become a hot loop
                if self._svc.now_ns() < self._end:
                    self._submit(idx)
        except BaseException as exc:  # noqa: BLE001 - surfaced through .error so the run is marked invalid
            self.error = exc


def run_live(cfg: RunConfig, scenario: ScenarioConfig, registry: ModelRegistry, seed: int, out_dir: str | Path,
             policy: PolicyConfig, solo: SoloCosts | None = None, fake_spec=None, telemetry: bool = True) -> dict:
    if cfg.execution_kind not in {"real_cuda", "cpu_fake"}:
        raise ConfigError(f"run_live does not support execution_kind {cfg.execution_kind!r}")
    backend = "torch" if cfg.execution_kind == "real_cuda" else "fake"
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    run_id = f"{scenario.name}-{policy.name}-s{seed}"
    trace = generate_trace(scenario, seed)
    trace_hash = write_trace(trace, out / "workload.jsonl")
    (out / "resolved_config.json").write_text(json.dumps(
        {"config": to_plain(cfg), "scenario": to_plain(scenario), "policy": to_plain(policy)},
        indent=2, sort_keys=True) + "\n")
    manifest = ManifestWriter(out, run_id, cfg.execution_kind, {
        "config_hash": fingerprint(cfg), "scenario_hash": fingerprint(scenario), "policy_hash": fingerprint(policy),
        "trace_hash": trace_hash, "seed": seed, "policy": policy.name, "input_placement": cfg.fixture_mode, "versions": _versions(),
        "limitations": [] if backend == "torch" else ["cpu_fake: durations are synthetic; not a performance result"],
    })
    manifest.start()
    svc = InferenceService(cfg, registry, policy, out, run_id, backend, solo, fake_spec)
    try:
        svc.start()
    except BaseException as exc:
        manifest.finalize("invalid", [], f"service failed to start: {exc}")
        raise
    sampler = None
    if telemetry and backend == "torch":
        sampler = TelemetrySampler(out / "telemetry.jsonl", 1.0, svc.origin_ns)
        sampler.start()

    if backend == "torch":
        svc.burn_in(BURN_IN_S)
    t0 = svc.now_ns() + LEAD_IN_NS
    window = Window(t0 + round(scenario.warmup_s * NS), t0 + round(scenario.duration_s * NS),
                    t0 + round((scenario.duration_s + scenario.drain_timeout_s) * NS))
    handles = []

    def sink(a, intended_ns, actual_ns) -> bool:
        # The producer works in absolute monotonic ns; the journal and ledger use ns since service start.
        req = request_from_arrival(run_id, a, registry, intended_ns - svc.origin_ns, svc.now_ns())
        handles.append(svc.submit_request(req))
        return True

    # The service clock and the producer clock must agree: the producer reads the same monotonic clock.
    producer = ArrivalProducer(trace, sink)
    closed = _ClosedLoop(scenario, svc, registry, run_id, t0, handles)
    producer.start(svc.origin_ns + t0)
    closed.start()
    producer.join(scenario.duration_s + LEAD_IN_NS / NS + 30)
    closed.stop()
    unfinished = svc.finish(scenario.drain_timeout_s)
    if sampler:
        sampler.stop()

    lag_threshold_ns = max(2_000_000, round(0.05 * min([a.deadline_ms for a in trace if a.deadline_ms] or [1e9]) * 1e6))
    late = sum(1 for lag in producer.lags_ns if lag > lag_threshold_ns)
    quality = {
        "arrivals_planned": len(trace), "arrivals_delivered": len(producer.lags_ns),
        "producer_error": None if producer.error is None else repr(producer.error),
        "generator_lag_p50_ms": (producer.lag_quantile_ns(0.5) or 0) / 1e6,
        "generator_lag_p99_ms": (producer.lag_quantile_ns(0.99) or 0) / 1e6,
        "generator_late_fraction": late / len(producer.lags_ns) if producer.lags_ns else None,
        "generator_lag_threshold_ms": lag_threshold_ns / 1e6,
        "scheduler_crashed": None if svc.crashed is None else repr(svc.crashed),
        "worker_failures": svc.sched.stats.worker_failures, "ignored_completions": svc.sched.stats.ignored_completions,
        "ipc_full": svc.sched.stats.ipc_full, "dispatched_batches": svc.sched.stats.dispatched_batches,
        "closed_loop_submitted": closed.submitted, "closed_loop_error": None if closed.error is None else repr(closed.error),
    }
    problems = []
    if producer.error is not None or len(producer.lags_ns) != len(trace):
        problems.append("arrival producer did not deliver the whole trace")
    if svc.crashed is not None:
        problems.append("scheduler thread crashed")
    if closed.error is not None:
        problems.append("closed-loop background driver failed")
    if quality["generator_late_fraction"] and (quality["generator_late_fraction"] > 0.01
                                               or quality["generator_lag_p99_ms"] * 1e6 > lag_threshold_ns):
        problems.append("generator lag above threshold: latency comparison invalid")
    run = derive_run(load_events(out / "events.jsonl"))
    problems += run.problems
    summary = summarize(run, window, cfg.execution_kind)
    if policy.name == "paced" and policy.pace_rate_samples_per_s:
        bg = summary["classes"].get("background")  # a pacing control is only meaningful if it delivered its rate
        quality["pace_target_samples_per_s"] = policy.pace_rate_samples_per_s
        quality["pace_achieved_ratio"] = (bg["samples_per_s_in_window"] / policy.pace_rate_samples_per_s) if bg else 0.0
    summary["quality"] = quality
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    manifest._doc.update({  # noqa: SLF001 - fields only known after the run
        "window": {"t0_ns": t0, "measure_start_ns": window.measure_start_ns, "measure_end_ns": window.measure_end_ns,
                   "cutoff_ns": window.cutoff_ns},
        "devices": svc.devices, "unfinished_at_cutoff": len(unfinished), "quality": quality})
    arts = [out / n for n in ("events.jsonl", "workload.jsonl", "summary.json", "resolved_config.json")]
    if sampler:
        arts.append(out / "telemetry.jsonl")
    manifest.finalize("invalid" if problems else "complete", arts, "; ".join(problems[:3]) if problems else None)
    return summary
