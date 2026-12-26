"""Live run: real worker processes, real clock, an independent arrival producer, one scheduler thread.
Used for real_cuda runs, and for cpu_fake runs with the fake backend to test the live path without a GPU."""

import gc
import json
import queue
import threading
import time
from importlib import metadata
from pathlib import Path

from gpulab.bench.accounting import NS, Window, service_drift, summarize
from gpulab.bench.clients import LoopbackHttpIngress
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
from gpulab.serving.service import InferenceService, ServiceClosed

CLOSED_LOOP_PREFIX = "cl-"  # ids of requests offered by closed-loop streams; they are not in workload.jsonl
LEAD_IN_NS = 1_000_000_000
BURN_IN_S = 3.0  # GPU keepalive before the window so every run starts from comparable clocks
ANCHOR_TOLERANCE_MS = 50.0  # HTTP runs: how far a request's ledger intended time may trail its planned time (transit)
INTERRUPT_DRAIN_S = 2.0  # an interrupted run waits this long for in-flight work before it stops the workers


def _versions() -> dict:
    out = {}
    for pkg in ("torch", "torchvision", "numpy"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


NO_FULL_COLLECTION = 1_000_000_000  # generation 2 threshold during a run: a full collection never triggers within one


class _GcPauseMonitor:
    """Longest garbage-collection pause and collections per generation in this process during a run. A pause stops the arrival producer and the
    scheduler thread together, so it is one candidate cause of generator lag; recording it lets a lag failure be attributed or ruled out."""

    def __init__(self) -> None:
        self.max_pause_ns = 0
        self.collections = [0, 0, 0]
        self._started_ns = 0

    def __call__(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._started_ns = time.perf_counter_ns()
        else:
            self.max_pause_ns = max(self.max_pause_ns, time.perf_counter_ns() - self._started_ns)
            self.collections[info["generation"]] += 1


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
        handle.future.add_done_callback(lambda f, i=idx: self._on_done(i, f))
        self._handles.append(handle)
        self.submitted += 1

    def _on_done(self, idx: int, future) -> None:
        """A stream resubmits when its request ends. A service that stops with requests outstanding resolves them
        with ServiceClosed: that ends the stream's loop, it is not an error. Anything else is surfaced."""
        exc = future.exception()
        if exc is None:
            self._done.put((idx, future.result().status))
        elif isinstance(exc, ServiceClosed):
            self._done.put((idx, "closed"))
        else:
            self.error = exc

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


class StopRequest:
    """Asks a running benchmark to end early. The CLI's signal handler calls `request`; the run loop ends the run
    cleanly within about 100 ms. `accepting` is True once the run loop is watching for it."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str | None = None
        self.accepting = False

    def request(self, reason: str) -> None:
        self.reason = self.reason or reason
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()


def _wait_for_window_end(svc: InferenceService, producer: ArrivalProducer, stop: StopRequest, window_end_ns: int,
                         grace_s: float) -> None:
    """Return when the scenario's window has closed and the producer has delivered everything, or on a stop request.
    A scenario with only closed-loop streams has an empty trace, so the producer alone cannot say when the run ends."""
    give_up = time.monotonic() + (window_end_ns - svc.now_ns()) / NS + grace_s
    while not stop.is_set() and time.monotonic() < give_up and (svc.now_ns() < window_end_ns or producer.alive()):
        producer.join(0.05) if producer.alive() else time.sleep(0.05)


def run_live(cfg: RunConfig, scenario: ScenarioConfig, registry: ModelRegistry, seed: int, out_dir: str | Path,
             policy: PolicyConfig, solo: SoloCosts | None = None, fake_spec=None, telemetry: bool = True,
             ingress: str = "direct", http_output_mode: str = "digest", stop: StopRequest | None = None) -> dict:
    """`ingress` is "direct" (the producer calls the service) or "http" (the producer sends loopback HTTP requests to
    the serving app over the same service). `stop` lets the caller end the run early; an interrupted or aborted run
    keeps its journal, stops its workers and gets a `partial` manifest."""
    if cfg.execution_kind not in {"real_cuda", "cpu_fake"}:
        raise ConfigError(f"run_live does not support execution_kind {cfg.execution_kind!r}")
    if ingress not in {"direct", "http"}:
        raise ConfigError(f"ingress must be 'direct' or 'http', got {ingress!r}")
    if ingress == "http" and any(t.closed_loop for t in scenario.traffic):
        raise ConfigError("closed-loop streams are offered straight to the service; run them with ingress = 'direct'")
    stop = stop or StopRequest()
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
        "ingress": ingress, "anchor_tolerance_ms": ANCHOR_TOLERANCE_MS if ingress == "http" else 0.0,
        "limitations": [] if backend == "torch" else ["cpu_fake: durations are synthetic; not a performance result"],
    })
    manifest.start()
    raw_files = ["events.jsonl", "workload.jsonl", "resolved_config.json"]
    svc = InferenceService(cfg, registry, policy, out, run_id, backend, solo, fake_spec,
                           output_mode="tensor" if ingress == "http" and http_output_mode == "tensor" else "digest")
    try:
        svc.start()
    except BaseException as exc:
        interrupted = isinstance(exc, KeyboardInterrupt)
        manifest.finalize("partial" if interrupted else "invalid", [],
                          f"interrupted during startup ({exc})" if interrupted else f"service failed to start: {exc}")
        raise
    sampler = http = None
    producer = closed = None
    unfinished: list[str] = []
    gc_monitor = _GcPauseMonitor()
    # A full (generation 2) collection scans every live object; with tens of thousands of ledger rows one took 90 to 216 ms and stalled the arrival producer and the
    # scheduler together. What exists now is frozen out of the scan and full collections are deferred until the run ends; young collections still run.
    gc_threshold = gc.get_threshold()
    gc.collect()
    gc.freeze()
    gc.set_threshold(gc_threshold[0], gc_threshold[1], NO_FULL_COLLECTION)
    gc.callbacks.append(gc_monitor)  # after the collection above, which happens before the window and is not a pause the run suffers
    try:
        if telemetry and backend == "torch":
            sampler = TelemetrySampler(out / "telemetry.jsonl", 1.0, svc.origin_ns)
            sampler.start()
            raw_files.append("telemetry.jsonl")
        if backend == "torch":
            svc.burn_in(BURN_IN_S)
        t0 = svc.now_ns() + LEAD_IN_NS
        window = Window(t0 + round(scenario.warmup_s * NS), t0 + round(scenario.duration_s * NS),
                        t0 + round((scenario.duration_s + scenario.drain_timeout_s) * NS))
        handles = []

        def direct_sink(a, intended_ns, actual_ns) -> bool:
            # The producer works in absolute monotonic ns; the journal and ledger use ns since service start.
            req = request_from_arrival(run_id, a, registry, intended_ns - svc.origin_ns, svc.now_ns())
            handles.append(svc.submit_request(req))
            return True

        if ingress == "http":
            http = LoopbackHttpIngress(svc, cfg, registry, http_output_mode)
        # The service clock and the producer clock must agree: the producer reads the same monotonic clock.
        producer = ArrivalProducer(trace, http.client.sink if http else direct_sink)
        closed = _ClosedLoop(scenario, svc, registry, run_id, t0, handles)
        producer.start(svc.origin_ns + t0)
        closed.start()
        stop.accepting = True
        _wait_for_window_end(svc, producer, stop, t0 + round(scenario.duration_s * NS), 30.0)
        interrupted_by = stop.reason if stop.is_set() else None
        if interrupted_by:
            producer.stop()
        closed.stop()
        drain_s = min(scenario.drain_timeout_s, INTERRUPT_DRAIN_S) if interrupted_by else scenario.drain_timeout_s
        if http:
            http.wait_idle(drain_s)
        unfinished = svc.finish(drain_s)
        if http:
            http.close()
            http.write_outcomes(out / "client_outcomes.jsonl")
            raw_files.append("client_outcomes.jsonl")
        if sampler:
            sampler.stop()
    except BaseException as exc:
        # An unexpected error or a forced interrupt: stop everything that is running, keep the evidence, mark partial.
        producer and producer.stop()
        closed and closed.stop()
        cleanup_error = None
        try:
            svc.finish(0.0)
        except Exception as cleanup_exc:  # noqa: BLE001 - the original failure is re-raised; this is recorded with it
            cleanup_error = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
        if http:
            http.close()
        if sampler:
            sampler.stop()
        reason = f"aborted by {type(exc).__name__}: {exc}" + (f"; cleanup failed: {cleanup_error}" if cleanup_error else "")
        manifest.finalize("partial", [out / n for n in raw_files if (out / n).exists()], reason)
        raise
    finally:
        gc.callbacks.remove(gc_monitor)
        gc.set_threshold(*gc_threshold)
        gc.unfreeze()

    lag_threshold_ns = max(2_000_000, round(0.05 * min([a.deadline_ms for a in trace if a.deadline_ms] or [1e9]) * 1e6))
    late = sum(1 for lag in producer.lags_ns if lag > lag_threshold_ns)
    quality = {
        "arrivals_planned": len(trace), "arrivals_delivered": len(producer.lags_ns),
        "producer_error": None if producer.error is None else repr(producer.error),
        "generator_lag_p50_ms": (producer.lag_quantile_ns(0.5) or 0) / 1e6,
        "generator_lag_p99_ms": (producer.lag_quantile_ns(0.99) or 0) / 1e6,
        "generator_late_fraction": late / len(producer.lags_ns) if producer.lags_ns else None,
        "generator_lag_threshold_ms": lag_threshold_ns / 1e6,
        "gc_pause_max_ms": gc_monitor.max_pause_ns / 1e6, "gc_collections_by_generation": gc_monitor.collections,
        "gc_full_collections_deferred": True,
        "scheduler_crashed": None if svc.crashed is None else repr(svc.crashed),
        "worker_failures": svc.sched.stats.worker_failures, "ignored_completions": svc.sched.stats.ignored_completions,
        "ipc_full": svc.sched.stats.ipc_full, "dispatched_batches": svc.sched.stats.dispatched_batches,
        "closed_loop_submitted": closed.submitted, "closed_loop_error": None if closed.error is None else repr(closed.error),
        "interrupted_by": interrupted_by, "profile_state": svc.profile_state,
    }
    problems: list[str] = []
    timing_problems: list[str] = []  # outside disturbances a re-run can clear; any other problem is never retried
    if policy.name == "interference" and not svc.profile_state.startswith("loaded:"):
        problems.append(f"the interference policy had no usable profile ({svc.profile_state}): "
                        "it ran as a strict gate, so this is not an interference-policy result")
    if http:
        statuses: dict[str, int] = {}
        for o in http.client.outcomes:
            statuses[str(o.status_code)] = statuses.get(str(o.status_code), 0) + 1
        quality.update(http_sent=len(http.client.outcomes), http_refused=len(http.client.refused),
                       http_transport_errors=statuses.get("None", 0), http_status_counts=statuses)
        if quality["http_refused"] or quality["http_transport_errors"]:
            problems.append("the HTTP client refused or lost arrivals: latency comparison invalid")
    if not interrupted_by and (producer.error is not None or len(producer.lags_ns) != len(trace)):
        problems.append("arrival producer did not deliver the whole trace")
    if svc.crashed is not None:
        problems.append("scheduler thread crashed")
    if closed.error is not None:
        problems.append("closed-loop background driver failed")
    if quality["generator_late_fraction"] and (quality["generator_late_fraction"] > 0.01
                                               or quality["generator_lag_p99_ms"] * 1e6 > lag_threshold_ns):
        problems.append("generator lag above threshold: latency comparison invalid")
        timing_problems.append(problems[-1])
    run = derive_run(load_events(out / "events.jsonl"))
    problems += run.problems
    summary = summarize(run, window, cfg.execution_kind)
    served = summary["classes"].get("all", {})
    if served.get("offered", 0) > 0 and served.get("succeeded", 0) == 0 and not interrupted_by:
        problems.append(f"no request succeeded ({served['rejected']} rejected, {served['failed']} failed of {served['offered']} "
                        f"offered): not a measurement")
    drift = service_drift(run, window)
    quality["service_drift"] = drift
    if drift["exceeded"] and not interrupted_by:
        problems.append(f"device speed changed within the run (clean critical batches: largest {drift['window_s']:g} s "
                        f"window median {drift['ratio']:.2f} times the smallest, limit {drift['limit_ratio']}): "
                        f"timing invalid")
        timing_problems.append(problems[-1])
    quality["invalid_for_timing_only"] = bool(problems) and len(problems) == len(timing_problems)
    if policy.name == "paced" and policy.pace_rate_samples_per_s:
        bg = summary["classes"].get("background")  # delivered rate over target; capped by the offered background load
        quality["pace_target_samples_per_s"] = policy.pace_rate_samples_per_s
        quality["pace_achieved_ratio"] = (bg["samples_per_s_in_window"] / policy.pace_rate_samples_per_s) if bg else 0.0
    summary["quality"] = quality
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    raw_files.append("summary.json")
    manifest._doc.update({  # noqa: SLF001 - fields only known after the run
        "window": {"t0_ns": t0, "measure_start_ns": window.measure_start_ns, "measure_end_ns": window.measure_end_ns,
                   "cutoff_ns": window.cutoff_ns},
        "devices": svc.devices, "unfinished_at_cutoff": len(unfinished), "quality": quality})
    arts = [out / n for n in raw_files]
    if interrupted_by:
        manifest.finalize("partial", arts, f"interrupted by {interrupted_by} after {len(producer.lags_ns)} of "
                                           f"{len(trace)} arrivals were delivered")
    else:
        manifest.finalize("invalid" if problems else "complete", arts, "; ".join(problems[:3]) if problems else None)
    return summary
