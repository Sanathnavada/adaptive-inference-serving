"""Run orchestration shared by the deterministic CPU-fake runner (execution_kind=cpu_fake, fake clock) and the
live runner: both drive the same Scheduler and write the same artifact set."""

import heapq
import json
from pathlib import Path

from adaptive_inference_serving.bench.accounting import NS, Window, summarize
from adaptive_inference_serving.bench.trace import Arrival, generate_trace, write_trace
from adaptive_inference_serving.clocks import FakeClock
from adaptive_inference_serving.config import RunConfig, ScenarioConfig, fingerprint, to_plain
from adaptive_inference_serving.errors import ConfigError
from adaptive_inference_serving.observe.derive import derive_run, load_events
from adaptive_inference_serving.observe.journal import Journal
from adaptive_inference_serving.observe.manifest import ManifestWriter
from adaptive_inference_serving.runtime.fake_worker import FakeWorker, FakeWorkerSpec
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.ledger import Ledger
from adaptive_inference_serving.serving.policies import PolicyConfig, SoloCosts, make_policy
from adaptive_inference_serving.serving.scheduler import Scheduler
from adaptive_inference_serving.types import InputSpec, ModelKey, Request, TrafficClass

FAKE_T0_NS = 0


def request_from_arrival(run_id: str, a: Arrival, registry: ModelRegistry, intended_ns: int, now: int) -> Request:
    """Build the Request for one planned arrival. An unknown model gets a placeholder key so the offer is still
    recorded and then rejected by the scheduler."""
    deadline = None if a.deadline_ms is None else intended_ns + round(a.deadline_ms * 1e6)
    try:
        spec = registry.get_spec(a.model_id)
    except KeyError:
        return Request(run_id, a.request_id, ModelKey(a.model_id, "unknown", "unknown", "unknown"),
                       TrafficClass(a.traffic_class), InputSpec("fixture", (a.samples,), "float32", "fixture",
                                                                 a.fixture_seed), a.samples, intended_ns, now, deadline)
    shape = (a.samples, *spec.supported_shapes[0])
    return Request(run_id, a.request_id, spec.key, TrafficClass(a.traffic_class),
                   InputSpec("fixture", shape, spec.input_dtype, "fixture", a.fixture_seed), a.samples,
                   intended_ns, now, deadline)


def run_fake(cfg: RunConfig, scenario: ScenarioConfig, registry: ModelRegistry, seed: int, out_dir: str | Path,
             fake: FakeWorkerSpec | None = None, policy: PolicyConfig | str = "fifo_serial") -> dict:
    """Simulate one run end to end and return the summary. Refuses any config not labelled cpu_fake."""
    if cfg.execution_kind != "cpu_fake":
        raise ConfigError("run_fake requires execution_kind = 'cpu_fake'")
    if any(t.closed_loop for t in scenario.traffic):
        raise ConfigError("run_fake does not simulate closed-loop streams; use the live runner")
    if cfg.staging.enabled:
        raise ConfigError("run_fake does not simulate staged execution; use the live runner on the fake backend")
    pol_cfg = PolicyConfig(policy) if isinstance(policy, str) else policy
    if pol_cfg.name == "interference":
        raise ConfigError("the interference policy needs measured profiles; run it with the live runner (--live)")
    fake = fake or FakeWorkerSpec.default()
    solo = SoloCosts({m: (c.base_ns, c.per_sample_ns) for m, c in fake.costs.items()})
    try:
        pol = make_policy(pol_cfg, solo)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)  # run directories are immutable: never overwrite
    run_id = f"{scenario.name}-{pol_cfg.name}-s{seed}"
    trace = generate_trace(scenario, seed)
    trace_hash = write_trace(trace, out / "workload.jsonl")
    window = Window(round(scenario.warmup_s * NS), round(scenario.duration_s * NS),
                    round((scenario.duration_s + scenario.drain_timeout_s) * NS))
    manifest = ManifestWriter(out, run_id, "cpu_fake", {
        "config_hash": fingerprint(cfg), "scenario_hash": fingerprint(scenario), "fake_spec_hash": fingerprint(fake),
        "policy_hash": fingerprint(pol_cfg), "trace_hash": trace_hash, "seed": seed, "policy": pol_cfg.name,
        "window": {"t0_ns": FAKE_T0_NS, "measure_start_ns": window.measure_start_ns,
                   "measure_end_ns": window.measure_end_ns, "cutoff_ns": window.cutoff_ns},
        "limitations": ["cpu_fake: durations are synthetic; not a performance result"],
    })
    manifest.start()
    (out / "resolved_config.json").write_text(json.dumps(
        {"config": to_plain(cfg), "scenario": to_plain(scenario), "policy": to_plain(pol_cfg)},
        indent=2, sort_keys=True) + "\n")
    journal = Journal(out / "events.jsonl", run_id)
    clock, ledger = FakeClock(FAKE_T0_NS), Ledger(sink=journal)
    contexts = cfg.mode == "contexts"  # one single-slot worker per model, slot i bound to model i
    slot_count = {d.visible_index: len(d.models) if contexts else cfg.worker_slots for d in cfg.devices}
    workers = {f"fake-gpu-{d.visible_index}": FakeWorker(f"fake-gpu-{d.visible_index}", fake, slot_count[d.visible_index])
               for d in cfg.devices}
    inflight: list[tuple[int, int, object]] = []  # (done_ns, order, batch)
    order = [0]

    def send(batch) -> bool:
        done = workers[batch.slot.device_uuid].submit(batch, clock.now_ns())
        order[0] += 1
        heapq.heappush(inflight, (done, order[0], batch))
        return True

    sched = Scheduler(cfg, registry, ledger, pol, send, solo=solo)
    for d in cfg.devices:
        sched.add_device(f"fake-gpu-{d.visible_index}", 1, d.models, slot_count[d.visible_index],
                         list(d.models) if contexts else None)

    ai, n = 0, len(trace)
    try:
        while True:
            times = [t for t in (FAKE_T0_NS + trace[ai].offset_ns if ai < n else None,
                                 inflight[0][0] if inflight else None, sched.next_wake_ns()) if t is not None]
            if not times or min(times) > window.cutoff_ns:
                break
            t = max(min(times), clock.now_ns())
            clock.advance_to(t)
            while inflight and inflight[0][0] <= t:  # completions first: they free credits
                _, _, batch = heapq.heappop(inflight)
                sched.on_completion(workers[batch.slot.device_uuid].finish(batch, t), t)
            while ai < n and FAKE_T0_NS + trace[ai].offset_ns <= t:
                a = trace[ai]
                sched.submit(request_from_arrival(run_id, a, registry, FAKE_T0_NS + a.offset_ns, t), t)
                ai += 1
            sched.on_tick(t)
            sched.dispatch(t)
        clock.advance_to(max(clock.now_ns(), round(scenario.duration_s * NS)))
        ledger.cutoff(clock.now_ns())
    except BaseException as exc:
        journal.close()
        manifest.finalize("partial", [], f"runner raised {type(exc).__name__}: {exc}")
        raise
    journal.close()
    run = derive_run(load_events(out / "events.jsonl"))
    summary = summarize(run, window, "cpu_fake")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    bad = run.problems
    manifest.finalize("invalid" if bad else "complete",
                      [out / "events.jsonl", out / "workload.jsonl", out / "summary.json", out / "resolved_config.json"],
                      "; ".join(bad[:3]) if bad else None)
    return summary
