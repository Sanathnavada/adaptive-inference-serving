"""Run orchestration. Currently only the deterministic CPU-fake runner (execution_kind=cpu_fake): FIFO
dispatch over fake devices on a fake clock, writing the full artifact set. The real-GPU runner will share
the ledger, journal, derive and accounting code paths."""

import heapq
import json
from collections import deque
from pathlib import Path

from gpulab.bench.accounting import NS, Window, summarize
from gpulab.bench.trace import Arrival, generate_trace, write_trace
from gpulab.clocks import FakeClock
from gpulab.config import RunConfig, ScenarioConfig, fingerprint, to_plain
from gpulab.errors import ConfigError
from gpulab.observe.derive import derive_run, load_events
from gpulab.observe.journal import Journal
from gpulab.observe.manifest import ManifestWriter
from gpulab.runtime.fake_worker import FakeWorker, FakeWorkerSpec
from gpulab.runtime.models import ModelRegistry
from gpulab.serving.ledger import Ledger
from gpulab.types import Batch, InputSpec, ModelKey, Request, TrafficClass

FAKE_T0_NS = 0


def _make_request(run_id: str, a: Arrival, registry: ModelRegistry, intended_ns: int, now: int) -> Request | None:
    """None when the model is unknown (caller rejects it)."""
    try:
        spec = registry.get_spec(a.model_id)
    except KeyError:
        return None
    shape = (a.samples, *spec.supported_shapes[0])
    deadline = None if a.deadline_ms is None else intended_ns + round(a.deadline_ms * 1e6)
    return Request(run_id, a.request_id, spec.key, TrafficClass(a.traffic_class),
                   InputSpec("fixture", shape, spec.input_dtype, "fixture", a.fixture_seed), a.samples,
                   intended_ns, now, deadline)


def run_fake(cfg: RunConfig, scenario: ScenarioConfig, registry: ModelRegistry, seed: int, out_dir: str | Path,
             fake: FakeWorkerSpec | None = None, policy: str = "fifo_serial") -> dict:
    """Simulate one run end to end and return the summary. Refuses any config not labelled cpu_fake."""
    if cfg.execution_kind != "cpu_fake":
        raise ConfigError("run_fake requires execution_kind = 'cpu_fake'")
    if policy != "fifo_serial":
        raise ConfigError(f"policy {policy!r} not implemented yet")
    fake = fake or FakeWorkerSpec.default()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)  # run directories are immutable: never overwrite
    run_id = f"{scenario.name}-s{seed}"
    trace = generate_trace(scenario, seed)
    trace_hash = write_trace(trace, out / "workload.jsonl")
    window = Window(round(scenario.warmup_s * NS), round(scenario.duration_s * NS),
                    round((scenario.duration_s + scenario.drain_timeout_s) * NS))
    manifest = ManifestWriter(out, run_id, "cpu_fake", {
        "config_hash": fingerprint(cfg), "scenario_hash": fingerprint(scenario), "fake_spec_hash": fingerprint(fake),
        "trace_hash": trace_hash, "seed": seed, "policy": policy,
        "window": {"t0_ns": FAKE_T0_NS, "measure_start_ns": window.measure_start_ns,
                   "measure_end_ns": window.measure_end_ns, "cutoff_ns": window.cutoff_ns},
        "resolved": {"config": to_plain(cfg), "scenario": to_plain(scenario)},
        "limitations": ["cpu_fake: durations are synthetic; not a performance result"],
    })
    manifest.start()
    (out / "resolved_config.json").write_text(json.dumps(
        {"config": to_plain(cfg), "scenario": to_plain(scenario)}, indent=2, sort_keys=True) + "\n")
    journal = Journal(out / "events.jsonl", run_id)
    clock, ledger = FakeClock(FAKE_T0_NS), Ledger(sink=journal)
    workers = {}
    resident: dict[str, list[str]] = {}
    for d in cfg.devices:
        uuid = f"fake-gpu-{d.visible_index}"
        workers[uuid] = FakeWorker(uuid, fake, cfg.worker_slots)
        resident[uuid] = d.models
    queue: deque[str] = deque()
    requests: dict[str, Request] = {}
    inflight: list[tuple[int, int, Batch]] = []  # (done_ns, order, batch)
    counters = {"batch": 0, "order": 0}

    def drop_expired(now: int) -> None:
        if cfg.expiry_policy != "drop_expired":
            return
        for rid in list(queue):
            dl = requests[rid].deadline_ns
            if dl is not None and now > dl:
                queue.remove(rid)
                ledger.expire(rid, now)

    def dispatch(now: int) -> None:
        drop_expired(now)
        progressed = True
        while progressed and queue:
            progressed = False
            for rid in list(queue):  # oldest eligible first
                req = requests[rid]
                target = next(((u, w.free_slot()) for u, w in workers.items()
                               if req.model.model_id in resident[u] and w.free_slot() is not None), None)
                if target is None:
                    continue
                uuid, sid = target
                counters["batch"] += 1
                bid = f"b-{counters['batch']}"
                batch = Batch(bid, f"d-{counters['batch']}", req.model, tuple(req.input.shape[1:]), (req,),
                              ((0, req.samples),), req.samples, workers[uuid].slot_key(sid), req.deadline_ns, now)
                queue.remove(rid)
                ledger.dispatch([rid], bid, batch.slot, now, decision_id=batch.decision_id,
                                data={"total_samples": req.samples, "policy": policy})
                done = workers[uuid].submit(batch, now)
                counters["order"] += 1
                heapq.heappush(inflight, (done, counters["order"], batch))
                progressed = True
                break

    def arrive(a: Arrival) -> None:
        now = clock.now_ns()
        intended = FAKE_T0_NS + a.offset_ns
        req = _make_request(run_id, a, registry, intended, now)
        if req is None:  # unknown model: record the offer with a placeholder key so it is accounted
            req = Request(run_id, a.request_id, ModelKey(a.model_id, "unknown", "unknown", "unknown"), TrafficClass(a.traffic_class),
                          InputSpec("fixture", (a.samples,), "float32", "fixture", a.fixture_seed), a.samples,
                          intended, now, None if a.deadline_ms is None else intended + round(a.deadline_ms * 1e6))
            ledger.offer(req, now)
            ledger.reject(a.request_id, "unknown_model", now)
            return
        requests[req.request_id] = req
        ledger.offer(req, now)
        spec = registry.get_spec(a.model_id)
        try:
            registry.validate_input(spec, req.input, req.samples, cfg.max_request_bytes)
        except ValueError:
            ledger.reject(req.request_id, "invalid_input", now)
            return
        per_key = sum(1 for q in queue if requests[q].model == req.model and requests[q].traffic_class == req.traffic_class)
        if ledger.outstanding >= cfg.max_outstanding or per_key >= cfg.max_queue_per_key:
            ledger.reject(req.request_id, "queue_full", now)
            return
        ledger.admit(req.request_id, now)
        queue.append(req.request_id)

    ai, n = 0, len(trace)
    try:
        while True:
            next_arr = FAKE_T0_NS + trace[ai].offset_ns if ai < n else None
            next_done = inflight[0][0] if inflight else None
            times = [t for t in (next_arr, next_done) if t is not None]
            if not times or min(times) > window.cutoff_ns:
                break
            t = min(times)
            clock.advance_to(t)
            while inflight and inflight[0][0] == t:  # completions first: they free credits
                _, _, batch = heapq.heappop(inflight)
                comp = workers[batch.slot.device_uuid].finish(batch, t)
                for res in comp.results:
                    ledger.complete(res, t)
            while ai < n and FAKE_T0_NS + trace[ai].offset_ns == t:
                arrive(trace[ai])
                ai += 1
            dispatch(t)
        clock.advance_to(max(clock.now_ns(), round(scenario.duration_s * NS)))
        ledger.cutoff(clock.now_ns())
    except BaseException:
        journal.close()
        manifest.finalize("partial", [], "runner raised; see traceback")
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

