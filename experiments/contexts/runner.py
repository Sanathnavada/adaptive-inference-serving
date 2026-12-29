"""Separate-process (`contexts`) reference runner: the historical protect experiment on the new evidence pipeline.

Two spawned processes, each with its own CUDA context: a critical process (open-loop arrivals from the shared trace,
one synchronous forward per request, device-resident input) and a background process (closed loop, one synchronous
forward per iteration). Gating, as in the historical code, reads arrived and completed counters published by the
critical process in shared memory. An arrival publisher thread records when each arrival was really published, so
publication lag is measured instead of assumed.

Output is a normal run directory (events, workload, summary, manifest), so `adaptive-inference-serving validate` and the report tools
work on it. Background iterations are closed loop and have no offer, so they are written to background.json and
counted in samples/s, not as requests. This is a reproduction and comparison harness, not the serving runtime.

  python experiments/contexts/runner.py --config configs/local.toml --scenario configs/scenarios/historical_15.toml \
      --policy gated --seed 15000 --out runs/contexts_gated"""

import argparse
import dataclasses
import json
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path

NOW = time.monotonic_ns
ARRIVED, COMPLETED, STOP, LAST_DONE, READY_CRIT, READY_BG = range(6)
KEEPALIVE_LEAD_NS = 250_000_000


def _load(registry_path: str, model_id: str, samples: int):
    import torch

    from adaptive_inference_serving.runtime.models import ModelRegistry
    from adaptive_inference_serving.runtime.torch_backend import DTYPES, build_module

    spec = ModelRegistry.load(registry_path).get_spec(model_id)
    model = build_module(spec).cuda()
    g = torch.Generator().manual_seed(1)
    x = torch.randn((samples, *spec.supported_shapes[0]), generator=g).to(DTYPES[spec.precision]).cuda()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def forward() -> tuple[int, int, float]:
        with torch.inference_mode():
            start = NOW()
            ev0.record()
            model(x)
            ev1.record()
            ev1.synchronize()
            return start, NOW(), ev0.elapsed_time(ev1)

    for _ in range(30):
        forward()
    return forward


def crit_main(sh, registry_path, model_id, samples, offsets_ns, t0_ns, hard_end_ns, hold_ms, out_path):
    sys.setswitchinterval(0.0005)  # keep the publisher thread responsive while the main thread launches kernels
    forward = _load(registry_path, model_id, samples)
    sh[READY_CRIT] = 1
    while NOW() < t0_ns - KEEPALIVE_LEAD_NS:
        forward()
    published: list[int] = []

    def publish() -> None:
        for off in offsets_ns:
            due = t0_ns + off
            while (d := due - NOW()) > 0:
                time.sleep(d / 1e9 if d < 2_000_000 else (d - 1_000_000) / 1e9)
            published.append(NOW())
            sh[ARRIVED] += 1  # single writer

    threading.Thread(target=publish, daemon=True).start()
    rows = []
    for i in range(len(offsets_ns)):
        while sh[ARRIVED] <= i and NOW() < hard_end_ns:
            time.sleep(0.0002)
        if NOW() >= hard_end_ns:
            break
        start, done, gpu_ms = forward()
        rows.append((start, done, gpu_ms))
        sh[LAST_DONE], sh[COMPLETED] = done, i + 1
        if done >= hard_end_ns:
            break
    sh[STOP] = 1
    Path(out_path).write_text(json.dumps({
        "intended_ns": [t0_ns + o for o in offsets_ns], "published_ns": published,
        "start_ns": [r[0] for r in rows], "done_ns": [r[1] for r in rows], "gpu_ms": [r[2] for r in rows]}))


def bg_main(sh, registry_path, model_id, samples, t0_ns, until_ns, policy, hold_ms, out_path):
    forward = _load(registry_path, model_id, samples)
    sh[READY_BG] = 1
    while NOW() < t0_ns - KEEPALIVE_LEAD_NS:
        forward()
    while NOW() < t0_ns:
        time.sleep(0.001)
    rows = []
    while not sh[STOP] and NOW() < until_ns:
        if policy == "gated" and (sh[ARRIVED] - sh[COMPLETED] > 0 or NOW() - sh[LAST_DONE] < hold_ms * 1_000_000):
            time.sleep(0.0005)
            continue
        start, done, _ = forward()
        rows.append((start, done))
    Path(out_path).write_text(json.dumps({"start_ns": [r[0] for r in rows], "done_ns": [r[1] for r in rows],
                                           "samples_per_iteration": samples}))


def _quality_arrivals(d: dict) -> dict:
    lags = sorted(p - i for p, i in zip(d["published_ns"], d["intended_ns"]))
    pick = lambda q: lags[max(0, int(q * len(lags)) - 1)] / 1e6 if lags else None  # noqa: E731
    return {"arrivals_planned": len(d["intended_ns"]), "arrivals_published": len(lags),
            "publish_lag_p50_ms": pick(0.5), "publish_lag_p99_ms": pick(0.99), "publish_lag_max_ms": pick(1.0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--policy", choices=["critical_only", "shared", "gated"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--hold-ms", type=float, default=0.0)
    ap.add_argument("--legacy-seed", type=int,
                    help="draw the critical arrivals with the archived experiment's generator (random.Random(seed))")
    ap.add_argument("--lead-s", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from adaptive_inference_serving.bench.accounting import NS, Window, summarize
    from adaptive_inference_serving.bench.trace import generate_trace, write_trace
    from adaptive_inference_serving.config import fingerprint, load_run_config, load_scenario, to_plain
    from adaptive_inference_serving.observe.derive import derive_run, load_events
    from adaptive_inference_serving.observe.journal import Journal
    from adaptive_inference_serving.observe.manifest import ManifestWriter
    from adaptive_inference_serving.observe.telemetry import TelemetrySampler

    cfg, full = load_run_config(a.config), load_scenario(a.scenario)
    crit = [t for t in full.traffic if t.traffic_class == "critical"]
    bgs = [t for t in full.traffic if t.traffic_class == "background"]
    if len(crit) != 1 or (a.policy != "critical_only" and len(bgs) != 1):
        sys.exit("scenario needs exactly one critical stream and, unless critical_only, one background stream")
    scenario = dataclasses.replace(full, traffic=crit)
    trace = generate_trace(scenario, a.seed)
    if a.legacy_seed is not None:  # same arrival times as the archived protect.py, for like-for-like comparison
        import random

        from adaptive_inference_serving.bench.trace import Arrival

        rng, t, offs = random.Random(a.legacy_seed), 0.0, []
        while (t := t + rng.expovariate(crit[0].rate_per_s)) < full.duration_s:
            offs.append(round(t * NS))
        trace = tuple(Arrival(o, f"r-{n:06d}", crit[0].model_id, crit[0].request_samples, "critical",
                              crit[0].deadline_ms, n, 0) for n, o in enumerate(offs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    trace_hash = write_trace(trace, out / "workload.jsonl")
    (out / "resolved_config.json").write_text(json.dumps(
        {"config": to_plain(cfg), "scenario": to_plain(full), "policy": a.policy, "hold_ms": a.hold_ms},
        indent=2, sort_keys=True) + "\n")
    run_id = f"{full.name}-contexts-{a.policy}-s{a.seed}"
    manifest = ManifestWriter(out, run_id, "real_cuda", {
        "runner": "contexts", "config_hash": fingerprint(cfg), "scenario_hash": fingerprint(full),
        "trace_hash": trace_hash, "seed": a.seed, "policy": a.policy, "hold_ms": a.hold_ms,
        "input_placement": "resident", "mode": "contexts",
        "limitations": ["background is closed loop and recorded in background.json, not as requests"]})
    manifest.start()

    ctx = mp.get_context("spawn")
    sh = ctx.Array("q", 8, lock=False)
    t0 = NOW() + round(a.lead_s * NS)
    hard_end = t0 + round((full.duration_s + full.drain_timeout_s) * NS)
    crit_t, bg_t = crit[0], (bgs[0] if bgs else None)
    procs = [ctx.Process(target=crit_main, args=(
        sh, cfg.model_registry, crit_t.model_id, crit_t.request_samples, [x.offset_ns for x in trace], t0, hard_end,
        a.hold_ms, str(out / "crit.json")))]
    if a.policy != "critical_only":
        procs.append(ctx.Process(target=bg_main, args=(
            sh, cfg.model_registry, bg_t.model_id, bg_t.request_samples, t0, hard_end, a.policy, a.hold_ms,
            str(out / "bg.json"))))
    sampler = TelemetrySampler(out / "telemetry.jsonl", 1.0, t0 - round(a.lead_s * NS))
    sampler.start()
    for p in procs:
        p.start()
    ready_by = t0 - NS
    while NOW() < ready_by and not (sh[READY_CRIT] and (a.policy == "critical_only" or sh[READY_BG])):
        time.sleep(0.05)
    if not (sh[READY_CRIT] and (a.policy == "critical_only" or sh[READY_BG])):
        for p in procs:
            p.kill()
        sampler.stop()
        manifest.finalize("invalid", [], "workers were not ready before the window opened; raise --lead-s")
        return 1
    for p in procs:
        p.join(full.duration_s + full.drain_timeout_s + a.lead_s + 60)
    sampler.stop()
    crashed = [p.exitcode for p in procs if p.exitcode != 0]

    d = json.loads((out / "crit.json").read_text()) if (out / "crit.json").exists() else None
    problems = [f"worker exit codes {crashed}"] if crashed else []
    window = Window(round(full.warmup_s * NS), round(full.duration_s * NS), round((full.duration_s + full.drain_timeout_s) * NS))
    if d is None:
        manifest.finalize("invalid", [], "; ".join(problems) or "critical process produced no output")
        return 1
    journal = Journal(out / "events.jsonl", run_id)
    rel = lambda ts: ts - t0  # noqa: E731 - events are run-relative, origin = window opening
    for n, arr in enumerate(trace):
        rid, intended = arr.request_id, arr.offset_ns
        if n >= len(d["published_ns"]):
            problems.append("arrival publisher did not deliver the whole trace")
            break
        dl = None if arr.deadline_ms is None else intended + round(arr.deadline_ms * 1e6)
        t_off = max(rel(d["published_ns"][n]), 0)
        journal.append("offered", t_off, [rid], data={
            "model_id": arr.model_id, "traffic_class": arr.traffic_class, "samples": arr.samples,
            "intended_ns": intended, "deadline_ns": dl})
        journal.append("admitted", t_off, [rid])
        if n < len(d["start_ns"]):
            bid = f"b-{rid}"
            journal.append("dispatch", max(rel(d["start_ns"][n]), t_off), [rid], batch_id=bid)
            journal.append("result", max(rel(d["done_ns"][n]), t_off), [rid], batch_id=bid, data={"status": "succeeded"})
    journal.append("cutoff", window.cutoff_ns, [])
    journal.close()

    quality = _quality_arrivals(d)
    bg_info = None
    if (out / "bg.json").exists():
        bg = json.loads((out / "bg.json").read_text())
        in_win = sum(1 for done in bg["done_ns"] if window.measure_start_ns <= rel(done) < window.measure_end_ns)
        seconds = (window.measure_end_ns - window.measure_start_ns) / NS
        bg_info = {"iterations_in_window": in_win, "samples_per_s_in_window": in_win * bg["samples_per_iteration"] / seconds}
        quality["background"] = bg_info
    run = derive_run(load_events(out / "events.jsonl"))
    problems += run.problems
    summary = summarize(run, window, "real_cuda")
    summary["quality"] = quality
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    manifest._doc.update({"window": {"t0_ns": 0, "measure_start_ns": window.measure_start_ns,  # noqa: SLF001
                                     "measure_end_ns": window.measure_end_ns, "cutoff_ns": window.cutoff_ns},
                          "quality": quality})
    arts = [out / n for n in ("events.jsonl", "workload.jsonl", "summary.json", "resolved_config.json", "telemetry.jsonl")]
    manifest.finalize("invalid" if problems else "complete", arts, "; ".join(problems[:3]) if problems else None)
    print(json.dumps({"status": "invalid" if problems else "complete", "critical": summary["classes"].get("critical"),
                      "background": bg_info, "publish_lag_ms": {k: v for k, v in quality.items() if k.startswith("publish")}},
                     indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
