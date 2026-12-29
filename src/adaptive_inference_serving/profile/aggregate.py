"""Turn profile runs into profile records. Everything is derived from the raw run directories (journal and
manifest), never from live state. A record needs the same key in at least MIN_REPEATS runs and MIN_OBSERVATIONS
batches to be high confidence; anything less is kept but marked low confidence."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from adaptive_inference_serving.errors import ProfileError
from adaptive_inference_serving.observe.derive import load_events
from adaptive_inference_serving.profile.keys import (MIN_OBSERVATIONS, MIN_REPEATS, BatchObservation, ProfileKey, ProfileRecord)

NS = 1_000_000_000
CO_RUN_OVERLAP = 0.5  # a batch that shared the device for at least this share of its time counts as co-run
SOLO_OVERLAP = 0.05  # below this a batch counts as having run alone
_STAGES = ("assemble_ns", "launch_ns", "gpu_wait_ns", "extract_ns")


def _quantile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def _overlap(a: tuple[int, int], others: list[tuple[int, int, str, int]]) -> tuple[float, str | None, int | None]:
    """Share of interval `a` covered by other batches on the same device, and the longest-overlapping other batch."""
    start, end = a
    length = max(end - start, 1)
    spans, best = [], (0, None, None)
    for s, e, model, samples in others:
        lo, hi = max(s, start), min(e, end)
        if hi > lo:
            spans.append((lo, hi))
            if hi - lo > best[0]:
                best = (hi - lo, model, samples)
    covered, last_end = 0, start
    for lo, hi in sorted(spans):  # union of the overlapping spans
        lo = max(lo, last_end)
        if hi > lo:
            covered += hi - lo
            last_end = hi
    return covered / length, best[1], best[2]


def observations_from_run(run_dir: str | Path) -> tuple[dict, list[BatchObservation]]:
    """The run's manifest and every successful batch whose whole interval lies inside the measurement window."""
    d = Path(run_dir)
    manifest = json.loads((d / "manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ProfileError(f"{d.name}: run is {manifest['status']} ({manifest.get('invalidation_reason')}); "
                           "only complete runs can be profiled")
    window = manifest["window"]
    dispatch, done = {}, {}
    for ev in load_events(d / "events.jsonl"):
        if ev["kind"] == "dispatch":
            dispatch[ev["batch_id"]] = ev
        elif ev["kind"] == "batch_done":
            done[ev["batch_id"]] = ev
    by_device: dict[str, list[tuple[int, int, str, int]]] = defaultdict(list)
    spans: dict[str, tuple[str, int, int, int, str]] = {}
    for bid, ev in dispatch.items():
        if bid in done:
            device = ev["worker"]["device_uuid"]
            span = (ev["t_ns"], done[bid]["t_ns"], ev["data"]["model"], ev["data"]["total_samples"])
            by_device[device].append(span)
            spans[bid] = (*span, device)
    observations = []
    for bid, (start, end, model, samples, device) in spans.items():
        if start < window["measure_start_ns"] or end > window["measure_end_ns"]:
            continue
        stages = [done[bid]["data"].get(k) for k in _STAGES]
        if any(v is None for v in stages):
            raise ProfileError(f"{d.name}: batch {bid} has no worker stage timing; cannot define service time")
        others = [o for o in by_device[device] if o[:2] != (start, end) or o[2:] != (model, samples)]
        frac, peer, peer_samples = _overlap((start, end), others)
        observations.append(BatchObservation(manifest["run_id"], bid, model, samples, start, end, sum(stages),
                                             end - start, frac, peer, peer_samples))
    return manifest, observations


def _condition(o: BatchObservation) -> tuple[str | None, int | None] | None:
    """Which partner condition an observation belongs to: (None, None) alone, (model, samples) co-run, or None when
    it only partly overlapped something and so belongs to neither."""
    if o.overlap_fraction < SOLO_OVERLAP:
        return (None, None)
    if o.overlap_fraction >= CO_RUN_OVERLAP and o.peer_model is not None:
        return (o.peer_model, o.peer_samples)
    return None


def build_records(runs: list[tuple[dict, list[BatchObservation]]], mode: str, input_placement: str,
                  stream_priority: str) -> list[ProfileRecord]:
    """One record per (victim, size, partner condition), pooled across the given runs (repeats)."""
    groups: dict[ProfileKey, dict[str, list[BatchObservation]]] = defaultdict(lambda: defaultdict(list))
    for manifest, observations in runs:
        for o in observations:
            cond = _condition(o)
            if cond is None:
                continue
            key = ProfileKey(mode, o.model_id, o.samples, cond[0], cond[1], input_placement, stream_priority)
            groups[key][o.run_id].append(o)
    records = []
    for key, per_run in sorted(groups.items(), key=lambda kv: kv[0].id()):
        usable = {rid: obs for rid, obs in per_run.items() if len(obs) >= 5}
        if not usable:
            continue
        flat = [o for obs in usable.values() for o in obs]
        p50s = [_quantile([o.service_ns for o in obs], 0.5) for obs in usable.values()]
        p95s = [_quantile([o.service_ns for o in obs], 0.95) for obs in usable.values()]
        overhead = statistics.median(o.round_trip_ns - o.service_ns for o in flat)
        busy_s = sum(o.round_trip_ns for o in flat) / NS
        overlap = statistics.median(o.overlap_fraction for o in flat)
        status = "solo" if key.partner is None else ("co_run" if overlap >= CO_RUN_OVERLAP else "serialized")
        confident = len(usable) >= MIN_REPEATS and len(flat) >= MIN_OBSERVATIONS
        records.append(ProfileRecord(
            key, len(flat), len(usable), round(statistics.median(p50s)), round(statistics.median(p95s)), min(p95s),
            max(p95s), round(overhead), sum(o.samples for o in flat) / busy_s if busy_s else 0.0, overlap, status,
            "high" if confident else "low", tuple(sorted(usable))))
    return records
