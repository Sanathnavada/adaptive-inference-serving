"""Recompute a run from its raw files and compare with what was written. Fails on any inconsistency."""

import json
from pathlib import Path

from adaptive_inference_serving.bench.accounting import Window, summarize
from adaptive_inference_serving.bench.trace import read_trace
from adaptive_inference_serving.config import canonical_json
from adaptive_inference_serving.observe.derive import derive_run, load_events
from adaptive_inference_serving.observe.manifest import sha256_file


def validate_run(run_dir: str | Path) -> list[str]:
    d = Path(run_dir)
    problems: list[str] = []
    try:
        manifest = json.loads((d / "manifest.json").read_text())
        events = load_events(d / "events.jsonl")
        trace = read_trace(d / "workload.jsonl")
    except (OSError, ValueError) as exc:
        return [f"cannot read run files: {exc}"]
    if manifest["status"] != "complete":
        problems.append(f"manifest status is {manifest['status']!r}: {manifest.get('invalidation_reason')}")
    for name, digest in manifest["artifacts"].items():
        if not (d / name).exists() or sha256_file(d / name) != digest:
            problems.append(f"artifact {name} missing or checksum mismatch")
    run = derive_run(events)
    problems += run.problems
    if run.run_id != manifest["run_id"]:
        problems.append("events run_id differs from manifest run_id")
    offered = set(run.rows)
    closed = {i for i in offered if i.startswith("cl-")}  # offered by closed-loop streams, not in the workload file
    offered -= closed
    planned = {a.request_id for a in trace}
    interrupted = (manifest.get("quality") or {}).get("interrupted_by")
    if interrupted:  # an interrupted run offered a prefix of the planned arrivals, never anything else
        if not offered <= planned:
            problems.append(f"offered ids not in the workload: {sorted(offered - planned)[:5]}")
    elif offered != planned:
        problems.append(f"offered ids differ from workload: missing {sorted(planned - offered)[:5]}, "
                        f"extra {sorted(offered - planned)[:5]}")
    t0 = manifest["window"]["t0_ns"]
    # A direct run records the planned intended time exactly. An HTTP run records it minus nothing but transit: the
    # server subtracts the client's reported send lag from its own clock, so it may trail the plan by up to the tolerance.
    tolerance_ns = round(manifest.get("anchor_tolerance_ms", 0.0) * 1e6)
    for a in trace:
        row = run.rows.get(a.request_id)
        if row is None:
            continue
        drift = row.intended_ns - (t0 + a.offset_ns)
        off_plan = not 0 <= drift <= tolerance_ns if tolerance_ns else drift != 0
        if off_plan:
            problems.append(f"{a.request_id}: intended_ns is {drift / 1e6:.3f} ms from the workload offset "
                            f"(allowed 0 to {tolerance_ns / 1e6:.0f} ms)")
        want = None if a.deadline_ms is None else row.intended_ns + round(a.deadline_ms * 1e6)
        if row.deadline_ns != want:
            problems.append(f"{a.request_id}: deadline_ns does not match intended + deadline_ms")
    for rid in closed:
        if run.rows[rid].deadline_ns is not None:
            problems.append(f"{rid}: closed-loop requests carry no deadline")
    if run.cutoff_ns is None:
        problems.append("no cutoff event")
    w = manifest["window"]
    summary = summarize(run, Window(w["measure_start_ns"], w["measure_end_ns"], w["cutoff_ns"]),
                        manifest["execution_kind"])
    try:
        written = json.loads((d / "summary.json").read_text())
    except (OSError, ValueError):
        written = None
    if written is not None and written.pop("quality", None) != manifest.get("quality"):
        problems.append("summary.json quality block differs from the manifest")  # quality comes from the live runner
    if written is None or canonical_json(written) != canonical_json(summary):
        problems.append("summary.json does not match the summary recomputed from events.jsonl")
    return problems
