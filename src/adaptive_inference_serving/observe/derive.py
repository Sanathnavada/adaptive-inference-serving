"""Rebuild per-request outcomes from events.jsonl alone, independent of the controller that wrote it.

Event kinds (schema v1): offered, admitted, rejected, dispatch, result, expired, canceled, abandoned, cutoff.
Replay enforces the shared lifecycle table in adaptive_inference_serving.types and collects every violation instead of stopping."""

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from adaptive_inference_serving.types import TERMINAL_STATES, TRANSITIONS, RequestState

S = RequestState
_KIND_TO_STATE = {"admitted": S.QUEUED, "rejected": S.REJECTED, "dispatch": S.DISPATCHED, "expired": S.EXPIRED,
                  "canceled": S.CANCELED}


@dataclass(slots=True)
class RequestRow:
    request_id: str
    model_id: str
    traffic_class: str
    samples: int
    intended_ns: int | None
    offered_ns: int
    deadline_ns: int | None
    state: RequestState = S.OFFERED
    admitted_ns: int | None = None
    dispatch_ns: int | None = None
    batch_id: str | None = None
    terminal_ns: int | None = None
    error_code: str | None = None
    abandoned: bool = False

    @property
    def deadline_met(self) -> bool | None:
        if self.state is S.SUCCEEDED and self.deadline_ns is not None and self.terminal_ns is not None:
            return self.terminal_ns <= self.deadline_ns
        return None


@dataclass(slots=True)
class DerivedRun:
    run_id: str | None
    rows: dict[str, RequestRow] = field(default_factory=dict)
    batches: dict[str, dict] = field(default_factory=dict)
    cutoff_ns: int | None = None
    problems: list[str] = field(default_factory=list)


def load_events(path: str | Path) -> list[dict]:
    """Read the journal and any rotated segments (`events.0001.jsonl`, ...) in order."""
    path = Path(path)
    out: list[dict] = []
    for p in [path, *sorted(path.parent.glob(f"{path.stem}.[0-9][0-9][0-9][0-9]{path.suffix}"))]:
        with open(p, encoding="utf-8") as f:
            out.extend(json.loads(line) for line in f if line.strip())
    return out


def derive_run(events: list[dict]) -> DerivedRun:
    run = DerivedRun(run_id=events[0]["run_id"] if events else None)
    bad = run.problems.append
    for n, ev in enumerate(events):
        if ev.get("schema_version") != 1:
            bad(f"event {n}: unsupported schema_version {ev.get('schema_version')}")
        if ev.get("seq") != n:
            bad(f"event {n}: seq {ev.get('seq')} is not contiguous")
        if ev.get("run_id") != run.run_id:
            bad(f"event {n}: run_id {ev.get('run_id')} differs from {run.run_id}")
        kind, t, ids = ev["kind"], ev["t_ns"], ev["request_ids"]
        if not isinstance(t, int) or t < 0:
            bad(f"event {n}: invalid t_ns {t!r}")
            continue
        if kind == "cutoff":
            run.cutoff_ns = t
            continue
        if kind == "offered":
            (rid,) = ids
            if rid in run.rows:
                bad(f"{rid}: duplicate offered")
                continue
            d = ev["data"]
            run.rows[rid] = RequestRow(rid, d["model_id"], d["traffic_class"], d["samples"], d["intended_ns"], t,
                                       d["deadline_ns"])
            continue
        if kind == "dispatch":
            run.batches[ev["batch_id"]] = {"request_ids": list(ids), "dispatch_ns": t, "worker": ev.get("worker"),
                                           "decision_id": ev.get("decision_id")}
        for rid in ids:
            row = run.rows.get(rid)
            if row is None:
                bad(f"{rid}: {kind} before offered")
                continue
            if kind == "abandoned":
                row.abandoned = True
                continue
            if kind == "result":
                to = S.SUCCEEDED if ev["data"]["status"] == "succeeded" else S.FAILED
                if row.batch_id != ev["batch_id"]:
                    bad(f"{rid}: result for batch {ev['batch_id']} but dispatched in {row.batch_id}")
                row.error_code = ev["data"].get("error_code")
            elif kind in _KIND_TO_STATE:
                to = _KIND_TO_STATE[kind]
                row.error_code = (ev["data"] or {}).get("reason", row.error_code)
            else:
                bad(f"{rid}: unknown event kind {kind!r}")
                continue
            if to not in TRANSITIONS.get(row.state, frozenset()):
                bad(f"{rid}: illegal {row.state} -> {to} at seq {n}")
                continue
            prev = max(x for x in (row.offered_ns, row.admitted_ns, row.dispatch_ns) if x is not None)
            if t < prev:
                bad(f"{rid}: {kind} at {t} precedes earlier event at {prev}")
            row.state = to
            if to is S.QUEUED:
                row.admitted_ns = t
            elif to is S.DISPATCHED:
                row.dispatch_ns, row.batch_id = t, ev["batch_id"]
            if to in TERMINAL_STATES:
                row.terminal_ns = t
    return run


REQUEST_COLUMNS = ("request_id", "model_id", "traffic_class", "samples", "state", "error_code", "intended_ns", "offered_ns",
                   "admitted_ns", "dispatch_ns", "terminal_ns", "deadline_ns", "deadline_met", "latency_ms", "queue_ms",
                   "service_ms", "batch_id", "abandoned")
BATCH_COLUMNS = ("batch_id", "decision_id", "dispatch_ns", "done_ns", "device_uuid", "slot_id", "model_id", "traffic_class",
                 "total_samples", "request_count", "assemble_ns", "launch_ns", "gpu_wait_ns", "extract_ns",
                 "cuda_forward_ms", "cuda_h2d_ms", "stages", "hold_ms", "forced_releases", "error_code")
DECISION_COLUMNS = ("decision_id", "batch_id", "t_ns", "policy", "reason", "flush", "considered_count", "considered")


def _ms(a: int | None, b: int | None) -> float | None:
    return None if a is None or b is None else round((b - a) / 1e6, 4)


def request_table(run: DerivedRun) -> list[dict]:
    out = []
    for r in sorted(run.rows.values(), key=lambda x: (x.offered_ns, x.request_id)):
        start = r.intended_ns if r.intended_ns is not None else r.offered_ns
        out.append({"request_id": r.request_id, "model_id": r.model_id, "traffic_class": r.traffic_class,
                    "samples": r.samples, "state": r.state.value, "error_code": r.error_code, "intended_ns": r.intended_ns,
                    "offered_ns": r.offered_ns, "admitted_ns": r.admitted_ns, "dispatch_ns": r.dispatch_ns,
                    "terminal_ns": r.terminal_ns, "deadline_ns": r.deadline_ns, "deadline_met": r.deadline_met,
                    "latency_ms": _ms(start, r.terminal_ns), "queue_ms": _ms(r.admitted_ns, r.dispatch_ns),
                    "service_ms": _ms(r.dispatch_ns, r.terminal_ns), "batch_id": r.batch_id, "abandoned": r.abandoned})
    return out


def batch_and_decision_tables(events: list[dict]) -> tuple[list[dict], list[dict]]:
    """One row per dispatched batch (placement, size, worker-side stage durations, error) and per scheduling decision."""
    batches: dict[str, dict] = {}
    decisions: list[dict] = []
    for ev in events:
        bid, kind, d = ev["batch_id"], ev["kind"], ev["data"] or {}
        if kind == "dispatch":
            w = ev.get("worker") or {}
            batches[bid] = {"batch_id": bid, "decision_id": ev["decision_id"], "dispatch_ns": ev["t_ns"],
                            "device_uuid": w.get("device_uuid"), "slot_id": w.get("slot_id"), "model_id": d.get("model"),
                            "traffic_class": d.get("class"), "total_samples": d.get("total_samples"),
                            "request_count": len(ev["request_ids"])}
            considered = d.get("considered") or []
            decisions.append({"decision_id": ev["decision_id"], "batch_id": bid, "t_ns": ev["t_ns"],
                              "policy": d.get("policy"), "reason": d.get("reason"), "flush": d.get("flush"),
                              "considered_count": len(considered), "considered": " | ".join(considered)})
        elif kind == "batch_done" and bid in batches:
            batches[bid].update(done_ns=ev["t_ns"], **{k: d.get(k) for k in (
                "assemble_ns", "launch_ns", "gpu_wait_ns", "extract_ns", "cuda_forward_ms", "cuda_h2d_ms", "stages",
                "hold_ms", "forced_releases")})
        elif kind == "batch_error" and bid in batches:
            batches[bid]["error_code"] = d.get("code")
    return list(batches.values()), decisions


def export_views(run_dir: str | Path) -> list[Path]:
    """Write `views/requests.csv`, `batches.csv` and `decisions.csv` next to the run's raw files. They are derived
    from events.jsonl alone, are not part of the manifest, and can be regenerated at any time."""
    d = Path(run_dir)
    events = load_events(d / "events.jsonl")
    batches, decisions = batch_and_decision_tables(events)
    tables = {"requests.csv": (REQUEST_COLUMNS, request_table(derive_run(events))),
              "batches.csv": (BATCH_COLUMNS, batches), "decisions.csv": (DECISION_COLUMNS, decisions)}
    (d / "views").mkdir(exist_ok=True)
    out = []
    for name, (columns, rows) in tables.items():
        path = d / "views" / name
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="raise")
            w.writeheader()
            w.writerows(rows)
        out.append(path)
    return out
