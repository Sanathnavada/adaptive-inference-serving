"""Rebuild per-request outcomes from events.jsonl alone, independent of the controller that wrote it.

Event kinds (schema v1): offered, admitted, rejected, dispatch, result, expired, canceled, abandoned, cutoff.
Replay enforces the shared lifecycle table in gpulab.types and collects every violation instead of stopping."""

import json
from dataclasses import dataclass, field
from pathlib import Path

from gpulab.types import TERMINAL_STATES, TRANSITIONS, RequestState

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
