"""Outcome accounting and metrics, computed from a DerivedRun. Closed accounting: every offered request
lands in exactly one bucket, and nothing is imputed for unfinished or failed work."""

import math
from dataclasses import dataclass

from gpulab.observe.derive import DerivedRun, RequestRow
from gpulab.types import RequestState

S = RequestState
NS = 1_000_000_000
SUMMARY_SCHEMA = 1


@dataclass(frozen=True)
class Window:
    """Offered cohort is [measure_start_ns, measure_end_ns) by offer time. Results after cutoff_ns do not count."""
    measure_start_ns: int
    measure_end_ns: int
    cutoff_ns: int


def quantile(sorted_vals: list[float], q: float) -> float | None:
    """Nearest-rank quantile; None for an empty sample."""
    if not sorted_vals:
        return None
    return sorted_vals[max(0, math.ceil(q * len(sorted_vals)) - 1)]


def _latency_ms(r: RequestRow) -> float:
    start = r.intended_ns if r.intended_ns is not None else r.offered_ns
    return (r.terminal_ns - start) / 1e6


def _effective_state(r: RequestRow, cutoff_ns: int) -> str:
    """Outcome as seen at the reporting cutoff. A terminal event after the cutoff is unfinished."""
    if r.state not in {S.SUCCEEDED, S.FAILED, S.EXPIRED, S.CANCELED, S.REJECTED}:
        return "unfinished"
    if r.terminal_ns is not None and r.terminal_ns > cutoff_ns:
        return "unfinished"
    return r.state.value


def _summarize_group(rows: list[RequestRow], w: Window) -> dict:
    seconds = (w.measure_end_ns - w.measure_start_ns) / NS
    eff = [(r, _effective_state(r, w.cutoff_ns)) for r in rows]
    counts = {k: 0 for k in ("rejected", "expired", "canceled", "failed", "succeeded", "unfinished")}
    for _, s in eff:
        counts[s] += 1
    succeeded = [r for r, s in eff if s == "succeeded"]
    with_deadline = [r for r in rows if r.deadline_ns is not None]
    on_time = [r for r in succeeded if r.deadline_ns is not None and r.terminal_ns <= r.deadline_ns]
    late = [r for r in succeeded if r.deadline_ns is not None and r.terminal_ns > r.deadline_ns]
    lat = sorted(_latency_ms(r) for r in succeeded)
    in_window = [r for r in succeeded if r.terminal_ns < w.measure_end_ns]
    out = {
        "offered": len(rows), **counts,
        "offered_with_deadline": len(with_deadline), "on_time": len(on_time), "late": len(late),
        "succeeded_no_deadline": len(succeeded) - len(on_time) - len(late),
        "misses": len(with_deadline) - len(on_time),
        "miss_rate": (len(with_deadline) - len(on_time)) / len(with_deadline) if with_deadline else None,
        "on_time_goodput_per_s": len(on_time) / seconds,
        "completed_in_window": len(in_window), "completed_in_drain": len(succeeded) - len(in_window),
        "latency_ms": {"n": len(lat), "p50": quantile(lat, 0.50), "p95": quantile(lat, 0.95),
                       "p99": quantile(lat, 0.99)},
        "samples_succeeded_in_window": sum(r.samples for r in in_window),
        "samples_per_s_in_window": sum(r.samples for r in in_window) / seconds,
        "samples_succeeded_in_drain": sum(r.samples for r in succeeded) - sum(r.samples for r in in_window),
    }
    total = sum(counts.values())
    if total != out["offered"] or out["on_time"] + out["late"] + out["succeeded_no_deadline"] != counts["succeeded"]:
        raise AssertionError("accounting does not close")
    return out


def summarize(run: DerivedRun, w: Window, execution_kind: str) -> dict:
    cohort = [r for r in run.rows.values()
              if w.measure_start_ns <= (r.intended_ns if r.intended_ns is not None else r.offered_ns) < w.measure_end_ns]
    cohort.sort(key=lambda r: r.request_id)
    groups = {"all": cohort}
    for cls in sorted({r.traffic_class for r in cohort}):
        groups[cls] = [r for r in cohort if r.traffic_class == cls]
    return {
        "schema_version": SUMMARY_SCHEMA, "run_id": run.run_id, "execution_kind": execution_kind,
        "window": {"measure_start_ns": w.measure_start_ns, "measure_end_ns": w.measure_end_ns,
                   "cutoff_ns": w.cutoff_ns},
        "offered_total_in_run": len(run.rows), "offered_outside_window": len(run.rows) - len(cohort),
        "classes": {name: _summarize_group(rows, w) for name, rows in groups.items()},
    }
