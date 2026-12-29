"""Outcome accounting and metrics, computed from a DerivedRun. Closed accounting: every offered request
lands in exactly one bucket, and nothing is imputed for unfinished or failed work."""

import math
from dataclasses import dataclass

from adaptive_inference_serving.observe.derive import DerivedRun, RequestRow
from adaptive_inference_serving.types import RequestState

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


def service_drift(run: DerivedRun, w: Window, window_ns: int = 5 * NS, min_per_window: int = 8,
                  limit_ratio: float = 1.25) -> dict:
    """Did the device itself change speed during the run? Only critical batches that ran with no other batch on the
    same device are used ("clean" batches), because their service time depends on the device and not on what the
    policy chose to run beside them: with background work co-running, healthy runs already vary by up to 1.7 times
    between windows. Clean batches are grouped by dispatch time into `window_ns` windows; the ratio is the largest
    window median over the smallest. Healthy runs stayed within 1.12 and a run that lost speed mid-run reached 1.45
    (P4 and P5.0 data, `docs/experiments/p5_scenario_calibration.md`), so a ratio above `limit_ratio` invalidates the
    run's timing. Windows with fewer than `min_per_window` clean batches are skipped; fewer than three usable windows
    leave the ratio unknown, which never invalidates a run."""
    spans: dict[str | None, list[tuple[int, int, str]]] = {}
    for batch_id, b in run.batches.items():
        rows = [run.rows[r] for r in b["request_ids"] if r in run.rows]
        if not rows or any(r.state is not S.SUCCEEDED or r.terminal_ns is None for r in rows):
            continue
        device = (b.get("worker") or {}).get("device_uuid")
        spans.setdefault(device, []).append((b["dispatch_ns"], max(r.terminal_ns for r in rows), batch_id))
    by_window: dict[int, list[float]] = {}
    for items in spans.values():
        items.sort()
        latest_end = 0
        for i, (start, end, batch_id) in enumerate(items):
            alone = latest_end <= start and (i + 1 == len(items) or items[i + 1][0] >= end)
            latest_end = max(latest_end, end)
            first = run.rows[run.batches[batch_id]["request_ids"][0]]
            if alone and first.traffic_class == "critical" and w.measure_start_ns <= start < w.measure_end_ns \
                    and end <= w.cutoff_ns:
                by_window.setdefault((start - w.measure_start_ns) // window_ns, []).append((end - start) / 1e6)
    medians = [(k, quantile(sorted(v), 0.5), len(v)) for k, v in sorted(by_window.items()) if len(v) >= min_per_window]
    out = {"window_s": window_ns / NS, "usable_windows": len(medians), "limit_ratio": limit_ratio,
           "smallest_ms": None, "largest_ms": None, "ratio": None, "exceeded": False,
           "window_medians_ms": [round(m, 2) for _, m, _ in medians]}
    if len(medians) >= 3:
        low, high = min(m for _, m, _ in medians), max(m for _, m, _ in medians)
        out.update(smallest_ms=round(low, 2), largest_ms=round(high, 2), ratio=round(high / low, 3),
                   exceeded=high > limit_ratio * low)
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
