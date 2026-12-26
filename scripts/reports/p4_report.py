"""Summarize the P4 held-out evaluation from raw run directories: per policy medians with min to max over seeds, and a
split of critical misses by whether the critical batch ran beside a background batch and how long it queued.

    .venv/bin/python scripts/reports/p4_report.py ~/archives/gpulab/p4_eval_2026-12-25
"""

import glob
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

WARMUP_NS = 5_000_000_000  # the scenario's warmup; requests offered earlier are not scored
ROWS = [  # (mode, suite directory, policy, label)
    ("streams", "p4_eval_streams", "uncontrolled", "uncontrolled"),
    ("streams", "p4_eval_streams", "static_gate", "gate, background batch 8"),
    ("streams", "p4_eval_streams_bgcap4", "static_gate", "gate, background batch 4"),
    ("streams", "p4_eval_streams", "interference", "interference"),
    ("contexts", "p4_eval_contexts", "uncontrolled", "uncontrolled"),
    ("contexts", "p4_eval_contexts", "static_gate", "gate, background batch 8"),
    ("contexts", "p4_eval_contexts_bgcap4", "static_gate", "gate, background batch 4"),
    ("contexts", "p4_eval_contexts", "interference", "interference"),
]


def run_dirs(base: Path, suite: str, policy: str) -> list[Path]:
    found = sorted(Path(p) for p in glob.glob(f"{base}/{suite}/p4_units2__{policy}__rep*") if ".attempt-" not in p)
    return [d for d in found if json.loads((d / "manifest.json").read_text())["status"] == "complete"]


def spread(values: list[float]) -> str:
    v = sorted(values)
    return f"{statistics.median(v):6.1f} ({v[0]:.1f} to {v[-1]:.1f})"


def critical_requests(run: Path) -> list[dict]:
    """One row per scored critical request: ran beside a background batch or not, queue wait, deadline miss."""
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    offered, dispatched, batch_class, done, result = {}, {}, {}, {}, {}
    for e in events:
        kind = e["kind"]
        if kind == "offered":
            offered[e["request_ids"][0]] = (e["t_ns"], e["data"]["deadline_ns"])
        elif kind == "dispatch":
            dispatched[e["batch_id"]] = e["t_ns"]
            batch_class[e["batch_id"]] = (e["data"]["class"], e["request_ids"])
        elif kind == "batch_done":
            done[e["batch_id"]] = e["t_ns"]
        elif kind == "result":
            result[e["request_ids"][0]] = e["t_ns"]
    background = [(dispatched[b], done[b]) for b, (c, _) in batch_class.items() if c == "background" and b in done]
    rows = []
    for batch, (traffic_class, request_ids) in batch_class.items():
        if traffic_class != "critical" or batch not in done:
            continue
        start, end = dispatched[batch], done[batch]
        beside = any(s < end and e > start for s, e in background)
        for rid in request_ids:
            offered_ns, deadline_ns = offered[rid]
            if offered_ns < WARMUP_NS:
                continue
            finished = result.get(rid, end)
            rows.append({"beside": beside, "wait_ms": (start - offered_ns) / 1e6,
                         "miss": deadline_ns is not None and finished > deadline_ns})
    return rows


def main(base: Path) -> None:
    print(f"{'mode':9}{'policy':27}{'n':>2}  {'critical miss % (min to max)':32}{'critical p95 ms':26}background samples/s")
    summaries: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for mode, suite, policy, label in ROWS:
        runs = run_dirs(base, suite, policy)
        classes = [json.loads((r / "summary.json").read_text())["classes"] for r in runs]
        summaries[(mode, label)] = classes
        print(f"{mode:9}{label:27}{len(runs):>2}  {spread([100 * c['critical']['miss_rate'] for c in classes]):32}"
              f"{spread([c['critical']['latency_ms']['p95'] for c in classes]):26}"
              f"{spread([c['background']['samples_per_s_in_window'] for c in classes])}")
    print("\nCritical requests split by whether their batch ran beside a background batch (all seeds pooled):")
    for mode, suite, policy, label in ROWS:
        if policy == "uncontrolled":
            continue
        rows = [x for r in run_dirs(base, suite, policy) for x in critical_requests(r)]
        for beside in (False, True):
            part = [x for x in rows if x["beside"] == beside]
            if part:
                waits = sorted(x["wait_ms"] for x in part)
                print(f"  {mode:9}{label:27}{'beside background' if beside else 'no background   '} "
                      f"{100 * len(part) / len(rows):3.0f}% of requests, miss {100 * sum(x['miss'] for x in part) / len(part):5.1f}%, "
                      f"queue wait median {statistics.median(waits):5.1f} ms, p95 {waits[int(0.95 * (len(waits) - 1))]:5.1f} ms")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).expanduser())
