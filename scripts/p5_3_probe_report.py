"""What the adaptive controller's cap decisions cost: critical misses by the cap in force when the request arrived.

For each run directory given (adaptive runs), reads the journal's `control` records to rebuild the cap over time, assigns
every critical request offered inside the measured window to the cap in force at its offer time, and prints the share of
time spent at each cap and the miss ratio of the requests that arrived while it was in force. It also separates requests
that arrived within one window length after a restore (the probe) from the rest. Usage:
  p5_3_probe_report.py RUN_DIR [RUN_DIR ...]
"""
import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path

WINDOW_S = 5.0


def analyse(run: Path) -> dict:
    manifest = json.loads((run / "manifest.json").read_text())
    start, end = manifest["window"]["measure_start_ns"], manifest["window"]["measure_end_ns"]
    changes, restores = [(0, None)], []
    offered, result = {}, {}
    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        kind = e["kind"]
        if kind == "control" and (e["data"]["changed"] or changes[-1][1] is None):
            cap = e["data"]["state"]["background_max_batch"]
            changes.append((e["t_ns"], cap))
            if e["data"]["decision"] in {"restore", "restored"}:
                restores.append(e["t_ns"])
        elif kind == "offered" and e["data"]["traffic_class"] == "critical":
            offered[e["request_ids"][0]] = (e["t_ns"], e["data"]["deadline_ns"])
        elif kind == "result" and e["request_ids"] and e["request_ids"][0] in offered:
            result[e["request_ids"][0]] = e["t_ns"]
    times = [t for t, _ in changes]
    cap_at = lambda t: changes[max(bisect.bisect_right(times, t) - 1, 0)][1]  # noqa: E731
    time_at, rows = defaultdict(float), defaultdict(lambda: [0, 0])
    edges = [max(t, start) for t, _ in changes if t < end] + [end]
    for (t0, cap), t1 in zip([(max(t, start), c) for t, c in changes if t < end], edges[1:]):
        if t1 > t0:
            time_at[cap] += (t1 - t0) / 1e9
    probe = [0, 0]
    window_ns = int(WINDOW_S * 1e9)
    for rid, (t, deadline) in offered.items():
        if not start <= t < end or deadline is None:
            continue
        missed = int(rid not in result or result[rid] > deadline)
        row = rows[cap_at(t)]
        row[0] += 1
        row[1] += missed
        if any(r <= t < r + window_ns for r in restores):
            probe[0] += 1
            probe[1] += missed
    return {"time_at": dict(time_at), "by_cap": {c: tuple(v) for c, v in rows.items()}, "probe": tuple(probe),
            "restores": len(restores)}


def main(paths: list[str]) -> None:
    for p in paths:
        r = analyse(Path(p).expanduser())
        total = sum(r["time_at"].values()) or 1.0
        print(f"{Path(p).name}: {r['restores']} restores")
        for cap in sorted(r["by_cap"], key=lambda c: (c is None, c)):
            n, miss = r["by_cap"][cap]
            print(f"  cap {cap}: {100 * r['time_at'].get(cap, 0) / total:5.1f}% of the window, {n} requests, "
                  f"{100 * miss / n if n else 0:5.1f}% missed")
        n, miss = r["probe"]
        print(f"  within {WINDOW_S:.0f} s after a restore: {n} requests, {100 * miss / n if n else 0:.1f}% missed")


if __name__ == "__main__":
    main(sys.argv[1:])
