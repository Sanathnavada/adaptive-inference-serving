"""Critical-only floor against deadline, from raw run directories: for each scenario the miss rate at a grid of deadlines
(computed from recorded latencies, offered time to result time) and the smallest deadline whose floor is within a limit.
Re-run it on any device to choose scenario deadlines there.

    .venv/bin/python scripts/p5_floor_report.py ~/archives/gpulab/p5_floor_2026-12-26 [--limit-percent 1.0]
"""

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

WARMUP_NS = 5_000_000_000  # the floor scenarios' warmup; requests offered earlier are not scored
GRID_MS = (25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120, 150)


def latencies_ms(run: Path) -> list[float]:
    offered, result = {}, {}
    for line in (run / "events.jsonl").read_text().splitlines():
        e = json.loads(line)
        if e["kind"] == "offered":
            offered[e["request_ids"][0]] = e["t_ns"]
        elif e["kind"] == "result":
            result[e["request_ids"][0]] = e["t_ns"]
    return [(result[r] - t) / 1e6 for r, t in offered.items() if t >= WARMUP_NS and r in result]


def main(base: Path, limit_percent: float) -> None:
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for d in sorted(glob.glob(f"{base}/*/*__*__rep*")):
        if ".attempt-" in d or json.loads((Path(d) / "manifest.json").read_text())["status"] != "complete":
            continue
        suite = Path(d).parent.name
        groups[(suite, Path(d).name.split("__")[0])].append(Path(d))
    header = "".join(f"{ms:>7}" for ms in GRID_MS)
    print(f"{'suite':20}{'scenario':16}{'runs':>5}{'requests':>9}{'p50':>7}{'p95':>7}{'p99':>7}   miss % at deadline (ms):\n{'':68}{header}")
    for (suite, scenario), runs in sorted(groups.items()):
        per_run = [latencies_ms(r) for r in runs]
        every = sorted(x for lat in per_run for x in lat)
        pct = lambda p: every[int(p * (len(every) - 1))]
        floors = [100 * sum(x > ms for x in every) / len(every) for ms in GRID_MS]
        worst = [max(100 * sum(x > ms for x in lat) / len(lat) for lat in per_run) for ms in GRID_MS]
        ok = [ms for ms, f, w in zip(GRID_MS, floors, worst) if f <= limit_percent and w <= 2 * limit_percent]
        print(f"{suite:20}{scenario:16}{len(runs):>5}{len(every):>9}{pct(.5):7.1f}{pct(.95):7.1f}{pct(.99):7.1f}   "
              + "".join(f"{f:7.1f}" for f in floors))
        print(f"{'':68}" + "".join(f"{w:7.1f}" for w in worst) + "  (worst single run)")
        print(f"{'':20}smallest grid deadline with floor <= {limit_percent}% (and every run <= {2 * limit_percent}%): "
              f"{ok[0] if ok else 'none on the grid'} ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("--limit-percent", type=float, default=1.0)
    args = ap.parse_args()
    main(args.base.expanduser(), args.limit_percent)
