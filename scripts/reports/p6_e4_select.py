"""Applies the E4 decision rules of docs/experiments/p6_e4_design.md to a finished calibration and writes the held-out suite. No judgement in the loop: the
baseline cap is `pick_baseline` from p5_3_report.py (highest background throughput among caps whose median miss is within the floor plus 2 points, else the lowest miss),
the floor is the median critical miss ratio of the critical-only runs, and the adaptive controller's floor is that rounded up to the next half point and its tolerated excess is 0.02 (the P5.3 setting).

    .venv/bin/python scripts/reports/p6_e4_select.py --mode streams --cal DIR --floor DIR --out configs/suites/p6_e4_eval_streams.toml
"""

import argparse
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from p5_3_report import load, pick_baseline  # noqa: E402

CONFIGS = {"streams": "dual_large", "contexts": "dual_large_contexts"}


def median_miss(root: str) -> float:
    rows = [r for by_label in load([root]).values() for rows in by_label.values() for r in rows if r["status"] == "complete"]
    if not rows:
        raise SystemExit(f"no complete runs under {root}")
    return statistics.median(r["miss"] for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=sorted(CONFIGS), required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--floor", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenario", default="p6_dual_r240_d50")
    ap.add_argument("--seed-base", type=int, default=18000)
    ap.add_argument("--tag", default="", help="suite name suffix, for example _phased")
    args = ap.parse_args()
    floor = median_miss(args.floor)
    cells = load([args.cal])
    scenario = args.scenario
    if scenario not in cells:
        raise SystemExit(f"{args.cal}: no runs of {scenario}")
    cap, why = pick_baseline(cells[scenario], floor)
    if cap is None:
        raise SystemExit(f"{args.cal}: {why}")
    floor_ratio = math.ceil(floor / 0.5) * 0.5 / 100 or 0.005  # next half point, never zero
    target_ratio = 0.02  # misses tolerated above the floor, the P5.3 setting
    cap_value = int(cap[3:])
    text = f'''# P6 E4 held-out comparison on two RTX 3090 ({args.mode}): routing policies, the calibration-chosen fixed cap and the adaptive controller. Seeds {args.seed_base} to {args.seed_base + 4} are disjoint from
# calibration (17000+). Written by scripts/reports/p6_e4_select.py from the calibration: floor {floor:.2f}% critical miss, baseline {cap} ({why}).
name = "p6_e4_eval{args.tag}_{args.mode}"
config = "configs/{CONFIGS[args.mode]}.toml"
expect_mode = "{args.mode}"
scenarios = ["configs/scenarios/{scenario}.toml"]
repetitions = 5
seed_base = {args.seed_base}
cooldown_s = 4.0

[[policies]]
name = "round_robin"

[[policies]]
name = "least_work"

[[policies]]
name = "uncontrolled"

[[policies]]
name = "controlled_gate"
label = "{cap}"

[policies.control]
cap = {cap_value}
cap_ladder = [4, 8, 16]

[[policies]]
name = "adaptive"
label = "adaptive"

[policies.control]
cap_ladder = [4, 8, 16]
floor_miss_ratio = {floor_ratio:.3f}
target_miss_ratio = {target_ratio:.3f}
'''
    Path(args.out).write_text(text)
    print(f"{args.mode}: floor {floor:.2f}%, baseline {cap} ({why}), adaptive floor {floor_ratio:.3f} target {target_ratio:.3f} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
