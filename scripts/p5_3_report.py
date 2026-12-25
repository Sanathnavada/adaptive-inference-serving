"""P5.3 comparison table from raw run directories.

Walks one or more roots for runs named <scenario>__<policy label>__rep<n> (matrix layout, attempts skipped), reads each
run's manifest and summary, and prints per scenario and policy: complete runs over all runs, the critical miss ratio and
the background samples per second as median (min to max) over seeds, and the per-seed values. With --floor
scenario=percent it also applies the baseline-cap rule of docs/experiments/p5_3_design.md (highest background throughput
among labels `cap<N>` whose median miss is at most floor plus 2 points, else the lowest miss) and prints each other
policy's paired per-seed difference to that baseline. Usage:
  p5_3_report.py ROOT [ROOT ...] [--floor scenario=percent ...] [--baseline scenario=label ...]
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r"^(?P<scenario>.+?)__(?P<label>.+?)__rep(?P<rep>\d+)$")
TIE_POINTS = 2.0


def spread(values):
    if not values:
        return "n/a"
    return f"{statistics.median(values):.1f} ({min(values):.1f} to {max(values):.1f})"


def load(roots):
    cells = defaultdict(lambda: defaultdict(list))  # scenario -> label -> [row]
    for root in roots:
        for run in sorted(Path(root).expanduser().rglob("*__rep*")):
            m = NAME.match(run.name)
            if not m or ".attempt-" in run.name or not (run / "manifest.json").exists():
                continue
            manifest = json.loads((run / "manifest.json").read_text())
            row = {"seed": manifest["seed"], "status": manifest["status"], "miss": None, "bg": None, "run": run.name}
            if manifest["status"] == "complete" and (run / "summary.json").exists():
                classes = json.loads((run / "summary.json").read_text())["classes"]
                row["miss"] = 100 * classes["critical"]["miss_rate"]
                row["bg"] = classes["background"]["samples_per_s_in_window"] if "background" in classes else 0.0
            cells[m["scenario"]][m["label"]].append(row)
    return cells


def verdict(dm, db):
    """dm: per-block miss difference in points (policy minus baseline); db: per-block background difference in percent.
    The thresholds are the ones fixed in docs/experiments/p5_3_design.md before the held-out runs."""
    n = len(dm)
    med_m, med_b = statistics.median(dm), statistics.median(db)
    if all(b >= -1.0 for b in db) and sum(d < 0 for d in dm) > n / 2 and all(d <= 0.5 for d in dm):
        return "wins on safety"
    if med_b >= 5.0 and med_m <= 1.0:
        return "wins on throughput"
    if (med_m > 1.0 and med_b < 5.0) or (med_b < -5.0 and not med_m < 0):
        return "loses"
    if med_b < -5.0:
        return "different operating point: less background work for fewer misses"
    return "no clear difference"


def pick_baseline(rows_by_label, floor_percent):
    caps = {label: [r for r in rows if r["status"] == "complete"] for label, rows in rows_by_label.items()
            if re.fullmatch(r"cap\d+", label)}
    caps = {label: rows for label, rows in caps.items() if rows}
    if not caps:
        return None, "no cap runs"
    med = {label: (statistics.median(r["miss"] for r in rows), statistics.median(r["bg"] for r in rows))
           for label, rows in caps.items()}
    ok = [label for label, (miss, _bg) in med.items() if miss <= floor_percent + TIE_POINTS]
    if ok:
        return max(ok, key=lambda label: med[label][1]), f"highest background among misses <= floor {floor_percent:.1f} + {TIE_POINTS:.0f}"
    return min(med, key=lambda label: med[label][0]), "none within the floor band: lowest miss"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--floor", action="append", default=[], metavar="scenario=percent")
    ap.add_argument("--baseline", action="append", default=[], metavar="scenario=label")
    ap.add_argument("--verdict", action="store_true", help="classify each policy against the baseline by the rules fixed in docs/experiments/p5_3_design.md")
    args = ap.parse_args()
    floors = {k: float(v) for k, v in (x.split("=") for x in args.floor)}
    fixed = dict(x.split("=") for x in args.baseline)
    cells = load(args.roots)
    for scenario in sorted(cells):
        labels = cells[scenario]
        print(f"\n## {scenario}")
        print(f"{'policy':20}{'ok/n':>6}  {'critical miss % median (min to max)':38}{'background samples/s':30}per-seed miss %")
        for label in sorted(labels):
            rows = labels[label]
            ok = [r for r in rows if r["status"] == "complete"]
            print(f"{label:20}{len(ok):>3}/{len(rows):<3} {spread([r['miss'] for r in ok]):38}{spread([r['bg'] for r in ok]):30}"
                  f"{[(r['seed'], round(r['miss'], 1)) for r in sorted(ok, key=lambda r: r['seed'])]}")
        if scenario in fixed:
            base, why = fixed[scenario], "given"
        elif scenario in floors:
            base, why = pick_baseline(labels, floors[scenario])
        else:
            continue
        print(f"baseline cap: {base} ({why})")
        if base not in labels:
            continue
        base_by_seed = {r["seed"]: r for r in labels[base] if r["status"] == "complete"}
        for label in sorted(labels):
            if label == base:
                continue
            pairs = [(r, base_by_seed[r["seed"]]) for r in labels[label] if r["status"] == "complete" and r["seed"] in base_by_seed]
            if not pairs:
                continue
            dm = [a["miss"] - b["miss"] for a, b in pairs]
            db = [100 * (a["bg"] - b["bg"]) / b["bg"] if b["bg"] else 0.0 for a, b in pairs]
            print(f"  {label:18} vs {base}: miss {statistics.median(dm):+.1f} points (lower in {sum(d < 0 for d in dm)} of {len(dm)} seeds), "
                  f"background {statistics.median(db):+.1f}% (more in {sum(d > 0 for d in db)} of {len(db)} seeds)")
            if args.verdict:
                print(f"    verdict: {verdict(dm, db)}")


if __name__ == "__main__":
    main()
