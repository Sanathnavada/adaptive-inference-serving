"""Per-phase scores of a phased scenario, recomputed from a run's raw events.

A phase is a [phase_start_s, phase_end_s) window of the scenario's critical traffic, in scenario time (zero is the measured window's start minus the warmup); the warm-up part of the
first phase is excluded because the measured window starts at the scenario's warmup. Critical miss ratio follows the run
summary's definition: of the critical requests offered in the phase (by intended time), the share that did not finish on
time (late, failed, expired, rejected or unfinished at the cutoff). Background rate is background samples that succeeded
before the cutoff per second of the phase.
With --floor LABEL it also prints the headroom of a phase-aware choice: in each phase the best fixed cap by the ADR 005 rule
(highest background rate among labels `cap<N>` whose median miss is at most the floor label's median plus 2 points), and the
background work a controller that always picked that cap would deliver against the best single fixed cap over the whole run.
With --baseline LABEL (needs --floor) it also classifies every other label against the baseline by the rules of
docs/experiments/p5_4_design.md part 3: wins, safer, loses or different operating point.
Usage: phase_scores.py SCENARIO.toml ROOT [ROOT ...] [--floor LABEL] [--baseline LABEL]  (ROOT holds runs named <scenario>__<label>__rep<n>; labels from a root named *_staged get a staged- prefix)
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from adaptive_inference_serving.config import load_scenario
from adaptive_inference_serving.observe.derive import derive_run, load_events

NS = 1_000_000_000
NAME = re.compile(r"^(?P<scenario>.+?)__(?P<label>.+?)__rep(?P<rep>\d+)$")


def phases_of(scenario) -> list[tuple[float, float]]:
    """Distinct critical phase windows in time order; traffic without phase bounds spans the whole run."""
    out = {(t.phase_start_s or 0.0, t.phase_end_s or scenario.duration_s) for t in scenario.traffic if t.traffic_class == "critical"}
    return sorted(out)


def run_phase_scores(run_dir: Path, scenario) -> list[dict]:
    summary = json.loads((run_dir / "summary.json").read_text())
    win = summary["window"]
    start_ns, cutoff_ns = win["measure_start_ns"], win["cutoff_ns"]
    t0_ns = start_ns - round(scenario.warmup_s * NS)  # scenario time zero on the run clock (the run starts with a burn-in)
    rows = derive_run(load_events(run_dir / "events.jsonl")).rows.values()
    out = []
    for a, b in phases_of(scenario):
        lo, hi = max(t0_ns + round(a * NS), start_ns), t0_ns + round(b * NS)
        if hi <= lo:
            continue
        crit = [r for r in rows if r.traffic_class == "critical" and r.deadline_ns is not None
                and lo <= (r.intended_ns if r.intended_ns is not None else r.offered_ns) < hi]
        on_time = [r for r in crit if r.state.value == "succeeded" and r.terminal_ns is not None
                   and r.terminal_ns <= cutoff_ns and r.terminal_ns <= r.deadline_ns]
        bg = [r for r in rows if r.traffic_class == "background" and r.state.value == "succeeded"
              and r.terminal_ns is not None and lo <= r.terminal_ns < min(hi, cutoff_ns)]
        out.append({"phase": f"{a:g}-{b:g}s", "requests": len(crit),
                    "miss_pct": 100 * (len(crit) - len(on_time)) / len(crit) if crit else None,
                    "bg_samples_per_s": sum(r.samples for r in bg) / ((hi - lo) / NS)})
    return out


def collect(roots: list[str], scenario) -> dict[str, dict[int, list[dict]]]:
    by_label: dict[str, dict[int, list[dict]]] = defaultdict(dict)
    for root in roots:
        staged_root = Path(root).expanduser().name.endswith("_staged")  # staged suites reuse the cap labels of the unstaged ones
        for run in sorted(Path(root).expanduser().rglob("*__rep*")):
            m = NAME.match(run.name)
            if not m or ".attempt-" in run.name or not (run / "summary.json").exists() or not (run / "events.jsonl").exists():
                continue
            if json.loads((run / "manifest.json").read_text())["status"] != "complete":
                continue
            label = f"staged-{m['label']}" if staged_root and not m["label"].startswith("staged") else m["label"]
            by_label[label][json.loads((run / "manifest.json").read_text())["seed"]] = run_phase_scores(run, scenario)
    return by_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--floor", default=None, metavar="LABEL", help="label of the critical-only runs, enables the headroom lines")
    ap.add_argument("--baseline", default=None, metavar="LABEL", help="label to compare every other policy against (needs --floor)")
    args = ap.parse_args()
    scenario = load_scenario(args.scenario)
    by_label = collect(args.roots, scenario)
    phase_names = [f"{a:g}-{b:g}s" for a, b in phases_of(scenario)]
    print(f"{'policy':16}" + "".join(f"{p:>34}" for p in phase_names))
    print(f"{'':16}" + "".join(f"{'miss % median (min to max) | bg/s':>34}" for _ in phase_names))
    for label in sorted(by_label):
        cells = []
        for i, _ in enumerate(phase_names):
            miss = [s[i]["miss_pct"] for s in by_label[label].values() if i < len(s) and s[i]["miss_pct"] is not None]
            bg = [s[i]["bg_samples_per_s"] for s in by_label[label].values() if i < len(s)]
            cells.append(f"{statistics.median(miss):.1f} ({min(miss):.1f} to {max(miss):.1f}) | {statistics.median(bg):.0f}" if miss else "n/a")
        print(f"{label:16}" + "".join(f"{c:>34}" for c in cells))
    if args.floor:
        headroom(by_label, args.floor, phases_of(scenario), scenario)
        if args.baseline:
            verdicts(by_label, args.floor, args.baseline, phases_of(scenario), scenario)


WIN_BG, SAFE_BAND, MISS_WIN, MISS_LOSE, QUIET_SLACK = 1.05, 0.05, 0.5, 1.0, 0.5


def classify(ratio: float, d_busy: float, d_quiet: float) -> str:
    """ratio: whole-run background samples over the baseline's; d_busy: busy-phase miss difference in points (policy minus
    baseline); d_quiet: the largest quiet-phase miss difference in points. Thresholds fixed in p5_4_design.md part 3."""
    if ratio >= WIN_BG and d_busy <= MISS_WIN and d_quiet <= QUIET_SLACK:
        return "wins"
    if abs(ratio - 1.0) <= SAFE_BAND and d_busy <= -MISS_WIN:
        return "safer"
    if (ratio < 1.0 - SAFE_BAND and d_busy >= 0) or d_busy >= MISS_LOSE:
        return "loses"
    return "different operating point"


def verdicts(by_label, floor_label, baseline, windows, scenario) -> None:
    seconds = [min(b, scenario.duration_s) - max(a, scenario.warmup_s) for a, b in windows]
    floor_miss = [statistics.median(s[i]["miss_pct"] for s in by_label[floor_label].values() if i < len(s)) for i in range(len(windows))]
    busy = max(range(len(windows)), key=lambda i: floor_miss[i])

    def run_total(per_phase):
        return sum(per_phase[i]["bg_samples_per_s"] * seconds[i] for i in range(len(windows)))

    base = by_label[baseline]
    print(f"\nagainst {baseline} (busy phase {windows[busy][0]:g}-{windows[busy][1]:g}s, floor {floor_miss[busy]:.1f}%), paired per seed")
    for label in sorted(by_label):
        if label in (baseline, floor_label):
            continue
        seeds = sorted(set(base) & set(by_label[label]))
        if not seeds:
            continue
        ratios = [run_total(by_label[label][s]) / run_total(base[s]) for s in seeds]
        d_busy = [by_label[label][s][busy]["miss_pct"] - base[s][busy]["miss_pct"] for s in seeds]
        d_quiet = [max(by_label[label][s][i]["miss_pct"] - base[s][i]["miss_pct"] for i in range(len(windows)) if i != busy) for s in seeds]
        r, d, q = statistics.median(ratios), statistics.median(d_busy), statistics.median(d_quiet)
        print(f"  {label:14} background x{r:.2f}, busy-phase miss {d:+.1f} points (lower in {sum(x < 0 for x in d_busy)} of {len(seeds)} seeds), "
              f"quiet-phase {q:+.1f}  ->  {classify(r, d, q)}")


def headroom(by_label, floor_label, windows, scenario) -> None:
    caps = sorted(l for l in by_label if re.fullmatch(r"cap\d+", l))
    seconds = [min(b, scenario.duration_s) - max(a, scenario.warmup_s) for a, b in windows]

    def med(label, i, key):
        vals = [s[i][key] for s in by_label[label].values() if i < len(s) and s[i][key] is not None]
        return statistics.median(vals) if vals else None

    print("\nheadroom of a phase-aware cap (medians over seeds; rule: highest background among misses <= floor + 2 points)")
    chosen, total = [], 0.0
    for i, (a, b) in enumerate(windows):
        floor = med(floor_label, i, "miss_pct")
        ok = [c for c in caps if med(c, i, "miss_pct") is not None and med(c, i, "miss_pct") <= floor + 2.0]
        best = max(ok, key=lambda c: med(c, i, "bg_samples_per_s")) if ok else min(caps, key=lambda c: med(c, i, "miss_pct"))
        chosen.append(best)
        total += med(best, i, "bg_samples_per_s") * seconds[i]
        print(f"  phase {a:g}-{b:g}s: floor miss {floor:.1f}%, best cap {best} ({med(best, i, 'bg_samples_per_s'):.0f} samples/s)")
    fixed = {c: sum(med(c, i, "bg_samples_per_s") * seconds[i] for i in range(len(windows))) for c in caps}
    for c in caps:
        ok_all = all(med(c, i, "miss_pct") <= med(floor_label, i, "miss_pct") + 2.0 for i in range(len(windows)))
        print(f"  fixed {c}: {fixed[c]:.0f} background samples over the run{'' if ok_all else '  (misses above the band in some phase)'}")
    ok_fixed = [c for c in caps if all(med(c, i, "miss_pct") <= med(floor_label, i, "miss_pct") + 2.0 for i in range(len(windows)))]
    if ok_fixed:
        top = max(ok_fixed, key=lambda c: fixed[c])
        print(f"  phase-aware choice {chosen}: {total:.0f} samples, {100 * (total / fixed[top] - 1):+.1f}% against the best fixed cap inside the band ({top})")
    else:
        print(f"  phase-aware choice {chosen}: {total:.0f} samples; no single fixed cap stays inside the band in every phase")


if __name__ == "__main__":
    main()
