"""P5.4 comparison of staged background execution against the plain strict gate, from raw run directories.

Reads the suite folders written by `adaptive-inference-serving matrix` for configs/suites/p5_4_eval_*.toml (the folder name ends in
_unstaged, _staged or _floor) and applies the rules fixed in docs/experiments/p5_4_design.md before the runs:
for each cap, staged against unstaged on the same seeds, classified as helps, trades, no effect, hurts or mixed.
Usage: p5_4_report.py ROOT   (ROOT holds the six suite folders)
"""
import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r"^(?P<scenario>.+?)__(?P<label>.+?)__rep(?P<rep>\d+)$")
MISS_DELTA = 0.3  # points of critical miss ratio
BG_KEEP = 0.95  # background samples per second, staged over unstaged
BG_HURT = 0.8
TRADE_MISS_SLACK = 0.1
TRADE_BG_GAIN = 1.05


def classify(d: float, r: float) -> str:
    """d: change in median critical miss ratio in points (staged minus unstaged); r: staged over unstaged median background rate."""
    if d <= -MISS_DELTA and r >= BG_KEEP:
        return "helps"
    if d <= -MISS_DELTA:
        return "trades"
    if d >= MISS_DELTA or r < BG_HURT:
        return "hurts"
    if abs(d) < MISS_DELTA and r >= BG_KEEP:
        return "no effect"
    return "mixed"


def trade_beats_lower_cap(staged_miss: float, staged_bg: float, lower_miss: float, lower_bg: float) -> bool:
    return staged_miss <= lower_miss + TRADE_MISS_SLACK and staged_bg >= TRADE_BG_GAIN * lower_bg


def load_suite(folder: Path) -> dict[str, dict[str, list[dict]]]:
    cells: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for run in sorted(folder.rglob("*__rep*")):
        m = NAME.match(run.name)
        if not m or ".attempt-" in run.name or not (run / "manifest.json").exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text())
        row = {"seed": manifest["seed"], "status": manifest["status"], "miss": None, "bg": None, "staged": None}
        if manifest["status"] == "complete" and (run / "summary.json").exists():
            classes = json.loads((run / "summary.json").read_text())["classes"]
            row["miss"] = 100 * classes["critical"]["miss_rate"]
            row["bg"] = classes["background"]["samples_per_s_in_window"] if "background" in classes else 0.0
            row["staged"] = staged_stats(run / "events.jsonl")
        cells[m["scenario"]][m["label"]].append(row)
    return cells


def staged_stats(events: Path) -> dict:
    batches = held = forced = 0
    hold_ms = 0.0
    holds_on = 0
    if not events.exists():
        return {"batches": 0, "mean_hold_ms": 0.0, "forced": 0, "hold_messages": 0}
    for line in events.read_text().splitlines():
        if '"batch_done"' in line:
            data = json.loads(line)["data"]
            if data.get("stages", 1) > 1:
                batches += 1
                hold_ms += data.get("hold_ms", 0.0)
                held += data.get("hold_ms", 0.0) > 0
                forced += data.get("forced_releases", 0)
        elif '"kind": "hold"' in line or '"kind":"hold"' in line:
            holds_on += json.loads(line)["data"]["hold"]
    return {"batches": batches, "held_batches": held, "mean_hold_ms": hold_ms / batches if batches else 0.0, "forced": forced,
            "hold_messages": holds_on}


def spread(values: list[float]) -> str:
    return "n/a" if not values else f"{statistics.median(values):.1f} ({min(values):.1f} to {max(values):.1f})"


def ok_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["status"] == "complete"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()
    root = Path(args.root).expanduser()
    suites = {p.name: load_suite(p) for p in sorted(root.iterdir()) if p.is_dir()}
    for scen in ("phased", "steady"):
        parts = {k: next((v for n, v in suites.items() if n.endswith(f"{scen}_{k}")), None) for k in ("unstaged", "staged", "floor")}
        if not parts["unstaged"] or not parts["staged"]:
            print(f"\n## {scen}: suites missing")
            continue
        scenario = next(iter(parts["unstaged"]))
        print(f"\n## {scenario}")
        print(f"{'policy':18}{'ok/n':>6}  {'critical miss % median (min to max)':38}{'background samples/s':26}per-seed miss %")
        table = {}
        if parts["floor"]:
            frows = next(iter(parts["floor"].values()))["critical-only"]
            print(f"{'critical-only':18}{len(ok_rows(frows)):>3}/{len(frows):<3} {spread([r['miss'] for r in ok_rows(frows)]):38}{'0':26}"
                  f"{[(r['seed'], round(r['miss'], 1)) for r in sorted(ok_rows(frows), key=lambda r: r['seed'])]}")
        for kind in ("unstaged", "staged"):
            for label, rows in sorted(next(iter(parts[kind].values())).items()):
                good = ok_rows(rows)
                table[(kind, label)] = good
                print(f"{kind + ' ' + label:18}{len(good):>3}/{len(rows):<3} {spread([r['miss'] for r in good]):38}{spread([r['bg'] for r in good]):26}"
                      f"{[(r['seed'], round(r['miss'], 1)) for r in sorted(good, key=lambda r: r['seed'])]}")
        for cap in ("cap4", "cap8"):
            a, b = table.get(("unstaged", cap)), table.get(("staged", cap))
            if not a or not b:
                continue
            seeds = sorted({r["seed"] for r in a} & {r["seed"] for r in b})
            by = lambda rows: {r["seed"]: r for r in rows}  # noqa: E731
            pa, pb = by(a), by(b)
            dm = [pb[s]["miss"] - pa[s]["miss"] for s in seeds]
            d = statistics.median(r["miss"] for r in b) - statistics.median(r["miss"] for r in a)
            r_bg = statistics.median(r["bg"] for r in b) / statistics.median(r["bg"] for r in a)
            print(f"  staged {cap} vs unstaged {cap}: miss {d:+.2f} points (median of paired {statistics.median(dm):+.2f}, lower in "
                  f"{sum(x < 0 for x in dm)} of {len(dm)} seeds), background x{r_bg:.2f}  ->  {classify(d, r_bg)}")
            st = [r["staged"] for r in b if r["staged"]]
            if st:
                print(f"    staged batches {sum(s['batches'] for s in st)}, held {sum(s.get('held_batches', 0) for s in st)}, "
                      f"mean hold {statistics.mean(s['mean_hold_ms'] for s in st):.1f} ms, forced releases {sum(s['forced'] for s in st)}")
            if cap == "cap8" and classify(d, r_bg) == "trades" and ("unstaged", "cap4") in table:
                lo = table[("unstaged", "cap4")]
                win = trade_beats_lower_cap(statistics.median(r["miss"] for r in b), statistics.median(r["bg"] for r in b),
                                            statistics.median(r["miss"] for r in lo), statistics.median(r["bg"] for r in lo))
                print(f"    against unstaged cap4: {'wins' if win else 'does not win'} by the trade rule")


if __name__ == "__main__":
    main()
