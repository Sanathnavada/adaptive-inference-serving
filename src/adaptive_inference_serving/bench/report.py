"""Markdown tables from a suite directory. Per-run summaries are never pooled across seeds: each cell is the
median over repetitions with the min to max range, and invalid runs are counted, not hidden."""

import csv
import io
import json
import statistics
from pathlib import Path

PACE_TOLERANCE = 0.05  # a paced control counts as matched when its background rate is within 5% of the gated one
PACE_REFERENCE_POLICY = "static_gate"


def _cell(vals: list[float], fmt: str) -> str:
    if not vals:
        return "n/a"
    med = statistics.median(vals)
    rng = f" ({fmt.format(min(vals))} to {fmt.format(max(vals))})" if len(vals) > 1 else ""
    return fmt.format(med) + rng


def _background_rate(d: Path, e: dict) -> float | None:
    try:
        s = json.loads((d / e["run"] / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    bg = s["classes"].get("background")
    return bg["samples_per_s_in_window"] if bg else None


def pace_matching(suite_dir: str | Path, index: list[dict]) -> list[dict]:
    """For every block that has both a paced run and the gated reference run (same scenario, same seed, so the same
    arrivals), the paced background rate divided by the gated one. Offered background work is identical, so a ratio
    away from 1 means the pacing control, not the workload, differs."""
    d = Path(suite_dir)
    blocks: dict[tuple[str, int], dict[str, dict]] = {}
    for e in index:
        blocks.setdefault((e["scenario"], e["seed"]), {})[e["policy"]] = e
    out = []
    for (scenario, seed), by_policy in sorted(blocks.items()):
        if "paced" not in by_policy or PACE_REFERENCE_POLICY not in by_policy:
            continue
        paced, ref = _background_rate(d, by_policy["paced"]), _background_rate(d, by_policy[PACE_REFERENCE_POLICY])
        if paced is None or not ref:
            continue
        ratio = paced / ref
        out.append({"scenario": scenario, "seed": seed, "paced_samples_per_s": paced, "gated_samples_per_s": ref,
                    "ratio": ratio, "matched": abs(ratio - 1) <= PACE_TOLERANCE})
    return out


def suite_csv(suite_dir: str | Path) -> str:
    """One row per run with the headline numbers, for plotting. Same inputs as the markdown report."""
    d = Path(suite_dir)
    index = json.loads((d / "index.json").read_text())
    columns = ("run", "scenario", "policy", "seed", "block", "status", "critical_offered", "critical_misses",
               "critical_miss_rate", "critical_p50_ms", "critical_p95_ms", "critical_p99_ms",
               "critical_on_time_goodput_per_s", "background_samples_per_s", "unfinished", "pace_achieved_ratio")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, restval="", lineterminator="\n")
    w.writeheader()
    for e in index:
        row = {"run": e["run"], "scenario": e["scenario"], "policy": e["policy"], "seed": e["seed"], "block": e["block"],
               "status": e["status"]}
        try:
            s = json.loads((d / e["run"] / "summary.json").read_text())
            row["status"] = json.loads((d / e["run"] / "manifest.json").read_text())["status"]
        except (OSError, ValueError):
            w.writerow(row)
            continue
        c, b = s["classes"].get("critical"), s["classes"].get("background")
        if c:
            row.update(critical_offered=c["offered"], critical_misses=c["misses"], critical_miss_rate=c["miss_rate"],
                       critical_p50_ms=c["latency_ms"]["p50"], critical_p95_ms=c["latency_ms"]["p95"],
                       critical_p99_ms=c["latency_ms"]["p99"], critical_on_time_goodput_per_s=c["on_time_goodput_per_s"])
        if b:
            row["background_samples_per_s"] = b["samples_per_s_in_window"]
        row["unfinished"] = s["classes"]["all"]["unfinished"]
        row["pace_achieved_ratio"] = s.get("quality", {}).get("pace_achieved_ratio", "")
        w.writerow(row)
    return buf.getvalue()


def suite_report(suite_dir: str | Path) -> str:
    d = Path(suite_dir)
    index = json.loads((d / "index.json").read_text())
    groups: dict[tuple[str, str], list[dict]] = {}
    for e in index:
        groups.setdefault((e["scenario"], e["policy"]), []).append(e)
    lines = []
    for scenario in sorted({k[0] for k in groups}):
        lines += [f"### {scenario}", "",
                  "| policy | runs (invalid) | critical miss % | critical p50 ms | critical p95 ms | background samples/s "
                  "| unfinished |", "|---|---|---|---|---|---|---|"]
        for (sc, pol), entries in sorted(groups.items()):
            if sc != scenario:
                continue
            miss, p50, p95, bg, unf, bad = [], [], [], [], [], 0
            for e in entries:
                try:
                    s = json.loads((d / e["run"] / "summary.json").read_text())
                    m = json.loads((d / e["run"] / "manifest.json").read_text())
                except OSError:
                    bad += 1
                    continue
                bad += m["status"] != "complete"
                c, b = s["classes"].get("critical"), s["classes"].get("background")
                if c and c["miss_rate"] is not None:
                    miss.append(100 * c["miss_rate"])
                    if c["latency_ms"]["p50"] is not None:  # a run in which nothing succeeded has no latencies
                        p50.append(c["latency_ms"]["p50"])
                        p95.append(c["latency_ms"]["p95"])
                if b:
                    bg.append(b["samples_per_s_in_window"])
                unf.append(s["classes"]["all"]["unfinished"])
            lines.append(f"| {pol} | {len(entries)} ({bad}) | {_cell(miss, '{:.1f}')} | {_cell(p50, '{:.1f}')} | "
                         f"{_cell(p95, '{:.1f}')} | {_cell(bg, '{:.1f}')} | {_cell(unf, '{:.0f}')} |")
        matches = [m for m in pace_matching(d, index) if m["scenario"] == scenario]
        if matches:
            ok = sum(m["matched"] for m in matches)
            lines.append(f"Paced background rate relative to the gated reference: "
                         f"{_cell([m['ratio'] for m in matches], '{:.3f}')}; within {PACE_TOLERANCE:.0%} in {ok} of "
                         f"{len(matches)} blocks" + ("" if ok == len(matches) else
                                                     " (not matched: recalibrate with `adaptive-inference-serving calibrate-pace`; "
                                                     "paced-versus-gated comparisons are not like with like)") + ".")
        lines.append("")
    return "\n".join(lines)
