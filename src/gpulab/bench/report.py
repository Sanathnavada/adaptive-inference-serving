"""Markdown tables from a suite directory. Per-run summaries are never pooled across seeds: each cell is the
median over repetitions with the min to max range, and invalid runs are counted, not hidden."""

import json
import statistics
from pathlib import Path


def _cell(vals: list[float], fmt: str) -> str:
    if not vals:
        return "n/a"
    med = statistics.median(vals)
    rng = f" ({fmt.format(min(vals))} to {fmt.format(max(vals))})" if len(vals) > 1 else ""
    return fmt.format(med) + rng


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
                    p50.append(c["latency_ms"]["p50"])
                    p95.append(c["latency_ms"]["p95"])
                if b:
                    bg.append(b["samples_per_s_in_window"])
                unf.append(s["classes"]["all"]["unfinished"])
            lines.append(f"| {pol} | {len(entries)} ({bad}) | {_cell(miss, '{:.1f}')} | {_cell(p50, '{:.1f}')} | "
                         f"{_cell(p95, '{:.1f}')} | {_cell(bg, '{:.1f}')} | {_cell(unf, '{:.0f}')} |")
        ratios = [json.loads((d / e["run"] / "summary.json").read_text())["quality"].get("pace_achieved_ratio")
                  for (sc, pol), entries in groups.items() if sc == scenario and pol == "paced" for e in entries
                  if (d / e["run"] / "summary.json").exists()]
        ratios = [r for r in ratios if r is not None]
        if ratios:
            lines.append(f"Paced control delivered {_cell(ratios, '{:.2f}')} of its target rate "
                         "(the plan requires within 5% of the gated background rate; recalibrate if not).")
        lines.append("")
    return "\n".join(lines)
