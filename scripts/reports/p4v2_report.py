"""Summarize the P4 v2 held-out comparison per seed and as medians (min to max), plus the queue split. Reuses the
helpers of scripts/reports/p4_report.py.

    .venv/bin/python scripts/reports/p4v2_report.py ~/archives/gpulab/p4v2_eval_2026-12-25
"""

import glob
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p4_report as base  # noqa: E402

ROWS = [  # (mode, suite, policy-label glob, label)
    ("streams", "p4v2_floor_streams", "static_gate", "floor: no background work"),
    ("streams", "p4v2_eval_streams_bgcap4", "static_gate", "gate, background batch 4"),
    ("streams", "p4v2_eval_streams_bgcap2", "static_gate", "gate, background batch 2 (control)"),
    ("streams", "p4v2_eval_streams", "interference-v1", "interference v1"),
    ("streams", "p4v2_eval_streams", "interference-v2-b05", "interference v2 (budget 0.05)"),
    ("contexts", "p4v2_floor_contexts", "static_gate", "floor: no background work"),
    ("contexts", "p4v2_eval_contexts_bgcap4", "static_gate", "gate, background batch 4"),
    ("contexts", "p4v2_eval_contexts_bgcap2", "static_gate", "gate, background batch 2 (control)"),
    ("contexts", "p4v2_eval_contexts", "interference-v1", "interference v1"),
    ("contexts", "p4v2_eval_contexts", "interference-v2-b20", "interference v2 (budget 0.20)"),
]

def runs(root, suite, policy):
    found = sorted(Path(p) for p in glob.glob(f"{root}/{suite}/p4_units2*__{policy}__rep*") if ".attempt-" not in p)
    return found

def main(root):
    print(f"{'mode':9}{'policy':32}{'ok/n':>5}  {'critical miss % (min to max)':30}{'background samples/s':24}per-seed miss %")
    for mode, suite, policy, label in ROWS:
        rs = runs(root, suite, policy)
        ok = [r for r in rs if json.loads((r / "manifest.json").read_text())["status"] == "complete"]
        cl = [json.loads((r / "summary.json").read_text())["classes"] for r in ok]
        if not cl:
            print(f"{mode:9}{label:32}{len(ok)}/{len(rs)}  no complete runs"); continue
        miss = [100 * c["critical"]["miss_rate"] for c in cl]
        bg = [c["background"]["samples_per_s_in_window"] if "background" in c else 0.0 for c in cl]
        print(f"{mode:9}{label:32}{len(ok):>2}/{len(rs)}  {base.spread(miss):30}{base.spread(bg):24}{[round(m, 1) for m in miss]}")
    print("\nQueue split (all seeds pooled): critical requests by whether their batch ran beside a background batch")
    for mode, suite, policy, label in ROWS:
        ok = [r for r in runs(root, suite, policy) if json.loads((r / "manifest.json").read_text())["status"] == "complete"]
        rows = [x for r in ok for x in base.critical_requests(r)]
        for beside in (False, True):
            part = [x for x in rows if x["beside"] == beside]
            if part:
                w = sorted(x["wait_ms"] for x in part)
                print(f"  {mode:9}{label:32}{'beside background' if beside else 'no background   '} {100*len(part)/len(rows):3.0f}% of requests, "
                      f"miss {100*sum(x['miss'] for x in part)/len(part):5.1f}%, queue wait median {statistics.median(w):5.1f} ms, p95 {w[int(.95*(len(w)-1))]:5.1f} ms")

if __name__ == "__main__":
    main(Path(sys.argv[1]).expanduser())
