"""Historical protect shape through the serving runtime in every supported execution mode (P3.7 acceptance).

Same trace per seed, condition order shuffled per seed block, one GPU job at a time, results in a new directory.
Usage: python scripts/campaigns/run_mode_comparison.py --out ~/archives/gpulab/mode_comparison [--seeds 15000 15001 15002]"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLI = str(ROOT / ".venv/bin/adaptive-inference-serving")
SC_MIX, SC_CRIT = "configs/scenarios/historical_closed_15.toml", "configs/scenarios/historical_critical_only.toml"
STREAMS, PRIORITY, CONTEXTS = "configs/local_resident.toml", "configs/local_resident_priority.toml", "configs/local_contexts.toml"
# name -> (config, scenario, policy)
CONDITIONS = {
    "streams_critical_only": (STREAMS, SC_CRIT, "uncontrolled"),
    "streams_uncontrolled": (STREAMS, SC_MIX, "uncontrolled"),
    "streams_static_gate": (STREAMS, SC_MIX, "static_gate"),
    "streams_priority_uncontrolled": (PRIORITY, SC_MIX, "uncontrolled"),
    "streams_priority_static_gate": (PRIORITY, SC_MIX, "static_gate"),
    "contexts_critical_only": (CONTEXTS, SC_CRIT, "uncontrolled"),
    "contexts_uncontrolled": (CONTEXTS, SC_MIX, "uncontrolled"),
    "contexts_static_gate": (CONTEXTS, SC_MIX, "static_gate"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[15000, 15001, 15002])
    ap.add_argument("--cooldown-s", type=float, default=5.0)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    index = []
    for seed in a.seeds:
        names = list(CONDITIONS)
        random.Random(f"modes:{seed}").shuffle(names)
        for name in names:
            config, scenario, policy = CONDITIONS[name]
            run_dir = out / f"{name}__s{seed}"
            cmd = [CLI, "run", "--config", config, "--scenario", scenario, "--policy", policy, "--seed", str(seed),
                   "--out", str(run_dir)]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            index.append({"condition": name, "seed": seed, "exit": proc.returncode, "dir": run_dir.name,
                          "stderr_tail": proc.stderr[-300:] if proc.returncode else ""})
            (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
            print(f"{name} s{seed}: exit {proc.returncode}", flush=True)
            time.sleep(a.cooldown_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
