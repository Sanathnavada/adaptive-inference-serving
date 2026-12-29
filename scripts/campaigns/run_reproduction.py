"""P0.4 reproduction: the historical protect shape on the separate-process (contexts) runner and on the serving
runtime, same trace per seed, condition order shuffled per seed block. One GPU job at a time, results in a new
directory. Usage: python scripts/campaigns/run_reproduction.py --out ~/archives/gpulab/p04_reproduction [--seeds 15000 15001 15002]"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY, CLI = str(ROOT / ".venv/bin/python"), str(ROOT / ".venv/bin/adaptive-inference-serving")
CONFIG = "configs/local_resident.toml"  # the historical boundary: input already on the device
SC_MIX, SC_CRIT = "configs/scenarios/historical_closed_15.toml", "configs/scenarios/historical_critical_only.toml"
CONDITIONS = {
    "ctx_critical_only": lambda seed, out: [PY, "experiments/contexts/runner.py", "--config", CONFIG, "--scenario", SC_MIX,
                                            "--policy", "critical_only", "--seed", str(seed), "--lead-s", "25", "--out", out],
    "ctx_shared": lambda seed, out: [PY, "experiments/contexts/runner.py", "--config", CONFIG, "--scenario", SC_MIX,
                                     "--policy", "shared", "--seed", str(seed), "--lead-s", "25", "--out", out],
    "ctx_gated": lambda seed, out: [PY, "experiments/contexts/runner.py", "--config", CONFIG, "--scenario", SC_MIX,
                                    "--policy", "gated", "--seed", str(seed), "--lead-s", "25", "--out", out],
    "new_critical_only": lambda seed, out: [CLI, "run", "--config", CONFIG, "--scenario", SC_CRIT, "--policy",
                                            "uncontrolled", "--seed", str(seed), "--out", out],
    "new_uncontrolled": lambda seed, out: [CLI, "run", "--config", CONFIG, "--scenario", SC_MIX, "--policy",
                                           "uncontrolled", "--seed", str(seed), "--out", out],
    "new_static_gate": lambda seed, out: [CLI, "run", "--config", CONFIG, "--scenario", SC_MIX, "--policy",
                                          "static_gate", "--seed", str(seed), "--out", out],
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
        random.Random(f"repro:{seed}").shuffle(names)
        for name in names:
            run_dir = out / f"{name}__s{seed}"
            proc = subprocess.run(CONDITIONS[name](seed, str(run_dir)), cwd=ROOT, capture_output=True, text=True)
            index.append({"condition": name, "seed": seed, "exit": proc.returncode, "dir": run_dir.name,
                          "stderr_tail": proc.stderr[-300:] if proc.returncode else ""})
            (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
            print(f"{name} s{seed}: exit {proc.returncode}", flush=True)
            time.sleep(a.cooldown_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
