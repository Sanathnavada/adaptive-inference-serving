"""Archived experiment code against the contexts runner, same arrival times, same 30 s window, same GPU session.

The archived scripts are copied once into the output directory and run from the copy, so the originals stay untouched.
Usage: python scripts/campaigns/run_prior_comparison.py --prior ~/archives/gpu-interference --out ~/archives/gpulab/prior_vs_runner"""

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv/bin/python")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[15000, 15001, 15002])
    ap.add_argument("--policies", nargs="+", default=["critical_only", "shared", "gated"])
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    code = out / "prior_code"
    code.mkdir()
    for name in ("bench.py", "protect.py", "analyze_protect.py"):
        shutil.copy(Path(a.prior).expanduser() / name, code / name)
    log = []
    for seed in a.seeds:
        conds = [(who, pol) for who in ("prior", "runner") for pol in a.policies]
        random.Random(f"cmp:{seed}").shuffle(conds)
        for who, pol in conds:
            tag = f"{who}_{pol}_s{seed}"
            if who == "prior":
                plan = code / f"plan_{tag}.json"
                plan.write_text(json.dumps([{"policy": pol, "rate": 15, "seed": seed, "rep": 0, "hold_ms": 0}]))
                cmd = [PY, str(code / "protect.py"), "run", "--plan", str(plan), "--name", tag, "--duration", "30"]
            else:
                cmd = [PY, "experiments/contexts/runner.py", "--config", "configs/local_resident.toml", "--scenario",
                       "configs/scenarios/historical_closed_15_30s.toml", "--policy", "gated" if pol == "gated" else pol,
                       "--seed", str(seed), "--legacy-seed", str(seed), "--lead-s", "20", "--out", str(out / tag)]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            log.append({"who": who, "policy": pol, "seed": seed, "exit": r.returncode,
                        "stderr_tail": r.stderr[-300:] if r.returncode else ""})
            (out / "index.json").write_text(json.dumps(log, indent=2) + "\n")
            print(tag, r.returncode, flush=True)
            time.sleep(5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
