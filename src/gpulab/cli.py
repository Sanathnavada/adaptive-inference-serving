"""Command line entry point. Subcommands are added as phases land."""

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpulab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    doctor = sub.add_parser("doctor", help="probe the machine and report device and feature support")
    doctor.add_argument("--out", help="write the JSON report to this path")
    doctor.add_argument("--skip-models", action="store_true", help="skip the real model forward checks")

    run = sub.add_parser("run", help="run one scenario (cpu_fake configs only for now)")
    run.add_argument("--config", required=True)
    run.add_argument("--scenario", required=True)
    run.add_argument("--seed", type=int, help="defaults to the scenario seed_base")
    run.add_argument("--out", required=True, help="new run directory (must not exist)")

    validate = sub.add_parser("validate", help="recompute a run from raw files and check consistency")
    validate.add_argument("run_dir")

    report = sub.add_parser("report", help="print a run summary")
    report.add_argument("run_dir")
    report.add_argument("--real-only", action="store_true", help="refuse runs that are not real_cuda")

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        from gpulab.doctor import run_doctor

        result = run_doctor(skip_models=args.skip_models)
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0 if result["ok"] else 1

    if args.cmd == "run":
        from gpulab.bench.run import run_fake
        from gpulab.config import load_run_config, load_scenario
        from gpulab.errors import GpuLabError
        from gpulab.runtime.models import ModelRegistry

        try:
            cfg = load_run_config(args.config)
            scenario = load_scenario(args.scenario)
            registry = ModelRegistry.load(cfg.model_registry)
            seed = scenario.seed_base if args.seed is None else args.seed
            summary = run_fake(cfg, scenario, registry, seed, args.out)
        except (GpuLabError, FileExistsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary["classes"]["all"], indent=2, sort_keys=True))
        return 0

    if args.cmd == "validate":
        from gpulab.observe.validate import validate_run

        problems = validate_run(args.run_dir)
        for p in problems:
            print(f"INVALID: {p}")
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1

    if args.cmd == "report":
        summary = json.loads((Path(args.run_dir) / "summary.json").read_text())
        if args.real_only and summary["execution_kind"] != "real_cuda":
            print(f"error: run is {summary['execution_kind']}, not real_cuda", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
