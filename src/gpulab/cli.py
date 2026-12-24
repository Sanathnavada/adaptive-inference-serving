"""Command line entry point. Subcommands are added as phases land."""

import argparse
import contextlib
import json
import signal
import sys
from pathlib import Path


EXIT_INTERRUPTED = 130  # the shell convention for a run ended by SIGINT, used for SIGTERM too


@contextlib.contextmanager
def _stop_on_signals(stop):
    """SIGINT and SIGTERM end a benchmark run cleanly. Once the run loop is watching `stop` the handler only records
    the request; before that (service startup) it raises, so startup is abandoned and the manifest marked partial."""
    def handler(signum, frame):
        stop.request(signal.Signals(signum).name)
        if not stop.accepting:
            raise KeyboardInterrupt

    previous = {s: signal.signal(s, handler) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for s, h in previous.items():
            signal.signal(s, h)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gpulab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    doctor = sub.add_parser("doctor", help="probe the machine and report device and feature support")
    doctor.add_argument("--out", help="write the JSON report to this path")
    doctor.add_argument("--skip-models", action="store_true", help="skip the real model forward checks")

    run = sub.add_parser("run", help="run one scenario against the config's backend")
    run.add_argument("--policy", default="fifo_serial",
                     choices=["fifo_serial", "round_robin", "least_work", "uncontrolled", "static_gate", "paced"])
    run.add_argument("--pace-rate", type=float, help="background samples/s for the paced policy")
    run.add_argument("--live", action="store_true", help="cpu_fake configs: use real worker processes and clock")
    run.add_argument("--ingress", choices=["direct", "http"], default="direct",
                     help="http: the producer sends loopback HTTP requests to the serving app over the same service "
                          "(implies --live)")
    run.add_argument("--config", required=True)
    run.add_argument("--scenario", required=True)
    run.add_argument("--seed", type=int, help="defaults to the scenario seed_base")
    run.add_argument("--out", required=True, help="new run directory (must not exist)")

    serve = sub.add_parser("serve", help="serve the HTTP API on loopback (single worker; the service owns the GPUs)")
    serve.add_argument("--config", required=True)
    serve.add_argument("--policy", default="uncontrolled")
    serve.add_argument("--out", required=True, help="new run directory for the serving journal")

    matrix = sub.add_parser("matrix", help="run a suite of scenarios x policies x repetitions")
    matrix.add_argument("--suite", required=True)
    matrix.add_argument("--out", required=True)

    calibrate = sub.add_parser("calibrate-pace", help="measure the gated background rate on calibration seeds and "
                                                      "print the pace_rate_samples_per_s for the suite")
    calibrate.add_argument("--suite", required=True)
    calibrate.add_argument("--scenario", required=True, help="one of the suite's scenarios")
    calibrate.add_argument("--seeds", type=int, nargs="+", help="calibration seeds, disjoint from the suite's seeds")
    calibrate.add_argument("--out", required=True, help="new directory for the calibration runs")

    validate = sub.add_parser("validate", help="recompute a run from raw files and check consistency")
    validate.add_argument("run_dir")

    export = sub.add_parser("export", help="write requests, batches and decisions CSV views for a run")
    export.add_argument("run_dir")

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
        from gpulab.bench.live import StopRequest, run_live
        from gpulab.bench.run import run_fake
        from gpulab.config import load_run_config, load_scenario
        from gpulab.serving.policies import PolicyConfig
        from gpulab.errors import GpuLabError
        from gpulab.runtime.models import ModelRegistry

        stop = StopRequest()
        try:
            cfg = load_run_config(args.config)
            scenario = load_scenario(args.scenario)
            registry = ModelRegistry.load(cfg.model_registry)
            seed = scenario.seed_base if args.seed is None else args.seed
            pol = PolicyConfig(args.policy, pace_rate_samples_per_s=args.pace_rate)
            if cfg.execution_kind == "cpu_fake" and not (args.live or args.ingress == "http"):
                summary = run_fake(cfg, scenario, registry, seed, args.out, policy=pol)
            else:
                with _stop_on_signals(stop):
                    summary = run_live(cfg, scenario, registry, seed, args.out, pol, ingress=args.ingress, stop=stop)
        except KeyboardInterrupt:
            print(f"interrupted by {stop.reason or 'SIGINT'} while starting; run directory {args.out} is marked partial",
                  file=sys.stderr)
            return EXIT_INTERRUPTED
        except (GpuLabError, FileExistsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(summary["classes"]["all"], indent=2, sort_keys=True))
        interrupted_by = summary.get("quality", {}).get("interrupted_by")
        if interrupted_by:
            print(f"interrupted by {interrupted_by}: the run is partial and not a result", file=sys.stderr)
            return EXIT_INTERRUPTED
        return 0

    if args.cmd == "serve":
        import uvicorn

        from gpulab.config import load_run_config
        from gpulab.runtime.models import ModelRegistry
        from gpulab.serving.api import create_app
        from gpulab.serving.policies import PolicyConfig

        cfg = load_run_config(args.config)
        app = create_app(cfg, ModelRegistry.load(cfg.model_registry), PolicyConfig(args.policy), args.out,
                         "torch" if cfg.execution_kind == "real_cuda" else "fake")
        # One worker, asyncio loop, h11: several workers would each try to own the GPUs and duplicate state.
        uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, workers=1, loop="asyncio", http="h11")
        return 0

    if args.cmd == "matrix":
        from gpulab.bench.matrix import run_suite
        from gpulab.bench.report import suite_csv, suite_report
        from gpulab.config import load_suite

        index = run_suite(load_suite(args.suite), args.out)
        (Path(args.out) / "report.md").write_text(suite_report(args.out))
        (Path(args.out) / "report.csv").write_text(suite_csv(args.out))
        bad = [e for e in index if e["status"] not in {"complete", "reused"}]
        print(f"{len(index)} runs, {len(bad)} not complete; report at {args.out}/report.md")
        return 1 if bad else 0

    if args.cmd == "calibrate-pace":
        from gpulab.bench.matrix import calibrate_pace
        from gpulab.config import load_suite
        from gpulab.errors import GpuLabError

        try:
            result = calibrate_pace(load_suite(args.suite), args.scenario, args.out, args.seeds)
        except (GpuLabError, FileExistsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"pace_rate_samples_per_s = {result['pace_rate_samples_per_s']}  "
              f"(range {result['range_samples_per_s'][0]} to {result['range_samples_per_s'][1]}, "
              f"seeds {result['seeds']}); details in {args.out}/calibration.json")
        return 0

    if args.cmd == "validate":
        from gpulab.observe.validate import validate_run

        problems = validate_run(args.run_dir)
        for p in problems:
            print(f"INVALID: {p}")
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1

    if args.cmd == "export":
        from gpulab.observe.derive import export_views

        try:
            paths = export_views(args.run_dir)
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        for p in paths:
            print(p)
        return 0

    if args.cmd == "report":
        if (Path(args.run_dir) / "index.json").exists():
            from gpulab.bench.report import suite_report

            print(suite_report(args.run_dir))
            return 0
        summary = json.loads((Path(args.run_dir) / "summary.json").read_text())
        if args.real_only and summary["execution_kind"] != "real_cuda":
            print(f"error: run is {summary['execution_kind']}, not real_cuda", file=sys.stderr)
            return 2
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
