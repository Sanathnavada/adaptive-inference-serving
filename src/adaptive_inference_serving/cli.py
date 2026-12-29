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
    parser = argparse.ArgumentParser(prog="adaptive-inference-serving")
    sub = parser.add_subparsers(dest="cmd", required=True)

    doctor = sub.add_parser("doctor", help="probe the machine and report device and feature support")
    doctor.add_argument("--out", help="write the JSON report to this path")
    doctor.add_argument("--skip-models", action="store_true", help="skip the real model forward checks")

    run = sub.add_parser("run", help="run one scenario against the config's backend")
    run.add_argument("--policy", default="fifo_serial",
                     choices=["fifo_serial", "round_robin", "least_work", "uncontrolled", "static_gate", "paced",
                              "interference", "controlled_gate", "scheduled_gate", "adaptive"])
    run.add_argument("--control-cap", type=int, help="controlled_gate and adaptive: starting background batch cap, a rung of "
                                                    "the cap ladder (default the largest)")
    run.add_argument("--control-credits", type=int, default=1, help="controlled_gate and adaptive: background batches a device may run at once")
    run.add_argument("--pace-rate", type=float, help="background samples/s for the paced policy")
    run.add_argument("--profile-store", help="interference policy: profile store from `adaptive-inference-serving profile`")
    run.add_argument("--critical-model", help="interference policy: the critical model it defends")
    run.add_argument("--critical-samples", type=int, help="interference policy: the critical physical batch size")
    run.add_argument("--critical-deadline-ms", type=float, help="interference policy: the critical latency objective")
    run.add_argument("--safety-margin-ms", type=float, default=2.0, help="interference policy: margin kept free")
    run.add_argument("--when-exposed", choices=["admit", "hold"], default="admit",
                     help="interference policy: background batch that cannot be made safe")
    run.add_argument("--miss-budget", type=float, help="interference policy: queue-aware admission, expected misses "
                     "per co-running critical batch (omit for the worst-case rule)")
    run.add_argument("--arrival-window-s", type=float, default=10.0, help="interference policy: arrival-rate window")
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

    profile = sub.add_parser("profile", help="measure solo and pair service times for every mode and build a profile store")
    profile.add_argument("--profile", required=True, help="profile campaign config (configs/profiles/*.toml)")
    profile.add_argument("--out", required=True, help="campaign directory (resumes if it already holds finished runs)")
    profile.add_argument("--build-only", action="store_true", help="aggregate existing runs without running anything")
    profile.add_argument("--check-only", action="store_true",
                         help="verify a finished campaign against its plan (every run present, complete and serving, every cell in the "
                              "store); runs and builds nothing")

    check = sub.add_parser("profile-check", help="compare a profile's predictions with held-out run directories")
    check.add_argument("--store", required=True)
    check.add_argument("--mode", required=True, help="execution mode the runs used")
    check.add_argument("--placement", default="resident", choices=["host", "resident"])
    check.add_argument("--priority", default="default")
    check.add_argument("runs", nargs="+", help="held-out run directories (complete runs)")

    select = sub.add_parser("select-mode", help="rank the profiled execution modes for a critical and background pair")
    select.add_argument("--store", required=True, help="profile store from `adaptive-inference-serving profile`")
    select.add_argument("--critical-model", required=True)
    select.add_argument("--critical-samples", type=int, required=True)
    select.add_argument("--critical-deadline-ms", type=float, required=True)
    select.add_argument("--background-model", required=True)
    select.add_argument("--background-samples", type=int, required=True)
    select.add_argument("--margin-ms", type=float, default=2.0)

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

    pack = sub.add_parser("pack", help="pack run directories into one checksummed .tar.gz (new file only)")
    pack.add_argument("paths", nargs="+", help="run or suite directories under the current directory")
    pack.add_argument("--out", required=True)

    unpack = sub.add_parser("unpack", help="verify an archive from `pack` and extract it into a new empty directory")
    unpack.add_argument("archive")
    unpack.add_argument("--out", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "doctor":
        from adaptive_inference_serving.doctor import run_doctor

        result = run_doctor(skip_models=args.skip_models)
        text = json.dumps(result, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).write_text(text + "\n")
        print(text)
        return 0 if result["ok"] else 1

    if args.cmd == "run":
        from adaptive_inference_serving.bench.live import StopRequest, run_live
        from adaptive_inference_serving.bench.run import run_fake
        from adaptive_inference_serving.config import ControlConfig, load_run_config, load_scenario
        from adaptive_inference_serving.serving.policies import PolicyConfig
        from adaptive_inference_serving.errors import ServingError
        from adaptive_inference_serving.runtime.models import ModelRegistry

        stop = StopRequest()
        try:
            cfg = load_run_config(args.config)
            scenario = load_scenario(args.scenario)
            registry = ModelRegistry.load(cfg.model_registry)
            seed = scenario.seed_base if args.seed is None else args.seed
            pol = PolicyConfig(args.policy, pace_rate_samples_per_s=args.pace_rate, profile_path=args.profile_store,
                               critical_model_id=args.critical_model, critical_samples=args.critical_samples,
                               critical_deadline_ms=args.critical_deadline_ms, safety_margin_ms=args.safety_margin_ms,
                               when_exposed=args.when_exposed, miss_budget=args.miss_budget,
                               arrival_window_s=args.arrival_window_s,
                               control=ControlConfig(cap=args.control_cap, credits=args.control_credits))
            if cfg.execution_kind == "cpu_fake" and not (args.live or args.ingress == "http"):
                summary = run_fake(cfg, scenario, registry, seed, args.out, policy=pol)
            else:
                with _stop_on_signals(stop):
                    summary = run_live(cfg, scenario, registry, seed, args.out, pol, ingress=args.ingress, stop=stop)
        except KeyboardInterrupt:
            print(f"interrupted by {stop.reason or 'SIGINT'} while starting; run directory {args.out} is marked partial",
                  file=sys.stderr)
            return EXIT_INTERRUPTED
        except (ServingError, FileExistsError) as exc:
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

        from adaptive_inference_serving.config import load_run_config
        from adaptive_inference_serving.runtime.models import ModelRegistry
        from adaptive_inference_serving.serving.api import create_app
        from adaptive_inference_serving.serving.policies import PolicyConfig

        cfg = load_run_config(args.config)
        app = create_app(cfg, ModelRegistry.load(cfg.model_registry), PolicyConfig(args.policy), args.out,
                         "torch" if cfg.execution_kind == "real_cuda" else "fake")
        # One worker, asyncio loop, h11: several workers would each try to own the GPUs and duplicate state.
        uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, workers=1, loop="asyncio", http="h11")
        return 0

    if args.cmd == "matrix":
        from adaptive_inference_serving.bench.matrix import run_suite
        from adaptive_inference_serving.bench.report import suite_csv, suite_report
        from adaptive_inference_serving.config import load_suite

        index = run_suite(load_suite(args.suite), args.out)
        (Path(args.out) / "report.md").write_text(suite_report(args.out))
        (Path(args.out) / "report.csv").write_text(suite_csv(args.out))
        bad = [e for e in index if e["status"] not in {"complete", "reused"}]
        print(f"{len(index)} runs, {len(bad)} not complete; report at {args.out}/report.md")
        return 1 if bad else 0

    if args.cmd == "profile":
        from adaptive_inference_serving.config import load_profile_config
        from adaptive_inference_serving.errors import ServingError
        from adaptive_inference_serving.profile.runner import build_profile_store, check_campaign, plan_profile_runs, run_profile_campaign

        try:
            pc = load_profile_config(args.profile)
            if args.check_only:
                problems = check_campaign(pc, args.out)
                for problem in problems:
                    print(f"PROBLEM: {problem}", file=sys.stderr)
                print("campaign check: " + (f"{len(problems)} problems" if problems else "ok"))
                return 1 if problems else 0
            if not args.build_only:
                planned, cut = plan_profile_runs(pc)
                print(f"{len(planned)} runs planned" + (f" ({cut} more cut by max_runs)" if cut else ""), flush=True)
                index = run_profile_campaign(pc, args.out)
                bad = [e for e in index if e.get("status") not in {"complete", "reused", None}]
                for e in bad:
                    print(f"run {e['run']}: {e['status']} {e.get('error', '')}", file=sys.stderr)
            path = build_profile_store(args.out)
            problems = check_campaign(pc, args.out, path.name)
        except (ServingError, FileExistsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"profile store: {path}")
        for problem in problems:
            print(f"PROBLEM: {problem}", file=sys.stderr)
        if problems:
            print(f"profile campaign NOT USABLE: {len(problems)} problems (see PROBLEM lines)", file=sys.stderr)
        return 1 if problems else 0

    if args.cmd == "profile-check":
        from adaptive_inference_serving.errors import ServingError
        from adaptive_inference_serving.profile.aggregate import observations_from_run
        from adaptive_inference_serving.profile.evaluate import evaluate_predictions
        from adaptive_inference_serving.profile.store import ProfileStore

        try:
            store = ProfileStore.inspect(args.store)
            batches = [observations_from_run(r)[1] for r in args.runs]
        except (ServingError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        rows, summary = evaluate_predictions(store.cost_model(args.mode, args.placement, args.priority), batches)
        pct = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
        for r in rows:
            who = "alone" if r.partner is None else f"with {r.partner}x{r.partner_samples}"
            print(f"{r.victim}x{r.victim_samples} {who}: {r.batches} batches, "
                  + (f"p95 covered {pct(r.p95_coverage)}, p50 error {pct(r.median_rel_error_p50)}"
                     + ("" if r.solo_only_rel_error_p50 is None
                        else f" (solo-only prediction would be off by {pct(r.solo_only_rel_error_p50)})")
                     if r.estimated else f"no usable estimate ({r.reason})"))
        print(f"coverage {pct(summary['coverage'])} of {summary['batches']} batches; "
              f"{summary['unclassified_partial_overlap']} partly overlapped batches fit no condition")
        return 0

    if args.cmd == "select-mode":
        from adaptive_inference_serving.errors import ServingError
        from adaptive_inference_serving.profile.select import Workload, rank_modes
        from adaptive_inference_serving.profile.store import ProfileStore

        try:
            store = ProfileStore.inspect(args.store)
        except ServingError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        w = Workload(args.critical_model, args.critical_samples, args.critical_deadline_ms, args.background_model,
                     args.background_samples, args.margin_ms)
        ranked = rank_modes(store, store.conditions(), w)
        print(f"device {store.fingerprint.name} (profile {store.content_hash[:12]}); the mode set in config still wins")
        for i, s in enumerate(ranked, 1):
            numbers = ""
            if s.background_corun_samples_per_s is not None:
                how = ("one batch at a time" if s.mode == "serial" else "while sharing the GPU")
                numbers = f"background {s.background_corun_samples_per_s:.0f} samples/s {how}; "
            print(f"{i}. {s.mode}: {s.verdict}; {numbers}{s.reason}")
        return 0

    if args.cmd == "calibrate-pace":
        from adaptive_inference_serving.bench.matrix import calibrate_pace
        from adaptive_inference_serving.config import load_suite
        from adaptive_inference_serving.errors import ServingError

        try:
            result = calibrate_pace(load_suite(args.suite), args.scenario, args.out, args.seeds)
        except (ServingError, FileExistsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"pace_rate_samples_per_s = {result['pace_rate_samples_per_s']}  "
              f"(range {result['range_samples_per_s'][0]} to {result['range_samples_per_s'][1]}, "
              f"seeds {result['seeds']}); details in {args.out}/calibration.json")
        return 0

    if args.cmd in {"pack", "unpack"}:
        from adaptive_inference_serving.errors import ValidationError
        from adaptive_inference_serving.observe.package import pack as pack_files, unpack as unpack_archive

        try:
            if args.cmd == "pack":
                digests = pack_files([Path(p) for p in args.paths], Path(args.out))
            else:
                digests = unpack_archive(Path(args.archive), Path(args.out))
        except ValidationError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"{len(digests)} files, checksums verified" if args.cmd == "unpack" else f"packed {len(digests)} files into {args.out}")
        return 0

    if args.cmd == "validate":
        from adaptive_inference_serving.observe.validate import validate_run

        problems = validate_run(args.run_dir)
        for p in problems:
            print(f"INVALID: {p}")
        print("ok" if not problems else f"{len(problems)} problem(s)")
        return 0 if not problems else 1

    if args.cmd == "export":
        from adaptive_inference_serving.observe.derive import export_views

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
            from adaptive_inference_serving.bench.report import suite_report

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
