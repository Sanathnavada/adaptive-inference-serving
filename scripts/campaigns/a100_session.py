"""One-card rental session (docs/experiments/p7_a100_plan.md): derives a bursty load from a measured profile, calibrates the
background cap and the interference policy's miss budget on calibration seeds, then runs one held-out comparison on fresh
seeds. Every stage logs to `<out>/session.log` and the session stops, naming the stage, on any failed run or any run that
served nothing, so a broken setup cannot silently burn rental hours.

    .venv/bin/python scripts/campaigns/a100_session.py --out /root/out/a100            # on the rented host
    .venv/bin/python scripts/campaigns/a100_session.py --out /tmp/rehearsal --rehearsal  # laptop, fake workers

The calibration seeds and held-out seeds are disjoint from each other and from every earlier campaign."""

import argparse
import dataclasses
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "reports"))

FLOOR_TOLERANCE_POINTS = 2.0  # the P5.3 rule: a cap or budget is acceptable if its median miss is within this of the floor
FLOOR_LIMIT_PERCENT = 2.0  # a load whose critical-only miss rate exceeds this is too hot to compare policies on
FLOOR_TARGET = 0.01  # the critical-only miss rate the load is derived for; the measured floor is the check
MISS_BUDGETS = (0.05, 0.10, 0.20)  # the interference policy's queue-aware budget, calibrated like the cap
QUIET_FACTOR = 0.3  # quiet phases run at this share of the busy rate (the P6 scenarios used 30 and 100 per second)
DEADLINE_MULTIPLE = 10.0  # deadline = this many solo p95 batch times, rounded up to 5 ms


@dataclasses.dataclass(frozen=True)
class LoadPlan:
    utilization: float
    busy_rate_per_s: float
    quiet_rate_per_s: float
    deadline_ms: float
    solo_ms: float
    predicted_miss: float


def predicted_miss(utilization: float, deadline_over_solo: float, cv: float) -> float:
    """Critical-only miss rate of one card serving fixed-size batches one at a time: the heavy-traffic tail of a
    G/G/1 queue, P(response > D) ~ rho * exp(-2 (1 - rho) (D / S - 1) / cv^2) with deterministic service (exact for
    M/M/1 up to its service variance). An approximation; the measured floor run is the check."""
    return utilization * math.exp(-2.0 * (1.0 - utilization) * (deadline_over_solo - 1.0) / (cv * cv))


def utilization_for_miss(deadline_over_solo: float, cv: float, target: float) -> float:
    """The busiest load whose predicted critical-only miss rate stays at or below `target` (bisection: the
    prediction rises with utilization)."""
    lo, hi = 0.01, 0.99
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if predicted_miss(mid, deadline_over_solo, cv) <= target else (lo, mid)
    return lo


def derive_load(p50_ns: int, p95_ns: int, overhead_ns: int, cv: float, miss_target: float = FLOOR_TARGET,
                scale: float = 1.0) -> LoadPlan:
    """From one measured solo batch time (one request is one batch): the deadline is a multiple of the solo p95, and the
    busy-phase critical rate is the highest one whose predicted critical-only misses stay within `miss_target` for
    that deadline and arrival burstiness, times `scale` (a retry lowers it). Quiet phases run at QUIET_FACTOR of it."""
    solo_ns = p50_ns + overhead_ns
    if solo_ns <= 0 or cv <= 0 or not 0.0 < miss_target < 1.0 or not 0.0 < scale <= 1.0:
        raise ValueError(f"need a positive solo time and cv, miss_target within 0 to 1, scale within 0 to 1; got "
                         f"solo {solo_ns} ns, cv {cv}, target {miss_target}, scale {scale}")
    deadline_ms = math.ceil(DEADLINE_MULTIPLE * (p95_ns + overhead_ns) / 1e6 / 5.0) * 5.0
    utilization = utilization_for_miss(deadline_ms * 1e6 / solo_ns, cv, miss_target) * scale
    busy = utilization * 1e9 / solo_ns
    return LoadPlan(utilization, round(busy, 1), round(busy * QUIET_FACTOR, 1), deadline_ms, solo_ns / 1e6,
                    predicted_miss(utilization, deadline_ms * 1e6 / solo_ns, cv))


def scenario_text(name: str, plan: LoadPlan, critical: str, samples: int, cv: float, phase_s: float, repetitions: int,
                  seed_base: int, background: str | None, bg_request_samples: int, bg_in_flight: int) -> str:
    rates = (plan.quiet_rate_per_s, plan.busy_rate_per_s, plan.quiet_rate_per_s)
    lines = [f"# Written by scripts/campaigns/a100_session.py: critical {critical}, {samples} samples per request, bursty gamma arrivals",
             f"# (cv {cv}), busy phase {plan.utilization:.0%} of the card's critical-only capacity (solo batch {plan.solo_ms:.1f} ms, predicted floor miss {plan.predicted_miss:.2%}).",
             f'name = "{name}"', f"duration_s = {3 * phase_s}", f"warmup_s = {min(4.0, phase_s)}",
             f"drain_timeout_s = {max(4.0, phase_s)}", f"repetitions = {repetitions}", f"seed_base = {seed_base}"]
    for i, rate in enumerate(rates):
        lines += ["", "[[traffic]]", f'model_id = "{critical}"', 'traffic_class = "critical"', 'distribution = "gamma"',
                  f"cv = {cv}", f"rate_per_s = {rate}", f"request_samples = {samples}", f"deadline_ms = {plan.deadline_ms}",
                  f"phase_start_s = {i * phase_s}", f"phase_end_s = {(i + 1) * phase_s}"]
    if background:
        lines += ["", "[[traffic]]", f'model_id = "{background}"', 'traffic_class = "background"', "closed_loop = true",
                  f"in_flight = {bg_in_flight}", f"request_samples = {bg_request_samples}"]
    return "\n".join(lines) + "\n"


def render_policy(p: dict) -> str:
    lines = ["[[policies]]", f'name = "{p["name"]}"']
    if "label" in p:
        lines.append(f'label = "{p["label"]}"')
    for key, value in p.get("fields", {}).items():
        lines.append(f'{key} = "{value}"' if isinstance(value, str) else f"{key} = {value}")
    if "control" in p:
        lines += ["", "[policies.control]"]
        for key, value in p["control"].items():
            lines.append(f"{key} = {value}")
    return "\n".join(lines)


def suite_text(name: str, config: str, mode: str, scenario: str, repetitions: int, seed_base: int, policies: list[dict],
               note: str, cooldown_s: float = 4.0, live: bool = False) -> str:
    head = [f"# {note}", f'name = "{name}"', f'config = "{config}"', f'expect_mode = "{mode}"',
            f'scenarios = ["{scenario}"]', f"repetitions = {repetitions}", f"seed_base = {seed_base}", f"cooldown_s = {cooldown_s}"]
    head += ["live = true"] if live else []  # fake workers are simulated unless asked to run live
    head += [""]
    return "\n".join(head) + "\n\n".join(render_policy(p) for p in policies) + "\n"


def gate_policy(cap: int, ladder: tuple[int, ...], label: str | None = None) -> dict:
    return {"name": "controlled_gate", "label": label or f"cap{cap}", "control": {"cap": cap, "cap_ladder": list(ladder)}}


def pick_by_rule(rows_by_label: dict, floor_percent: float, prefix: str) -> tuple[str | None, str]:
    """Among labels starting with `prefix`, the one with the most background work whose median miss is within the floor
    plus `FLOOR_TOLERANCE_POINTS`; if none is, the lowest miss. Same rule as p5_3_report.pick_baseline."""
    med = {}
    for label, rows in rows_by_label.items():
        done = [r for r in rows if r["status"] == "complete"]
        if re.fullmatch(prefix + r"\d+", label) and done:
            med[label] = (statistics.median(r["miss"] for r in done), statistics.median(r["bg"] for r in done))
    if not med:
        return None, f"no {prefix} runs"
    within = {k: v for k, v in med.items() if v[0] <= floor_percent + FLOOR_TOLERANCE_POINTS}
    if within:
        best = max(within, key=lambda k: within[k][1])
        return best, f"most background work within {FLOOR_TOLERANCE_POINTS} points of the floor"
    best = min(med, key=lambda k: med[k][0])
    return best, "none within tolerance of the floor; lowest miss"


def profile_text(name: str, critical: str, samples: int, background: str, sizes: tuple[int, ...], modes: dict[str, str],
                 repeats: int, window_s: float, settle_s: float = 2.0) -> str:
    lines = [f'name = "{name}"', f"repeats = {repeats}", f"window_s = {window_s}", f"warmup_s = {settle_s}",
             f"cooldown_s = {settle_s}",
             "seed_base = 19500", "", "[[models]]", f'model_id = "{critical}"', f"sizes = [{samples}]", "",
             "[[models]]", f'model_id = "{background}"', f"sizes = {list(sizes)}"]
    for mode, config in modes.items():
        lines += ["", "[[modes]]", f'name = "{mode}"', f'config = "{config}"']
    return "\n".join(lines) + "\n"


class Session:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out = Path(args.out).expanduser()
        self.out.mkdir(parents=True, exist_ok=False)  # a session never reuses a directory
        installed = Path(sys.executable).parent / "adaptive-inference-serving"
        self.cli = [str(installed)] if installed.exists() else [sys.executable, "-m", "adaptive_inference_serving.cli"]
        self.started = time.monotonic()

    def log(self, text: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} ({(time.monotonic() - self.started) / 60:5.1f} min) {text}"
        print(line, flush=True)
        with open(self.out / "session.log", "a") as f:
            f.write(line + "\n")

    def stop(self, reason: str) -> None:
        self.log(f"STOPPED by guard: {reason}")
        raise SystemExit(1)

    def run(self, stage: str, cmd: list[str], log_name: str) -> None:
        self.log(f"{stage}: start")
        with open(self.out / log_name, "w") as f:
            code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code != 0:
            self.stop(f"{stage} exited {code} (see {log_name})")
        self.log(f"{stage}: done")

    def matrix(self, stage: str, suite_path: Path, root: Path, need_background: bool) -> None:
        self.run(stage, self.cli + ["matrix", "--suite", str(suite_path), "--out", str(root)], f"{stage}.log")
        self.assert_served(stage, root, need_background)

    def assert_served(self, stage: str, root: Path, need_background: bool) -> None:
        """A run can be `complete` and still have served nothing (every request rejected); that is a setup error."""
        runs = [r for r in sorted(root.rglob("*__rep*")) if ".attempt-" not in r.name and (r / "summary.json").exists()]
        if not runs:
            self.stop(f"{stage}: no finished runs under {root}")
        for run in runs:
            classes = json.loads((run / "summary.json").read_text())["classes"]
            if classes.get("critical", {}).get("succeeded", 0) <= 0:
                self.stop(f"{stage}: {run.name} served no critical request")
            if need_background and classes.get("background", {}).get("succeeded", 0) <= 0:
                self.stop(f"{stage}: {run.name} served no background request")


def single_card_config(source: Path, dest: Path, mps_share: int | None, expected_uuid: str | None) -> Path:
    text = source.read_text()
    if expected_uuid:
        text = text.replace("visible_index = 0\n", f'visible_index = 0\nexpected_uuid = "{expected_uuid}"\n', 1)
    if mps_share is not None:
        text = text.replace("[[devices]]", f'[[mps_shares]]\nmodel_id = "BACKGROUND"\nthread_percentage = {mps_share}\n\n[[devices]]', 1)
    dest.write_text(text)
    return dest


FAKE_CONFIG = """schema_version = 1
execution_kind = "cpu_fake"
mode = "{mode}"
fixture_mode = "resident"
model_registry = "configs/models_large.toml"
worker_slots = {slots}
max_outstanding = 512
max_request_bytes = 134217728  # as configs/host_*.toml: a larger batch is a bigger request

[[devices]]
visible_index = 0
models = ["mobilenet_v3_large", "resnet50", "encoder6"]

[batching.critical]
max_samples = 16
wait_ms = 2.0

[batching.background]
max_samples = 32
wait_ms = 5.0
"""


def card_uuid() -> str:
    text = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], capture_output=True, text=True,
                          check=True).stdout.split()
    if len(text) != 1:
        raise SystemExit(f"this session is for one card, nvidia-smi lists {len(text)}")
    return text[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rehearsal", action="store_true", help="fake workers and short phases: proves every stage runs")
    ap.add_argument("--critical", default="resnet50")
    ap.add_argument("--critical-samples", type=int, default=16)
    ap.add_argument("--background", default="encoder6")
    ap.add_argument("--background-request-samples", type=int, default=4)
    ap.add_argument("--cap-ladder", default="4,8,16,32", help="background batch caps to calibrate")
    ap.add_argument("--retry-scale", type=float, default=0.7, help="one retry at this share of the derived load if the measured floor is too high")
    ap.add_argument("--cv", type=float, default=1.5)
    ap.add_argument("--arms", default="streams,contexts_mps", help="comma list from: streams, contexts_mps")
    ap.add_argument("--cal-seed", type=int, default=20000)
    ap.add_argument("--eval-seed", type=int, default=21000)
    ap.add_argument("--short", action="store_true", help="real card, short phases and few repetitions: proves the real-card path "
                    "(card identity, real profile, MPS check) cheaply; results are not evidence")
    ap.add_argument("--try-mig", action="store_true", help="last stage: try to enable MIG, record the outcome, always restore")
    args = ap.parse_args()
    s = Session(args)
    rehearsal = args.rehearsal
    ladder = tuple(int(x) for x in args.cap_ladder.split(","))
    arms = set(args.arms.split(","))
    phase_s, cal_reps, eval_reps = (2.0, 1, 2) if rehearsal else (4.0, 1, 2) if args.short else (12.0, 2, 5)
    prof_repeats, prof_window = (2, 2.0) if rehearsal else (2, 3.0) if args.short else (3, 6.0)
    settle_s = 0.5 if rehearsal else 1.0 if args.short else 2.0  # warm-up and cool-down around each profile run
    cooldown_s = 0.5 if rehearsal else 2.0 if args.short else 4.0  # between matrix runs
    uuid = None if rehearsal else card_uuid()
    placement = "resident"  # fixture_mode of the fake configs here and of configs/host_*.toml
    s.log(f"session start: critical {args.critical}x{args.critical_samples}, background {args.background}, arms {sorted(arms)}, "
          f"{'REHEARSAL on fake workers' if rehearsal else 'real card ' + str(uuid)}")

    # ---- configs for this card ----
    cfg_dir = s.out / "configs"
    cfg_dir.mkdir()
    if rehearsal:
        streams_cfg = cfg_dir / "streams.toml"
        streams_cfg.write_text(FAKE_CONFIG.format(mode="streams", slots=2))
        contexts_cfg = cfg_dir / "contexts.toml"
        contexts_cfg.write_text(FAKE_CONFIG.format(mode="contexts", slots=1))
    else:
        streams_cfg = single_card_config(ROOT / "configs/host_streams.toml", cfg_dir / "streams.toml", None, uuid)
        contexts_cfg = single_card_config(ROOT / "configs/host_contexts.toml", cfg_dir / "contexts.toml", None, uuid)
    mps_cfgs = {}
    for share in (25, 50):
        path = single_card_config(contexts_cfg, cfg_dir / f"contexts_mps{share}.toml", share, None)
        path.write_text(path.read_text().replace("BACKGROUND", args.background))
        mps_cfgs[share] = path

    # ---- profile ----
    prof_modes = {"streams": str(streams_cfg)}  # only the interference policy reads the profile, and it runs in streams mode
    prof_cfg = s.out / "profile.toml"
    prof_cfg.write_text(profile_text("a100_scenario", args.critical, args.critical_samples, args.background, ladder,
                                     prof_modes, prof_repeats, prof_window, settle_s))
    s.run("profile", s.cli + ["profile", "--profile", str(prof_cfg), "--out", str(s.out / "profile")], "profile.log")
    store_path = s.out / "profile" / "profile.json"

    from adaptive_inference_serving.profile.store import ProfileStore
    from adaptive_inference_serving.profile.keys import Missing
    from p5_3_report import load
    store = ProfileStore.inspect(store_path)

    def solo(mode: str):
        e = store.lookup_solo(mode, args.critical, args.critical_samples, placement)
        if isinstance(e, Missing):
            s.stop(f"the profile has no solo record for {args.critical} x {args.critical_samples} in {mode}: {e.reason}")
        return e

    # ---- load: derived from the solo measurement, one fallback to a lower utilization, no search ----
    plan = floor_miss = None
    chosen_target = None
    solo_est = solo("streams")
    attempts = (1.0, args.retry_scale)
    for i, scale in enumerate(attempts):
        plan = derive_load(solo_est.p50_ns, solo_est.p95_ns, solo_est.overhead_ns, args.cv, scale=scale)
        tag = f"u{round(plan.utilization * 100):02d}"
        for suffix, background in (("", args.background), ("_floor", None)):
            (s.out / f"load{suffix}_{tag}.toml").write_text(scenario_text(
                f"a100_load{suffix}_{tag}", plan, args.critical, args.critical_samples, args.cv, phase_s, cal_reps,
                args.cal_seed, background, args.background_request_samples, 8))
        s.log(f"derived load at {plan.utilization:.0%} busy: {plan.busy_rate_per_s}/s, quiet {plan.quiet_rate_per_s}/s, deadline "
              f"{plan.deadline_ms} ms (solo batch {plan.solo_ms:.1f} ms), predicted floor miss {plan.predicted_miss:.2%}")
        floor_suite = s.out / f"suite_floor_{tag}.toml"
        floor_suite.write_text(suite_text(
            f"a100_floor_{tag}", str(streams_cfg), "streams", str(s.out / f"load_floor_{tag}.toml"), cal_reps, args.cal_seed,
            [{"name": "uncontrolled", "label": "floor"}], "critical stream alone on the card: the best any policy can do", cooldown_s, rehearsal))
        s.matrix(f"floor_{tag}", floor_suite, s.out / f"floor_{tag}", need_background=False)
        rows = [r for by in load([str(s.out / f"floor_{tag}")]).values() for rows_ in by.values() for r in rows_ if r["status"] == "complete"]
        floor_miss = statistics.median(r["miss"] for r in rows)
        s.log(f"critical-only miss at {plan.utilization:.0%}: {floor_miss:.2f}%")
        if floor_miss <= FLOOR_LIMIT_PERCENT:
            chosen_target = tag
            break
        s.log(f"load {plan.utilization:.0%} is too hot (floor above {FLOOR_LIMIT_PERCENT}%)" + ("; one retry at a lower load" if i + 1 < len(attempts) else ""))
    if chosen_target is None:
        s.stop("neither the derived load nor the retry gave a critical-only miss within the limit; the card or deadline needs a person's look")
    scenario = s.out / f"load_{chosen_target}.toml"

    # ---- calibration: caps and miss budgets on calibration seeds ----
    cal_policies = [gate_policy(c, ladder) for c in ladder] + [
        {"name": "interference", "label": f"mb{round(b * 100):02d}", "fields": {
            "profile_path": str(store_path), "critical_model_id": args.critical, "critical_samples": args.critical_samples,
            "critical_deadline_ms": plan.deadline_ms, "safety_margin_ms": 2.0, "miss_budget": b}} for b in MISS_BUDGETS]
    cal_suite = s.out / "suite_cal.toml"
    cal_suite.write_text(suite_text("a100_cal", str(streams_cfg), "streams", str(scenario), cal_reps, args.cal_seed + 100,
                                    cal_policies, "calibration seeds: background caps and the interference miss budget", cooldown_s, rehearsal))
    s.matrix("calibration", cal_suite, s.out / "cal", need_background=True)
    cells = next(iter(load([str(s.out / "cal")]).values()))
    cap_label, cap_why = pick_by_rule(cells, floor_miss, "cap")
    mb_label, mb_why = pick_by_rule(cells, floor_miss, "mb")
    if cap_label is None or mb_label is None:
        s.stop(f"calibration produced no usable cap ({cap_why}) or miss budget ({mb_why})")
    cap = int(cap_label[3:])
    budget = int(mb_label[2:]) / 100
    s.log(f"calibration chose cap {cap} ({cap_why}) and miss budget {budget} ({mb_why})")
    floor_ratio = math.ceil(floor_miss / 0.5) * 0.5 / 100 or 0.005

    # ---- held-out comparison ----
    def held_out(stage: str, config: Path, mode: str, policies: list[dict], seed: int, note: str, need_bg: bool = True) -> None:
        suite = s.out / f"suite_{stage}.toml"
        scn = s.out / f"load_{chosen_target}_eval.toml"
        if not scn.exists():
            scn.write_text(scenario.read_text().replace(f"repetitions = {cal_reps}", f"repetitions = {eval_reps}")
                           .replace(f"seed_base = {args.cal_seed}", f"seed_base = {args.eval_seed}"))
        suite.write_text(suite_text(f"a100_{stage}", str(config), mode, str(scn), eval_reps, seed, policies, note, cooldown_s, rehearsal))
        s.matrix(stage, suite, s.out / stage, need_bg)

    interference = {"name": "interference", "label": "interference", "fields": {
        "profile_path": str(store_path), "critical_model_id": args.critical, "critical_samples": args.critical_samples,
        "critical_deadline_ms": plan.deadline_ms, "safety_margin_ms": 2.0, "miss_budget": budget}}
    adaptive = {"name": "adaptive", "label": "adaptive", "control": {
        "cap_ladder": list(ladder), "floor_miss_ratio": f"{floor_ratio:.3f}", "target_miss_ratio": "0.020"}}
    if "streams" in arms:
        held_out("eval_streams", streams_cfg, "streams",
                 [{"name": "uncontrolled"}, gate_policy(cap, ladder, f"cap{cap}"), adaptive, interference], args.eval_seed,
                 f"held-out seeds: streams mode, calibration chose cap {cap} and miss budget {budget}")
    if "contexts_mps" in arms:
        held_out("eval_contexts", contexts_cfg, "contexts", [{"name": "uncontrolled"}, gate_policy(cap, ladder, f"cap{cap}")],
                 args.eval_seed + 100, "held-out seeds: contexts mode without MPS")
        if rehearsal or shutil.which("nvidia-cuda-mps-control"):
            if not rehearsal:
                if subprocess.run(["nvidia-cuda-mps-control", "-d"]).returncode != 0:
                    s.stop("the MPS daemon did not start")
                time.sleep(2)
            try:
                held_out("eval_contexts_mps", contexts_cfg, "contexts",
                         [{"name": "uncontrolled"}, gate_policy(cap, ladder, f"cap{cap}")], args.eval_seed + 200,
                         "held-out seeds: contexts mode under the MPS daemon, no share limits")
                for share, path in mps_cfgs.items():
                    held_out(f"eval_mps_share{share}", path, "contexts", [{"name": "uncontrolled", "label": f"share{share}"}],
                             args.eval_seed + 300 + share, f"held-out seeds: background worker limited to {share}% of the SMs under MPS")
            finally:
                if not rehearsal:
                    subprocess.run("echo quit | nvidia-cuda-mps-control", shell=True, capture_output=True)
        else:
            s.log("nvidia-cuda-mps-control not found: the MPS arms are skipped (recorded, not silent)")

    # ---- MIG probe: last, because enabling it changes how the whole card is seen ----
    if args.try_mig and not rehearsal:
        s.log("mig probe: start")
        probe = {}
        for step, cmd in (("enable", ["nvidia-smi", "-i", "0", "-mig", "1"]), ("state", ["nvidia-smi", "-i", "0", "--query-gpu=mig.mode.current,mig.mode.pending", "--format=csv"]),
                          ("restore", ["nvidia-smi", "-i", "0", "-mig", "0"])):
            r = subprocess.run(cmd, capture_output=True, text=True)
            probe[step] = {"code": r.returncode, "out": (r.stdout + r.stderr).strip()[-600:]}
        (s.out / "mig_probe.json").write_text(json.dumps(probe, indent=2))
        s.log(f"mig probe: enable exit {probe['enable']['code']}: {probe['enable']['out'][-120:]!r}")

    summary = {"critical": args.critical, "critical_samples": args.critical_samples, "background": args.background,
               "utilization": plan.utilization, "busy_rate_per_s": plan.busy_rate_per_s, "deadline_ms": plan.deadline_ms,
               "floor_miss_percent": floor_miss, "cap": cap, "miss_budget": budget, "arms": sorted(arms),
               "rehearsal": rehearsal, "minutes": round((time.monotonic() - s.started) / 60, 1)}
    (s.out / "session_summary.json").write_text(json.dumps(summary, indent=2))
    with tarfile.open(s.out.with_name(s.out.name + ".tar.gz"), "w:gz") as tar:
        tar.add(s.out, arcname=s.out.name)
    s.log(f"SESSION DONE: {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
