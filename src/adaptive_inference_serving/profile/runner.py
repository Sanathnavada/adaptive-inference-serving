"""Profile campaign: plan the solo and pair runs, execute them through the normal live runner (so a profile run is
an ordinary immutable run directory), then aggregate the raw runs into a profile store. A pair run keeps both
models saturated (closed loop, one batch outstanding each), so one run yields both directions."""

import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from adaptive_inference_serving.bench.live import run_live
from adaptive_inference_serving.bench.matrix import reusable_run
from adaptive_inference_serving.config import ProfileConfig, ScenarioConfig, TrafficConfig, load_run_config
from adaptive_inference_serving.errors import ProfileError
from adaptive_inference_serving.profile.aggregate import build_records, observations_from_run
from adaptive_inference_serving.profile.keys import DeviceFingerprint
from adaptive_inference_serving.profile.store import priority_label, read_device_fingerprint, write_store
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig

PROFILE_POLICY = PolicyConfig("uncontrolled")  # no gate: every ready batch goes to a free slot


@dataclass(frozen=True)
class ProfileRun:
    name: str
    mode: str
    config_path: str
    streams: tuple[tuple[str, int], ...]  # (model_id, physical batch) closed-loop streams, one or two
    repeat: int
    seed: int


def plan_profile_runs(pc: ProfileConfig) -> tuple[list[ProfileRun], int]:
    """Solo run per (model, size) and, for modes that can co-run, one pair run per unordered model pair and size
    combination. Order is shuffled within each (mode, repeat) block with a fixed seed so thermal drift is not
    confounded with a model. Returns the runs and how many were cut by `max_runs`."""
    runs: list[ProfileRun] = []
    models = sorted(pc.models, key=lambda m: m.model_id)
    for mode in pc.modes:
        for rep in range(pc.repeats):
            block = [ProfileRun(f"{mode.name}__solo__{m.model_id}x{s}__r{rep}", mode.name, mode.config,
                                ((m.model_id, s),), rep, pc.seed_base + rep) for m in models for s in m.sizes]
            if mode.pairs:
                for a, b in itertools.combinations(models, 2):
                    for sa, sb in itertools.product(a.sizes, b.sizes):
                        block.append(ProfileRun(f"{mode.name}__pair__{a.model_id}x{sa}+{b.model_id}x{sb}__r{rep}",
                                                mode.name, mode.config, ((a.model_id, sa), (b.model_id, sb)), rep,
                                                pc.seed_base + rep))
            random.Random(f"{pc.seed_base}:{mode.name}:{rep}").shuffle(block)
            runs += block
    total = len(runs)
    if pc.max_runs and total > pc.max_runs:
        runs = runs[:pc.max_runs]
    return runs, total - len(runs)


def _scenario(pc: ProfileConfig, run: ProfileRun) -> ScenarioConfig:
    traffic = [TrafficConfig(model_id=m, traffic_class="background", closed_loop=True, in_flight=1,
                             request_samples=s) for m, s in run.streams]
    return ScenarioConfig(name=run.name, duration_s=pc.warmup_s + pc.window_s, warmup_s=pc.warmup_s,
                          drain_timeout_s=pc.drain_timeout_s, traffic=traffic, seed_base=run.seed)


def run_profile_campaign(pc: ProfileConfig, out_dir: str | Path, fake_spec=None) -> list[dict]:
    """Execute (or reuse) every planned run under `<out>/runs`. A finished run with the same config, seed and code
    is reused, so an interrupted campaign resumes. Each entry carries the run's status; nothing is hidden."""
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    planned, cut = plan_profile_runs(pc)
    index: list[dict] = [{"cut_by_max_runs": cut}] if cut else []
    registries: dict[str, tuple] = {}
    for run in planned:
        if run.config_path not in registries:
            cfg = load_run_config(run.config_path)
            registries[run.config_path] = (cfg, ModelRegistry.load(cfg.model_registry))
        cfg, registry = registries[run.config_path]
        scenario = _scenario(pc, run)
        run_dir = out / "runs" / run.name
        entry = {"run": run.name, "mode": run.mode, "streams": [list(s) for s in run.streams], "repeat": run.repeat}
        if run_dir.exists() and reusable_run(run_dir, scenario, PROFILE_POLICY, cfg, run.seed):
            entry["status"] = "reused"
        else:
            if run_dir.exists():
                run_dir.rename(out / "runs" / f"{run.name}.attempt-{int(time.time())}")
            try:
                run_live(cfg, scenario, registry, run.seed, run_dir, PROFILE_POLICY, fake_spec=fake_spec)
                entry["status"] = json.loads((run_dir / "manifest.json").read_text())["status"]
            except Exception as exc:  # noqa: BLE001 - one failed run must not hide the rest of the campaign
                entry["status"], entry["error"] = "error", f"{type(exc).__name__}: {exc}"
            time.sleep(pc.cooldown_s)
        index.append(entry)
        (out / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index


def check_campaign(pc: ProfileConfig, out_dir: str | Path, store_name: str = "profile.json") -> list[str]:
    """Problems that make a finished campaign unusable even though every run says "complete": a planned run that is
    missing or not complete, a profile run that did not serve every offered request (a profile run offers only valid
    work, so any rejection, failure or expiry is a setup error), and planned (victim, partner) cells absent from the
    store. An empty list means the store covers the plan."""
    out = Path(out_dir)
    planned, _ = plan_profile_runs(pc)
    problems: list[str] = []
    expected: set[tuple] = set()
    for run in planned:
        run_dir = out / "runs" / run.name
        if not (run_dir / "manifest.json").exists():
            problems.append(f"{run.name}: planned but never ran")
            continue
        status = json.loads((run_dir / "manifest.json").read_text())["status"]
        if status != "complete":
            problems.append(f"{run.name}: status {status}")
            continue
        served = json.loads((run_dir / "summary.json").read_text())["classes"].get("all", {})
        offered, succeeded = served.get("offered", 0), served.get("succeeded", 0)
        refused = {k: served.get(k, 0) for k in ("rejected", "failed", "expired") if served.get(k, 0)}
        if offered == 0 or succeeded == 0 or refused:
            problems.append(f"{run.name}: {succeeded} of {offered} offered requests served" +
                            (f", {refused}" if refused else ""))
        if len(run.streams) == 1:
            expected.add((run.mode, run.streams[0][0], run.streams[0][1], None, None))
        else:
            (a, sa), (b, sb) = run.streams
            expected |= {(run.mode, a, sa, b, sb), (run.mode, b, sb, a, sa)}
    store_path = out / store_name
    if not store_path.exists():
        problems.append(f"{store_path}: store was not built")
        return problems
    present = {(r["key"]["mode"], r["key"]["victim"], r["key"]["victim_samples"], r["key"]["partner"],
                r["key"]["partner_samples"]) for r in json.loads(store_path.read_text())["records"]}
    missing = sorted(expected - present, key=str)
    if missing:
        problems.append(f"{len(missing)} planned profile cells are missing from the store, first: {missing[0]}")
    return problems


def build_profile_store(out_dir: str | Path, store_name: str = "profile.json") -> Path:
    """Aggregate every complete run under `<out>/runs` into one store. Runs are grouped by the mode, input placement
    and stream priority their manifests record, so the store is derived from raw files alone."""
    out = Path(out_dir)
    groups: dict[tuple[str, str, str], list] = {}
    fingerprints: set[DeviceFingerprint] = set()
    skipped = []
    for run_dir in sorted((out / "runs").iterdir()):
        if not (run_dir / "manifest.json").exists() or ".attempt-" in run_dir.name:
            continue
        try:
            manifest, observations = observations_from_run(run_dir)
        except ProfileError as exc:
            skipped.append(str(exc))
            continue
        if len(manifest["devices"]) != 1:
            raise ProfileError(f"{run_dir.name}: a profile run must use exactly one device, got "
                               f"{len(manifest['devices'])}; profile each device with its own config")
        (uuid, dev), = manifest["devices"].items()
        fingerprints.add(read_device_fingerprint(uuid, manifest["execution_kind"], manifest["versions"].get("torch", "")))
        key = (dev["mode"], manifest["input_placement"], priority_label(dev.get("stream_priorities", {})))
        groups.setdefault(key, []).append((manifest, observations))
    if not groups:
        raise ProfileError(f"{out}: no complete profile runs to aggregate (skipped: {skipped[:3]})")
    if len(fingerprints) != 1:
        raise ProfileError(f"{out}: runs come from {len(fingerprints)} different device fingerprints; profile one at a time")
    records = [r for (mode, placement, priority), runs in sorted(groups.items())
               for r in build_records(runs, mode, placement, priority)]
    provenance = {"runs": sum(len(v) for v in groups.values()), "skipped_runs": skipped,
                  "config_hashes": sorted({m["config_hash"] for runs in groups.values() for m, _ in runs}),
                  "code": sorted({json.dumps(m["code"], sort_keys=True) for runs in groups.values() for m, _ in runs})}
    return write_store(out / store_name, next(iter(fingerprints)), records, provenance)
