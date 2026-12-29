"""Suite planning and execution. Runs are grouped in blocks (one scenario, one repetition, one seed), and the
policy order inside a block is shuffled with a seed, so thermal drift is not confounded with policy. Every
policy in a block sees the identical arrival trace."""

import dataclasses
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from adaptive_inference_serving.bench.live import run_live
from adaptive_inference_serving.bench.run import run_fake
from adaptive_inference_serving.config import SuiteConfig, fingerprint, load_run_config, load_scenario
from adaptive_inference_serving.errors import ConfigError
from adaptive_inference_serving.observe.manifest import code_identity
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.policies import PolicyConfig


@dataclass(frozen=True)
class RunSpec:
    run_name: str
    scenario_path: str
    policy: PolicyConfig
    seed: int
    block: int


def plan_suite(suite: SuiteConfig) -> list[RunSpec]:
    specs, block = [], 0
    for sc_path in suite.scenarios:
        scenario = load_scenario(sc_path)
        for rep in range(suite.repetitions):
            seed = suite.seed_base + rep
            policies = [PolicyConfig(**{f.name: getattr(p, f.name) for f in dataclasses.fields(p)})
                        for p in suite.policies]
            random.Random(f"{suite.seed_base}:{scenario.name}:{rep}").shuffle(policies)
            for pol in policies:
                specs.append(RunSpec(f"{scenario.name}__{pol.label or pol.name}__rep{rep}", sc_path, pol, seed, block))
            block += 1
    return specs


def reusable_run(run_dir: Path, scenario, policy, cfg, seed: int) -> bool:
    """A finished run is reused only if its manifest matches the exact configuration, seed and code."""
    try:
        m = json.loads((run_dir / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    code = code_identity()
    return (m["status"] == "complete" and m["config_hash"] == fingerprint(cfg) and m["scenario_hash"] == fingerprint(scenario)
            and m["policy_hash"] == fingerprint(policy) and m["seed"] == seed
            and m["code"]["commit"] == code["commit"] and m["code"]["diff_sha256"] == code["diff_sha256"])


def _execute(cfg, scenario, registry, seed: int, run_dir: Path, policy: PolicyConfig, solo, live: bool) -> None:
    if cfg.execution_kind == "cpu_fake" and not live:
        run_fake(cfg, scenario, registry, seed, run_dir, policy=policy)
    else:
        run_live(cfg, scenario, registry, seed, run_dir, policy, solo)


def calibrate_pace(suite: SuiteConfig, scenario_path: str, out_dir: str | Path, seeds: list[int] | None = None,
                   reference: str = "static_gate", solo=None) -> dict:
    """Pick the background rate for the paced control: run the reference policy on calibration seeds and take the
    median background samples/s it delivered. The calibration seeds must be disjoint from the suite's evaluation
    seeds, so the paced runs are not tuned on the data they are compared on."""
    evaluation = set(range(suite.seed_base, suite.seed_base + suite.repetitions))
    seeds = seeds or [suite.seed_base + 1000 + i for i in range(3)]
    if evaluation & set(seeds):
        raise ConfigError(f"calibration seeds {sorted(evaluation & set(seeds))} overlap the suite's evaluation seeds "
                          f"{sorted(evaluation)}; use disjoint seeds")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    cfg = load_run_config(suite.config)
    registry = ModelRegistry.load(cfg.model_registry)
    scenario = load_scenario(scenario_path)
    runs = []
    for seed in seeds:
        run_dir = out / f"calibration__{reference}__s{seed}"
        _execute(cfg, scenario, registry, seed, run_dir, PolicyConfig(reference), solo, suite.live)
        manifest = json.loads((run_dir / "manifest.json").read_text())
        summary = json.loads((run_dir / "summary.json").read_text())
        bg = summary["classes"].get("background")
        if manifest["status"] != "complete" or not bg:
            raise ConfigError(f"calibration run {run_dir.name} is {manifest['status']}: "
                              f"{manifest.get('invalidation_reason') or 'no background class in the scenario'}")
        runs.append({"run": run_dir.name, "seed": seed, "background_samples_per_s": bg["samples_per_s_in_window"]})
        time.sleep(suite.cooldown_s)
    rates = [r["background_samples_per_s"] for r in runs]
    result = {"reference_policy": reference, "scenario": scenario.name, "config_hash": fingerprint(cfg),
              "scenario_hash": fingerprint(scenario), "seeds": seeds, "runs": runs,
              "pace_rate_samples_per_s": round(statistics.median(rates), 2),
              "range_samples_per_s": [round(min(rates), 2), round(max(rates), 2)]}
    (out / "calibration.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def run_suite(suite: SuiteConfig, out_dir: str | Path, solo=None) -> list[dict]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_run_config(suite.config)
    registry = ModelRegistry.load(cfg.model_registry)
    index = []
    for spec in plan_suite(suite):
        run_dir = out / spec.run_name
        scenario = load_scenario(spec.scenario_path)
        entry = {"run": spec.run_name, "scenario": scenario.name, "policy": spec.policy.name, "seed": spec.seed,
                 "block": spec.block}
        if run_dir.exists() and reusable_run(run_dir, scenario, spec.policy, cfg, spec.seed):
            entry["status"] = "reused"
        else:
            if run_dir.exists():  # never overwrite: a stale or invalid attempt is kept under a new name
                run_dir.rename(out / f"{spec.run_name}.attempt-{int(time.time())}")
            retried: list[str] = []
            for attempt in range(suite.max_retries + 1):
                try:
                    _execute(cfg, scenario, registry, spec.seed, run_dir, spec.policy, solo, suite.live)
                    manifest = json.loads((run_dir / "manifest.json").read_text())
                    entry["status"] = manifest["status"]
                except Exception as exc:  # noqa: BLE001 - one broken run must not hide the others
                    entry["status"], entry["error"] = "error", f"{type(exc).__name__}: {exc}"
                    break
                time.sleep(suite.cooldown_s)
                timing_only = (manifest.get("quality") or {}).get("invalid_for_timing_only") is True
                if entry["status"] != "invalid" or not timing_only or attempt == suite.max_retries:
                    break
                retried.append(manifest.get("invalidation_reason") or "")  # kept as an attempt, never hidden
                run_dir.rename(out / f"{spec.run_name}.attempt-{int(time.time())}-timing")
            if retried:
                entry["attempts"], entry["retried_for"] = len(retried) + 1, retried
        index.append(entry)
        (out / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index
