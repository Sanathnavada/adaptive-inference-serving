"""Strict TOML configuration. Unknown keys, wrong types and missing required keys are errors with a path."""

import dataclasses
import hashlib
import json
import re
import tomllib
import types
import typing
from pathlib import Path
from typing import Any, Literal

from adaptive_inference_serving.errors import ConfigError


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        return build(tp, value, where)
    if origin is typing.Union or origin is types.UnionType:
        args = typing.get_args(tp)
        if value is None and type(None) in args:
            return None
        errors = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return _coerce(arg, value, where)
            except ConfigError as exc:
                errors.append(str(exc))
        raise ConfigError(f"{where}: no variant matched ({'; '.join(errors)})")
    if origin is Literal:
        if value not in typing.get_args(tp):
            raise ConfigError(f"{where}: {value!r} not in {typing.get_args(tp)}")
        return value
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list")
        (item,) = typing.get_args(tp)
        return [_coerce(item, v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list")
        (item, _ellipsis) = typing.get_args(tp)
        return tuple(_coerce(item, v, f"{where}[{i}]") for i, v in enumerate(value))
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected a bool")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string")
        return value
    raise ConfigError(f"{where}: unsupported config type {tp!r}")


def build[T](cls: type[T], data: Any, where: str = "config") -> T:
    """Construct dataclass `cls` from a mapping, rejecting unknown keys and bad types."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a table")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for name, f in fields.items():
        if name in data:
            kwargs[name] = _coerce(hints[name], data[name], f"{where}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where}: missing required key '{name}'")
    return cls(**kwargs)


def load_toml[T](cls: type[T], path: str | Path) -> T:
    path = Path(path)
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    return build(cls, data, str(path))


def to_plain(obj: Any) -> Any:
    """Dataclass tree to JSON-ready dicts/lists."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(to_plain(v) for v in obj)
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    return obj


def canonical_json(obj: Any) -> str:
    return json.dumps(to_plain(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(obj: Any) -> str:
    """SHA-256 of the canonical JSON form. Stable across key order and processes."""
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


# ---- run configuration (configs/local.toml) ----


@dataclasses.dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    response_timeout_ms: int = 30000
    journal_segment_mib: int = 64  # serve mode rotates the journal at this size
    journal_max_segments: int = 0  # 0 keeps every segment; a positive cap deletes the oldest and records it
    gc_idle_sweep_s: float = 30.0  # serve mode runs a full garbage collection this often while nothing is outstanding; 0 never does


@dataclasses.dataclass(frozen=True)
class DeviceConfig:
    visible_index: int
    models: list[str]
    expected_uuid: str | None = None  # physical GPU this index must resolve to; a mismatch stops the worker at start


@dataclasses.dataclass(frozen=True)
class StagingConfig:
    """Staged execution with a hold (design 4.2.2): batches of the listed classes run as stages, and the controller can hold them
    between stages while urgent work is waiting or running on the device."""
    enabled: bool = False
    stages: int = 4  # target stages per forward pass (a model with fewer units gets fewer)
    lookahead_stages: int = 0  # stages queued on the GPU beyond the running one; a hold takes effect after at most 1 + this many stages
    hold_max_ms: float = 200.0  # a held batch resumes after this long even if the hold persists (journaled as a forced release)
    classes: tuple[str, ...] = ("background",)


@dataclasses.dataclass(frozen=True)
class MpsShareConfig:
    model_id: str
    thread_percentage: int  # share of the SMs this model's worker may use under the CUDA MPS daemon (1 to 100)


@dataclasses.dataclass(frozen=True)
class BatchClassConfig:
    max_samples: int
    wait_ms: float


@dataclasses.dataclass(frozen=True)
class BatchingConfig:
    critical: BatchClassConfig = BatchClassConfig(max_samples=4, wait_ms=2.0)
    background: BatchClassConfig = BatchClassConfig(max_samples=8, wait_ms=5.0)


@dataclasses.dataclass(frozen=True)
class StreamPriorityConfig:
    """CUDA stream priority per traffic class (streams mode only). Lower numbers are higher priority; 0 is the default.
    The allowed range is a property of the device and is checked by the worker at startup."""
    critical: int = 0
    background: int = 0


@dataclasses.dataclass(frozen=True)
class AdaptiveConfig:
    target_on_time: float = 0.95
    interval_ms: int = 500
    window_ms: int = 5000
    min_deadline_observations: int = 30
    enter_high_ticks: int = 2
    exit_low_ticks: int = 4
    cooldown_ms: int = 2000
    background_credits_max: int = 1


@dataclasses.dataclass(frozen=True)
class RunConfig:
    schema_version: int
    execution_kind: Literal["real_cuda", "cpu_fake", "simulation"]
    mode: Literal["serial", "streams", "contexts"]
    model_registry: str
    devices: list[DeviceConfig]
    worker_slots: int = 2
    same_instance_overlap: bool = False
    fixture_mode: Literal["host", "resident"] = "host"
    memory_reserve_fraction: float = 0.15
    memory_reserve_min_bytes: int = 268435456
    worker_heartbeat_ms: int = 2000
    worker_timeout_ms: int = 10000
    worker_restart_max: int = 0  # restarts allowed per worker over a run; 0 (the default) leaves a failed worker down
    worker_restart_backoff_ms: float = 500.0  # wait between a failure and the restart
    max_outstanding: int = 512
    max_queue_per_key: int = 256
    max_request_bytes: int = 16777216
    queue_max_residence_ms: int = 30000
    expiry_policy: Literal["serve_late", "drop_expired"] = "serve_late"
    server: ServerConfig = ServerConfig()
    batching: BatchingConfig = BatchingConfig()
    stream_priority: StreamPriorityConfig = StreamPriorityConfig()
    staging: StagingConfig = StagingConfig()
    mps_shares: tuple[MpsShareConfig, ...] = ()  # per-model SM share, contexts mode under an MPS daemon; unset models are unlimited
    adaptive: AdaptiveConfig = AdaptiveConfig()


def validate_run_config(cfg: RunConfig) -> None:
    if cfg.schema_version != 1:
        raise ConfigError(f"unsupported schema_version {cfg.schema_version}")
    if not cfg.devices:
        raise ConfigError("config.devices: at least one device is required")
    idx = [d.visible_index for d in cfg.devices]
    if len(set(idx)) != len(idx):
        raise ConfigError(f"config.devices: duplicate visible_index in {idx}")
    uuids = [d.expected_uuid for d in cfg.devices if d.expected_uuid]
    if len(set(uuids)) != len(uuids):
        raise ConfigError("config.devices: two devices expect the same expected_uuid")
    if cfg.mode in {"serial", "contexts"} and cfg.worker_slots != 1:
        raise ConfigError(f"config.worker_slots must be 1 in {cfg.mode} mode (one credit per worker process in "
                          "contexts mode, one in flight per device in serial mode)")
    st = cfg.staging
    if st.enabled:
        if cfg.mode == "serial":
            raise ConfigError("config.staging.enabled needs mode = \"streams\" or \"contexts\": in serial mode a held batch would keep the only credit, so urgent work could never start")
        if st.stages < 2:
            raise ConfigError(f"config.staging.stages must be at least 2, got {st.stages}")
        if st.lookahead_stages < 0:
            raise ConfigError(f"config.staging.lookahead_stages must be >= 0, got {st.lookahead_stages}")
        if st.hold_max_ms <= 0:
            raise ConfigError(f"config.staging.hold_max_ms must be positive, got {st.hold_max_ms}")
        if not st.classes or not set(st.classes) <= {"critical", "background"}:
            raise ConfigError(f"config.staging.classes must be a non-empty subset of critical and background, got {list(st.classes)}")
    if cfg.mps_shares:
        if cfg.mode != "contexts":
            raise ConfigError("config.mps_shares only applies to mode = \"contexts\" (one worker process per model)")
        ids = [s.model_id for s in cfg.mps_shares]
        if len(set(ids)) != len(ids):
            raise ConfigError(f"config.mps_shares: a model may appear once, got {ids}")
        resident = {m for d in cfg.devices for m in d.models}
        for s in cfg.mps_shares:
            if s.model_id not in resident:
                raise ConfigError(f"config.mps_shares: model {s.model_id!r} is not resident on any device ({sorted(resident)})")
            if not 1 <= s.thread_percentage <= 100:
                raise ConfigError(f"config.mps_shares[{s.model_id}]: thread_percentage must be within 1 and 100, got {s.thread_percentage}")
    if cfg.stream_priority != StreamPriorityConfig() and cfg.mode != "streams":
        raise ConfigError("config.stream_priority only applies to mode = \"streams\" (one process, several streams); "
                          f"mode is {cfg.mode!r}")
    if cfg.stream_priority.critical > 0 or cfg.stream_priority.background > 0:
        raise ConfigError("config.stream_priority values must be <= 0 (0 is default priority, more negative is higher)")
    if cfg.server.host not in {"127.0.0.1", "localhost", "::1"}:
        raise ConfigError("config.server.host must be loopback: the service has no authentication or TLS")
    if cfg.server.gc_idle_sweep_s < 0:
        raise ConfigError(f"config.server.gc_idle_sweep_s must be >= 0 (0 never sweeps), got {cfg.server.gc_idle_sweep_s}")
    if cfg.worker_slots < 1:
        raise ConfigError("config.worker_slots must be >= 1")
    if not 0 <= cfg.worker_restart_max <= 10 or cfg.worker_restart_backoff_ms < 0:
        raise ConfigError("config.worker_restart_max must be within 0 and 10 and worker_restart_backoff_ms >= 0")
    if not 0 <= cfg.memory_reserve_fraction < 1:
        raise ConfigError("config.memory_reserve_fraction must be in [0, 1)")
    for name in ("max_outstanding", "max_queue_per_key", "max_request_bytes", "queue_max_residence_ms"):
        if getattr(cfg, name) < 1:
            raise ConfigError(f"config.{name} must be >= 1")


def load_run_config(path: str | Path) -> RunConfig:
    cfg = load_toml(RunConfig, path)
    validate_run_config(cfg)
    return cfg


# ---- scenario configuration (configs/scenarios/*.toml) ----


@dataclasses.dataclass(frozen=True)
class TrafficConfig:
    model_id: str
    traffic_class: Literal["critical", "background"]
    distribution: Literal["poisson", "periodic", "gamma"] = "poisson"
    rate_per_s: float = 0.0  # unused by closed-loop streams
    request_samples: int = 1
    deadline_ms: float | None = None
    phase_start_s: float = 0.0
    phase_end_s: float | None = None
    fixture_seed: int = 0
    closed_loop: bool = False  # background only: keep `in_flight` requests outstanding, offer the next on completion
    in_flight: int = 1
    cv: float = 1.0  # gamma only: coefficient of variation of the gaps (1 is Poisson, above 1 is burstier); the mean rate is rate_per_s


@dataclasses.dataclass(frozen=True)
class ScenarioConfig:
    name: str
    duration_s: float
    traffic: list[TrafficConfig]
    drain_timeout_s: float = 30.0
    warmup_s: float = 0.0
    repetitions: int = 1
    seed_base: int = 0


def validate_scenario(sc: ScenarioConfig) -> None:
    if sc.duration_s <= 0 or sc.warmup_s < 0 or sc.warmup_s >= sc.duration_s:
        raise ConfigError("scenario: need 0 <= warmup_s < duration_s")
    if sc.drain_timeout_s < 0 or sc.repetitions < 1:
        raise ConfigError("scenario: drain_timeout_s >= 0 and repetitions >= 1 required")
    if not sc.traffic:
        raise ConfigError("scenario: at least one [[traffic]] stream is required")
    for i, t in enumerate(sc.traffic):
        where = f"scenario.traffic[{i}]"
        if t.closed_loop:
            if t.traffic_class != "background" or t.deadline_ms is not None or t.in_flight < 1:
                raise ConfigError(f"{where}: closed_loop is for background streams without a deadline, in_flight >= 1")
        elif t.rate_per_s <= 0:
            raise ConfigError(f"{where}: rate_per_s must be > 0")
        if t.request_samples < 1:
            raise ConfigError(f"{where}: request_samples must be >= 1")
        if t.distribution == "gamma" and t.cv <= 0:
            raise ConfigError(f"{where}: cv must be > 0 for gamma arrivals")
        if t.distribution != "gamma" and t.cv != 1.0:
            raise ConfigError(f"{where}: cv applies only to the gamma distribution")
        end = sc.duration_s if t.phase_end_s is None else t.phase_end_s
        if not 0 <= t.phase_start_s < end <= sc.duration_s:
            raise ConfigError(f"{where}: need 0 <= phase_start_s < phase_end_s <= duration_s")
        if t.traffic_class == "critical" and t.deadline_ms is None:
            raise ConfigError(f"{where}: critical traffic needs deadline_ms")
        if t.deadline_ms is not None and t.deadline_ms <= 0:
            raise ConfigError(f"{where}: deadline_ms must be > 0")


def load_scenario(path: str | Path) -> ScenarioConfig:
    sc = load_toml(ScenarioConfig, path)
    validate_scenario(sc)
    return sc


# ---- suite configuration (configs/suites/*.toml) ----


@dataclasses.dataclass(frozen=True)
class ControlConfig:
    """Settings of the `controlled_gate`, `scheduled_gate` and `adaptive` policies (design 8). Only the first four apply to
    `controlled_gate`; `rate_bounds_per_s` and `rate_caps` drive `scheduled_gate`; the rest drive the `adaptive` control loop."""
    cap_ladder: tuple[int, ...] = (2, 4, 8)  # background batch caps in samples, ascending: the knob's rungs
    cap: int | None = None  # starting rung; None: the largest
    credits: int = 1  # background batches a device may run at once (the limit and the starting value)
    window_s: float = 5.0  # rolling window for the window statistics
    tick_ms: float = 500.0  # how often the loop looks at the window
    target_miss_ratio: float = 0.05  # misses tolerated above the floor: more than floor + target is a violation
    floor_miss_ratio: float = 0.0  # the critical stream's own miss ratio with no background work (P5.0 calibration)
    confidence_z: float = 1.645  # high risk needs the Wilson lower bound of the miss ratio above the target
    restore_fraction: float = 0.5  # low risk: miss ratio at or below this fraction of the target
    min_matured: int = 30  # judged critical requests needed before the miss ratio is trusted
    enter_high_ticks: int = 2  # consecutive high-risk ticks before protecting (severe risk acts at once)
    exit_low_ticks: int = 4  # consecutive low-risk ticks before one restore step
    cooldown_ms: float = 2000.0  # minimum time after any change before a restore step
    severe_queue_depth: int = 4  # this many critical requests queued is severe at once
    slack_margin_ms: float = 5.0  # two or more queued with the oldest this close to its deadline is severe
    max_backoff_doublings: int = 3  # each failed restore doubles the low ticks needed, up to this many times
    rate_bounds_per_s: tuple[float, ...] = ()  # scheduled_gate: ascending critical arrival rates (per second) at which the cap changes
    rate_caps: tuple[int, ...] = ()  # scheduled_gate: cap below the first bound, between bounds, and at or above the last (one more entry than bounds)


def validate_control(c: ControlConfig, where: str = "control") -> None:
    ladder = c.cap_ladder
    if not ladder or any(v < 1 for v in ladder) or list(ladder) != sorted(set(ladder)):
        raise ConfigError(f"{where}.cap_ladder must be positive integers in strictly ascending order, got {ladder}")
    if c.cap is not None and c.cap not in ladder:
        raise ConfigError(f"{where}.cap {c.cap} is not a rung of cap_ladder {ladder}")
    if c.credits < 0:
        raise ConfigError(f"{where}.credits must be >= 0, got {c.credits}")
    for name in ("window_s", "tick_ms", "confidence_z", "slack_margin_ms"):
        if getattr(c, name) <= 0:
            raise ConfigError(f"{where}.{name} must be > 0, got {getattr(c, name)}")
    if not 0 < c.target_miss_ratio < 1 or not 0 < c.restore_fraction <= 1:
        raise ConfigError(f"{where}: target_miss_ratio must be within 0 and 1 and restore_fraction within 0 and 1")
    if not 0 <= c.floor_miss_ratio < 1 or c.floor_miss_ratio + c.target_miss_ratio >= 1:
        raise ConfigError(f"{where}: floor_miss_ratio must be within 0 and 1 and floor plus target below 1")
    if c.tick_ms / 1000 > c.window_s:
        raise ConfigError(f"{where}.tick_ms must not exceed window_s")
    for name in ("min_matured", "enter_high_ticks", "exit_low_ticks", "severe_queue_depth"):
        if getattr(c, name) < 1:
            raise ConfigError(f"{where}.{name} must be >= 1, got {getattr(c, name)}")
    if c.cooldown_ms < 0 or c.max_backoff_doublings < 0:
        raise ConfigError(f"{where}: cooldown_ms and max_backoff_doublings must be >= 0")
    if c.rate_caps or c.rate_bounds_per_s:
        if len(c.rate_caps) != len(c.rate_bounds_per_s) + 1:
            raise ConfigError(f"{where}: rate_caps needs one more entry than rate_bounds_per_s, got {len(c.rate_caps)} caps "
                              f"for {len(c.rate_bounds_per_s)} bounds")
        if any(b <= 0 for b in c.rate_bounds_per_s) or list(c.rate_bounds_per_s) != sorted(set(c.rate_bounds_per_s)):
            raise ConfigError(f"{where}.rate_bounds_per_s must be positive and strictly ascending, got {c.rate_bounds_per_s}")
        if any(cap not in c.cap_ladder for cap in c.rate_caps):
            raise ConfigError(f"{where}.rate_caps must be rungs of cap_ladder {c.cap_ladder}, got {c.rate_caps}")


@dataclasses.dataclass(frozen=True)
class PolicyEntry:
    name: Literal["fifo_serial", "round_robin", "least_work", "uncontrolled", "static_gate", "paced", "interference",
                  "controlled_gate", "scheduled_gate", "adaptive"]
    pace_rate_samples_per_s: float | None = None
    pace_burst_samples: int = 8
    profile_path: str | None = None
    critical_model_id: str | None = None
    critical_samples: int | None = None
    critical_deadline_ms: float | None = None
    safety_margin_ms: float = 2.0
    when_exposed: Literal["admit", "hold"] = "admit"
    miss_budget: float | None = None
    arrival_window_s: float = 10.0
    control: ControlConfig = ControlConfig()
    label: str | None = None  # run directory name for this entry; needed when a policy appears more than once


@dataclasses.dataclass(frozen=True)
class SuiteConfig:
    name: str
    config: str
    scenarios: list[str]
    policies: list[PolicyEntry]
    repetitions: int = 3
    seed_base: int = 0
    cooldown_s: float = 3.0
    expect_mode: str | None = None  # the run config's execution mode; a mismatch is a config error
    expect_background_max_samples: int | None = None  # the run config's background batch cap
    max_retries: int = 2  # re-runs of a run invalidated only by generator lag or mid-run service drift (0 to 5)
    live: bool = False  # cpu_fake configs only: run the live service on fake workers instead of the simulation (rehearsals; closed-loop background needs it)


def load_suite(path: str | Path) -> SuiteConfig:
    suite = load_toml(SuiteConfig, path)
    if not suite.scenarios or not suite.policies or suite.repetitions < 1:
        raise ConfigError("suite: needs scenarios, policies and repetitions >= 1")
    if not 0 <= suite.max_retries <= 5:
        raise ConfigError(f"suite {suite.name}: max_retries must be within 0 to 5, got {suite.max_retries}")
    for p in suite.policies:
        if p.name == "paced" and not p.pace_rate_samples_per_s:
            raise ConfigError("suite: the paced policy needs pace_rate_samples_per_s")
        if p.name == "interference" and not (p.profile_path and p.critical_model_id and p.critical_samples
                                             and p.critical_deadline_ms):
            raise ConfigError("suite: the interference policy needs profile_path, critical_model_id, "
                              "critical_samples and critical_deadline_ms")
        if p.miss_budget is not None and not 0.0 <= p.miss_budget <= 1.0:
            raise ConfigError(f"suite: miss_budget must be within 0 to 1, got {p.miss_budget}")
        if p.arrival_window_s <= 0:
            raise ConfigError(f"suite: arrival_window_s must be positive, got {p.arrival_window_s}")
        validate_control(p.control, f"suite {suite.name} policy {p.label or p.name} control")
        if p.label is not None and not re.fullmatch(r"[A-Za-z0-9.-]+", p.label):
            raise ConfigError(f"suite: label {p.label!r} may only hold letters, digits, dot and dash")
    names = [p.label or p.name for p in suite.policies]
    if len(set(names)) != len(names):
        raise ConfigError(f"suite: policy entries need distinct names or labels, got {names}")
    if suite.expect_mode is not None or suite.expect_background_max_samples is not None:
        run_config = load_run_config(suite.config)
        if suite.expect_mode is not None and run_config.mode != suite.expect_mode:
            raise ConfigError(f"suite {suite.name}: expects mode {suite.expect_mode!r} but {suite.config} runs "
                              f"{run_config.mode!r}")
        cap = run_config.batching.background.max_samples
        if suite.expect_background_max_samples is not None and cap != suite.expect_background_max_samples:
            raise ConfigError(f"suite {suite.name}: expects a background batch cap of "
                              f"{suite.expect_background_max_samples} but {suite.config} sets {cap}")
    return suite


# ---- profile campaign configuration (configs/profiles/*.toml) ----


@dataclasses.dataclass(frozen=True)
class ProfileModelEntry:
    model_id: str
    sizes: list[int]  # physical batch sizes to profile; each must be one of the model's allowed batches


@dataclasses.dataclass(frozen=True)
class ProfileModeEntry:
    name: str  # a label for the report; the execution mode itself comes from `config`
    config: str
    pairs: bool = True  # False: solo only (a serial device cannot co-run)


@dataclasses.dataclass(frozen=True)
class ProfileConfig:
    name: str
    models: list[ProfileModelEntry]
    modes: list[ProfileModeEntry]
    repeats: int = 3
    window_s: float = 8.0
    warmup_s: float = 2.0
    drain_timeout_s: float = 5.0
    cooldown_s: float = 2.0
    seed_base: int = 9000
    max_runs: int = 0  # 0: no cap; otherwise stop planning after this many runs (reported, not silent)


def load_profile_config(path: str | Path) -> ProfileConfig:
    cfg = load_toml(ProfileConfig, path)
    if not cfg.models or not cfg.modes or cfg.repeats < 1:
        raise ConfigError(f"{path}: needs models, modes and repeats >= 1")
    if cfg.window_s <= 0 or cfg.warmup_s < 0 or cfg.max_runs < 0:
        raise ConfigError(f"{path}: need window_s > 0, warmup_s >= 0, max_runs >= 0")
    for m in cfg.models:
        if not m.sizes or any(s < 1 for s in m.sizes) or len(set(m.sizes)) != len(m.sizes):
            raise ConfigError(f"{path}: models.{m.model_id}.sizes must be distinct positive integers")
    return cfg
