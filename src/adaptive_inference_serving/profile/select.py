"""Pick an execution mode for a device and workload from measured profiles (ADR 003). The caller still honors an
explicit `mode` in config: this only says which configured mode the measurements favor, and why."""

from dataclasses import dataclass

from adaptive_inference_serving.profile.keys import Estimate, Missing
from adaptive_inference_serving.profile.store import ProfileStore


@dataclass(frozen=True, slots=True)
class Workload:
    critical_model: str
    critical_samples: int
    critical_deadline_ms: float
    background_model: str
    background_samples: int
    margin_ms: float = 2.0


@dataclass(frozen=True, slots=True)
class ModeScore:
    mode: str
    verdict: str  # "co_run_meets_deadline" | "co_run_misses_deadline" | "unknown"
    critical_solo_p95_ms: float | None
    critical_corun_p95_ms: float | None  # measured with the background batch running alongside, plus overhead
    background_corun_samples_per_s: float | None
    background_solo_samples_per_s: float | None
    reason: str


def _solo_samples_per_s(e: Estimate, samples: int) -> float:
    return samples / (e.p50_ns / 1e9) if e.p50_ns else 0.0


def score_mode(store: ProfileStore, mode: str, placement: str, priority: str, w: Workload) -> ModeScore:
    cost = store.cost_model(mode, placement, priority)
    solo_c = cost.solo(w.critical_model, w.critical_samples)
    solo_b = cost.solo(w.background_model, w.background_samples)
    pair_c = cost.pair(w.critical_model, w.critical_samples, w.background_model, w.background_samples)
    # Background throughput while sharing: its measured pair cost, or its solo cost on a serial device.
    pair_b = solo_b if mode == "serial" else cost.pair(w.background_model, w.background_samples, w.critical_model,
                                                        w.critical_samples)
    cells = {"critical_solo": solo_c, "critical_pair": pair_c, "background_pair": pair_b, "background_solo": solo_b}
    bad = {k: (v.reason if isinstance(v, Missing) else f"low_confidence:{v.record_id}") for k, v in cells.items()
           if isinstance(v, Missing) or v.confidence != "high"}
    if bad:
        return ModeScore(mode, "unknown", None, None, None, None, "; ".join(f"{k}={v}" for k, v in sorted(bad.items())))
    budget_ms = w.critical_deadline_ms - w.margin_ms
    corun_ms = (pair_c.p95_ns + pair_c.overhead_ns) / 1e6
    verdict = "co_run_meets_deadline" if corun_ms <= budget_ms else "co_run_misses_deadline"
    return ModeScore(mode, verdict, solo_c.p95_ns / 1e6, corun_ms, _solo_samples_per_s(pair_b, w.background_samples),
                     _solo_samples_per_s(solo_b, w.background_samples),
                     f"critical worst case p95 {corun_ms:.1f} ms against a budget of {budget_ms:.1f} ms")


def rank_modes(store: ProfileStore, modes: list[tuple[str, str, str]], w: Workload) -> list[ModeScore]:
    """Best first. Modes whose co-run keeps the critical deadline come first, ordered by background throughput while
    co-running; modes that miss it follow, ordered by the smaller critical co-run time (least harm); modes without
    a confident measurement come last and are never ranked above a measured one."""
    scores = [score_mode(store, mode, placement, priority, w) for mode, placement, priority in modes]
    order = {"co_run_meets_deadline": 0, "co_run_misses_deadline": 1, "unknown": 2}

    def key(s: ModeScore):
        if s.verdict == "co_run_meets_deadline":
            return (0, -s.background_corun_samples_per_s, s.mode)
        if s.verdict == "co_run_misses_deadline":
            return (1, s.critical_corun_p95_ms, s.mode)
        return (2, 0.0, s.mode)

    return sorted(scores, key=lambda s: (order[s.verdict], key(s)))
