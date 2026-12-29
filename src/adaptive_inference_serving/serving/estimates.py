"""Cost estimates from measured profiles (design 7.3). Pure functions over a CostModel: they never invent a number.
An unmeasured or low-confidence cell is reported as unknown and the caller must treat the risk as unknown."""

from dataclasses import dataclass
from typing import Protocol

from adaptive_inference_serving.profile.keys import Estimate, Missing

HIGH = "high"


class CostModel(Protocol):
    """Profile lookups for one device, mode and input placement."""

    def solo(self, model_id: str, samples: int) -> Estimate | Missing: ...

    def pair(self, victim: str, victim_samples: int, partner: str, partner_samples: int) -> Estimate | Missing: ...

    def sizes(self, model_id: str) -> tuple[int, ...]:
        """Profiled physical batch sizes of `model_id`, ascending."""
        ...


@dataclass(frozen=True, slots=True)
class Protected:
    """The critical workload whose deadline the policy defends: one model at one physical batch size."""
    model_id: str
    samples: int
    deadline_ns: int  # the latency objective, relative to the request's intended time
    margin_ns: int  # safety margin kept free of the prediction


@dataclass(frozen=True, slots=True)
class HarmVerdict:
    """Predicted effect of a background batch on a critical batch that overlaps it."""
    state: str  # "ok" | "exceeds" | "unknown"
    finish_ns: int | None  # predicted critical service plus controller overhead; None when unknown
    budget_ns: int  # what the critical batch may spend
    reason: str


def _usable(e: Estimate | Missing) -> Estimate | None:
    return e if isinstance(e, Estimate) and e.confidence == HIGH else None


def critical_harm(cost: CostModel, critical_model: str, critical_samples: int, background_model: str,
                  background_samples: int, budget_ns: int) -> HarmVerdict:
    """Would a critical batch that runs alongside this background batch still finish within `budget_ns`? Uses the
    p95 of the critical batch measured with this exact partner and sizes, plus the measured controller overhead.
    A missing or low-confidence record is unknown, never assumed safe."""
    e = cost.pair(critical_model, critical_samples, background_model, background_samples)
    usable = _usable(e)
    if usable is None:
        why = e.reason if isinstance(e, Missing) else f"low_confidence:{e.record_id}"
        return HarmVerdict("unknown", None, budget_ns, why)
    finish = usable.p95_ns + usable.overhead_ns
    return HarmVerdict("ok" if finish <= budget_ns else "exceeds", finish, budget_ns, usable.record_id)


@dataclass(frozen=True, slots=True)
class QueueExposure:
    """Expected critical misses caused by queueing behind a critical batch that co-runs with a background batch."""
    state: str  # "ok" | "exceeds" | "unknown"
    expected_misses: float | None  # per co-running critical batch
    window_ns: int | None  # how long after a critical batch starts an arrival is predicted to miss
    reason: str


def queue_exposure(cost: CostModel, protected: Protected, background_model: str, background_samples: int,
                   rate_per_s: float, miss_budget: float) -> QueueExposure:
    """A critical request that arrives while a critical batch is running waits for the rest of it, then runs. If that
    batch is slowed by a co-running background batch (`service_co`) and the next one runs at `service_next`, an
    arrival within `window = service_co + service_next - (deadline - margin)` after the batch started misses.
    With Poisson arrivals at `rate_per_s` the expected misses per co-running critical batch is `rate * window`
    (small-window approximation). The next batch is solo when the background batch ends before the slowed critical
    batch does, and slowed again otherwise. Any missing or low-confidence measurement makes the exposure unknown."""
    pair = _usable(cost.pair(protected.model_id, protected.samples, background_model, background_samples))
    solo = _usable(cost.solo(protected.model_id, protected.samples))
    background = _usable(cost.solo(background_model, background_samples))
    if pair is None or solo is None or background is None:
        return QueueExposure("unknown", None, None, "missing_pair_or_solo_measurement")
    service_co = pair.p95_ns + pair.overhead_ns
    background_ns = background.p95_ns + background.overhead_ns
    service_next = solo.p95_ns + solo.overhead_ns if background_ns <= service_co else service_co
    window = max(0, service_co + service_next - (protected.deadline_ns - protected.margin_ns))
    expected = rate_per_s * window / 1e9
    return QueueExposure("ok" if expected <= miss_budget else "exceeds", expected, window,
                         f"{pair.record_id}:window_ms={window / 1e6:.1f}")


def remaining_finish_ns(estimate_p95_ns: int, overhead_ns: int, elapsed_ns: int, floor_ns: int) -> int:
    """Predicted time until a running batch is back at the controller: its p95 minus what has elapsed, never below a
    positive floor (an outlier that already ran longer than p95 is not assumed to be finished)."""
    return max(estimate_p95_ns - elapsed_ns, floor_ns) + overhead_ns


def largest_feasible_size(cost: CostModel, protected: Protected, background_model: str,
                          rate_per_s: float | None = None, miss_budget: float | None = None) -> tuple[int | None, str]:
    """The largest profiled background batch size whose co-run with the protected critical batch is predicted to
    meet its budget, or None with the reason no size qualifies. Larger batches mean more background throughput, so
    the largest feasible size is the preferred quantum. With a critical arrival rate and a miss budget, a size must
    also keep the queueing exposure within the budget (`queue_exposure`)."""
    sizes = cost.sizes(background_model)
    if not sizes:
        return None, f"no_profile_for:{background_model}"
    budget = protected.deadline_ns - protected.margin_ns
    verdicts = [(k, critical_harm(cost, protected.model_id, protected.samples, background_model, k, budget))
                for k in sizes]
    feasible = [k for k, v in verdicts if v.state == "ok"]
    if rate_per_s is not None and miss_budget is not None:
        exposure = {k: queue_exposure(cost, protected, background_model, k, rate_per_s, miss_budget) for k in feasible}
        queue_ok = [k for k in feasible if exposure[k].state == "ok"]
        if queue_ok:
            return max(queue_ok), f"largest_within_miss_budget:rate={rate_per_s:.1f}/s"
        if feasible:
            return None, "no_size_fits_miss_budget" if all(e.state == "exceeds" for e in exposure.values()) \
                else "queue_exposure_unknown"
    elif feasible:
        return max(feasible), "largest_feasible"
    if all(v.state == "unknown" for _, v in verdicts):
        return None, "unknown_for_every_size"
    return None, "no_size_fits_budget"
