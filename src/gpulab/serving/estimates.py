"""Cost estimates from measured profiles (design 7.3). Pure functions over a CostModel: they never invent a number.
An unmeasured or low-confidence cell is reported as unknown and the caller must treat the risk as unknown."""

from dataclasses import dataclass
from typing import Protocol

from gpulab.profile.keys import Estimate, Missing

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


def remaining_finish_ns(estimate_p95_ns: int, overhead_ns: int, elapsed_ns: int, floor_ns: int) -> int:
    """Predicted time until a running batch is back at the controller: its p95 minus what has elapsed, never below a
    positive floor (an outlier that already ran longer than p95 is not assumed to be finished)."""
    return max(estimate_p95_ns - elapsed_ns, floor_ns) + overhead_ns


def largest_feasible_size(cost: CostModel, protected: Protected, background_model: str) -> tuple[int | None, str]:
    """The largest profiled background batch size whose co-run with the protected critical batch is predicted to
    meet its budget, or None with the reason no size qualifies. Larger batches mean more background throughput, so
    the largest feasible size is the preferred quantum."""
    sizes = cost.sizes(background_model)
    if not sizes:
        return None, f"no_profile_for:{background_model}"
    budget = protected.deadline_ns - protected.margin_ns
    verdicts = [(k, critical_harm(cost, protected.model_id, protected.samples, background_model, k, budget))
                for k in sizes]
    feasible = [k for k, v in verdicts if v.state == "ok"]
    if feasible:
        return max(feasible), "largest_feasible"
    if all(v.state == "unknown" for _, v in verdicts):
        return None, "unknown_for_every_size"
    return None, "no_size_fits_budget"
