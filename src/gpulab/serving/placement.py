"""Model placement across devices (design P6.3): which model is resident on which device.

Pure and offline: it runs at start-up or at a quiescent run boundary, never inside the scheduling loop. For a few
models and devices the search space is small (a nonempty device subset per model), so every placement is enumerated,
filtered by measured memory footprints, and ranked on the measured solo and pair profiles. Larger clusters need a
heuristic search (AlpaServe's simulator-guided search, CascadeServe's greedy pruning); this planner states its limit
and refuses to enumerate beyond it instead of silently sampling.

A placement never invents a cost. If a needed profile cell is missing the planner does not rank on it: it falls back
to full replication where memory allows and says so in the decision (design rule: unknown cost means the conservative
choice, logged)."""

import itertools
from dataclasses import dataclass, field
from typing import Mapping

from gpulab.errors import PlacementError
from gpulab.profile.keys import Estimate
from gpulab.runtime.memory import ModelFootprint, check_residency
from gpulab.serving.estimates import CostModel

Placement = tuple[tuple[str, tuple[int, ...]], ...]  # (model_id, sorted device ids), sorted by model_id


@dataclass(frozen=True, slots=True)
class DeviceCapacity:
    device_id: int
    total_bytes: int
    context_bytes: int
    cost: CostModel  # profile view for this device (devices of one SKU may share one)


@dataclass(frozen=True, slots=True)
class ModelForecast:
    """Expected load of one model, from calibration data only (never the evaluation trace)."""
    model_id: str
    rate_per_s: float  # requests per second across the whole host
    samples_per_request: int  # physical batch the model runs at
    critical: bool
    footprint: ModelFootprint
    min_replicas: int = 1  # more than one when the model must survive a device loss


@dataclass(frozen=True, slots=True)
class PlacementLimits:
    slots: int  # concurrently executing batches per device
    reserve_fraction: float
    reserve_min_bytes: int
    max_total_copies: int | None = None  # replica budget across all devices, for like-with-like comparisons
    utilization_tolerance: float = 0.02  # busy fractions within this are a tie and the interference risk decides
    unknown_pair_slowdown: float = 3.0  # assumed victim slowdown for an unprofiled pair
    max_candidates: int = 200_000


@dataclass(frozen=True, slots=True)
class Candidate:
    placement: Placement
    feasible: bool
    reason: str  # why infeasible, or "ok"
    max_utilization: float = 0.0  # busiest device's busy fraction (1.0 means saturated)
    interference_risk: float = 0.0  # worst device: sum of (victim slowdown - 1) x partner busy fraction, critical victims
    copies: int = 0
    unprofiled: tuple[str, ...] = ()  # profile cells that were missing and assumed conservatively

    def rank_key(self, tolerance: float) -> tuple:
        return (round(self.max_utilization / tolerance), self.interference_risk, self.copies, self.placement)


@dataclass(frozen=True, slots=True)
class PlacementDecision:
    chosen: Candidate
    basis: str  # "ranked" or "full_replication_unknown_profile"
    candidates: tuple[Candidate, ...] = field(default_factory=tuple)  # every enumerated candidate, for the journal


def _p50(e: object) -> int | None:
    return e.p50_ns if isinstance(e, Estimate) else None


class PlacementPlanner:
    def __init__(self, devices: list[DeviceCapacity], models: list[ModelForecast], limits: PlacementLimits) -> None:
        if not devices or not models:
            raise PlacementError("placement needs at least one device and one model")
        if len({d.device_id for d in devices}) != len(devices) or len({m.model_id for m in models}) != len(models):
            raise PlacementError("device ids and model ids must be unique")
        self.devices = {d.device_id: d for d in sorted(devices, key=lambda d: d.device_id)}
        self.models = {m.model_id: m for m in sorted(models, key=lambda m: m.model_id)}
        self.limits = limits
        for m in self.models.values():
            if m.min_replicas > len(self.devices):
                raise PlacementError(f"{m.model_id}: min_replicas {m.min_replicas} exceeds the {len(self.devices)} devices")

    def _subsets(self) -> list[tuple[int, ...]]:
        ids = list(self.devices)
        return [c for r in range(1, len(ids) + 1) for c in itertools.combinations(ids, r)]

    def enumerate(self):
        subsets = self._subsets()
        total = len(subsets) ** len(self.models)
        if total > self.limits.max_candidates:
            raise PlacementError(f"{total} placements exceed max_candidates {self.limits.max_candidates}: "
                                 f"this planner enumerates exhaustively and a larger cluster needs a heuristic search")
        ids = list(self.models)
        for combo in itertools.product(subsets, repeat=len(ids)):
            yield tuple(zip(ids, combo))

    def evaluate(self, placement: Placement) -> Candidate:
        """Feasibility and score of one placement (also used to price baselines such as full replication)."""
        by_model = dict(placement)
        copies = sum(len(d) for d in by_model.values())
        for model_id, devs in placement:
            if len(devs) < self.models[model_id].min_replicas:
                return Candidate(placement, False, f"{model_id} needs {self.models[model_id].min_replicas} replicas", copies=copies)
        if self.limits.max_total_copies is not None and copies > self.limits.max_total_copies:
            return Candidate(placement, False, f"{copies} copies exceed the budget of {self.limits.max_total_copies}", copies=copies)
        resident: dict[int, list[str]] = {d: [] for d in self.devices}
        for model_id, devs in placement:
            for d in devs:
                resident[d].append(model_id)
        for d, mids in resident.items():
            if not mids:
                continue
            cap = self.devices[d]
            check = check_residency([self.models[m].footprint for m in mids], self.limits.slots, cap.total_bytes,
                                    cap.context_bytes, self.limits.reserve_fraction, self.limits.reserve_min_bytes)
            if not check.ok:
                return Candidate(placement, False, f"device {d}: {check.reason}", copies=copies)
        worst_util, worst_risk, missing = 0.0, 0.0, set()
        for d, mids in resident.items():
            util: dict[str, float] = {}
            for m in mids:
                f = self.models[m]
                solo = _p50(self.devices[d].cost.solo(m, f.samples_per_request))
                if solo is None:
                    missing.add(f"solo:{m}x{f.samples_per_request}@{d}")
                    continue
                util[m] = f.rate_per_s / len(by_model[m]) * solo / 1e9
            worst_util = max(worst_util, sum(util.values()))
            risk = 0.0
            for victim in (m for m in mids if self.models[m].critical and m in util):
                vf = self.models[victim]
                solo_v = _p50(self.devices[d].cost.solo(victim, vf.samples_per_request))
                for partner in (p for p in mids if p != victim and p in util):
                    pf = self.models[partner]
                    pair = _p50(self.devices[d].cost.pair(victim, vf.samples_per_request, partner, pf.samples_per_request))
                    if pair is None or not solo_v:
                        missing.add(f"pair:{victim}x{vf.samples_per_request}+{partner}x{pf.samples_per_request}@{d}")
                        slowdown = self.limits.unknown_pair_slowdown
                    else:
                        slowdown = max(1.0, pair / solo_v)
                    risk += (slowdown - 1.0) * util[partner]
            worst_risk = max(worst_risk, risk)
        return Candidate(placement, True, "ok", worst_util, worst_risk, copies, tuple(sorted(missing)))

    def choose(self) -> PlacementDecision:
        candidates = tuple(self.evaluate(p) for p in self.enumerate())
        feasible = [c for c in candidates if c.feasible]
        if not feasible:
            reasons = sorted({c.reason for c in candidates})[:4]
            raise PlacementError("no feasible placement: " + "; ".join(reasons))
        if any(c.unprofiled for c in feasible):
            # A needed solo cell is missing for some placement: ranking would compare unlike things, so use the most
            # replicated feasible placement (ties by fewest unprofiled cells, then name) and say why.
            solo_gaps = [c for c in feasible if any(u.startswith("solo:") for u in c.unprofiled)]
            if solo_gaps:
                best = max(feasible, key=lambda c: (c.copies, -len(c.unprofiled), c.placement))
                return PlacementDecision(best, "full_replication_unknown_profile", candidates)
        best = min(feasible, key=lambda c: c.rank_key(self.limits.utilization_tolerance))
        return PlacementDecision(best, "ranked", candidates)

    def full_replication(self) -> Candidate:
        everywhere = tuple((m, tuple(self.devices)) for m in self.models)
        return self.evaluate(everywhere)


def placement_map(placement: Placement) -> Mapping[str, tuple[int, ...]]:
    return dict(placement)
