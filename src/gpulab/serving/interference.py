"""Profile-aware policy (design 7.3). Critical work is scheduled like every other priority policy; what changes is
background admission and the background batch quantum, both decided from measured pair costs:

* a background batch may run next to a critical batch only if the critical batch's measured p95 with that exact
  partner still meets its deadline minus a margin (otherwise the batch waits, like a gate);
* with no critical work present, a background batch is admitted when a critical arrival during it would still meet
  its deadline; the batch cap (quantum) is the largest profiled size for which that holds;
* an unknown or low-confidence measurement never permits a risky co-run with critical work. Without any profile the
  policy applies the strict gate rule and says so in every decision."""

from dataclasses import dataclass

from gpulab.profile.keys import Estimate, Missing
from gpulab.serving.batching import Proposal
from gpulab.serving.estimates import (HIGH, CostModel, Protected, critical_harm, largest_feasible_size,
                                      remaining_finish_ns)
from gpulab.serving.policies import (Action, DeviceView, Defer, Snapshot, SoloCosts, Uncontrolled, _priority_order)


@dataclass(frozen=True, slots=True)
class Admission:
    admit: bool
    reason: str


class InterferencePolicy(Uncontrolled):
    name = "interference"

    def __init__(self, protected: Protected, costs: SoloCosts | None = None, when_exposed: str = "admit",
                 floor_ns: int = 1_000_000) -> None:
        super().__init__(costs)
        if when_exposed not in {"admit", "hold"}:
            raise ValueError(f"when_exposed must be 'admit' or 'hold', got {when_exposed!r}")
        self._protected, self._when_exposed, self._floor_ns = protected, when_exposed, floor_ns
        self._cost: CostModel | None = None
        self._cap_cache: dict[str, tuple[int | None, str]] = {}
        self.profile_state = "unbound"

    def bind_cost_model(self, cost: CostModel | None, state: str) -> None:
        """`state` says why there is (or is not) a cost model, e.g. "loaded:<hash>" or "fallback:<reason>"."""
        self._cost, self.profile_state = cost, state
        self._cap_cache.clear()

    # ---- background batch quantum ----
    def batch_cap(self, model_id: str, traffic_class: str) -> tuple[int | None, str] | None:
        if traffic_class != "background" or self._cost is None or model_id == self._protected.model_id:
            return None
        if model_id not in self._cap_cache:
            self._cap_cache[model_id] = largest_feasible_size(self._cost, self._protected, model_id)
        return self._cap_cache[model_id]

    # ---- dispatch ----
    def choose(self, snap: Snapshot, proposals: list[Proposal]) -> Action | Defer:
        ordered = _priority_order(proposals)
        waiting_critical = [p for p in ordered if p.traffic_class == "critical"]
        notes: list[str] = []
        for p in ordered:
            options = self._eligible(snap, p)
            if not options:
                notes.append(f"{p.model_id}/{p.traffic_class}: no_free_eligible_slot")
                continue
            if p.traffic_class == "critical":
                d, s, why = self._pick(snap, p, options)
                return Action(p, d.uuid, s, self.name, why, tuple(notes[:6]))
            admitted = []
            for d, s in options:
                verdict = self._background_admission(snap, d, p, waiting_critical)
                notes.append(f"{p.model_id}/background on {d.uuid}: {'admit' if verdict.admit else 'hold'} {verdict.reason}")
                if verdict.admit:
                    admitted.append((d, s, verdict.reason))
            if admitted:
                d, s, why = min(admitted, key=lambda o: o[0].order)
                return Action(p, d.uuid, s, self.name, why, tuple(notes[:6]))
        return Defer("; ".join(notes[:6]) or "no_eligible_slot")

    def _background_admission(self, snap: Snapshot, d: DeviceView, p: Proposal,
                              waiting_critical: list[Proposal]) -> Admission:
        running = [s for s in d.slots if s.busy and s.traffic_class == "critical"]
        waiting = [c for c in waiting_critical if c.model_id in d.ready_models]
        present = bool(running or waiting)
        cost = self._cost
        if cost is None:
            return Admission(not present, f"no_profile({self.profile_state}):strict_gate_rule")
        now = snap.now_ns
        margin = self._protected.margin_ns
        for s in running:  # a critical batch already executing: what is left of it, slowed by this partner
            e = cost.pair(s.model_id, s.samples, p.model_id, p.total_samples)
            if not isinstance(e, Estimate) or e.confidence != HIGH:
                return Admission(False, f"unknown_pair_risk:{e.reason if isinstance(e, Missing) else e.record_id}")
            if s.deadline_ns is None or s.dispatch_ns is None:
                return Admission(False, "critical_in_flight_without_deadline")
            finish = now + remaining_finish_ns(e.p95_ns, e.overhead_ns, now - s.dispatch_ns, self._floor_ns)
            if finish > s.deadline_ns - margin:
                return Admission(False, f"critical_in_flight_would_miss:{e.record_id}")
        for c in waiting:  # a critical batch about to start next to this one
            e = cost.pair(c.model_id, c.total_samples, p.model_id, p.total_samples)
            if not isinstance(e, Estimate) or e.confidence != HIGH:
                return Admission(False, f"unknown_pair_risk:{e.reason if isinstance(e, Missing) else e.record_id}")
            deadline = c.earliest_deadline_ns if c.earliest_deadline_ns is not None else now + self._protected.deadline_ns
            if now + e.p95_ns + e.overhead_ns > deadline - margin:
                return Admission(False, f"critical_waiting_would_miss:{e.record_id}")
        if present:
            return Admission(True, "co_run_within_margin")
        harm = critical_harm(cost, self._protected.model_id, self._protected.samples, p.model_id, p.total_samples,
                             self._protected.deadline_ns - margin)
        if harm.state == "ok":
            return Admission(True, f"idle_feasible_for_arrival:{harm.reason}")
        reason = f"idle_exposed:{harm.state}:{harm.reason}"
        return Admission(self._when_exposed == "admit", reason)
