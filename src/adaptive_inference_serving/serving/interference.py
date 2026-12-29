"""Profile-aware policy (design 7.3). Critical work is scheduled like every other priority policy; what changes is
background admission and the background batch quantum, both decided from measured pair costs:

* a background batch may run next to a critical batch only if the critical batch's measured p95 with that exact
  partner still meets its deadline minus a margin (otherwise the batch waits, like a gate);
* with no critical work present, a background batch is admitted when a critical arrival during it would still meet
  its deadline; the batch cap (quantum) is the largest profiled size for which that holds;
* an unknown or low-confidence measurement never permits a risky co-run with critical work. Without any profile the
  policy applies the strict gate rule and says so in every decision.

With a `miss_budget` the rule is queue-aware: a critical request also waits behind the critical batch in flight, and
a co-running background batch lengthens that batch. The policy measures the critical arrival rate over a sliding
window and admits (and caps) background batches only while `rate * window` stays within the budget (design 7.3,
`estimates.queue_exposure`). Until the rate is known it applies the worst-case rule and journals that."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

from adaptive_inference_serving.profile.keys import Estimate, Missing
from adaptive_inference_serving.serving.batching import Proposal
from adaptive_inference_serving.serving.estimates import (HIGH, CostModel, Protected, critical_harm, largest_feasible_size,
                                      queue_exposure, remaining_finish_ns)
from adaptive_inference_serving.serving.policies import (Action, DeviceView, Defer, Snapshot, SoloCosts, Uncontrolled, _priority_order)


@dataclass(frozen=True, slots=True)
class Admission:
    admit: bool
    reason: str


class InterferencePolicy(Uncontrolled):
    name = "interference"

    MIN_RATE_ARRIVALS = 8  # fewer arrivals in the window than this: the rate is unknown

    def __init__(self, protected: Protected, costs: SoloCosts | None = None, when_exposed: str = "admit",
                 floor_ns: int = 1_000_000, miss_budget: float | None = None,
                 arrival_window_ns: int = 10_000_000_000) -> None:
        super().__init__(costs)
        if when_exposed not in {"admit", "hold"}:
            raise ValueError(f"when_exposed must be 'admit' or 'hold', got {when_exposed!r}")
        if miss_budget is not None and not 0.0 <= miss_budget <= 1.0:
            raise ValueError(f"miss_budget must be within 0 to 1, got {miss_budget}")
        if arrival_window_ns <= 0:
            raise ValueError(f"arrival_window_ns must be positive, got {arrival_window_ns}")
        self._protected, self._when_exposed, self._floor_ns = protected, when_exposed, floor_ns
        self._miss_budget, self._window_ns = miss_budget, arrival_window_ns
        self._costs: dict[str, CostModel] = {}  # by device uuid: a profile describes one card
        self._cap_cache: dict[tuple[str, str, int | None], tuple[int | None, str]] = {}
        self._arrivals: deque[int] = deque()  # critical arrivals inside the window; bounded by the window
        self._first_arrival_ns: int | None = None
        self._now_ns = 0
        self.profile_state = "unbound"

    # ---- arrival rate ----
    def on_arrival(self, model_id: str, traffic_class: str, now_ns: int) -> None:
        self._now_ns = now_ns
        if model_id != self._protected.model_id or traffic_class != "critical":
            return
        if self._first_arrival_ns is None:
            self._first_arrival_ns = now_ns
        self._arrivals.append(now_ns)
        self._trim(now_ns)

    def _trim(self, now_ns: int) -> None:
        while self._arrivals and self._arrivals[0] < now_ns - self._window_ns:
            self._arrivals.popleft()

    def arrival_rate_per_s(self, now_ns: int) -> float | None:
        """Critical arrivals per second over the window, or None until enough have been seen."""
        self._trim(now_ns)
        if self._first_arrival_ns is None or len(self._arrivals) < self.MIN_RATE_ARRIVALS:
            return None
        span_ns = min(self._window_ns, now_ns - self._first_arrival_ns)
        return len(self._arrivals) * 1e9 / span_ns if span_ns > 0 else None

    def bind_cost_models(self, costs: Mapping[str, CostModel], state: str) -> None:
        """One cost model per device uuid. A device without one follows the strict gate rule. `state` says why
        models are (or are not) present, e.g. "loaded:<hash>" or "fallback:<reason>"."""
        self._costs, self.profile_state = dict(costs), state
        self._cap_cache.clear()

    # ---- background batch quantum ----
    def batch_cap(self, model_id: str, traffic_class: str) -> tuple[int | None, str] | None:
        if traffic_class != "background" or not self._costs or model_id == self._protected.model_id:
            return None
        rate = self.arrival_rate_per_s(self._now_ns) if self._miss_budget is not None else None
        rate_key = None if rate is None else round(rate)
        caps = []
        for uuid, cost in self._costs.items():
            key = (uuid, model_id, rate_key)
            if key not in self._cap_cache:
                self._cap_cache[key] = largest_feasible_size(cost, self._protected, model_id, rate, self._miss_budget)
            caps.append(self._cap_cache[key])
        # A batch is formed before a device is chosen, so it must be safe on every profiled device it may land on:
        # the smallest per-device cap applies. Admission still checks each device with its own profile.
        sized = [c for c in caps if c[0] is not None]
        if not sized:
            return caps[0]
        cap, reason = min(sized, key=lambda c: c[0])
        return (cap, reason) if len(caps) == 1 else (cap, f"{reason}|min_over_{len(caps)}_devices")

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
        cost = self._costs.get(d.uuid)
        if cost is None:
            return Admission(not present, f"no_profile({self.profile_state}):strict_gate_rule")
        now = snap.now_ns
        self._now_ns = now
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
        queue = self._queue_check(now, p, cost)
        if queue is not None and not queue.admit:
            # with critical work present the batch is held; with none, `when_exposed` decides (as for the worst-case
            # rule), so background cannot starve when no profiled size fits the budget
            return queue if present else Admission(self._when_exposed == "admit", f"idle_{queue.reason}")
        suffix = "" if queue is None else f"|{queue.reason}"
        if present:
            return Admission(True, f"co_run_within_margin{suffix}")
        harm = critical_harm(cost, self._protected.model_id, self._protected.samples, p.model_id, p.total_samples,
                             self._protected.deadline_ns - margin)
        if harm.state == "ok":
            return Admission(True, f"idle_feasible_for_arrival:{harm.reason}{suffix}")
        reason = f"idle_exposed:{harm.state}:{harm.reason}"
        return Admission(self._when_exposed == "admit", reason)

    def _queue_check(self, now_ns: int, p: Proposal, cost: CostModel) -> Admission | None:
        """None when the queue-aware rule is off or the rate is not yet known (the worst-case rule then decides and
        the decision says so); otherwise admit only while the predicted queueing exposure stays within budget."""
        if self._miss_budget is None:
            return None
        rate = self.arrival_rate_per_s(now_ns)
        if rate is None:
            return Admission(True, "rate_unknown:worst_case_rule")
        e = queue_exposure(cost, self._protected, p.model_id, p.total_samples, rate, self._miss_budget)
        if e.state == "ok":
            return Admission(True, f"queue_ok:{e.expected_misses:.3f}<={self._miss_budget}:rate={rate:.1f}/s")
        if e.state == "unknown":
            return Admission(False, f"queue_exposure_unknown:{e.reason}")
        return Admission(False, f"queue_exposure_exceeds:{e.expected_misses:.3f}>{self._miss_budget}:{e.reason}")
