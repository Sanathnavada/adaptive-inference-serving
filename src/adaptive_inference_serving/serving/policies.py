"""Baseline dispatch policies (design 7.2). A policy is a pure function of an immutable snapshot and the ready
batch proposals: it returns an Action (proposal, device, slot) or a Defer, and never mutates scheduler state.
State that must change on commit (round-robin index, pacing tokens) changes in `on_commit`."""

from dataclasses import dataclass, field
from typing import Protocol

from adaptive_inference_serving.config import ControlConfig, validate_control
from adaptive_inference_serving.serving.batching import Proposal

NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SlotView:
    slot_id: int
    busy: bool
    model_id: str | None = None
    traffic_class: str | None = None
    samples: int = 0
    dispatch_ns: int | None = None
    bound_model: str | None = None  # a worker process serving one model (contexts mode); None: any ready model
    healthy: bool = True
    deadline_ns: int | None = None  # earliest deadline of the batch in flight, when it has one


@dataclass(frozen=True, slots=True)
class DeviceView:
    uuid: str
    order: int  # stable tie-break, never the CUDA ordinal
    healthy: bool
    ready_models: frozenset[str]
    slots: tuple[SlotView, ...]

    def inflight(self) -> int:
        return sum(s.busy for s in self.slots)

    def free_slot_ids(self, model_id: str | None = None) -> list[int]:
        """Healthy idle slots, restricted to those that can run `model_id` when it is given."""
        return [s.slot_id for s in self.slots if not s.busy and s.healthy
                and (model_id is None or s.bound_model in (None, model_id))]


@dataclass(frozen=True, slots=True)
class Snapshot:
    now_ns: int
    devices: tuple[DeviceView, ...]
    queued: dict[tuple[str, str], tuple[int, int]]  # (model, class) -> (requests, samples)
    same_instance_overlap: bool = False


@dataclass(frozen=True, slots=True)
class Action:
    proposal: Proposal
    device_uuid: str
    slot_id: int
    policy: str
    reason: str
    considered: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OfferedRequest:
    """A request as the policy sees it when it is offered (before validation, so refused ones are seen too)."""
    request_id: str
    model_id: str
    traffic_class: str
    samples: int
    deadline_ns: int | None


@dataclass(frozen=True, slots=True)
class Outcome:
    """A request's terminal outcome: `state` is the ledger state value (succeeded, failed, expired, canceled,
    rejected). `dispatch_ns` is None when it never started."""
    request_id: str
    model_id: str
    traffic_class: str
    samples: int
    deadline_ns: int | None
    state: str
    dispatch_ns: int | None
    terminal_ns: int


@dataclass(frozen=True, slots=True)
class Defer:
    reason: str
    wake_ns: int | None = None


@dataclass(frozen=True, slots=True)
class SoloCosts:
    """Measured solo service per model: base + per-sample. Only used for load-balancing estimates."""
    table: dict[str, tuple[int, int]] = field(default_factory=dict)

    def est(self, model_id: str, samples: int) -> int | None:
        c = self.table.get(model_id)
        return None if c is None else c[0] + c[1] * samples


class Policy(Protocol):
    name: str
    credits_per_device: int | None  # None: every slot may be used

    def choose(self, snap: Snapshot, proposals: list[Proposal]) -> Action | Defer: ...
    def on_commit(self, action: Action, now_ns: int) -> None: ...

    def on_arrival(self, model_id: str, traffic_class: str, now_ns: int) -> None:
        """Called by the scheduler for every admitted request, so a policy can track arrival rates."""
        ...

    def batch_cap(self, model_id: str, traffic_class: str) -> tuple[int | None, str] | None:
        """A policy may lower the batch cap for a class (never raise it). None: no opinion. The reason is journaled."""
        ...

    def on_offered(self, req: OfferedRequest, now_ns: int) -> None:
        """Called for every offered request, accepted or not, before it is validated."""
        ...

    def on_terminal(self, out: Outcome) -> None:
        """Called once for every request that reaches a terminal state, before the caller is notified."""
        ...

    def on_tick(self, now_ns: int) -> list[tuple[str, dict]]:
        """Called by the scheduler on every pass of its loop, before dispatch. Returns journal records (kind, data)
        for anything the policy decided; a policy without a control loop returns none."""
        ...

    def next_tick_ns(self) -> int | None:
        """When the policy next wants `on_tick` to run, so the scheduler wakes for it; None: never."""
        ...


def _fifo_order(ps: list[Proposal]) -> list[Proposal]:
    return sorted(ps, key=lambda p: p.head_seq)


def _priority_order(ps: list[Proposal]) -> list[Proposal]:
    """Critical first by earliest deadline then arrival; background by arrival."""
    crit = sorted((p for p in ps if p.traffic_class == "critical"),
                  key=lambda p: (p.earliest_deadline_ns if p.earliest_deadline_ns is not None else float("inf"),
                                 p.head_seq))
    return crit + sorted((p for p in ps if p.traffic_class != "critical"), key=lambda p: p.head_seq)


class _Base:
    name = "base"
    credits_per_device: int | None = None

    def __init__(self, costs: SoloCosts | None = None) -> None:
        self.costs = costs or SoloCosts()

    def on_commit(self, action: Action, now_ns: int) -> None:
        pass

    def on_arrival(self, model_id: str, traffic_class: str, now_ns: int) -> None:
        pass

    def batch_cap(self, model_id: str, traffic_class: str) -> tuple[int | None, str] | None:
        return None

    def on_offered(self, req: OfferedRequest, now_ns: int) -> None:
        pass

    def on_terminal(self, out: Outcome) -> None:
        pass

    def on_tick(self, now_ns: int) -> list[tuple[str, dict]]:
        return []

    def next_tick_ns(self) -> int | None:
        return None

    # -- shared pieces --
    def _order(self, ps: list[Proposal]) -> list[Proposal]:
        return _fifo_order(ps)

    def _eligible(self, snap: Snapshot, p: Proposal) -> list[tuple[DeviceView, int]]:
        out = []
        for d in snap.devices:
            if not d.healthy or p.model_id not in d.ready_models:
                continue
            if self.credits_per_device is not None and d.inflight() >= self.credits_per_device:
                continue
            if not snap.same_instance_overlap and any(s.busy and s.model_id == p.model_id for s in d.slots):
                continue  # one resident instance per model: it cannot run in two slots at once
            free = d.free_slot_ids(p.model_id)
            if free:
                out.append((d, free[0]))
        return out

    def _filter(self, snap: Snapshot, p: Proposal, options: list[tuple[DeviceView, int]], notes: list[str]):
        return options

    def _pick(self, snap: Snapshot, p: Proposal, options: list[tuple[DeviceView, int]]) -> tuple[DeviceView, int, str]:
        d, s = min(options, key=lambda o: o[0].order)
        return d, s, "first_eligible_device"

    def _defer(self, snap: Snapshot, notes: list[str]) -> Defer:
        return Defer("; ".join(notes[:6]) or "no_eligible_slot")

    def choose(self, snap: Snapshot, proposals: list[Proposal]) -> Action | Defer:
        notes: list[str] = []
        for p in self._order(proposals):
            options = self._eligible(snap, p)
            if not options:
                notes.append(f"{p.model_id}/{p.traffic_class}: no_free_eligible_slot")
                continue
            options = self._filter(snap, p, options, notes)
            if not options:
                continue
            d, s, why = self._pick(snap, p, options)
            return Action(p, d.uuid, s, self.name, why, tuple(notes[:6]))
        return self._defer(snap, notes)


class FifoSerial(_Base):
    """Oldest eligible request first, one batch in flight per device."""
    name, credits_per_device = "fifo_serial", 1


class RoundRobin(_Base):
    """Oldest eligible request; devices taken cyclically. The cursor advances only on committed dispatch."""
    name, credits_per_device = "round_robin", 1

    def __init__(self, costs: SoloCosts | None = None) -> None:
        super().__init__(costs)
        self._cursor = 0

    def _pick(self, snap, p, options):
        n = max(len(snap.devices), 1)
        d, s = min(options, key=lambda o: (o[0].order - self._cursor) % n)
        return d, s, f"cursor={self._cursor}"

    def on_commit(self, action: Action, now_ns: int) -> None:
        self._cursor += 1


def _residual_ns(costs: SoloCosts, s: SlotView, now: int) -> int:
    est = costs.est(s.model_id, s.samples) if s.model_id else None
    if est is None or s.dispatch_ns is None:
        return 0
    return max(est - (now - s.dispatch_ns), est // 10)  # never assume the running batch is already done


def estimated_work_ns(snap: Snapshot, d: DeviceView, costs: SoloCosts) -> int | None:
    """In-flight residual plus an even share of queued work among the devices that could run it."""
    total = 0
    for s in d.slots:
        if s.busy:
            total += _residual_ns(costs, s, snap.now_ns)
    for (model, _cls), (_n, samples) in snap.queued.items():
        if model in d.ready_models:
            alts = sum(1 for x in snap.devices if x.healthy and model in x.ready_models) or 1
            est = costs.est(model, samples)
            if est is None:
                return None
            total += est // alts
    return total


class LeastWork(_Base):
    """FIFO batches, routed to the device with the least estimated outstanding solo work. Uses no pair costs."""
    name, credits_per_device = "least_work", 1

    def _pick(self, snap, p, options):
        work = {d.uuid: estimated_work_ns(snap, d, self.costs) for d, _ in options}
        if any(v is None for v in work.values()):  # missing solo estimate: fall back to in-flight count
            d, s = min(options, key=lambda o: (o[0].inflight(), o[0].order))
            return d, s, "no_solo_estimate:min_inflight"
        d, s = min(options, key=lambda o: (work[o[0].uuid], o[0].order))
        return d, s, f"min_work_ns={work[d.uuid]}"


class Uncontrolled(_Base):
    """Every ready head may use any free slot (critical first). Least-work routing, no gates, no co-run penalty."""
    name, credits_per_device = "uncontrolled", None

    def _order(self, ps):
        return _priority_order(ps)

    _pick = LeastWork._pick


class StaticGate(Uncontrolled):
    """Background starts on a device only when no compatible critical request is queued or in flight there.
    A batch already submitted is never interrupted. Ignores any profile."""
    name = "static_gate"

    def _filter(self, snap, p, options, notes):
        if p.traffic_class == "critical":
            return options
        crit_models = {m for (m, c), (n, _s) in snap.queued.items() if c == "critical" and n > 0}
        kept = []
        for d, s in options:
            queued_here = bool(crit_models & d.ready_models)
            running_here = any(sv.busy and sv.traffic_class == "critical" for sv in d.slots)
            if queued_here or running_here:
                notes.append(f"{p.model_id}/background on {d.uuid}: gated by critical")
                continue
            kept.append((d, s))
        return kept


class Paced(Uncontrolled):
    """Uncontrolled routing with a token bucket on background samples: work-matched timing control that ignores
    the critical workload."""
    name = "paced"

    def __init__(self, rate_samples_per_s: float, burst_samples: int, costs: SoloCosts | None = None) -> None:
        super().__init__(costs)
        self._rate, self._burst = rate_samples_per_s, burst_samples
        self._tokens, self._last, self._wake = float(burst_samples), None, None

    def _refill(self, now: int) -> None:
        if self._last is not None:
            self._tokens = min(self._burst, self._tokens + (now - self._last) * self._rate / NS)
        self._last = now

    def _filter(self, snap, p, options, notes):
        if p.traffic_class == "critical":
            return options
        self._refill(snap.now_ns)
        if self._tokens >= p.total_samples:
            return options
        wait_ns = int((p.total_samples - self._tokens) / self._rate * NS) + 1
        notes.append(f"background paced: wake_ns={snap.now_ns + wait_ns}")
        self._wake = snap.now_ns + wait_ns
        return []

    def _defer(self, snap, notes):
        wake = getattr(self, "_wake", None)
        self._wake = None
        return Defer("; ".join(notes[:6]) or "no_eligible_slot", wake)

    def on_commit(self, action: Action, now_ns: int) -> None:
        if action.proposal.traffic_class != "critical":
            self._refill(now_ns)
            self._tokens -= action.proposal.total_samples


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    pace_rate_samples_per_s: float | None = None
    pace_burst_samples: int = 8
    # `interference` only: the profile store and the critical workload whose deadline it defends
    profile_path: str | None = None
    critical_model_id: str | None = None
    critical_samples: int | None = None
    critical_deadline_ms: float | None = None
    safety_margin_ms: float = 2.0
    when_exposed: str = "admit"  # background batch whose size cannot be made safe: "admit" (logged) or "hold"
    # queue-aware admission: expected critical misses per co-running critical batch must stay within `miss_budget`
    # (None keeps the worst-case rule). The arrival rate is measured over `arrival_window_s`.
    miss_budget: float | None = None
    arrival_window_s: float = 10.0
    control: ControlConfig = ControlConfig()  # `controlled_gate`, `scheduled_gate` and `adaptive` only
    label: str | None = None  # suite runs only: names the run directory when one policy appears with several settings


def make_policy(cfg: PolicyConfig, costs: SoloCosts | None = None) -> Policy:
    simple = {"fifo_serial": FifoSerial, "round_robin": RoundRobin, "least_work": LeastWork,
              "uncontrolled": Uncontrolled, "static_gate": StaticGate}
    if cfg.name in simple:
        return simple[cfg.name](costs)
    if cfg.name == "paced":
        if not cfg.pace_rate_samples_per_s or cfg.pace_rate_samples_per_s <= 0:
            raise ValueError("paced policy needs pace_rate_samples_per_s > 0")
        return Paced(cfg.pace_rate_samples_per_s, cfg.pace_burst_samples, costs)
    if cfg.name == "interference":
        from adaptive_inference_serving.serving.estimates import Protected
        from adaptive_inference_serving.serving.interference import InterferencePolicy

        if not (cfg.critical_model_id and cfg.critical_samples and cfg.critical_deadline_ms):
            raise ValueError("interference policy needs critical_model_id, critical_samples and critical_deadline_ms")
        if not cfg.profile_path:
            raise ValueError("interference policy needs profile_path (a store written by `adaptive-inference-serving profile`)")
        protected = Protected(cfg.critical_model_id, cfg.critical_samples, round(cfg.critical_deadline_ms * 1e6),
                              round(cfg.safety_margin_ms * 1e6))
        return InterferencePolicy(protected, costs, cfg.when_exposed, miss_budget=cfg.miss_budget,
                                  arrival_window_ns=round(cfg.arrival_window_s * NS))
    if cfg.name in {"controlled_gate", "scheduled_gate", "adaptive"}:
        from adaptive_inference_serving.serving.controller import AdaptiveGate, ControlledGate, ScheduledGate

        validate_control(cfg.control)
        if cfg.name == "scheduled_gate" and not cfg.control.rate_caps:
            raise ValueError("scheduled_gate needs control.rate_caps (one more entry than control.rate_bounds_per_s)")
        return {"adaptive": AdaptiveGate, "scheduled_gate": ScheduledGate}.get(cfg.name, ControlledGate)(cfg.control, costs)
    raise ValueError(f"unknown policy {cfg.name!r}")
