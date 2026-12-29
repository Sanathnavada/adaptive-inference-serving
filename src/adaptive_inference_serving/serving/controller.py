"""Controller foundations (design 7.4, P5.1): the window measurements a control loop reads, the bounded state it may
change, and the gate that applies that state. Pure logic: no clock, no threads, no torch.

* `WindowTracker` turns the request lifecycle into `WindowStats`. A critical request counts toward the miss ratio only
  once its deadline has passed, and then as on time (succeeded by the deadline) or a miss (anything else). Judging every
  request at its own deadline keeps the cohort consistent: judging late ones when they finish and on-time ones when they
  finish would show misses early and hide the on-time work.
* `ControlLimits` are the immutable bounds a state must stay inside; `ControlState` is one immutable, versioned
  setting of the knobs. A new state is built only through `ControlState.change`, which validates it against the limits.
* `ControlledGate` is the strict gate (background never starts while critical work is queued or running on a device,
  a batch in flight is never interrupted) whose background batch cap and background credits come from the state. With a
  fixed state it behaves like `static_gate`.
* `ScheduledGate` is the feedforward alternative: a table from the measured critical arrival rate to a background cap,
  calibrated offline, so the cap follows the load without waiting for misses.
* `AdaptiveController` is the control loop: every tick it reads the window, decides whether the critical deadline risk
  is high, low or unknown, and moves the state one rung. `AdaptiveGate` is the `controlled_gate` that runs the loop."""

import heapq
import math
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum

from adaptive_inference_serving.config import ControlConfig
from adaptive_inference_serving.errors import ControlError
from adaptive_inference_serving.serving.policies import NS, Action, OfferedRequest, Outcome, Snapshot, SoloCosts, StaticGate

MIN_SERVICE_SAMPLES = 5  # fewer critical completions in the window than this: the service-time p95 is unknown
MIN_RATE_OFFERS = 2  # fewer critical offers in the window than this: the arrival rate is unknown


class Mode(StrEnum):
    BALANCED = "balanced"
    PROTECT = "protect"
    RECOVER = "recover"


@dataclass(frozen=True, slots=True)
class WindowStats:
    """What a control loop may read at one instant. Counts cover critical requests whose deadline passed inside the
    window; the rest describe the present."""
    now_ns: int
    window_ns: int
    matured: int  # critical requests judged in the window (on_time + misses; client cancellations are excluded)
    on_time: int
    misses: int
    canceled: int  # matured critical requests the client withdrew: counted in neither side
    queue_depth: int  # critical requests queued, not yet dispatched
    oldest_slack_ns: int | None  # deadline minus now for the most urgent queued critical request; negative: overdue
    arrival_rate_per_s: float | None  # critical offers per second over the window; None until enough were seen
    p95_service_ns: int | None  # critical dispatch-to-result of successes in the window; None until enough were seen
    background_samples: int  # background samples that succeeded inside the window
    coverage: float  # fraction of the window the tracker has been observing (0 to 1); low means start-up

    @property
    def miss_ratio(self) -> float | None:
        return self.misses / self.matured if self.matured else None


@dataclass(slots=True)
class _Critical:
    deadline_ns: int
    offered_ns: int
    dispatch_ns: int | None = None
    terminal_ns: int | None = None
    state: str | None = None  # the terminal state value once known
    matured: bool = False


class WindowTracker:
    """Single-writer: the scheduler actor calls it. Memory is bounded: open requests by the scheduler's outstanding
    cap, finished ones until their deadline passes (at most `max_tracked`, then `ControlError`), matured ones by the
    window."""

    def __init__(self, window_ns: int, max_tracked: int = 200_000) -> None:
        if window_ns <= 0:
            raise ControlError(f"control window must be positive, got {window_ns} ns")
        self._window_ns, self._max_tracked = window_ns, max_tracked
        self._critical: dict[str, _Critical] = {}
        self._unmatured: list[tuple[int, str]] = []  # heap of (deadline_ns, request_id)
        self._matured: deque[tuple[int, bool]] = deque()  # (deadline_ns, missed), ordered by deadline
        self._canceled: deque[int] = deque()  # deadlines of matured critical requests the client withdrew
        self._offers: deque[int] = deque()
        self._service: deque[tuple[int, int]] = deque()  # (terminal_ns, dispatch-to-result ns)
        self._background: deque[tuple[int, int]] = deque()  # (terminal_ns, samples)
        self._first_offer_ns: int | None = None

    @property
    def tracked(self) -> int:
        """Critical requests held in memory: open ones and finished ones whose deadline has not passed."""
        return len(self._critical)

    def offered(self, req: OfferedRequest, now_ns: int) -> None:
        if req.traffic_class != "critical" or req.deadline_ns is None:
            return
        if len(self._critical) >= self._max_tracked:
            raise ControlError(f"the controller tracks {self._max_tracked} critical requests whose deadline has not "
                               f"passed, which is its bound; shorten deadlines or raise max_tracked")
        self._critical[req.request_id] = _Critical(req.deadline_ns, now_ns)
        heapq.heappush(self._unmatured, (req.deadline_ns, req.request_id))
        self._offers.append(now_ns)
        if self._first_offer_ns is None:
            self._first_offer_ns = now_ns

    def dispatched(self, request_ids: tuple[str, ...], now_ns: int) -> None:
        for rid in request_ids:
            entry = self._critical.get(rid)
            if entry is not None:
                entry.dispatch_ns = now_ns

    def terminal(self, out: Outcome) -> None:
        if out.traffic_class == "background":
            if out.state == "succeeded":
                self._background.append((out.terminal_ns, out.samples))
            return
        entry = self._critical.get(out.request_id)
        if entry is None:
            return
        entry.terminal_ns, entry.state = out.terminal_ns, out.state
        if out.state == "succeeded" and out.dispatch_ns is not None:
            self._service.append((out.terminal_ns, out.terminal_ns - out.dispatch_ns))
        if entry.matured:  # already judged at its deadline: nothing more to track
            del self._critical[out.request_id]

    def _mature(self, now_ns: int) -> None:
        while self._unmatured and self._unmatured[0][0] <= now_ns:
            deadline_ns, rid = heapq.heappop(self._unmatured)
            entry = self._critical[rid]
            if entry.state == "canceled":
                self._canceled.append(deadline_ns)
            else:
                on_time = entry.state == "succeeded" and entry.terminal_ns is not None and entry.terminal_ns <= deadline_ns
                self._matured.append((deadline_ns, not on_time))
            if entry.terminal_ns is None:
                entry.matured = True  # still open: it keeps counting for queue depth until it finishes
            else:
                del self._critical[rid]

    def stats(self, now_ns: int, since_ns: int | None = None) -> WindowStats:
        """The window statistics. With `since_ns`, the judged counts cover only requests whose deadline is later than
        it, which is the evidence about whatever setting began then; everything else is unchanged."""
        self._mature(now_ns)
        floor = now_ns - self._window_ns
        for dq in (self._canceled, self._offers):
            while dq and dq[0] <= floor:
                dq.popleft()
        for dq in (self._matured, self._service, self._background):
            while dq and dq[0][0] <= floor:
                dq.popleft()
        judged = [missed for deadline_ns, missed in self._matured if since_ns is None or deadline_ns > since_ns]
        canceled = sum(1 for deadline_ns in self._canceled if since_ns is None or deadline_ns > since_ns)
        misses = sum(judged)
        queued = [e for e in self._critical.values() if e.dispatch_ns is None and e.terminal_ns is None]
        slack = min((e.deadline_ns - now_ns for e in queued), default=None)
        observed_ns = 0 if self._first_offer_ns is None else now_ns - self._first_offer_ns
        rate = None
        if len(self._offers) >= MIN_RATE_OFFERS and observed_ns > 0:
            rate = len(self._offers) * NS / min(self._window_ns, observed_ns)
        p95 = None
        if len(self._service) >= MIN_SERVICE_SAMPLES:
            values = sorted(v for _, v in self._service)
            p95 = values[max(0, -(-95 * len(values) // 100) - 1)]  # nearest rank
        return WindowStats(
            now_ns, self._window_ns, len(judged), len(judged) - misses, misses, canceled,
            len(queued), slack, rate, p95, sum(s for _, s in self._background),
            0.0 if self._first_offer_ns is None else min(1.0, max(0.0, observed_ns / self._window_ns)))


@dataclass(frozen=True, slots=True)
class ControlLimits:
    cap_ladder: tuple[int, ...]  # background batch caps in samples, strictly ascending (the supported sizes)
    max_background_credits: int = 1  # most background batches a device may run at once

    def __post_init__(self) -> None:
        ladder = self.cap_ladder
        if not ladder or any(not isinstance(c, int) or c < 1 for c in ladder) or list(ladder) != sorted(set(ladder)):
            raise ControlError(f"cap_ladder must be positive integers in strictly ascending order, got {ladder}")
        if self.max_background_credits < 0:
            raise ControlError(f"max_background_credits must be >= 0, got {self.max_background_credits}")


@dataclass(frozen=True, slots=True)
class ControlState:
    mode: Mode
    background_max_batch: int  # samples; one of the ladder rungs
    background_credits: int  # background batches a device may run at once; 0 holds all background work
    last_change_ns: int
    version: int = 0

    @classmethod
    def initial(cls, limits: ControlLimits, background_max_batch: int | None, background_credits: int | None,
                now_ns: int) -> "ControlState":
        state = cls(Mode.BALANCED, limits.cap_ladder[-1] if background_max_batch is None else background_max_batch,
                    limits.max_background_credits if background_credits is None else background_credits, now_ns)
        state.check(limits)
        return state

    def check(self, limits: ControlLimits) -> None:
        if self.background_max_batch not in limits.cap_ladder:
            raise ControlError(f"background_max_batch {self.background_max_batch} is not a rung of {limits.cap_ladder}")
        if not 0 <= self.background_credits <= limits.max_background_credits:
            raise ControlError(f"background_credits {self.background_credits} is outside 0 to {limits.max_background_credits}")

    def change(self, limits: ControlLimits, now_ns: int, *, mode: Mode | None = None,
               background_max_batch: int | None = None, background_credits: int | None = None) -> "ControlState":
        """The next state: validated against the limits, version raised, change time recorded."""
        new = replace(self, mode=self.mode if mode is None else mode,
                      background_max_batch=self.background_max_batch if background_max_batch is None else background_max_batch,
                      background_credits=self.background_credits if background_credits is None else background_credits,
                      last_change_ns=now_ns, version=self.version + 1)
        new.check(limits)
        return new


class ControlledGate(StaticGate):
    """The strict gate with the background batch cap and credits taken from a `ControlState`, and the window
    measurements kept up to date from the request lifecycle."""
    name = "controlled_gate"

    def __init__(self, cfg: ControlConfig, costs: SoloCosts | None = None, max_tracked: int = 200_000) -> None:
        super().__init__(costs)
        self.cfg = cfg
        self.limits = ControlLimits(tuple(cfg.cap_ladder), cfg.credits)
        self.state = ControlState.initial(self.limits, cfg.cap, None, 0)
        self.tracker = WindowTracker(round(cfg.window_s * NS), max_tracked)

    def apply(self, state: ControlState) -> None:
        """Install a new state (only the control loop calls this). It takes effect for proposals made from now on;
        batches already submitted are never touched."""
        state.check(self.limits)
        self.state = state

    def window_stats(self, now_ns: int) -> WindowStats:
        return self.tracker.stats(now_ns)

    # ---- lifecycle feed ----
    def on_offered(self, req: OfferedRequest, now_ns: int) -> None:
        self.tracker.offered(req, now_ns)

    def on_terminal(self, out: Outcome) -> None:
        self.tracker.terminal(out)

    def on_commit(self, action: Action, now_ns: int) -> None:
        if action.proposal.traffic_class == "critical":
            self.tracker.dispatched(action.proposal.request_ids, now_ns)

    # ---- knobs ----
    def batch_cap(self, model_id: str, traffic_class: str) -> tuple[int | None, str] | None:
        if traffic_class != "background":
            return None
        s = self.state
        return s.background_max_batch, f"control_v{s.version}:{s.mode.value}"

    def _filter(self, snap: Snapshot, p, options, notes):
        kept = super()._filter(snap, p, options, notes)  # the strict gate on critical work queued or running
        if p.traffic_class == "critical":
            return kept
        credits = self.state.background_credits
        out = []
        for d, s in kept:
            running = sum(1 for sv in d.slots if sv.busy and sv.traffic_class == "background")
            if running >= credits:
                notes.append(f"{p.model_id}/background on {d.uuid}: no background credit ({running} of {credits})")
                continue
            out.append((d, s))
        return out


def wilson_bounds(misses: int, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval for a proportion: well behaved for the small windows a 5 s window gives, where the raw
    ratio of 2 misses in 30 (6.7%) says little about whether the true rate exceeds 5%."""
    if n <= 0:
        return 0.0, 1.0
    p, z2 = misses / n, z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True, slots=True)
class ControlTick:
    """What one look at the window decided. `state` is in force after the tick; `previous` before it."""
    now_ns: int
    decision: str  # hold | protect | restore | restored | at_floor
    reason: str
    previous: ControlState
    state: ControlState
    high_ticks: int
    low_ticks: int
    regressions: int
    window: WindowStats
    evidence: WindowStats  # the judged counts since the last change

    @property
    def changed(self) -> bool:
        return self.state != self.previous

    def as_event(self) -> dict:
        def knobs(st: ControlState) -> dict:
            return {"mode": st.mode.value, "background_max_batch": st.background_max_batch,
                    "background_credits": st.background_credits, "version": st.version}
        w = self.window
        return {"decision": self.decision, "reason": self.reason, "changed": self.changed, "state": knobs(self.state),
                **({"previous": knobs(self.previous)} if self.changed else {}),
                "high_ticks": self.high_ticks, "low_ticks": self.low_ticks, "regressions": self.regressions,
                "evidence": {"since_ns": self.previous.last_change_ns, "matured": self.evidence.matured,
                             "misses": self.evidence.misses},
                "window": {"matured": w.matured, "misses": w.misses, "queue_depth": w.queue_depth,
                           "oldest_slack_ns": w.oldest_slack_ns, "arrival_rate_per_s": w.arrival_rate_per_s,
                           "p95_service_ns": w.p95_service_ns, "background_samples": w.background_samples,
                           "coverage": w.coverage}}


class AdaptiveController:
    """The control loop's decision rule. It owns only the streak counters; the state it works on is passed in and the
    next one is returned, so a test can drive it with hand-made `WindowStats`.

    Risk is judged on the evidence about the current setting only (requests whose deadline came after the last
    change), so one fix is not followed by more steps taken on misses it already cured:
    * high: the Wilson lower bound of the miss ratio exceeds the floor plus the target, or the critical queue grew two
      ticks running;
    * low: the miss ratio is at or under the floor plus `restore_fraction` of the target, with the queue near empty and
      slack to spare;
    * severe (acts at once): the queue is deep, or two or more are queued and the oldest is nearly at its deadline.
    Too little evidence is neither high nor low. A protective step lowers the background cap one rung, and at the
    lowest rung takes one background credit; a restore step runs the same ladder upward, credits first. A failed
    restore (high risk while recovering) doubles the low ticks the next restore needs, up to a cap."""

    def __init__(self, cfg: ControlConfig, limits: ControlLimits, baseline: ControlState) -> None:
        self.cfg, self.limits, self.baseline = cfg, limits, baseline
        self._high = self._low = self._regressions = 0
        self._depths: deque[int] = deque(maxlen=3)

    def update(self, now_ns: int, window: WindowStats, evidence: WindowStats, state: ControlState) -> ControlTick:
        cfg = self.cfg
        self._depths.append(window.queue_depth)
        growing = (len(self._depths) == 3 and self._depths[0] < self._depths[1] < self._depths[2]
                   and window.queue_depth >= 2)
        margin_ns = round(cfg.slack_margin_ms * 1e6)
        slack = window.oldest_slack_ns
        severe_queue = window.queue_depth >= cfg.severe_queue_depth
        severe_slack = window.queue_depth >= 2 and slack is not None and slack < margin_ns
        enough = evidence.matured >= cfg.min_matured
        lower, _upper = wilson_bounds(evidence.misses, evidence.matured, cfg.confidence_z) if enough else (0.0, 1.0)
        # misses the critical stream has anyway (floor) are not the background's doing, so risk is judged above them
        high_above = cfg.floor_miss_ratio + cfg.target_miss_ratio
        low_below = cfg.floor_miss_ratio + cfg.restore_fraction * cfg.target_miss_ratio
        high = (enough and lower > high_above) or growing
        low = (enough and evidence.misses / evidence.matured <= low_below
               and window.queue_depth <= 1 and (slack is None or slack >= margin_ns))
        if high:
            self._high, self._low = self._high + 1, 0
        elif low:
            self._high, self._low = 0, self._low + 1
        else:
            self._high = self._low = 0

        if severe_queue or severe_slack or self._high >= cfg.enter_high_ticks:
            why = ("severe_queue_depth" if severe_queue else "severe_slack" if severe_slack
                   else "queue_growing" if growing and not (enough and lower > high_above)
                   else f"miss_ratio_lower_bound={lower:.3f}>{high_above:.3f}")
            return self._protect(now_ns, window, evidence, state, why)
        needed = cfg.exit_low_ticks * 2 ** min(self._regressions, cfg.max_backoff_doublings)
        cooled = now_ns - state.last_change_ns >= cfg.cooldown_ms * 1e6
        if state.mode is not Mode.BALANCED and self._low >= needed and cooled:
            return self._restore(now_ns, window, evidence, state)
        if state.mode is Mode.BALANCED:
            why = "balanced" if enough or window.queue_depth else f"insufficient_evidence:{evidence.matured}<{cfg.min_matured}"
        elif not enough:
            why = f"insufficient_evidence:{evidence.matured}<{cfg.min_matured}"
        elif self._low >= needed:
            why = "cooling_down"
        else:
            why = f"waiting_for_low_risk:{self._low}/{needed}"
        return self._tick(now_ns, "hold", why, state, state, window, evidence)

    def _tick(self, now_ns, decision, reason, previous, state, window, evidence) -> ControlTick:
        return ControlTick(now_ns, decision, reason, previous, state, self._high, self._low, self._regressions,
                           window, evidence)

    def _protect(self, now_ns, window, evidence, state: ControlState, why: str) -> ControlTick:
        ladder = self.limits.cap_ladder
        rung = ladder.index(state.background_max_batch)
        if rung > 0:
            knobs = {"background_max_batch": ladder[rung - 1]}
        elif state.background_credits > 0:
            knobs = {"background_credits": state.background_credits - 1}
        else:
            self._high = self._low = 0
            return self._tick(now_ns, "at_floor", f"{why}; no further protection available", state, state, window,
                              evidence)
        if state.mode is Mode.RECOVER:
            self._regressions += 1  # the last restore did not hold
        new = state.change(self.limits, now_ns, mode=Mode.PROTECT, **knobs)
        self._high = self._low = 0
        return self._tick(now_ns, "protect", why, state, new, window, evidence)

    def _restore(self, now_ns, window, evidence, state: ControlState) -> ControlTick:
        ladder, base = self.limits.cap_ladder, self.baseline
        if state.background_credits < base.background_credits:
            knobs = {"background_credits": state.background_credits + 1}
        elif state.background_max_batch < base.background_max_batch:
            knobs = {"background_max_batch": ladder[ladder.index(state.background_max_batch) + 1]}
        else:
            knobs = {}
        after = (knobs.get("background_credits", state.background_credits),
                 knobs.get("background_max_batch", state.background_max_batch))
        done = after == (base.background_credits, base.background_max_batch)
        new = state.change(self.limits, now_ns, mode=Mode.BALANCED if done else Mode.RECOVER, **knobs)
        self._high = self._low = 0
        if done:
            self._regressions = 0
        return self._tick(now_ns, "restored" if done else "restore", "low_risk", state, new, window, evidence)


class AdaptiveGate(ControlledGate):
    """`controlled_gate` plus the control loop: every `tick_ms` it reads the window and may move the state one rung.
    A decision takes effect for proposals made afterwards; a batch already submitted is never touched. Ticks start with
    the first offered request and each one is journaled as a `control` event."""
    name = "adaptive"

    def __init__(self, cfg: ControlConfig, costs: SoloCosts | None = None, max_tracked: int = 200_000) -> None:
        super().__init__(cfg, costs, max_tracked)
        self.controller = AdaptiveController(cfg, self.limits, self.state)
        self._tick_ns = round(cfg.tick_ms * 1e6)
        self._next_tick_ns: int | None = None

    def on_offered(self, req: OfferedRequest, now_ns: int) -> None:
        super().on_offered(req, now_ns)
        if self._next_tick_ns is None:
            self._next_tick_ns = now_ns + self._tick_ns

    def next_tick_ns(self) -> int | None:
        return self._next_tick_ns

    def on_tick(self, now_ns: int) -> list[tuple[str, dict]]:
        if self._next_tick_ns is None or now_ns < self._next_tick_ns:
            return []
        self._next_tick_ns = now_ns + self._tick_ns  # a stalled loop runs one tick, not a burst of missed ones
        tick = self.controller.update(now_ns, self.tracker.stats(now_ns),
                                      self.tracker.stats(now_ns, since_ns=self.state.last_change_ns), self.state)
        if tick.changed:
            self.apply(tick.state)
        return [("control", tick.as_event())]


def cap_for_rate(bounds: tuple[float, ...], caps: tuple[int, ...], rate_per_s: float) -> int:
    """The cap for a measured critical arrival rate: caps[i] below bounds[i], the last cap at or above the last bound."""
    for bound, cap in zip(bounds, caps):
        if rate_per_s < bound:
            return cap
    return caps[-1]


class ScheduledGate(ControlledGate):
    """`controlled_gate` whose background cap follows the measured critical arrival rate through a calibrated table
    (`rate_bounds_per_s`, `rate_caps`). The cap is lowered at once when the rate calls for it and raised only after
    `exit_low_ticks` consecutive ticks that call for a higher one, so a rate hovering at a bound does not flap. Nothing
    changes while the rate is unknown (too few offers in the window). Every tick that changes the cap is journaled as a
    `control` event with decision `scheduled`."""
    name = "scheduled_gate"

    def __init__(self, cfg: ControlConfig, costs: SoloCosts | None = None, max_tracked: int = 200_000) -> None:
        super().__init__(cfg, costs, max_tracked)
        self._tick_ns = round(cfg.tick_ms * 1e6)
        self._next_tick_ns: int | None = None
        self._wants_higher = 0
        self.apply(self.state.change(self.limits, 0, background_max_batch=cfg.rate_caps[-1]))  # start at the busiest rate's cap

    def on_offered(self, req: OfferedRequest, now_ns: int) -> None:
        super().on_offered(req, now_ns)
        if self._next_tick_ns is None:
            self._next_tick_ns = now_ns + self._tick_ns

    def next_tick_ns(self) -> int | None:
        return self._next_tick_ns

    def on_tick(self, now_ns: int) -> list[tuple[str, dict]]:
        if self._next_tick_ns is None or now_ns < self._next_tick_ns:
            return []
        self._next_tick_ns = now_ns + self._tick_ns
        rate = self.tracker.stats(now_ns).arrival_rate_per_s
        if rate is None:
            return []
        current = self.state.background_max_batch
        target = cap_for_rate(self.cfg.rate_bounds_per_s, self.cfg.rate_caps, rate)
        if target > current:
            self._wants_higher += 1
            if self._wants_higher < self.cfg.exit_low_ticks:
                return []
        elif target == current:
            self._wants_higher = 0
            return []
        self._wants_higher = 0
        mode = Mode.PROTECT if target < max(self.cfg.rate_caps) else Mode.BALANCED
        self.apply(self.state.change(self.limits, now_ns, mode=mode, background_max_batch=target))
        return [("control", {"decision": "scheduled", "changed": True, "reason": f"critical arrival rate {rate:.1f}/s",
                             "arrival_rate_per_s": round(rate, 2), "cap_from": current, "cap_to": target,
                             "state": {"mode": mode.value, "background_max_batch": target,
                                       "background_credits": self.state.background_credits, "version": self.state.version}})]
