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
  fixed state it behaves like `static_gate`; the P5.2 control loop changes the state, never the gate."""

import heapq
from collections import deque
from dataclasses import dataclass, replace
from enum import StrEnum

from gpulab.errors import ControlError
from gpulab.serving.policies import NS, Action, OfferedRequest, Outcome, Snapshot, SoloCosts, StaticGate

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

    def stats(self, now_ns: int) -> WindowStats:
        self._mature(now_ns)
        floor = now_ns - self._window_ns
        for dq in (self._canceled, self._offers):
            while dq and dq[0] <= floor:
                dq.popleft()
        for dq in (self._matured, self._service, self._background):
            while dq and dq[0][0] <= floor:
                dq.popleft()
        misses = sum(1 for _, missed in self._matured if missed)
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
            now_ns, self._window_ns, len(self._matured), len(self._matured) - misses, misses, len(self._canceled),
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

    def __init__(self, limits: ControlLimits, state: ControlState, window_ns: int, costs: SoloCosts | None = None,
                 max_tracked: int = 200_000) -> None:
        super().__init__(costs)
        state.check(limits)
        self.limits, self.state = limits, state
        self.tracker = WindowTracker(window_ns, max_tracked)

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
