"""Monotonic clocks in integer nanoseconds. Wall-clock time is never used for elapsed time."""

import time
from typing import Protocol


class Clock(Protocol):
    def now_ns(self) -> int: ...


class RealClock:
    def now_ns(self) -> int:
        return time.monotonic_ns()


class FakeClock:
    """Deterministic clock for CPU tests. Only moves forward, and only when told to."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns

    def now_ns(self) -> int:
        return self._now

    def advance_to(self, ns: int) -> None:
        if ns < self._now:
            raise ValueError(f"FakeClock cannot go backwards: {ns} < {self._now}")
        self._now = ns
