"""Independent arrival producer. Delivers each arrival at its absolute scheduled time regardless of
how busy the workers are, and records how late it really was. Never waits for responses."""

import math
import threading
import time
from collections.abc import Callable

from adaptive_inference_serving.bench.trace import Arrival
from adaptive_inference_serving.clocks import Clock, RealClock

# sink(arrival, intended_ns, actual_ns) -> True if accepted, False if its bounded mailbox overflowed.
Sink = Callable[[Arrival, int, int], bool]


class ArrivalProducer:
    SPIN_NS = 1_000_000  # sleep until 1 ms before the due time, then spin

    def __init__(self, trace: tuple[Arrival, ...], sink: Sink, clock: Clock | None = None) -> None:
        self._trace, self._sink, self._clock = trace, sink, clock or RealClock()
        self.lags_ns: list[int] = []
        self.overflow_ids: list[str] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None

    def start(self, t0_ns: int) -> None:
        """t0_ns is the run origin on this clock; arrival offsets are relative to it."""
        self._thread = threading.Thread(target=self._run, args=(t0_ns,), name="arrival-producer", daemon=True)
        self._thread.start()

    def _run(self, t0_ns: int) -> None:
        try:
            for a in self._trace:
                due = t0_ns + a.offset_ns
                while not self._stop.is_set():
                    remaining = due - self._clock.now_ns()
                    if remaining <= 0:
                        break
                    if remaining > self.SPIN_NS:
                        time.sleep((remaining - self.SPIN_NS) / 1e9)
                if self._stop.is_set():
                    return
                now = self._clock.now_ns()
                self.lags_ns.append(now - due)
                if not self._sink(a, due, now):
                    self.overflow_ids.append(a.request_id)
        except BaseException as exc:  # noqa: BLE001 - surfaced through .error so the run can be marked invalid
            self.error = exc

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def lag_quantile_ns(self, q: float) -> int | None:
        """Nearest-rank quantile of observed (actual - intended) lag."""
        if not self.lags_ns:
            return None
        s = sorted(self.lags_ns)
        return s[max(0, math.ceil(q * len(s)) - 1)]
