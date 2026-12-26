"""Keeps Python's cyclic garbage collector from stalling the scheduler. A full (generation 2) collection scans every live object and
pauses every thread in the process; with tens of thousands of ledger rows one took 90 to 216 ms and stalled the arrival producer and the
scheduler together. The guard freezes everything that exists at start out of later scans, optionally defers full collections, and can run
them while the service has nothing outstanding."""
import gc
import time

# Generation 2 threshold that a full collection never reaches within one bounded run.
NO_FULL_COLLECTION = 1_000_000_000


class GcGuard:
    """`full_collection_threshold` None keeps the interpreter's own generation 2 threshold (a long-lived server must not defer full
    collections for ever); a number replaces it. `idle_sweep_s` is the shortest gap between full collections run by `idle_sweep` while
    nothing is outstanding; None never sweeps."""

    def __init__(self, full_collection_threshold: int | None = None, idle_sweep_s: float | None = None) -> None:
        if idle_sweep_s is not None and idle_sweep_s <= 0:
            raise ValueError("idle_sweep_s must be positive, or None to never sweep")
        self._full_threshold, self._idle_sweep_s = full_collection_threshold, idle_sweep_s
        self._saved: tuple[int, int, int] | None = None
        self._started_ns = 0
        self._sweeping = False
        self._last_sweep_s = 0.0
        self.max_pause_ns = 0
        self.collections = [0, 0, 0]
        self.idle_sweeps = 0

    def start(self) -> None:
        """Collect once and freeze what survives. The collection happens before the guarded period, so it is not a pause the run suffers."""
        if self._saved is not None:
            raise RuntimeError("GcGuard is already started")
        self._saved = gc.get_threshold()
        gc.collect()
        gc.freeze()
        if self._full_threshold is not None:
            gc.set_threshold(self._saved[0], self._saved[1], self._full_threshold)
        gc.callbacks.append(self._on_collection)
        self._last_sweep_s = time.monotonic()

    def stop(self) -> None:
        if self._saved is None:
            return
        gc.callbacks.remove(self._on_collection)
        gc.set_threshold(*self._saved)
        gc.unfreeze()
        self._saved = None

    def idle_sweep(self, outstanding: int, now_s: float) -> bool:
        """Run a full collection if nothing is outstanding and the sweep gap has passed. Returns whether it ran. Call from the thread that
        would otherwise wait, so the pause lands where no request can be waiting on it."""
        if self._idle_sweep_s is None or outstanding > 0 or now_s - self._last_sweep_s < self._idle_sweep_s:
            return False
        self._sweeping = True
        try:
            gc.collect()
        finally:
            self._sweeping = False
        self._last_sweep_s = now_s
        self.idle_sweeps += 1
        return True

    @property
    def full_collections_deferred(self) -> bool:
        return self._full_threshold is not None and self._full_threshold >= NO_FULL_COLLECTION

    def stats(self) -> dict:
        return {"gc_pause_max_ms": self.max_pause_ns / 1e6, "gc_collections_by_generation": list(self.collections),
                "gc_full_collections_deferred": self.full_collections_deferred, "gc_idle_sweeps": self.idle_sweeps}

    def _on_collection(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._started_ns = time.perf_counter_ns()
            return
        self.collections[info["generation"]] += 1
        if not self._sweeping:  # a sweep runs while nothing is outstanding, so no request suffers it
            self.max_pause_ns = max(self.max_pause_ns, time.perf_counter_ns() - self._started_ns)
