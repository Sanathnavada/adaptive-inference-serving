"""Controller-side process management: spawn, handshake, bounded send/receive bridges, heartbeats, failure.

Each worker has one reader thread (pipe -> bounded inbox) and one sender thread (bounded outbox -> pipe), so the
scheduler never blocks on IPC. A message from an old generation is counted and dropped, never delivered."""

import dataclasses
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass, field

from adaptive_inference_serving.errors import WorkerStartError
from adaptive_inference_serving.runtime.transport import (ERROR, EVENTS, HEARTBEAT, READY, STOP, STOPPED, BoundedOutbox,
                                      envelope, validate_envelope)
from adaptive_inference_serving.runtime.worker import WorkerProcessSpec, worker_main

_NOW = time.monotonic_ns


@dataclass
class WorkerHandle:
    worker_id: int  # unique per process; several workers can share one physical device (contexts mode)
    spec: WorkerProcessSpec
    process: object
    conn: object
    outbox: BoundedOutbox
    inbox: queue.Queue
    state: str = "STARTING"  # STARTING -> READY -> DRAINING -> STOPPED, or UNHEALTHY
    device_uuid: str | None = None
    ready_info: dict | None = None
    last_heartbeat_ns: int | None = None
    last_loop_ns: int | None = None
    dropped_stale: int = 0
    malformed: int = 0
    wakeup: object | None = None  # called from the reader thread after each event is queued
    retired: bool = False  # replaced by a restart: its state no longer matters to anyone
    _next_cmd: int = 1
    _threads: list = field(default_factory=list)
    _eof: threading.Event = field(default_factory=threading.Event)

    @property
    def generation(self) -> int:
        return self.spec.generation

    def try_send(self, kind: str, batch_id: str | None = None, **payload) -> bool:
        """Queue a command without blocking. False means the mailbox is full: the caller must treat the
        dispatch as not sent and reconcile its credit."""
        cid, self._next_cmd = self._next_cmd, self._next_cmd + 1
        return self.outbox.try_put(envelope(kind, self.generation, cid, batch_id, **payload))

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def poll_events(self, max_events: int = 64) -> list[dict]:
        out = []
        while len(out) < max_events:
            try:
                msg = self.inbox.get_nowait()
            except queue.Empty:
                break
            if msg["kind"] == READY:
                self.state, self.device_uuid, self.ready_info = "READY", msg["payload"]["device_uuid"], msg["payload"]
            elif msg["kind"] == HEARTBEAT:
                self.last_heartbeat_ns, self.last_loop_ns = msg["payload"]["t_ns"], msg["payload"]["loop_ns"]
            elif msg["kind"] == ERROR and msg["payload"].get("fatal"):
                self.state = "UNHEALTHY"
            elif msg["kind"] == STOPPED:
                self.state = "STOPPED"
            out.append(msg)
        if self.state in {"STARTING", "READY", "DRAINING"} and not self.process.is_alive() and self.inbox.empty():
            self.state = "UNHEALTHY"  # died without a STOPPED message
        return out


class Supervisor:
    def __init__(self, mailbox_capacity: int = 16, inbox_capacity: int = 10_000) -> None:
        self._ctx = mp.get_context("spawn")  # never fork: a forked child would inherit CUDA state
        self._mailbox, self._inbox_cap = mailbox_capacity, inbox_capacity
        self.workers: dict[int, WorkerHandle] = {}  # worker_id -> handle

    def start(self, spec: WorkerProcessSpec) -> WorkerHandle:
        worker_id = len(self.workers)
        parent, child = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(target=worker_main, args=(spec, child), name=f"adaptive-inference-serving-worker-{worker_id}")
        proc.start()
        child.close()  # parent keeps only its end, so EOF is seen if the worker dies
        h = WorkerHandle(worker_id, spec, proc, parent, BoundedOutbox(self._mailbox), queue.Queue(self._inbox_cap))
        for target, name in ((self._reader, "reader"), (self._sender, "sender")):
            t = threading.Thread(target=target, args=(h,), daemon=True, name=f"{name}-{worker_id}")
            t.start()
            h._threads.append(t)
        self.workers[worker_id] = h
        return h

    def wait_ready(self, h: WorkerHandle, timeout_s: float = 180) -> list[dict]:
        """Drive polling until READY (returns the events seen) or fail with the worker's own error."""
        seen, deadline = [], time.monotonic() + timeout_s
        while h.state == "STARTING":
            seen += h.poll_events()
            if time.monotonic() > deadline:
                raise TimeoutError("worker did not become READY")
            time.sleep(0.01)
        if h.state != "READY":
            errs = [m["payload"] for m in seen if m["kind"] == ERROR]
            raise WorkerStartError(f"worker failed to start: {errs or h.state}")
        return seen

    def _reader(self, h: WorkerHandle) -> None:
        while True:
            try:
                msg = h.conn.recv()
            except (EOFError, OSError):
                h._eof.set()
                return
            if validate_envelope(msg, EVENTS) is not None:
                h.malformed += 1
            elif msg["gen"] != h.generation:
                h.dropped_stale += 1
            else:
                h.inbox.put(msg)  # blocks (backpressure on the pipe) only if the controller stops draining
                if h.wakeup is not None:
                    h.wakeup()

    def _sender(self, h: WorkerHandle) -> None:
        while True:
            try:
                msg = h.outbox.get(timeout=0.1)
            except queue.Empty:
                if h._eof.is_set() or not h.process.is_alive():
                    return
                continue
            if msg is None:
                return
            try:
                h.conn.send(msg)
            except (OSError, ValueError):
                return

    def stop(self, h: WorkerHandle, grace_s: float = 10.0) -> str:
        """Ask the worker to finish in-flight batches and exit; terminate it if the grace period passes."""
        if h.state in {"READY", "STARTING"}:
            h.state = "DRAINING"
        h.try_send(STOP)
        h.process.join(grace_s)
        outcome = "clean"
        if h.process.is_alive():
            h.process.terminate()
            h.process.join(5)
            outcome = "terminated"
            if h.process.is_alive():
                h.process.kill()
                h.process.join(5)
                outcome = "killed"
        h.outbox.try_put(None)
        h.conn.close()
        for t in h._threads:
            t.join(2)
        h.state = "STOPPED" if outcome == "clean" else "UNHEALTHY"
        return outcome

    def restart(self, h: WorkerHandle, grace_s: float = 0.5) -> WorkerHandle:
        """Retire a failed worker (killing it if it is still running) and start a new process on the same device index
        and slots with the next generation. The new handle is STARTING: the caller waits for READY."""
        h.retired = True
        self.stop(h, grace_s)
        return self.start(dataclasses.replace(h.spec, generation=h.spec.generation + 1))

    def stop_all(self, grace_s: float = 10.0) -> dict[int, str]:
        return {i: self.stop(h, grace_s) for i, h in self.workers.items()}
