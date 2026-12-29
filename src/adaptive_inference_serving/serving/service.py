"""Live inference service: worker processes, a single scheduler thread, and a thread-safe submit API.

All request state is owned by the scheduler thread. Callers (the HTTP layer, the benchmark producer) hand
requests over through a bounded inbox and wait on a future that is resolved exactly once, at the request's
terminal state."""

import collections
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from adaptive_inference_serving.config import DeviceConfig, RunConfig
from adaptive_inference_serving.errors import ServingError, LedgerError, ProfileError
from adaptive_inference_serving.observe.journal import Journal
from adaptive_inference_serving.profile.store import ProfileStore, priority_label, read_device_fingerprint
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.runtime.supervisor import Supervisor, WorkerHandle
from adaptive_inference_serving.runtime.stages import StagingSpec
from adaptive_inference_serving.runtime.transport import BURN, COMPLETE, ERROR, EXECUTE, HOLD
from adaptive_inference_serving.runtime.worker import WorkerProcessSpec
from adaptive_inference_serving.serving.estimates import CostModel
from adaptive_inference_serving.serving.gc_guard import GcGuard
from adaptive_inference_serving.serving.ledger import Ledger, LedgerEntry
from adaptive_inference_serving.serving.policies import PolicyConfig, SoloCosts, make_policy
from adaptive_inference_serving.serving.scheduler import Scheduler
from adaptive_inference_serving.types import Batch, Request, Result

_NOW = time.monotonic_ns
IDLE_TICK_S = 0.02


class ServiceClosed(ServingError):
    pass


@dataclass(frozen=True, slots=True)
class InferenceResult:
    request_id: str
    status: str  # succeeded | failed | rejected | expired | canceled
    error_code: str | None
    result: Result | None
    deadline_met: bool | None
    intended_ns: int | None
    admitted_ns: int | None
    dispatch_ns: int | None
    terminal_ns: int | None
    device_uuid: str | None


class RequestHandle:
    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.future: Future[InferenceResult] = Future()

    def result(self, timeout: float | None = None) -> InferenceResult:
        return self.future.result(timeout)


class InferenceService:
    def __init__(self, cfg: RunConfig, registry: ModelRegistry, policy_cfg: PolicyConfig, out_dir: str | Path,
                 run_id: str, backend: str, solo: SoloCosts | None = None, fake_spec=None,
                 output_mode: str = "digest", inbox_capacity: int = 4096, serve_mode: bool = False) -> None:
        self.cfg, self.registry, self.policy_cfg, self.run_id = cfg, registry, policy_cfg, run_id
        self._out, self._backend, self._solo, self._fake_spec = Path(out_dir), backend, solo, fake_spec
        self._output_mode, self._inbox_cap, self._serve_mode = output_mode, inbox_capacity, serve_mode
        self._inbox: collections.deque = collections.deque()
        self._kick = threading.Event()
        self._stop = threading.Event()
        self._futures: dict[str, Future] = {}
        self._gc: GcGuard | None = None
        self._burned: set[int] = set()  # worker ids that finished burn-in
        self._route: dict[tuple[str, int], WorkerHandle] = {}  # (device uuid, slot id) -> worker serving that slot
        self._uuid_of_index: dict[int, str] = {}  # visible_index -> the physical GPU it resolved to at start
        self._restarts_used: dict[tuple[int, tuple[int, ...]], int] = {}  # (visible_index, slot ids) -> restarts so far
        self._restart_due: dict[int, int] = {}  # failed worker id -> time the restart may begin
        self._recovering: dict[int, int] = {}  # restarted worker id -> deadline for READY
        self._handled_down: set[int] = set()  # worker ids whose failure was already acted on
        self._ready_timeout_s = 240.0
        self.worker_restarts = 0
        self._thread: threading.Thread | None = None
        self.origin_ns = 0
        self.devices: dict[str, dict] = {}
        self.profile_state = "not_applicable"
        self.journal: Journal | None = None
        self.ledger: Ledger | None = None
        self.sched: Scheduler | None = None
        self.sup: Supervisor | None = None
        self.crashed: BaseException | None = None

    def now_ns(self) -> int:
        return _NOW() - self.origin_ns

    def _worker_layout(self, d: DeviceConfig) -> list[tuple[list[str], tuple[int, ...]]]:
        """Worker processes for one device as (models, device-level slot ids). Streams and serial: one worker with
        every slot. Contexts: one worker per model with one slot, slot i bound to model i."""
        if self.cfg.mode == "contexts":
            return [([m], (i,)) for i, m in enumerate(d.models)]
        return [(list(d.models), tuple(range(self.cfg.worker_slots)))]

    # ---- lifecycle ----
    def start(self, ready_timeout_s: float = 240) -> None:
        self.origin_ns = _NOW()
        self._ready_timeout_s = ready_timeout_s
        srv = self.cfg.server
        self.journal = Journal(self._out / "events.jsonl", self.run_id,
                               segment_bytes=srv.journal_segment_mib << 20 if self._serve_mode else None,
                               max_segments=srv.journal_max_segments or None if self._serve_mode else None)
        self.ledger = Ledger(sink=self.journal, retain_terminal=not self._serve_mode)
        self.sup = Supervisor(mailbox_capacity=self.cfg.worker_slots * 4 + 8)
        warm = {m.id: sorted(m.allowed_batches) for m in (self.registry.get_spec(i) for i in self.registry.ids())}
        sp = self.cfg.stream_priority
        priorities = {"critical": sp.critical, "background": sp.background}
        shares = {s.model_id: s.thread_percentage for s in self.cfg.mps_shares}
        st = self.cfg.staging
        staging = StagingSpec(st.stages, st.lookahead_stages, st.hold_max_ms, st.classes) if st.enabled else None
        try:
            # (device config, its workers, slot model binding): one worker per device, or one per model in contexts mode
            started: list[tuple[DeviceConfig, list[WorkerHandle], list[str]]] = []
            for d in self.cfg.devices:
                handles: list[WorkerHandle] = []
                for models, slot_ids in self._worker_layout(d):
                    specs = [self.registry.get_spec(m) for m in models]
                    wspec = WorkerProcessSpec(
                        d.visible_index, specs, {m.id: warm[m.id] for m in specs}, slot_ids, 1, self._backend,
                        self.cfg.worker_heartbeat_ms, self.cfg.fixture_mode, self._output_mode,
                        self.cfg.same_instance_overlap, reserve_fraction=self.cfg.memory_reserve_fraction,
                        reserve_min_bytes=self.cfg.memory_reserve_min_bytes, fake_spec=self._fake_spec,
                        expected_uuid=d.expected_uuid,
                        stream_priorities=priorities if self.cfg.mode == "streams" else {},
                        mps_thread_percentage=shares.get(models[0]) if self.cfg.mode == "contexts" else None,
                        staging=staging)
                    h = self.sup.start(wspec)
                    h.wakeup = self._kick.set
                    handles.append(h)
                    if self.cfg.mode == "contexts":  # one at a time so each process's memory check sees the earlier ones
                        self.sup.wait_ready(h, ready_timeout_s)
                started.append((d, handles, list(d.models) if self.cfg.mode == "contexts" else []))
            for h in self.sup.workers.values():
                if h.state == "STARTING":
                    self.sup.wait_ready(h, ready_timeout_s)
        except BaseException:
            self.sup.stop_all(5)
            self.journal.close()
            raise
        policy = make_policy(self.policy_cfg, self._solo)
        self.sched = Scheduler(self.cfg, self.registry, self.ledger, policy, self._send, self._on_terminal, self._solo,
                               self._send_hold)
        for d, handles, slot_models in started:
            uuids = {h.device_uuid for h in handles}
            if len(uuids) != 1:  # visible_index must name one physical GPU for every worker of the device
                self.sup.stop_all(5)
                self.journal.close()
                raise ServingError(f"workers of device {d.visible_index} reported different GPUs: {sorted(uuids)}")
            uuid = uuids.pop()
            self._uuid_of_index[d.visible_index] = uuid
            self.devices[uuid] = {
                "visible_index": d.visible_index, "models": d.models, "mode": self.cfg.mode, "workers": len(handles),
                "weight_hashes": {k: v for h in handles for k, v in h.ready_info["residency"].items()},
                "pinned_ok": all(h.ready_info["pinned_ok"] is not False for h in handles),
                "stream_priorities": handles[0].ready_info.get("stream_priorities", {}),
                "stage_plans": {m: p for h in handles for m, p in h.ready_info.get("stage_plans", {}).items()}}
            slots = sum(len(h.spec.slot_ids) for h in handles)
            self.sched.add_device(uuid, handles[0].generation, d.models, slots, slot_models or None)
            for h in handles:
                for sid in h.spec.slot_ids:
                    self._route[(uuid, sid)] = h
        self._bind_profile(policy)
        self._thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)
        self._thread.start()
        if self._serve_mode:  # a long-lived server freezes its startup objects out of full collections and sweeps while idle
            sweep_s = self.cfg.server.gc_idle_sweep_s
            self._gc = GcGuard(idle_sweep_s=sweep_s if sweep_s > 0 else None)
            self._gc.start()

    def _bind_profile(self, policy) -> None:
        """Give a profile-aware policy one cost model per device. A missing, unreadable or foreign profile is not an
        error here: that device falls back to the strict gate rule, the reason is journaled and kept in
        `profile_state`, and a benchmark run that needed the profile is marked invalid."""
        if not hasattr(policy, "bind_cost_models"):
            return
        costs: dict[str, CostModel] = {}
        state = "fallback:no profile_path configured"
        if self.policy_cfg.profile_path:
            torch_version = metadata.version("torch") if self.cfg.execution_kind == "real_cuda" else ""
            sp = self.cfg.stream_priority
            label = priority_label({"critical": sp.critical, "background": sp.background}
                                   if self.cfg.mode == "streams" else {})
            hashes, refused = [], []
            for uuid in self.devices:  # a profile describes one card, so each device loads its own store
                try:
                    fingerprint = read_device_fingerprint(uuid, self.cfg.execution_kind, torch_version)
                    store = ProfileStore.load_for_device(Path(self.policy_cfg.profile_path).expanduser(), fingerprint)
                    costs[uuid] = store.cost_model(self.cfg.mode, self.cfg.fixture_mode, label)
                    hashes.append(store.content_hash[:12])
                except ProfileError as exc:
                    refused.append(str(exc) if len(self.devices) == 1 else f"{uuid[:8]}: {exc}")
            # "loaded:" only when every device has a profile, so a run that needs the profile is marked invalid otherwise
            state = f"loaded:{'+'.join(hashes)}" if not refused else f"fallback:{' | '.join(refused)}"
        policy.bind_cost_models(costs, state)
        self.profile_state = state
        self.journal.append("profile_bound", self.now_ns(), data={"state": state[:500]})

    def burn_in(self, seconds: float) -> None:
        """Run the workers' GPU keepalive and wait for it. Call before the measured window, never during it."""
        if seconds <= 0:
            return
        for h in self.sup.workers.values():
            h.try_send(BURN, seconds=seconds)
        end = time.monotonic() + seconds + 30
        while not set(self.sup.workers) <= self._burned and time.monotonic() < end:
            time.sleep(0.005)  # the scheduler thread owns worker events and records the ACKs

    def finish(self, drain_timeout_s: float) -> list[str]:
        """Wait for outstanding work up to the timeout, then report what is still unresolved at cutoff, stop the
        workers and flush the journal. Returns the unfinished request ids."""
        end = time.monotonic() + drain_timeout_s
        # Barrier: once the scheduler has processed it, every request submitted before it has been offered and
        # admitted, so `outstanding` below cannot read zero merely because the last arrival is still in the inbox.
        barrier = threading.Event()
        self._inbox.append(("barrier", barrier, None))
        self._kick.set()
        barrier.wait(10)
        while self.ledger.outstanding > 0 and time.monotonic() < end and self._thread.is_alive():
            time.sleep(0.005)
        self._stop.set()
        self._kick.set()
        self._thread.join(30)
        unfinished = self.ledger.cutoff(self.now_ns())
        self.sup.stop_all(10)
        for rid, fut in list(self._futures.items()):
            fut.set_exception(ServiceClosed("service stopped before the request finished"))
        self._futures.clear()
        self.journal.close()
        if self._gc is not None:
            self._gc.stop()
        return unfinished

    # ---- thread-safe entry points ----
    def submit_request(self, req: Request) -> RequestHandle:
        """Never blocks. A full inbox is recorded by the scheduler as a rejected offer, not dropped."""
        if self._stop.is_set():
            raise ServiceClosed("service is stopping")
        h = RequestHandle(req.request_id)
        self._inbox.append(("submit" if len(self._inbox) < self._inbox_cap else "overflow", req, h))
        self._kick.set()
        return h

    def status(self, timeout_s: float = 2.0) -> dict:
        """Bounded snapshot taken on the scheduler thread, so it never reads state mid-update."""
        fut: Future = Future()
        self._inbox.append(("status", fut, None))
        self._kick.set()
        return fut.result(timeout_s)

    def cancel(self, request_id: str) -> None:
        self._inbox.append(("cancel", request_id, None))
        self._kick.set()

    # ---- scheduler thread ----
    def _send_hold(self, device_uuid: str, hold: bool) -> bool:
        """Every worker of the device gets the state; a worker with no staged batch ignores it. Sending again is harmless."""
        handles = {id(h): h for (uuid, _sid), h in self._route.items() if uuid == device_uuid}.values()
        return all(h.try_send(HOLD, hold=hold) for h in handles)

    def _send(self, batch: Batch) -> bool:
        h = self._route.get((batch.slot.device_uuid, batch.slot.slot_id))
        if h is not None and h.state == "READY":
            return h.try_send(EXECUTE, batch.batch_id, batch=batch, slot_id=batch.slot.slot_id)
        return False

    def _on_terminal(self, entry: LedgerEntry, res: Result | None) -> None:
        fut = self._futures.pop(entry.request.request_id, None)
        result = None if fut is None else InferenceResult(
            entry.request.request_id, entry.state.value, entry.error_code, res, entry.deadline_met,
            entry.request.intended_ns, entry.admitted_ns, entry.dispatch_ns, entry.terminal_ns,
            entry.slot.device_uuid if entry.slot else None)
        # Release the row before the caller can see the result: a client that has its answer may reuse the id at once.
        self.ledger.release(entry.request.request_id)
        if fut is not None:
            fut.set_result(result)

    def _loop(self) -> None:
        try:
            while True:
                nxt = self.sched.next_wake_ns()
                timeout = IDLE_TICK_S if nxt is None else min(max((nxt - self.now_ns()) / 1e9, 0.0), IDLE_TICK_S)
                self._kick.wait(timeout)
                self._kick.clear()
                now = self.now_ns()
                self._drain_inbox(now)
                self._drain_workers(now)
                self.sched.on_tick(now)
                self.sched.dispatch(now)
                if self._gc is not None and not self._inbox:
                    self._gc.idle_sweep(self.ledger.outstanding, time.monotonic())
                if self._stop.is_set() and not self._inbox:
                    return
        except BaseException as exc:  # noqa: BLE001 - recorded; the run becomes invalid rather than silently stalling
            self.crashed = exc
            self._stop.set()

    def _drain_inbox(self, now: int) -> None:
        for _ in range(2048):
            try:
                kind, a, h = self._inbox.popleft()
            except IndexError:
                return
            if kind == "barrier":
                a.set()
                continue
            if kind == "status":
                a.set_result({
                    "outstanding": self.ledger.outstanding, "queued": self.sched.queues.total(),
                    "counts": self.ledger.counts(), "occupancy": self.sched.occupancy(),
                    "devices": {u: {"healthy": d.healthy, "models": sorted(d.available_models()), "slots": len(d.slots)}
                                for u, d in self.sched.devices.items()},
                    "stats": {"dispatched_batches": self.sched.stats.dispatched_batches,
                              "ipc_full": self.sched.stats.ipc_full,
                              "ignored_completions": self.sched.stats.ignored_completions,
                              "worker_failures": self.sched.stats.worker_failures,
                              "worker_restarts": self.worker_restarts},
                    **({"gc": self._gc.stats()} if self._gc is not None else {})})
                continue
            if kind == "cancel":
                self.sched.cancel(a, now)
                continue
            rid = a.request_id
            if rid in self._futures:  # same id still active: the original keeps its future
                h.future.set_exception(LedgerError(f"duplicate active request id {rid}"))
                continue
            self._futures[rid] = h.future
            try:
                if kind == "overflow":
                    self.ledger.offer(a, now)
                    self.ledger.reject(rid, "ingress_overflow", now)
                    self._on_terminal(self.ledger.get(rid), None)
                else:
                    self.sched.submit(a, now)
            except LedgerError as exc:  # id already used by a finished request
                self._futures.pop(rid, None)
                h.future.set_exception(exc)

    def _drain_workers(self, now: int) -> None:
        for h in list(self.sup.workers.values()):
            if h.retired:
                continue
            for msg in h.poll_events(256):
                kind, p = msg["kind"], msg["payload"]
                if kind == "ACK" and "burned_iterations" in p:
                    self._burned.add(h.worker_id)
                elif kind == COMPLETE:
                    self.sched.on_completion(p["completion"], now)
                elif kind == ERROR:
                    if msg["batch_id"] and not p.get("fatal"):
                        self.sched.on_batch_error(msg["batch_id"], p.get("code", "error"), now, p.get("message", ""))
                    elif p.get("fatal"):
                        self._worker_down(h, now, p.get("code", "fatal"))
            if h.state == "UNHEALTHY":
                self._worker_down(h, now, "worker_unhealthy")
            elif h.state == "READY" and h.last_heartbeat_ns is not None and h.device_uuid:
                if _NOW() - h.last_heartbeat_ns > self.cfg.worker_timeout_ms * 1_000_000:
                    self._worker_down(h, now, "heartbeat_timeout")
            if h.worker_id in self._recovering:
                self._check_recovery(h, now)
        for worker_id, due in list(self._restart_due.items()):
            if now >= due:
                del self._restart_due[worker_id]
                self._restart_worker(self.sup.workers[worker_id], now)

    def _worker_down(self, h: WorkerHandle, now: int, reason: str) -> None:
        """A worker failed: fail what it owned, stop routing to it, and schedule a restart if the config allows one."""
        if h.worker_id in self._handled_down:
            return
        self._handled_down.add(h.worker_id)
        self._recovering.pop(h.worker_id, None)
        uuid = self._uuid_of_index.get(h.spec.visible_index)
        if uuid is not None:
            self.sched.on_worker_failure(uuid, now, reason, h.spec.slot_ids)
        lineage = (h.spec.visible_index, h.spec.slot_ids)
        used = self._restarts_used.get(lineage, 0)
        if self.cfg.worker_restart_max == 0:
            return
        if used >= self.cfg.worker_restart_max:
            self.journal.append("worker_restart_exhausted", now, data={
                "device": uuid, "slots": list(h.spec.slot_ids), "restarts": used, "reason": reason})
            return
        self._restarts_used[lineage] = used + 1
        self._restart_due[h.worker_id] = now + round(self.cfg.worker_restart_backoff_ms * 1_000_000)

    def _restart_worker(self, failed: WorkerHandle, now: int) -> None:
        new = self.sup.restart(failed)
        new.wakeup = self._kick.set
        self.worker_restarts += 1
        self._recovering[new.worker_id] = now + round(self._ready_timeout_s * 1e9)
        uuid = self._uuid_of_index[new.spec.visible_index]
        for sid in new.spec.slot_ids:
            self._route[(uuid, sid)] = new
        self.journal.append("worker_restart", now, data={
            "device": uuid, "slots": list(new.spec.slot_ids), "generation": new.generation,
            "attempt": self._restarts_used[(new.spec.visible_index, new.spec.slot_ids)]})

    def _check_recovery(self, h: WorkerHandle, now: int) -> None:
        """A restarted worker either reaches READY on the same physical GPU (route to it again) or is declared failed."""
        if h.state == "READY":
            uuid = self._uuid_of_index[h.spec.visible_index]
            del self._recovering[h.worker_id]
            if h.device_uuid != uuid:
                self.journal.append("worker_restart_mismatch", now, data={"expected": uuid, "got": h.device_uuid})
                h.state = "UNHEALTHY"
                self._worker_down(h, now, "device_changed")
                return
            self.sched.on_worker_recovered(uuid, h.spec.slot_ids, h.generation, now)
        elif now > self._recovering[h.worker_id]:
            h.state = "UNHEALTHY"
            self._worker_down(h, now, "restart_timeout")
