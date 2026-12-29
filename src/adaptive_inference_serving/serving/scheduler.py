"""Scheduler actor core. It is the only writer of request state: queues, ledger, slot credits and policy
state all change here, from one thread, on events the driver feeds it (arrival, completion, tick, failure).

The driver owns time and transport. It passes `now` (run-relative ns) into every call and provides `send`,
which must either take a batch for the named device slot or return False without any effect."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from adaptive_inference_serving.config import RunConfig
from adaptive_inference_serving.runtime.models import ModelRegistry
from adaptive_inference_serving.serving.batching import BatchLimits, Proposal, Wait, plan_batch
from adaptive_inference_serving.serving.ledger import Ledger, LedgerEntry
from adaptive_inference_serving.serving.policies import (Action, DeviceView, OfferedRequest, Outcome, Policy, SlotView, Snapshot,
                                     SoloCosts)
from adaptive_inference_serving.serving.queueing import Queued, QueueSet
from adaptive_inference_serving.types import Batch, Completion, RequestState, Request, Result, SlotKey

MS = 1_000_000
Send = Callable[[Batch], bool]
SendHold = Callable[[str, bool], bool]  # (device uuid, hold) -> whether the workers of that device were told
OnTerminal = Callable[[LedgerEntry, Result | None], None]


@dataclass(slots=True)
class _Slot:
    """One credit. `bound_model` is set when the slot is a worker process serving a single model (contexts mode);
    None means any model loaded on the device may use it (streams and serial modes)."""
    busy: bool = False
    batch: Batch | None = None
    dispatch_ns: int | None = None
    bound_model: str | None = None
    healthy: bool = True
    generation: int = 1  # the worker incarnation serving this slot; a restart raises it

    def release(self) -> None:
        self.busy, self.batch, self.dispatch_ns = False, None, None


@dataclass(slots=True)
class _Device:
    uuid: str
    generation: int
    order: int
    ready_models: frozenset[str]
    slots: list[_Slot]

    @property
    def healthy(self) -> bool:
        return any(s.healthy for s in self.slots)

    def available_models(self) -> frozenset[str]:
        """Models that at least one healthy slot can run."""
        out: set[str] = set()
        for s in self.slots:
            if s.healthy:
                out |= self.ready_models if s.bound_model is None else {s.bound_model}
        return frozenset(out)


@dataclass(slots=True)
class Stats:
    dispatched_batches: int = 0
    ipc_full: int = 0
    ignored_completions: int = 0
    worker_failures: int = 0


class Scheduler:
    def __init__(self, cfg: RunConfig, registry: ModelRegistry, ledger: Ledger, policy: Policy, send: Send,
                 on_terminal: OnTerminal | None = None, solo: SoloCosts | None = None,
                 send_hold: SendHold | None = None) -> None:
        self.cfg, self.registry, self.ledger, self.policy, self._send = cfg, registry, ledger, policy, send
        self._send_hold = send_hold if cfg.staging.enabled else None
        self._hold_sent: dict[str, bool] = {}  # device uuid -> hold state its workers were last told
        self.on_terminal = on_terminal
        self.solo = solo or SoloCosts()
        self.queues = QueueSet(cfg.max_queue_per_key)
        self.devices: dict[str, _Device] = {}
        self.limits = {
            "critical": BatchLimits(cfg.batching.critical.max_samples, round(cfg.batching.critical.wait_ms * MS)),
            "background": BatchLimits(cfg.batching.background.max_samples, round(cfg.batching.background.wait_ms * MS)),
        }
        self.stats = Stats()
        self._seq = 0
        self._batch_no = 0
        self._inflight: dict[str, tuple[_Device, int, Batch]] = {}
        self._wake_ns: int | None = None
        self._cap_notes: dict[tuple[str, str], dict] = {}

    # ---- devices ----
    def add_device(self, uuid: str, generation: int, ready_models: list[str], slots: int,
                   slot_models: list[str] | None = None) -> None:
        """`slot_models` binds slot i to one model (contexts mode); omitted, every slot may run any ready model."""
        if slot_models is not None and len(slot_models) != slots:
            raise ValueError(f"slot_models has {len(slot_models)} entries for {slots} slots")
        self.devices[uuid] = _Device(uuid, generation, len(self.devices), frozenset(ready_models),
                                     [_Slot(bound_model=None if slot_models is None else slot_models[i], generation=generation)
                                      for i in range(slots)])

    def _device_has_model(self, model_id: str) -> bool:
        return any(model_id in d.available_models() for d in self.devices.values())

    # ---- arrivals ----
    def submit(self, req: Request, now: int) -> RequestState:
        """Offer, validate and admit one request. Every outcome is recorded in the ledger."""
        self.ledger.offer(req, now)
        rid = req.request_id
        self.policy.on_offered(OfferedRequest(rid, req.model.model_id, req.traffic_class.value, req.samples,
                                              req.deadline_ns), now)
        try:
            spec = self.registry.get_spec(req.model.model_id)
        except KeyError:
            return self._reject(rid, "unknown_model", now)
        try:
            self.registry.validate_input(spec, req.input, req.samples, self.cfg.max_request_bytes)
        except ValueError:
            return self._reject(rid, "invalid_input", now)
        if not self._device_has_model(spec.id):
            return self._reject(rid, "no_ready_placement", now)
        if self.ledger.outstanding >= self.cfg.max_outstanding:
            return self._reject(rid, "queue_full", now)
        self._seq += 1
        if not self.queues.enqueue(Queued(req, self._seq, now)):
            return self._reject(rid, "queue_full", now)
        self.ledger.admit(rid, now)
        self.policy.on_arrival(spec.id, req.traffic_class, now)
        return RequestState.QUEUED

    def _reject(self, rid: str, reason: str, now: int) -> RequestState:
        self.ledger.reject(rid, reason, now)
        self._notify(rid, None)
        return RequestState.REJECTED

    def cancel(self, request_id: str, now: int) -> None:
        if self.ledger.cancel(request_id, now):
            self.queues.remove([request_id])
            self._notify(request_id, None)

    def _notify(self, rid: str, result: Result | None) -> None:
        entry = self.ledger.get(rid)
        req = entry.request
        self.policy.on_terminal(Outcome(rid, req.model.model_id, req.traffic_class.value, req.samples, req.deadline_ns,
                                        entry.state.value, entry.dispatch_ns, entry.terminal_ns))
        if self.on_terminal is not None:
            self.on_terminal(entry, result)

    # ---- completions and failures ----
    def on_completion(self, comp: Completion, now: int) -> None:
        rec = self._inflight.get(comp.batch_id)
        dev = self.devices.get(comp.slot.device_uuid)
        slot = dev.slots[comp.slot.slot_id] if dev is not None and 0 <= comp.slot.slot_id < len(dev.slots) else None
        if rec is None or slot is None or comp.slot.generation != slot.generation or rec[0] is not dev:
            self.stats.ignored_completions += 1  # stale generation, duplicate, or unknown batch
            self.ledger.sink and self.ledger.sink.append(
                "ignored_completion", now, [], batch_id=comp.batch_id,
                data={"generation": comp.slot.generation, "device": comp.slot.device_uuid})
            return
        _, slot_id, batch = self._inflight.pop(comp.batch_id)
        dev.slots[slot_id].release()  # credit released exactly once, here
        if self.ledger.sink is not None:  # worker-side stage durations (ns); host timestamps come from one monotonic clock
            ms = lambda v: None if v is None else round(v, 3)  # noqa: E731
            self.ledger.sink.append("batch_done", now, [], batch_id=comp.batch_id, data={
                "assemble_ns": comp.launch_start_ns - comp.worker_received_ns,
                "launch_ns": comp.launch_end_ns - comp.launch_start_ns,
                "gpu_wait_ns": (comp.gpu_done_observed_ns or comp.launch_end_ns) - comp.launch_end_ns,
                "extract_ns": comp.result_ready_ns - (comp.gpu_done_observed_ns or comp.launch_end_ns),
                "cuda_forward_ms": ms(comp.cuda_forward_ms), "cuda_h2d_ms": ms(comp.cuda_h2d_ms),
                "stages": comp.stages, "hold_ms": comp.hold_ms, "forced_releases": comp.forced_releases})
        by_id = {r.request_id: r for r in comp.results}
        for req in batch.requests:
            res = by_id.get(req.request_id) or Result(req.request_id, "failed", error_code="missing_result")
            self.ledger.complete(res, now)
            self._notify(req.request_id, res)

    def on_batch_error(self, batch_id: str, code: str, now: int, message: str = "") -> None:
        """The worker refused a batch it never started (e.g. bad slot state). Fail its requests, free the credit."""
        rec = self._inflight.pop(batch_id, None)
        if rec is None:
            return
        dev, slot_id, batch = rec
        dev.slots[slot_id].release()
        self.ledger.sink and self.ledger.sink.append("batch_error", now, [], batch_id=batch_id,
                                                      data={"code": code, "message": message[:500]})
        for req in batch.requests:
            res = Result(req.request_id, "failed", error_code=code)
            self.ledger.complete(res, now)
            self._notify(req.request_id, res)

    def on_worker_failure(self, uuid: str, now: int, reason: str, slot_ids: tuple[int, ...] | None = None) -> None:
        """Fail everything owned by a dead worker (execution state is unknown) and stop routing to its slots.
        `slot_ids` names the slots that worker served; omitted, the whole device failed. Repeats are ignored."""
        dev = self.devices.get(uuid)
        if dev is None:
            return
        failed = [i for i in (range(len(dev.slots)) if slot_ids is None else slot_ids) if dev.slots[i].healthy]
        if not failed:
            return
        for i in failed:
            dev.slots[i].healthy = False
        self.stats.worker_failures += 1
        self.ledger.sink and self.ledger.sink.append("worker_failed", now, [], data={
            "device": uuid, "reason": reason, "slots": failed})
        for bid in [b for b, (d, s, _batch) in self._inflight.items() if d is dev and s in failed]:
            _, slot_id, batch = self._inflight.pop(bid)
            dev.slots[slot_id].release()
            for req in batch.requests:
                res = Result(req.request_id, "failed", error_code="worker_failed")
                self.ledger.complete(res, now)
                self._notify(req.request_id, res)

    def on_worker_recovered(self, uuid: str, slot_ids: tuple[int, ...], generation: int, now: int) -> None:
        """A restarted worker is READY: route to its slots again under its new generation. Completions that still carry
        an older generation are ignored and journaled, so a late message from the dead process cannot free a credit."""
        dev = self.devices.get(uuid)
        if dev is None:
            raise ValueError(f"unknown device {uuid}")
        for i in slot_ids:
            slot = dev.slots[i]
            if slot.healthy or slot.busy:
                raise ValueError(f"slot {i} of {uuid} is not a failed, idle slot")
            if generation <= slot.generation:
                raise ValueError(f"generation {generation} does not advance slot {i} (now {slot.generation})")
        for i in slot_ids:
            dev.slots[i].healthy, dev.slots[i].generation = True, generation
        self._hold_sent.pop(uuid, None)  # the new worker process starts without a hold: send the current state again
        self.ledger.sink and self.ledger.sink.append("worker_recovered", now, [], data={
            "device": uuid, "slots": list(slot_ids), "generation": generation})

    # ---- time ----
    def on_tick(self, now: int) -> None:
        for rid, _reason in self.queues.expired(now, self.cfg.expiry_policy == "drop_expired",
                                                self.cfg.queue_max_residence_ms * MS):
            self.queues.remove([rid])
            self.ledger.expire(rid, now)
            self._notify(rid, None)
        for kind, data in self.policy.on_tick(now):  # the policy's own decisions, journaled in loop order
            if self.ledger.sink is not None:
                self.ledger.sink.append(kind, now, [], data=data)

    def next_wake_ns(self) -> int | None:
        """Earliest time something may become possible with no new event: a batch wait, pacing, or an expiry."""
        cands = [t for t in (self._wake_ns, self.policy.next_tick_ns(), self.queues.next_expiry_ns(
            self.cfg.expiry_policy == "drop_expired", self.cfg.queue_max_residence_ms * MS)) if t is not None]
        return min(cands) if cands else None

    # ---- dispatch ----
    def _snapshot(self, now: int) -> Snapshot:
        devs = tuple(DeviceView(
            d.uuid, d.order, d.healthy, d.available_models(),
            tuple(SlotView(i, s.busy, s.batch.model.model_id if s.batch else None,
                           s.batch.requests[0].traffic_class.value if s.batch else None,
                           s.batch.total_samples if s.batch else 0, s.dispatch_ns, s.bound_model, s.healthy,
                           s.batch.min_deadline_ns if s.batch else None)
                  for i, s in enumerate(d.slots)))
            for d in self.devices.values())
        queued: dict[tuple[str, str], tuple[int, int]] = {}
        for key in self.queues.keys():
            items = self.queues.ordered(key)
            queued[key] = (len(items), sum(i.request.samples for i in items))
        return Snapshot(now, devs, queued, self.cfg.same_instance_overlap)

    def _limits_for(self, model_id: str, cls: str) -> BatchLimits:
        """The configured limits, lowered (never raised) by the policy's cap. The cap and why are journaled with
        every dispatch of that queue, so a changed batch size is never silent."""
        limits = self.limits[cls]
        decision = self.policy.batch_cap(model_id, cls)
        if decision is None:
            self._cap_notes.pop((model_id, cls), None)
            return limits
        cap, reason = decision
        applied = cap is not None and cap < limits.max_samples
        self._cap_notes[(model_id, cls)] = {"cap_samples": cap, "cap_reason": reason, "cap_applied": applied}
        return replace(limits, max_samples=cap) if applied else limits

    def dispatch(self, now: int) -> int:
        """Commit as many dispatches as policy and credits allow. Returns the number committed."""
        committed, wake = 0, None
        for _ in range(sum(len(d.slots) for d in self.devices.values()) + 1):
            proposals: list[Proposal] = []
            for key in self.queues.keys():
                model_id, cls = key
                spec = self.registry.get_spec(model_id)
                limits = self._limits_for(model_id, cls)
                est = self.solo.est(model_id, limits.max_samples) or 0
                plan = plan_batch(spec, self.queues.ordered(key), limits, now, est)
                if isinstance(plan, Wait):
                    wake = plan.wake_ns if wake is None else min(wake, plan.wake_ns)
                elif plan is not None:
                    proposals.append(plan)
            if not proposals:
                break
            action = self.policy.choose(self._snapshot(now), proposals)
            if not isinstance(action, Action):
                if action.wake_ns is not None:
                    wake = action.wake_ns if wake is None else min(wake, action.wake_ns)
                break
            if not self._commit(action, now):
                wake = now + MS if wake is None else min(wake, now + MS)  # mailbox full: retry shortly
                break
            committed += 1
        if not self._update_holds(now):
            wake = now + MS if wake is None else min(wake, now + MS)  # mailbox full: tell the workers again shortly
        self._wake_ns = wake
        return committed

    def _update_holds(self, now: int) -> bool:
        """Tell each device's workers to hold staged batches while urgent work is running there, or is queued and has a free slot
        to start in. A queued urgent request with no free slot does not hold: the staged batches must finish to free one.
        Returns False if a hold message could not be sent (it is retried on the next dispatch)."""
        if self._send_hold is None:
            return True
        queued_models = {m for (m, cls) in self.queues.keys() if cls == "critical"}
        ok = True
        for dev in self.devices.values():
            running = any(s.busy and s.batch is not None and s.batch.requests[0].traffic_class.value == "critical"
                          for s in dev.slots)
            can_start = any(s.healthy and not s.busy and (
                (s.bound_model is None and dev.ready_models & queued_models) or s.bound_model in queued_models)
                for s in dev.slots)
            want = running or can_start
            if self._hold_sent.get(dev.uuid, False) == want:
                continue
            if self._send_hold(dev.uuid, want):
                self._hold_sent[dev.uuid] = want
                if self.ledger.sink is not None:
                    self.ledger.sink.append("hold", now, [], data={
                        "device": dev.uuid, "hold": want, "critical_running": running, "critical_can_start": can_start})
            else:
                ok = False
        return ok

    def _commit(self, action: Action, now: int) -> bool:
        dev = self.devices[action.device_uuid]
        p = action.proposal
        items = [self.queues.get(rid) for rid in p.request_ids]
        offs, a = [], 0
        for it in items:
            offs.append((a, a + it.request.samples))
            a += it.request.samples
        self._batch_no += 1
        n = self._batch_no
        head = items[0].request
        batch = Batch(f"b-{n}", f"d-{n}", head.model, tuple(self.registry.get_spec(p.model_id).supported_shapes[0]),
                      tuple(i.request for i in items), tuple(offs), p.total_samples,
                      SlotKey(dev.uuid, dev.slots[action.slot_id].generation, action.slot_id), p.earliest_deadline_ns, now)
        if not self._send(batch):  # nothing has changed yet: the requests stay queued
            self.stats.ipc_full += 1
            self._batch_no -= 1
            return False
        slot = dev.slots[action.slot_id]
        slot.busy, slot.batch, slot.dispatch_ns = True, batch, now
        self._inflight[batch.batch_id] = (dev, action.slot_id, batch)
        self.queues.remove(p.request_ids)
        self.ledger.dispatch(list(p.request_ids), batch.batch_id, batch.slot, now, decision_id=batch.decision_id,
                             data={"total_samples": p.total_samples, "policy": action.policy, "reason": action.reason,
                                   "flush": p.flush_reason, "model": p.model_id, "class": p.traffic_class,
                                   "considered": list(action.considered),
                                   **self._cap_notes.get((p.model_id, p.traffic_class), {})})
        self.policy.on_commit(action, now)
        self.stats.dispatched_batches += 1
        return True

    # ---- invariants (used by tests) ----
    def occupancy(self) -> dict[str, int]:
        return {d.uuid: sum(s.busy for s in d.slots) for d in self.devices.values()}

    def inflight_batches(self) -> int:
        return len(self._inflight)
